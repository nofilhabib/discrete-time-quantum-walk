"""Spectral degeneracy diagnostics, block-contrast metrics, and walk comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Literal, Sequence
import warnings

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from dtqw.graph import CommunityGraph, PortOrdering, rewire_degree_preserving, with_port_ordering
from dtqw.operators import CoinType, HilbertSpace, build_evolution_operator
from dtqw.walk import (
    DEFAULT_DEG_TOL,
    CoinInitScheme,
    NormalizationScheme,
    UnitarySpectrum,
    circular_phase_distance,
    classical_rw_finite_average,
    classical_rw_stationary,
    finite_time_average,
    infinite_time_average,
    spectral_decomposition_unitary,
)


@dataclass(frozen=True)
class DegeneracySummary:
    """Eigenvalue degeneracy statistics for a unitary evolution operator U."""

    dim: int
    num_distinct: int
    num_degenerate_clusters: int
    num_degenerate_eigenvalues: int
    max_multiplicity: int
    multiplicity_plus_one: int
    multiplicity_minus_one: int
    deg_tol: float
    cluster_multiplicities: tuple[tuple[complex, int], ...]


@dataclass(frozen=True)
class BlockContrastMetrics:
    """Community block-structure and localization diagnostics on an N x N probability matrix."""

    intra_mean: float
    intra_offdiag_mean: float
    inter_mean: float
    diagonal_mean: float
    contrast_ratio: float
    offdiag_contrast_ratio: float
    contrast_diff: float
    self_localization_ratio: float
    modularity_like_score: float
    threshold_q: float
    threshold_accuracy: float
    threshold_precision: float
    threshold_recall: float
    num_singleton_communities: int = 0
    threshold_q_is_exact_flat_baseline: bool = True


def eigenvalue_degeneracy_summary(
    U: np.ndarray,
    deg_tol: float = DEFAULT_DEG_TOL,
    spectrum: UnitarySpectrum | None = None,
) -> DegeneracySummary:
    """Count eigenvalue clusters and +/-1 degeneracies of unitary operator ``U``."""
    spec = spectral_decomposition_unitary(U, deg_tol=deg_tol) if spectrum is None else spectrum
    cluster_info: list[tuple[complex, int]] = []
    mult_plus_one = 0
    mult_minus_one = 0

    for cluster in spec.clusters:
        rep = complex(np.mean(spec.eigenvalues[cluster]))
        rep_phase = float(np.angle(rep))
        mult = int(len(cluster))
        cluster_info.append((rep, mult))
        if circular_phase_distance(rep_phase, 0.0) < deg_tol:
            mult_plus_one += mult
        elif circular_phase_distance(rep_phase, np.pi) < deg_tol:
            mult_minus_one += mult

    multiplicities = [m for _, m in cluster_info]
    num_deg_clusters = sum(1 for m in multiplicities if m > 1)
    num_deg_evals = sum(m for m in multiplicities if m > 1)

    return DegeneracySummary(
        dim=spec.eigenvalues.shape[0],
        num_distinct=len(cluster_info),
        num_degenerate_clusters=num_deg_clusters,
        num_degenerate_eigenvalues=num_deg_evals,
        max_multiplicity=max(multiplicities),
        multiplicity_plus_one=mult_plus_one,
        multiplicity_minus_one=mult_minus_one,
        deg_tol=deg_tol,
        cluster_multiplicities=tuple(cluster_info),
    )


def _is_unweighted_simple_graph(graph: CommunityGraph) -> bool:
    """Return True iff ``graph`` has no self-loops and every edge has unit weight 1.0."""
    if any(u == v for u, v in graph.edges):
        return False
    return all(np.isclose(float(graph.weights[u, v]), 1.0, atol=1e-12) for u, v in graph.edges)


def block_contrast_metrics(
    P: np.ndarray,
    graph: CommunityGraph,
    threshold_q: float | None = None,
    column_scale: Literal["degree", "strength", "none"] = "degree",
    warn_weighted_threshold: bool = True,
) -> BlockContrastMetrics:
    """Evaluate community block contrast, self-localization, and Mukai threshold accuracy.

    Off-diagonal contrast (``intra_offdiag_mean``, ``inter_mean``, ``offdiag_contrast_ratio``)
    and threshold classification are always computed on the symmetrized, non-negative,
    zero-diagonal affinity ``A = affinity_from_transition(P)`` so asymmetric transition
    matrices are scored identically to downstream clustering.

    Args:
        P: N x N transition or affinity matrix (rows = initial node i, cols = target node l).
        graph: ``CommunityGraph`` providing ground-truth community labels and D = 2|E|.
        threshold_q: Classification threshold for same-community pairs. When ``None``:
            * On unweighted simple graphs under ``column_scale="degree"``, uses Mukai &
              Hatano Eq. (20): ``q = 1 / D`` (exact flat CRW baseline).
            * On weighted graphs under ``column_scale="strength"``, uses the exact flat
              weighted CRW baseline ``q = 1 / sum(s_i)``.
            * On weighted/self-loop graphs under ``column_scale != "strength"``, emits a
              warning that Mukai's ``q = 1 / D`` applies only to unweighted simple graphs
              and flags ``threshold_q_is_exact_flat_baseline=False``.
        column_scale: Column normalization convention of ``P`` (``"degree"``, ``"strength"``,
            or ``"none"``).
        warn_weighted_threshold: If True (default), warns when ``threshold_q is None`` and
            ``q = 1 / D`` is evaluated on a weighted or self-loop graph.
    """
    P_arr = np.asarray(P, dtype=float)
    N = graph.num_nodes
    if P_arr.shape != (N, N):
        raise ValueError(f"Expected P of shape {(N, N)}, got {P_arr.shape}.")

    # Symmetrized non-negative matrix (preserving diagonal for self-localization) and strict A_ii=0 affinity
    P_sym = np.maximum(0.5 * (P_arr + P_arr.T), 0.0)
    aff = affinity_from_transition(P_arr)

    comm = graph.node_to_community
    same_mask = comm[:, None] == comm[None, :]
    diag_mask = np.eye(N, dtype=bool)
    intra_offdiag_mask = same_mask & (~diag_mask)
    inter_mask = ~same_mask

    num_singletons = sum(1 for nodes in graph.communities.values() if len(nodes) < 2)
    eps = 1e-15

    intra_mean = float(np.mean(P_sym[same_mask]))
    diagonal_mean = float(np.mean(P_sym[diag_mask]))
    inter_mean = float(np.mean(aff[inter_mask])) if np.any(inter_mask) else float("nan")

    if np.any(intra_offdiag_mask):
        intra_offdiag_mean = float(np.mean(aff[intra_offdiag_mask]))
        offdiag_contrast_ratio = (
            intra_offdiag_mean / max(inter_mean, eps) if np.isfinite(inter_mean) else float("nan")
        )
        self_localization_ratio = diagonal_mean / max(intra_offdiag_mean, eps)
    else:
        warnings.warn(
            "All communities are singletons (no intra-community off-diagonal pairs); "
            "intra_offdiag_mean, offdiag_contrast_ratio, and self_localization_ratio are NaN.",
            UserWarning,
            stacklevel=2,
        )
        intra_offdiag_mean = float("nan")
        offdiag_contrast_ratio = float("nan")
        self_localization_ratio = float("nan")

    contrast_ratio = intra_mean / max(inter_mean, eps) if np.isfinite(inter_mean) else float("nan")
    contrast_diff = (intra_mean - inter_mean) if np.isfinite(inter_mean) else float("nan")

    is_unw_simple = _is_unweighted_simple_graph(graph)
    if threshold_q is not None:
        q = float(threshold_q)
        q_exact = True
    elif is_unw_simple:
        q = 1.0 / float(graph.num_directed_edges)
        q_exact = column_scale == "degree"
    elif column_scale == "strength":
        total_strength = float(np.sum(graph.strengths))
        q = 1.0 / max(total_strength, eps)
        q_exact = True
    else:
        q = 1.0 / float(graph.num_directed_edges)
        q_exact = False
        if warn_weighted_threshold:
            warnings.warn(
                "Mukai's flat threshold q = 1/D applies strictly to unweighted simple graphs "
                "under degree normalization; on weighted or self-loop graphs, the flat stationary "
                "CRW baseline requires column_scale='strength' with q = 1 / sum(s_i).",
                UserWarning,
                stacklevel=2,
            )

    # Modularity-like excess mass inside ground-truth community blocks relative to uniform baseline.
    mean_all = float(np.mean(P_sym))
    total_mass = float(np.sum(P_sym))
    modularity_like = (
        float(np.sum((P_sym - mean_all)[same_mask])) / max(total_mass, eps)
        if total_mass > eps
        else 0.0
    )

    # Threshold classification on off-diagonal pairs (i != l): predicts same community iff aff[i, l] > q.
    offdiag_mask = ~diag_mask
    pred_same = (aff > q) & offdiag_mask
    true_same = intra_offdiag_mask

    tp = int(np.sum(pred_same & true_same))
    tn = int(np.sum((~pred_same) & inter_mask))
    fp = int(np.sum(pred_same & inter_mask))
    fn = int(np.sum((~pred_same) & true_same))
    total_offdiag = tp + tn + fp + fn

    accuracy = (tp + tn) / max(total_offdiag, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)

    return BlockContrastMetrics(
        intra_mean=intra_mean,
        intra_offdiag_mean=intra_offdiag_mean,
        inter_mean=inter_mean,
        diagonal_mean=diagonal_mean,
        contrast_ratio=contrast_ratio,
        offdiag_contrast_ratio=offdiag_contrast_ratio,
        contrast_diff=contrast_diff,
        self_localization_ratio=self_localization_ratio,
        modularity_like_score=modularity_like,
        threshold_q=q,
        threshold_accuracy=accuracy,
        threshold_precision=precision,
        threshold_recall=recall,
        num_singleton_communities=num_singletons,
        threshold_q_is_exact_flat_baseline=q_exact,
    )


def convergence_curve_quantum(
    U: np.ndarray,
    space: HilbertSpace,
    P_inf: np.ndarray,
    T_values: Sequence[int],
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    deg_tol: float = DEFAULT_DEG_TOL,
    spectrum: UnitarySpectrum | None = None,
    graph: CommunityGraph | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Frobenius and max-abs distance ``||P_bar(T) - P_bar(inf)||`` across ``T_values``."""
    spec = spectral_decomposition_unitary(U, deg_tol=deg_tol) if spectrum is None else spectrum
    frob = np.empty(len(T_values), dtype=float)
    max_abs = np.empty(len(T_values), dtype=float)
    for idx, T in enumerate(T_values):
        P_T = finite_time_average(
            U=U,
            space=space,
            T=int(T),
            init=init,
            normalization=normalization,
            deg_tol=deg_tol,
            spectrum=spec,
            graph=graph,
        )
        diff = P_T - P_inf
        frob[idx] = float(np.linalg.norm(diff, ord="fro"))
        max_abs[idx] = float(np.max(np.abs(diff)))
    return frob, max_abs


def convergence_curve_classical(
    graph: CommunityGraph,
    P_inf: np.ndarray,
    T_values: Sequence[int],
    normalization: NormalizationScheme = "target_degree",
    use_edge_weights: bool = False,
    include_t0: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Frobenius and max-abs distance ``||P_bar^CRW(T) - P^CRW_inf||`` across ``T_values``."""
    frob = np.empty(len(T_values), dtype=float)
    max_abs = np.empty(len(T_values), dtype=float)
    for idx, T in enumerate(T_values):
        P_T = classical_rw_finite_average(
            graph=graph,
            T=int(T),
            normalization=normalization,
            include_t0=include_t0,
            use_edge_weights=use_edge_weights,
        )
        diff = P_T - P_inf
        frob[idx] = float(np.linalg.norm(diff, ord="fro"))
        max_abs[idx] = float(np.max(np.abs(diff)))
    return frob, max_abs


def null_model_rewiring_benchmark(
    graph: CommunityGraph,
    coin: CoinType = "fourier",
    num_trials: int = 10,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    deg_tol: float = DEFAULT_DEG_TOL,
    base_seed: int = 100,
) -> dict[str, float]:
    """Compare block-diagonal contrast on ``graph`` vs degree-preserving rewired null graphs."""
    U_orig, _, _, space_orig = build_evolution_operator(graph, coin=coin)
    P_orig = infinite_time_average(
        U_orig, space_orig, init=init, normalization=normalization, deg_tol=deg_tol, graph=graph
    )
    m_orig = block_contrast_metrics(P_orig, graph)

    rewired_ratios: list[float] = []
    rewired_offdiag_ratios: list[float] = []
    rewired_mod: list[float] = []

    for trial in range(num_trials):
        g_null = rewire_degree_preserving(graph, seed=base_seed + trial, port_ordering=graph.port_ordering)
        U_null, _, _, space_null = build_evolution_operator(g_null, coin=coin)
        P_null = infinite_time_average(
            U_null, space_null, init=init, normalization=normalization, deg_tol=deg_tol, graph=g_null
        )
        m_null = block_contrast_metrics(P_null, g_null)
        rewired_ratios.append(m_null.contrast_ratio)
        rewired_offdiag_ratios.append(m_null.offdiag_contrast_ratio)
        rewired_mod.append(m_null.modularity_like_score)

    return {
        "orig_contrast_ratio": m_orig.contrast_ratio,
        "orig_offdiag_contrast_ratio": m_orig.offdiag_contrast_ratio,
        "orig_modularity_like": m_orig.modularity_like_score,
        "null_contrast_ratio_mean": float(np.mean(rewired_ratios)),
        "null_contrast_ratio_std": float(np.std(rewired_ratios)),
        "null_offdiag_contrast_ratio_mean": float(np.mean(rewired_offdiag_ratios)),
        "null_offdiag_contrast_ratio_std": float(np.std(rewired_offdiag_ratios)),
        "null_modularity_like_mean": float(np.mean(rewired_mod)),
        "null_modularity_like_std": float(np.std(rewired_mod)),
    }


def compare_walks(
    graph: CommunityGraph,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    crw_finite_T: int = 15,
    deg_tol: float = DEFAULT_DEG_TOL,
) -> dict[str, dict[str, object]]:
    """Run Fourier DTQW, Grover DTQW, and Classical RW (inf & finite T) and collect diagnostics."""
    results: dict[str, dict[str, object]] = {}

    for label, coin in [("Fourier DTQW", "fourier"), ("Grover DTQW", "grover")]:
        U, S, C, space = build_evolution_operator(graph, coin=coin)  # type: ignore[arg-type]
        spec = spectral_decomposition_unitary(U, deg_tol=deg_tol)
        P_inf = infinite_time_average(
            U, space, init=init, normalization=normalization, deg_tol=deg_tol, spectrum=spec, graph=graph
        )
        P_raw = infinite_time_average(
            U, space, init=init, normalization="none", deg_tol=deg_tol, spectrum=spec, graph=graph
        )
        results[label] = {
            "U": U,
            "S": S,
            "C": C,
            "space": space,
            "spectrum": spec,
            "P_inf": P_inf,
            "P_raw": P_raw,
            "degeneracy": eigenvalue_degeneracy_summary(U, deg_tol=deg_tol, spectrum=spec),
            "metrics": block_contrast_metrics(P_inf, graph),
        }

    P_crw_inf = classical_rw_stationary(graph, normalization=normalization)
    P_crw_finite = classical_rw_finite_average(
        graph, T=crw_finite_T, normalization=normalization, include_t0=False
    )

    results["Classical RW (inf)"] = {
        "P_inf": P_crw_inf,
        "metrics": block_contrast_metrics(P_crw_inf, graph),
    }
    results[f"Classical RW (T={crw_finite_T})"] = {
        "P_inf": P_crw_finite,
        "metrics": block_contrast_metrics(P_crw_finite, graph),
    }
    return results


@dataclass(frozen=True)
class PortOrderingSweepResult:
    """Results of sweeping port orderings (deterministic + random ensemble) for a coin."""

    coin: CoinType
    num_random_seeds: int
    deterministic_P: dict[str, np.ndarray]
    deterministic_metrics: dict[str, BlockContrastMetrics]
    deterministic_distinct_evals: dict[str, int]
    random_P_stack: np.ndarray  # shape (num_random_seeds, N, N)
    random_metrics: tuple[BlockContrastMetrics, ...]
    random_distinct_evals: np.ndarray
    ensemble_mean_P: np.ndarray
    ensemble_std_P: np.ndarray
    ensemble_mean_metrics: BlockContrastMetrics
    grover_max_diff_across_seeds: float
    grover_metrics: BlockContrastMetrics
    mean_relative_matrix_dispersion: float
    grover_distinct_evals: int = 0
    hilbert_dim: int = 0


def run_port_ordering_sweep(
    graph: CommunityGraph,
    coin: CoinType = "fourier",
    num_random_seeds: int = 50,
    base_seed: int = 0,
    deterministic_orderings: Sequence[PortOrdering] = ("ascending", "geometric", "degree_desc"),
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    deg_tol: float = DEFAULT_DEG_TOL,
) -> PortOrderingSweepResult:
    """Evaluate sensitivity of ``P_bar(inf)`` to local port ordering across deterministic & random seeds.

    Also computes the ensemble-averaged matrix ``<P_bar_random(inf)>`` across all random
    port permutations and verifies Grover coin permutation invariance across ALL random seeds.
    """
    det_P: dict[str, np.ndarray] = {}
    det_metrics: dict[str, BlockContrastMetrics] = {}
    det_distinct: dict[str, int] = {}

    for ordering in deterministic_orderings:
        if ordering == "geometric" and graph.positions is None:
            continue
        g_ord = with_port_ordering(graph, port_ordering=ordering)
        U, _, _, sp = build_evolution_operator(g_ord, coin=coin)
        spec = spectral_decomposition_unitary(U, deg_tol=deg_tol)
        P_inf = infinite_time_average(
            U, sp, init=init, normalization=normalization, deg_tol=deg_tol, spectrum=spec, graph=g_ord
        )
        det_P[ordering] = P_inf
        det_metrics[ordering] = block_contrast_metrics(P_inf, g_ord)
        det_distinct[ordering] = eigenvalue_degeneracy_summary(U, deg_tol=deg_tol, spectrum=spec).num_distinct

    N = graph.num_nodes
    rand_stack = np.empty((num_random_seeds, N, N), dtype=float)
    rand_metrics: list[BlockContrastMetrics] = []
    rand_distinct = np.empty(num_random_seeds, dtype=int)

    # Grover invariance check across ALL random port permutations
    edge_weights = [float(graph.weights[u, v]) for u, v in graph.edges]
    has_nonunit_weights = bool(edge_weights) and (not np.allclose(edge_weights, 1.0, atol=1e-12))
    grover_coin_type: CoinType = "weighted_grover" if has_nonunit_weights else "grover"

    g_asc = with_port_ordering(graph, port_ordering="ascending")
    U_g_ref, _, _, sp_g_ref = build_evolution_operator(g_asc, coin=grover_coin_type)
    spec_g_ref = spectral_decomposition_unitary(U_g_ref, deg_tol=deg_tol)
    P_g_ref = infinite_time_average(
        U_g_ref,
        sp_g_ref,
        init=init,
        normalization=normalization,
        deg_tol=deg_tol,
        spectrum=spec_g_ref,
        graph=g_asc,
    )
    grover_deg = eigenvalue_degeneracy_summary(U_g_ref, deg_tol=deg_tol, spectrum=spec_g_ref)
    grover_metrics = block_contrast_metrics(P_g_ref, g_asc)
    grover_max_diff = 0.0

    for idx in range(num_random_seeds):
        seed = base_seed + idx
        g_rnd = with_port_ordering(graph, port_ordering="random", seed=seed)

        U, _, _, sp = build_evolution_operator(g_rnd, coin=coin)
        spec = spectral_decomposition_unitary(U, deg_tol=deg_tol)
        P_inf = infinite_time_average(
            U, sp, init=init, normalization=normalization, deg_tol=deg_tol, spectrum=spec, graph=g_rnd
        )
        rand_stack[idx] = P_inf
        rand_metrics.append(block_contrast_metrics(P_inf, g_rnd))
        rand_distinct[idx] = eigenvalue_degeneracy_summary(U, deg_tol=deg_tol, spectrum=spec).num_distinct

        # Verify Grover permutation invariance on EVERY random port seed
        U_g, _, _, sp_g = build_evolution_operator(g_rnd, coin=grover_coin_type)
        P_g = infinite_time_average(
            U_g, sp_g, init=init, normalization=normalization, deg_tol=deg_tol, graph=g_rnd
        )
        grover_max_diff = max(grover_max_diff, float(np.max(np.abs(P_g - P_g_ref))))

    ens_mean = np.mean(rand_stack, axis=0)
    ens_std = np.std(rand_stack, axis=0)
    ens_metrics = block_contrast_metrics(ens_mean, graph)

    mean_norm = float(np.linalg.norm(ens_mean, ord="fro"))
    rel_dispersions = [
        float(np.linalg.norm(rand_stack[i] - ens_mean, ord="fro")) / max(mean_norm, 1e-15)
        for i in range(num_random_seeds)
    ]

    return PortOrderingSweepResult(
        coin=coin,
        num_random_seeds=num_random_seeds,
        deterministic_P=det_P,
        deterministic_metrics=det_metrics,
        deterministic_distinct_evals=det_distinct,
        random_P_stack=rand_stack,
        random_metrics=tuple(rand_metrics),
        random_distinct_evals=rand_distinct,
        ensemble_mean_P=ens_mean,
        ensemble_std_P=ens_std,
        ensemble_mean_metrics=ens_metrics,
        grover_max_diff_across_seeds=grover_max_diff,
        grover_metrics=grover_metrics,
        mean_relative_matrix_dispersion=float(np.mean(rel_dispersions)),
        grover_distinct_evals=grover_deg.num_distinct,
        hilbert_dim=grover_deg.dim,
    )


# ---------------------------------------------------------------------------
# Kernel-based community extraction & weighted-network benchmarking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KernelBenchmarkRow:
    """Evaluation summary for a single walk or direct-affinity baseline."""

    name: str
    ari_spectral: float
    nmi_spectral: float
    ari_louvain: float
    nmi_louvain: float
    louvain_num_clusters: int
    offdiag_contrast_ratio: float
    self_localization_ratio: float
    distinct_eigenvalues: int | None
    hilbert_dim: int | None
    runtime_sec: float
    matrix: np.ndarray
    extra: dict[str, float]
    oracle: bool = False
    normalization: str = "target_degree"
    column_scale: str = "degree"


def resolve_cluster_seeds(
    seed: int = 42,
    n_seeds: int = 1,
    cluster_seeds: Sequence[int] | None = None,
) -> tuple[int, ...]:
    """Resolve one or more clustering RNG seeds for multi-seed Spectral / Louvain evaluation."""
    if cluster_seeds is not None:
        seeds = tuple(int(s) for s in cluster_seeds)
        if not seeds:
            raise ValueError("cluster_seeds must be non-empty.")
        return seeds
    if n_seeds <= 0:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}.")
    return tuple(int(seed) + i for i in range(int(n_seeds)))


def affinity_from_transition(P: np.ndarray) -> np.ndarray:
    """Convert any N x N matrix into a symmetric non-negative affinity with zero diagonal."""
    A = 0.5 * (np.asarray(P, dtype=float) + np.asarray(P, dtype=float).T)
    A = np.maximum(A, 0.0)
    np.fill_diagonal(A, 0.0)
    return A


def cluster_affinity_spectral(
    affinity: np.ndarray,
    num_clusters: int,
    seed: int = 42,
) -> np.ndarray:
    """Extract hard community labels via Spectral Clustering on a precomputed affinity matrix."""
    A = affinity_from_transition(affinity)
    # Guard against numerical all-zero rows so SpectralClustering never fails
    row_sums = A.sum(axis=1)
    if np.any(row_sums <= 1e-15):
        A = A + 1e-12
        np.fill_diagonal(A, 0.0)
    sc = SpectralClustering(
        n_clusters=int(num_clusters),
        affinity="precomputed",
        random_state=seed,
        assign_labels="kmeans",
        n_init=10,
    )
    return sc.fit_predict(A)


def cluster_affinity_louvain(
    affinity: np.ndarray,
    seed: int = 42,
    resolution: float = 1.0,
) -> np.ndarray:
    """Extract unsupervised community labels via Louvain modularity optimization."""
    A = affinity_from_transition(affinity)
    N = A.shape[0]
    g = nx.Graph()
    g.add_nodes_from(range(N))
    for i in range(N):
        for j in range(i + 1, N):
            if A[i, j] > 0.0:
                g.add_edge(i, j, weight=float(A[i, j]))
    comms = nx.community.louvain_communities(g, weight="weight", resolution=resolution, seed=seed)
    labels = np.empty(N, dtype=int)
    for cid, members in enumerate(comms):
        for node in members:
            labels[int(node)] = cid
    return labels


def score_community_kernel(
    matrix: np.ndarray,
    graph: CommunityGraph,
    *,
    seed: int = 42,
    n_cluster_seeds: int = 1,
    cluster_seeds: Sequence[int] | None = None,
    include_louvain: bool = True,
    louvain_resolution: float = 1.0,
    normalization: str = "target_degree",
    column_scale: Literal["degree", "strength", "none"] = "degree",
    oracle: bool = False,
    return_partitions: bool = False,
) -> dict[str, object]:
    """Canonical community-detection scoring & contrast pipeline for any N x N kernel.

    Consolidates all per-script scoring helpers into one consistent pipeline:
      * Always forms ``aff = affinity_from_transition(matrix)`` (symmetric, non-negative,
        strictly ``A_ii == 0``) and computes ALL off-diagonal contrast metrics
        (``offdiag_contrast``, ``per_community_contrast``, ``smallest_contrast``,
        ``weakest_contrast``) on ``aff``.
      * Computes ``weakest_contrast`` as the actual minimum contrast across all non-singleton
        communities (fixing the equal-sized-sector tie bug). For ``smallest_contrast``, when
        multiple communities tie for minimum size, selects the minimum contrast among them.
      * Supports multi-seed Spectral & Louvain evaluation (reporting mean and std across
        ``cluster_seeds``).
      * Explicitly records ``normalization``, ``column_scale``, and ``oracle`` provenance.
    """
    y_true = graph.node_to_community
    num_clusters = len(graph.communities)
    seeds = resolve_cluster_seeds(seed=seed, n_seeds=n_cluster_seeds, cluster_seeds=cluster_seeds)

    aff = affinity_from_transition(matrix)
    assert np.all(np.diag(aff) == 0.0)

    ari_s_list: list[float] = []
    nmi_s_list: list[float] = []
    worst_f1_list: list[float] = []
    macro_f1_list: list[float] = []
    per_f1_lists: dict[int, list[float]] = {int(c): [] for c in sorted(graph.communities.keys())}

    ari_l_list: list[float] = []
    nmi_l_list: list[float] = []
    num_l_list: list[float] = []
    louv_worst_list: list[float] = []
    louv_macro_list: list[float] = []

    first_y_spec: np.ndarray | None = None
    first_y_louv: np.ndarray | None = None
    first_matched: dict[int, int | None] | None = None

    for s in seeds:
        y_spec = cluster_affinity_spectral(aff, num_clusters=num_clusters, seed=s)
        f1_spec = per_community_f1_hungarian(y_true, y_spec)
        ari_s_list.append(float(adjusted_rand_score(y_true, y_spec)))
        nmi_s_list.append(float(normalized_mutual_info_score(y_true, y_spec)))
        worst_f1_list.append(float(f1_spec.worst_f1))
        macro_f1_list.append(float(f1_spec.macro_f1))
        for cid, val in f1_spec.per_community_f1.items():
            per_f1_lists[int(cid)].append(float(val))
        if first_y_spec is None:
            first_y_spec = y_spec
            first_matched = f1_spec.matched_pred_cluster

        if include_louvain:
            y_louv = cluster_affinity_louvain(aff, seed=s, resolution=louvain_resolution)
            f1_louv = per_community_f1_hungarian(y_true, y_louv)
            ari_l_list.append(float(adjusted_rand_score(y_true, y_louv)))
            nmi_l_list.append(float(normalized_mutual_info_score(y_true, y_louv)))
            num_l_list.append(float(len(np.unique(y_louv))))
            louv_worst_list.append(float(f1_louv.worst_f1))
            louv_macro_list.append(float(f1_louv.macro_f1))
            if first_y_louv is None:
                first_y_louv = y_louv

    # Off-diagonal contrast on strict zero-diagonal symmetrized affinity; self_loc from matrix vs aff
    cm_full = block_contrast_metrics(
        matrix, graph, column_scale=column_scale, warn_weighted_threshold=False
    )
    per_c = per_community_block_contrast(aff, graph)
    valid_contr = {int(c): float(v) for c, v in per_c.items() if np.isfinite(v)}

    if valid_contr:
        weakest_contrast_cid = min(valid_contr.keys(), key=lambda c: valid_contr[c])
        weakest_contrast = valid_contr[weakest_contrast_cid]
    else:
        weakest_contrast_cid = -1
        weakest_contrast = float("nan")

    min_size = min(len(nodes) for nodes in graph.communities.values())
    smallest_candidates = sorted(
        int(c) for c, nodes in graph.communities.items() if len(nodes) == min_size
    )
    smallest_unique = len(smallest_candidates) == 1
    if smallest_unique:
        smallest_cid = smallest_candidates[0]
        smallest_contrast = float(per_c[smallest_cid])
        smallest_f1 = float(np.mean(per_f1_lists[smallest_cid]))
    else:
        # Equal-sized communities (e.g., 6 x 10 GICS sectors): pick actual weakest among tied smallest
        valid_small = [c for c in smallest_candidates if c in valid_contr]
        smallest_cid = (
            min(valid_small, key=lambda c: valid_contr[c]) if valid_small else smallest_candidates[0]
        )
        smallest_contrast = float(per_c[smallest_cid])
        smallest_f1 = float(min(np.mean(per_f1_lists[c]) for c in smallest_candidates))

    per_f1_mean = {int(c): float(np.mean(vals)) for c, vals in per_f1_lists.items()}

    result: dict[str, object] = {
        "ari": float(np.mean(ari_s_list)),
        "ari_spectral": float(np.mean(ari_s_list)),
        "ari_spectral_std": float(np.std(ari_s_list)),
        "nmi": float(np.mean(nmi_s_list)),
        "nmi_spectral": float(np.mean(nmi_s_list)),
        "nmi_spectral_std": float(np.std(nmi_s_list)),
        "worst_f1": float(np.mean(worst_f1_list)),
        "worst_f1_std": float(np.std(worst_f1_list)),
        "macro_f1": float(np.mean(macro_f1_list)),
        "macro_f1_std": float(np.std(macro_f1_list)),
        "per_community_f1": per_f1_mean,
        "offdiag_contrast": float(cm_full.offdiag_contrast_ratio),
        "self_loc": float(cm_full.self_localization_ratio),
        "per_community_contrast": per_c,
        "smallest_community_id": int(smallest_cid),
        "smallest_community_is_unique": bool(smallest_unique),
        "smallest_f1": float(smallest_f1),
        "smallest_contrast": float(smallest_contrast),
        "weakest_contrast_community_id": int(weakest_contrast_cid),
        "weakest_contrast": float(weakest_contrast),
        "num_singleton_communities": int(cm_full.num_singleton_communities),
        "normalization": normalization,
        "column_scale": column_scale,
        "oracle": bool(oracle),
        "cluster_seeds": seeds,
        "n_cluster_seeds": len(seeds),
        "louvain_resolution": float(louvain_resolution),
    }

    for cid, score in per_f1_mean.items():
        result[f"f1_c{cid}"] = score

    if include_louvain:
        result.update(
            {
                "ari_louvain": float(np.mean(ari_l_list)),
                "ari_louvain_std": float(np.std(ari_l_list)),
                "nmi_louvain": float(np.mean(nmi_l_list)),
                "nmi_louvain_std": float(np.std(nmi_l_list)),
                "num_louv": float(np.mean(num_l_list)),
                "louv_worst_f1": float(np.mean(louv_worst_list)),
                "louv_macro_f1": float(np.mean(louv_macro_list)),
            }
        )

    if return_partitions:
        result["y_spectral"] = first_y_spec
        result["y_louvain"] = first_y_louv
        result["matched_pred_cluster"] = first_matched

    return result


def evaluate_community_kernel(
    name: str,
    matrix: np.ndarray,
    graph: CommunityGraph,
    runtime_sec: float,
    distinct_eigenvalues: int | None = None,
    hilbert_dim: int | None = None,
    seed: int = 42,
    n_cluster_seeds: int = 1,
    cluster_seeds: Sequence[int] | None = None,
    louvain_resolution: float = 1.0,
    normalization: str = "target_degree",
    column_scale: Literal["degree", "strength", "none"] = "degree",
    oracle: bool = False,
    extra: dict[str, float] | None = None,
) -> KernelBenchmarkRow:
    """Evaluate a transition or affinity matrix with Spectral Clustering, Louvain, and contrast metrics."""
    scored = score_community_kernel(
        matrix=matrix,
        graph=graph,
        seed=seed,
        n_cluster_seeds=n_cluster_seeds,
        cluster_seeds=cluster_seeds,
        include_louvain=True,
        louvain_resolution=louvain_resolution,
        normalization=normalization,
        column_scale=column_scale,
        oracle=oracle,
    )
    extra_dict: dict[str, float] = {} if extra is None else dict(extra)
    extra_dict["worst_f1"] = float(scored["worst_f1"])  # type: ignore[arg-type]
    extra_dict["macro_f1"] = float(scored["macro_f1"])  # type: ignore[arg-type]
    extra_dict["weakest_contrast"] = float(scored["weakest_contrast"])  # type: ignore[arg-type]
    extra_dict["n_cluster_seeds"] = float(scored["n_cluster_seeds"])  # type: ignore[arg-type]
    if int(scored["n_cluster_seeds"]) > 1:  # type: ignore[arg-type]
        extra_dict["ari_spectral_std"] = float(scored["ari_spectral_std"])  # type: ignore[arg-type]
        extra_dict["ari_louvain_std"] = float(scored["ari_louvain_std"])  # type: ignore[arg-type]

    return KernelBenchmarkRow(
        name=name,
        ari_spectral=float(scored["ari_spectral"]),  # type: ignore[arg-type]
        nmi_spectral=float(scored["nmi_spectral"]),  # type: ignore[arg-type]
        ari_louvain=float(scored["ari_louvain"]),  # type: ignore[arg-type]
        nmi_louvain=float(scored["nmi_louvain"]),  # type: ignore[arg-type]
        louvain_num_clusters=int(round(float(scored["num_louv"]))),  # type: ignore[arg-type]
        offdiag_contrast_ratio=float(scored["offdiag_contrast"]),  # type: ignore[arg-type]
        self_localization_ratio=float(scored["self_loc"]),  # type: ignore[arg-type]
        distinct_eigenvalues=distinct_eigenvalues,
        hilbert_dim=hilbert_dim,
        runtime_sec=runtime_sec,
        matrix=matrix,
        extra=extra_dict,
        oracle=oracle,
        normalization=normalization,
        column_scale=column_scale,
    )


def benchmark_weighted_network(
    graph: CommunityGraph,
    phase_thetas: Sequence[float] = (
        np.pi / 4.0,
        np.pi / 2.0,
        3.0 * np.pi / 4.0,
        5.0 * np.pi / 6.0,
        np.pi,
    ),
    crw_T_grid: Sequence[int] = (3, 5, 10, 15, 25, 50),
    crw_fixed_T: int = 15,
    fourier_port_avg_seeds: int = 10,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    deg_tol: float = DEFAULT_DEG_TOL,
    cluster_seed: int = 42,
    n_cluster_seeds: int = 1,
    cluster_seeds: Sequence[int] | None = None,
) -> dict[str, object]:
    """Run all DTQW variants, Classical RW baselines, and direct W clustering on ``graph``.

    Standardizes CRW Cesaro averaging on ``include_t0=False`` (``t = 1..T``), explicitly
    records column scaling (``"degree"`` for quantum vs. ``"strength"`` for weighted CRW),
    and tags label-selected rows (``best theta``, ``best T``) with ``oracle=True``.

    Returns a dictionary containing:
      * ``rows``: ordered list of ``KernelBenchmarkRow`` for summary tables/plots.
      * ``phase_sweep``: list of ``(theta, KernelBenchmarkRow)`` across ``phase_thetas``.
      * ``crw_sweep``: list of ``(T, KernelBenchmarkRow)`` across ``crw_T_grid``.
      * ``by_name``: lookup dict from row name to ``KernelBenchmarkRow``.
    """
    rows: list[KernelBenchmarkRow] = []
    q_col_scale: Literal["degree", "strength", "none"] = "none" if normalization == "none" else "degree"
    crw_col_scale: Literal["degree", "strength", "none"] = "none" if normalization == "none" else "strength"

    # 1. Fourier DTQW (weight_desc)
    t0 = time.perf_counter()
    g_wdesc = with_port_ordering(graph, port_ordering="weight_desc")
    U_f, _, _, sp_f = build_evolution_operator(g_wdesc, coin="fourier")
    spec_f = spectral_decomposition_unitary(U_f, deg_tol=deg_tol)
    P_f = infinite_time_average(
        U_f, sp_f, init=init, normalization=normalization, deg_tol=deg_tol, spectrum=spec_f, graph=g_wdesc
    )
    dt = time.perf_counter() - t0
    deg_f = eigenvalue_degeneracy_summary(U_f, deg_tol=deg_tol, spectrum=spec_f)
    rows.append(
        evaluate_community_kernel(
            name="Fourier DTQW (weight_desc)",
            matrix=P_f,
            graph=g_wdesc,
            runtime_sec=dt,
            distinct_eigenvalues=deg_f.num_distinct,
            hilbert_dim=deg_f.dim,
            seed=cluster_seed,
            n_cluster_seeds=n_cluster_seeds,
            cluster_seeds=cluster_seeds,
            normalization=normalization,
            column_scale=q_col_scale,
            oracle=False,
        )
    )

    # 2. Fourier DTQW (port-avg over random port seeds)
    if fourier_port_avg_seeds > 0:
        t0 = time.perf_counter()
        P_acc = np.zeros((graph.num_nodes, graph.num_nodes), dtype=float)
        distinct_list: list[int] = []
        dim_f = sp_f.dim
        for s in range(fourier_port_avg_seeds):
            g_rnd = with_port_ordering(graph, port_ordering="random", seed=1000 + s)
            U_r, _, _, sp_r = build_evolution_operator(g_rnd, coin="fourier")
            spec_r = spectral_decomposition_unitary(U_r, deg_tol=deg_tol)
            P_acc += infinite_time_average(
                U_r, sp_r, init=init, normalization=normalization, deg_tol=deg_tol, spectrum=spec_r, graph=g_rnd
            )
            distinct_list.append(len(spec_r.clusters))
        P_f_avg = P_acc / float(fourier_port_avg_seeds)
        dt = time.perf_counter() - t0
        rows.append(
            evaluate_community_kernel(
                name=f"Fourier DTQW (port-avg, {fourier_port_avg_seeds}s)",
                matrix=P_f_avg,
                graph=graph,
                runtime_sec=dt,
                distinct_eigenvalues=int(round(float(np.mean(distinct_list)))),
                hilbert_dim=dim_f,
                seed=cluster_seed,
                n_cluster_seeds=n_cluster_seeds,
                cluster_seeds=cluster_seeds,
                normalization=normalization,
                column_scale=q_col_scale,
                oracle=False,
            )
        )

    # 3 & 4. Weighted Phase-Grover sweep (includes theta=pi == Weighted Grover / Szegedy)
    phase_sweep: list[tuple[float, KernelBenchmarkRow]] = []
    grover_row: KernelBenchmarkRow | None = None
    for theta in phase_thetas:
        t0 = time.perf_counter()
        U_p, _, _, sp_p = build_evolution_operator(
            graph, coin="weighted_phase_grover", phase_theta=float(theta)
        )
        spec_p = spectral_decomposition_unitary(U_p, deg_tol=deg_tol)
        P_p = infinite_time_average(
            U_p, sp_p, init=init, normalization=normalization, deg_tol=deg_tol, spectrum=spec_p, graph=graph
        )
        dt = time.perf_counter() - t0
        deg_p = eigenvalue_degeneracy_summary(U_p, deg_tol=deg_tol, spectrum=spec_p)
        row_p = evaluate_community_kernel(
            name=f"Phase-Grover (theta={theta / np.pi:.2f}pi)",
            matrix=P_p,
            graph=graph,
            runtime_sec=dt,
            distinct_eigenvalues=deg_p.num_distinct,
            hilbert_dim=deg_p.dim,
            seed=cluster_seed,
            n_cluster_seeds=n_cluster_seeds,
            cluster_seeds=cluster_seeds,
            normalization=normalization,
            column_scale=q_col_scale,
            oracle=False,
            extra={"theta": float(theta)},
        )
        phase_sweep.append((float(theta), row_p))
        if np.isclose(theta, np.pi, atol=1e-9):
            grover_row = KernelBenchmarkRow(
                name="Weighted Grover (Szegedy, pi)",
                ari_spectral=row_p.ari_spectral,
                nmi_spectral=row_p.nmi_spectral,
                ari_louvain=row_p.ari_louvain,
                nmi_louvain=row_p.nmi_louvain,
                louvain_num_clusters=row_p.louvain_num_clusters,
                offdiag_contrast_ratio=row_p.offdiag_contrast_ratio,
                self_localization_ratio=row_p.self_localization_ratio,
                distinct_eigenvalues=row_p.distinct_eigenvalues,
                hilbert_dim=row_p.hilbert_dim,
                runtime_sec=row_p.runtime_sec,
                matrix=row_p.matrix,
                extra={**row_p.extra, "theta": float(np.pi)},
                oracle=False,
                normalization=normalization,
                column_scale=q_col_scale,
            )

    if grover_row is None:
        t0 = time.perf_counter()
        U_g, _, _, sp_g = build_evolution_operator(graph, coin="weighted_grover")
        spec_g = spectral_decomposition_unitary(U_g, deg_tol=deg_tol)
        P_g = infinite_time_average(
            U_g, sp_g, init=init, normalization=normalization, deg_tol=deg_tol, spectrum=spec_g, graph=graph
        )
        dt = time.perf_counter() - t0
        deg_g = eigenvalue_degeneracy_summary(U_g, deg_tol=deg_tol, spectrum=spec_g)
        grover_row = evaluate_community_kernel(
            name="Weighted Grover (Szegedy, pi)",
            matrix=P_g,
            graph=graph,
            runtime_sec=dt,
            distinct_eigenvalues=deg_g.num_distinct,
            hilbert_dim=deg_g.dim,
            seed=cluster_seed,
            n_cluster_seeds=n_cluster_seeds,
            cluster_seeds=cluster_seeds,
            normalization=normalization,
            column_scale=q_col_scale,
            oracle=False,
            extra={"theta": float(np.pi)},
        )

    rows.append(grover_row)

    # Best Phase-Grover across sweep (label-selected -> oracle=True)
    best_theta, best_pg = max(
        phase_sweep,
        key=lambda item: (item[1].ari_spectral, item[1].nmi_spectral, item[1].offdiag_contrast_ratio),
    )
    rows.append(
        KernelBenchmarkRow(
            name=f"Phase-Grover (best={best_theta / np.pi:.2f}pi)",
            ari_spectral=best_pg.ari_spectral,
            nmi_spectral=best_pg.nmi_spectral,
            ari_louvain=best_pg.ari_louvain,
            nmi_louvain=best_pg.nmi_louvain,
            louvain_num_clusters=best_pg.louvain_num_clusters,
            offdiag_contrast_ratio=best_pg.offdiag_contrast_ratio,
            self_localization_ratio=best_pg.self_localization_ratio,
            distinct_eigenvalues=best_pg.distinct_eigenvalues,
            hilbert_dim=best_pg.hilbert_dim,
            runtime_sec=best_pg.runtime_sec,
            matrix=best_pg.matrix,
            extra={**best_pg.extra, "theta": float(best_theta)},
            oracle=True,
            normalization=normalization,
            column_scale=q_col_scale,
        )
    )

    # 5. Classical RW (weighted, standardized include_t0=False) at fixed T and oracle best-T
    crw_sweep: list[tuple[int, KernelBenchmarkRow]] = []
    crw_fixed_row: KernelBenchmarkRow | None = None
    all_Ts = sorted(set(list(crw_T_grid) + [crw_fixed_T]))
    for T in all_Ts:
        t0 = time.perf_counter()
        P_crw = classical_rw_finite_average(
            graph=graph,
            T=int(T),
            normalization=normalization,
            include_t0=False,
            use_edge_weights=True,
        )
        dt = time.perf_counter() - t0
        row_c = evaluate_community_kernel(
            name=f"Classical RW (T={T})",
            matrix=P_crw,
            graph=graph,
            runtime_sec=dt,
            distinct_eigenvalues=None,
            hilbert_dim=None,
            seed=cluster_seed,
            n_cluster_seeds=n_cluster_seeds,
            cluster_seeds=cluster_seeds,
            normalization=normalization,
            column_scale=crw_col_scale,
            oracle=False,
            extra={"T": float(T)},
        )
        if T in crw_T_grid:
            crw_sweep.append((int(T), row_c))
        if T == crw_fixed_T:
            crw_fixed_row = row_c

    assert crw_fixed_row is not None
    rows.append(crw_fixed_row)

    best_T, best_crw = max(
        crw_sweep,
        key=lambda item: (item[1].ari_spectral, item[1].nmi_spectral, item[1].offdiag_contrast_ratio),
    )
    rows.append(
        KernelBenchmarkRow(
            name=f"Classical RW (best T={best_T})",
            ari_spectral=best_crw.ari_spectral,
            nmi_spectral=best_crw.nmi_spectral,
            ari_louvain=best_crw.ari_louvain,
            nmi_louvain=best_crw.nmi_louvain,
            louvain_num_clusters=best_crw.louvain_num_clusters,
            offdiag_contrast_ratio=best_crw.offdiag_contrast_ratio,
            self_localization_ratio=best_crw.self_localization_ratio,
            distinct_eigenvalues=None,
            hilbert_dim=None,
            runtime_sec=best_crw.runtime_sec,
            matrix=best_crw.matrix,
            extra={**best_crw.extra, "T": float(best_T)},
            oracle=True,
            normalization=normalization,
            column_scale=crw_col_scale,
        )
    )

    # 6. Direct Classical Baselines on W (Spectral Clustering & Louvain directly on W)
    t0 = time.perf_counter()
    W_direct = graph.weights.copy()
    np.fill_diagonal(W_direct, 0.0)
    dt = time.perf_counter() - t0
    rows.append(
        evaluate_community_kernel(
            name="Direct Baseline on W",
            matrix=W_direct,
            graph=graph,
            runtime_sec=dt,
            distinct_eigenvalues=None,
            hilbert_dim=None,
            seed=cluster_seed,
            n_cluster_seeds=n_cluster_seeds,
            cluster_seeds=cluster_seeds,
            normalization="none",
            column_scale="none",
            oracle=False,
        )
    )

    by_name = {r.name: r for r in rows}
    return {
        "rows": rows,
        "phase_sweep": phase_sweep,
        "crw_sweep": crw_sweep,
        "by_name": by_name,
    }


# ---------------------------------------------------------------------------
# Per-community F1 (Hungarian matching) & per-community block contrast
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PerCommunityF1Result:
    """Optimal one-to-one Hungarian-matched F1 scores per ground-truth community."""

    per_community_f1: dict[int, float]
    macro_f1: float
    worst_f1: float
    matched_pred_cluster: dict[int, int | None]


def per_community_f1_hungarian(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> PerCommunityF1Result:
    """Compute per-community F1 via optimal Hungarian assignment between true and predicted labels.

    Handles both ``K_pred == C`` (Spectral Clustering) and ``K_pred != C`` (Louvain).
    Zero-overlap & unmatched behavior:
      * The cost matrix maximizes total one-to-one F1 across pairs ``(c, k)`` where
        ``F1(c, k) = 2 * TP / (|C_c| + |K_k|)``.
      * When ``K_pred < C``, unmatched ground-truth communities receive ``F1 = 0.0`` and
        ``matched_pred_cluster[c] = None``.
      * When ``K_pred >= C`` and a ground-truth community has zero overlap (``TP = 0``)
        with its assigned predicted cluster, it receives ``F1 = 0.0`` (with its assigned
        cluster ID recorded in ``matched_pred_cluster``).
    """
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape:
        raise ValueError(f"y_true and y_pred must have the same shape, got {yt.shape} vs {yp.shape}.")

    true_ids = [int(c) for c in np.unique(yt)]
    pred_ids = [int(k) for k in np.unique(yp)]
    C = len(true_ids)
    K = len(pred_ids)

    f1_mat = np.zeros((C, K), dtype=float)
    for r, c in enumerate(true_ids):
        mask_c = yt == c
        size_c = int(np.sum(mask_c))
        for col, k in enumerate(pred_ids):
            mask_k = yp == k
            size_k = int(np.sum(mask_k))
            tp = int(np.sum(mask_c & mask_k))
            denom = size_c + size_k
            f1_mat[r, col] = (2.0 * tp / denom) if denom > 0 else 0.0

    row_ind, col_ind = linear_sum_assignment(-f1_mat)
    per_f1: dict[int, float] = {c: 0.0 for c in true_ids}
    matched: dict[int, int | None] = {c: None for c in true_ids}
    for r, col in zip(row_ind, col_ind):
        c = true_ids[int(r)]
        per_f1[c] = float(f1_mat[int(r), int(col)])
        matched[c] = pred_ids[int(col)]

    vals = list(per_f1.values())
    return PerCommunityF1Result(
        per_community_f1=per_f1,
        macro_f1=float(np.mean(vals)),
        worst_f1=float(np.min(vals)),
        matched_pred_cluster=matched,
    )


def per_community_block_contrast(
    P: np.ndarray,
    graph: CommunityGraph,
) -> dict[int, float]:
    """Compute off-diagonal intra-vs-inter block contrast separately for each community.

    Always evaluates on the symmetrized, non-negative, zero-diagonal affinity matrix
    ``A = affinity_from_transition(P)`` so asymmetric transition matrices are scored
    identically to downstream Spectral/Louvain clustering.

    For non-singleton community ``c`` (``|C_c| >= 2``):
        ``contrast[c] = mean(A[i, l] for i, l in C_c, i != l) / mean(A[i, l] for i in C_c, l not in C_c)``.

    For singleton communities (``|C_c| < 2``), emits a ``UserWarning`` and returns ``NaN``
    rather than silently returning ``0.0``.
    """
    aff = affinity_from_transition(P)
    N = graph.num_nodes
    if aff.shape != (N, N):
        raise ValueError(f"Expected P of shape {(N, N)}, got {aff.shape}.")

    comm = graph.node_to_community
    diag = np.eye(N, dtype=bool)
    out: dict[int, float] = {}
    singleton_ids: list[int] = []
    for cid in sorted(graph.communities.keys()):
        in_c = comm == cid
        intra_off = np.outer(in_c, in_c) & (~diag)
        inter = np.outer(in_c, ~in_c)
        if not np.any(intra_off):
            singleton_ids.append(int(cid))
            out[int(cid)] = float("nan")
            continue
        if not np.any(inter):
            out[int(cid)] = float("nan")
            continue
        intra_mean = float(np.mean(aff[intra_off]))
        inter_mean = float(np.mean(aff[inter]))
        out[int(cid)] = intra_mean / max(inter_mean, 1e-15)

    if singleton_ids:
        warnings.warn(
            f"Singleton community ID(s) {singleton_ids} have no intra-community off-diagonal "
            "pairs; per_community_block_contrast returns NaN for these communities.",
            UserWarning,
            stacklevel=2,
        )
    return out

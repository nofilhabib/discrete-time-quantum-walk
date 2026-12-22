"""Spectral degeneracy diagnostics, block-contrast metrics, and walk comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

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
        mult = int(len(cluster))
        cluster_info.append((rep, mult))
        if abs(rep - 1.0) < max(deg_tol * 10.0, 1e-7):
            mult_plus_one += mult
        elif abs(rep + 1.0) < max(deg_tol * 10.0, 1e-7):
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


def block_contrast_metrics(
    P: np.ndarray,
    graph: CommunityGraph,
    threshold_q: float | None = None,
) -> BlockContrastMetrics:
    """Evaluate community block contrast, self-localization, and Mukai threshold accuracy.

    Args:
        P: N x N transition matrix (rows = initial node i, cols = target node l).
        graph: ``CommunityGraph`` providing ground-truth community labels and D = 2|E|.
        threshold_q: Classification threshold for same-community pairs. Defaults to
            Mukai & Hatano Eq. (20): ``q = 1 / D`` (the flat CRW baseline under
            ``target_degree`` normalization).
    """
    N = graph.num_nodes
    if P.shape != (N, N):
        raise ValueError(f"Expected P of shape {(N, N)}, got {P.shape}.")

    comm = graph.node_to_community
    same_mask = comm[:, None] == comm[None, :]
    diag_mask = np.eye(N, dtype=bool)
    intra_offdiag_mask = same_mask & (~diag_mask)
    inter_mask = ~same_mask

    intra_mean = float(np.mean(P[same_mask]))
    intra_offdiag_mean = float(np.mean(P[intra_offdiag_mask]))
    inter_mean = float(np.mean(P[inter_mask]))
    diagonal_mean = float(np.mean(P[diag_mask]))

    eps = 1e-15
    contrast_ratio = intra_mean / max(inter_mean, eps)
    offdiag_contrast_ratio = intra_offdiag_mean / max(inter_mean, eps)
    contrast_diff = intra_mean - inter_mean
    self_localization_ratio = diagonal_mean / max(intra_offdiag_mean, eps)

    q = (1.0 / float(graph.num_directed_edges)) if threshold_q is None else float(threshold_q)

    # Modularity-like excess mass inside ground-truth community blocks relative to uniform baseline.
    mean_all = float(np.mean(P))
    total_mass = float(np.sum(P))
    modularity_like = (
        float(np.sum((P - mean_all)[same_mask])) / max(total_mass, eps)
        if total_mass > eps
        else 0.0
    )

    # Threshold classification on off-diagonal pairs (i != l): predicts same community iff P[i, l] > q.
    offdiag_mask = ~diag_mask
    pred_same = (P > q) & offdiag_mask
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
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Frobenius and max-abs distance ``||P_bar^CRW(T) - P^CRW_inf||`` across ``T_values``."""
    frob = np.empty(len(T_values), dtype=float)
    max_abs = np.empty(len(T_values), dtype=float)
    for idx, T in enumerate(T_values):
        P_T = classical_rw_finite_average(
            graph=graph,
            T=int(T),
            normalization=normalization,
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
    P_crw_finite = classical_rw_finite_average(graph, T=crw_finite_T, normalization=normalization)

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
    port permutations and verifies Grover coin permutation invariance on the same seeds.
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

    # Grover invariance check across the exact same random port permutations
    U_g_ref, _, _, sp_g_ref = build_evolution_operator(
        with_port_ordering(graph, port_ordering="ascending"), coin="grover"
    )
    P_g_ref = infinite_time_average(
        U_g_ref, sp_g_ref, init=init, normalization=normalization, deg_tol=deg_tol, graph=graph
    )
    grover_metrics = block_contrast_metrics(P_g_ref, graph)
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

        # Check Grover invariance on first 10 seeds (plus full check if small)
        if idx < min(num_random_seeds, 10):
            U_g, _, _, sp_g = build_evolution_operator(g_rnd, coin="grover")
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


def evaluate_community_kernel(
    name: str,
    matrix: np.ndarray,
    graph: CommunityGraph,
    runtime_sec: float,
    distinct_eigenvalues: int | None = None,
    hilbert_dim: int | None = None,
    seed: int = 42,
    extra: dict[str, float] | None = None,
) -> KernelBenchmarkRow:
    """Evaluate a transition or affinity matrix with Spectral Clustering, Louvain, and contrast metrics."""
    y_true = graph.node_to_community
    num_clusters = len(graph.communities)

    aff = affinity_from_transition(matrix)
    y_spec = cluster_affinity_spectral(aff, num_clusters=num_clusters, seed=seed)
    y_louv = cluster_affinity_louvain(aff, seed=seed)

    ari_spec = float(adjusted_rand_score(y_true, y_spec))
    nmi_spec = float(normalized_mutual_info_score(y_true, y_spec))
    ari_louv = float(adjusted_rand_score(y_true, y_louv))
    nmi_louv = float(normalized_mutual_info_score(y_true, y_louv))
    n_louv = int(len(np.unique(y_louv)))

    cm = block_contrast_metrics(matrix, graph)
    return KernelBenchmarkRow(
        name=name,
        ari_spectral=ari_spec,
        nmi_spectral=nmi_spec,
        ari_louvain=ari_louv,
        nmi_louvain=nmi_louv,
        louvain_num_clusters=n_louv,
        offdiag_contrast_ratio=cm.offdiag_contrast_ratio,
        self_localization_ratio=cm.self_localization_ratio,
        distinct_eigenvalues=distinct_eigenvalues,
        hilbert_dim=hilbert_dim,
        runtime_sec=runtime_sec,
        matrix=matrix,
        extra={} if extra is None else dict(extra),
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
) -> dict[str, object]:
    """Run all DTQW variants, Classical RW baselines, and direct W clustering on ``graph``.

    Returns a dictionary containing:
      * ``rows``: ordered list of ``KernelBenchmarkRow`` for summary tables/plots.
      * ``phase_sweep``: list of ``(theta, KernelBenchmarkRow)`` across ``phase_thetas``.
      * ``crw_sweep``: list of ``(T, KernelBenchmarkRow)`` across ``crw_T_grid``.
      * ``by_name``: lookup dict from row name to ``KernelBenchmarkRow``.
    """
    rows: list[KernelBenchmarkRow] = []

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
                extra={"theta": float(np.pi)},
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
            extra={"theta": float(np.pi)},
        )

    rows.append(grover_row)

    # Best Phase-Grover across sweep (rank by spectral ARI, tie-break by NMI then off-diag contrast)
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
            extra={"theta": float(best_theta)},
        )
    )

    # 5. Classical RW (weighted) at fixed T and tuned best-T
    crw_sweep: list[tuple[int, KernelBenchmarkRow]] = []
    crw_fixed_row: KernelBenchmarkRow | None = None
    all_Ts = sorted(set(list(crw_T_grid) + [crw_fixed_T]))
    for T in all_Ts:
        t0 = time.perf_counter()
        P_crw = classical_rw_finite_average(
            graph=graph, T=int(T), normalization=normalization, use_edge_weights=True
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
            extra={"T": float(best_T)},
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
    Any ground-truth community that cannot be matched (when ``K_pred < C``) receives F1 = 0.0.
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

    For community ``c``:
        ``contrast[c] = mean(P[i, l] for i, l in C_c, i != l) / mean(P[i, l] for i in C_c, l not in C_c)``.
    """
    mat = np.asarray(P, dtype=float)
    N = graph.num_nodes
    if mat.shape != (N, N):
        raise ValueError(f"Expected P of shape {(N, N)}, got {mat.shape}.")

    comm = graph.node_to_community
    diag = np.eye(N, dtype=bool)
    out: dict[int, float] = {}
    for cid in sorted(graph.communities.keys()):
        in_c = comm == cid
        intra_off = np.outer(in_c, in_c) & (~diag)
        inter = np.outer(in_c, ~in_c)
        intra_mean = float(np.mean(mat[intra_off])) if np.any(intra_off) else 0.0
        inter_mean = float(np.mean(mat[inter])) if np.any(inter) else 0.0
        out[int(cid)] = intra_mean / max(inter_mean, 1e-15)
    return out

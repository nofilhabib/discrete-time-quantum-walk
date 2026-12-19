"""Spectral degeneracy diagnostics, block-contrast metrics, and walk comparison utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from dtqw.graph import CommunityGraph, PortOrdering, rewire_degree_preserving, with_port_ordering
from dtqw.operators import CoinType, HilbertSpace, build_evolution_operator
from dtqw.walk import (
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
    deg_tol: float = 1e-9,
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
    deg_tol: float = 1e-9,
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
    deg_tol: float = 1e-9,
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
    deg_tol: float = 1e-9,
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
    deg_tol: float = 1e-9,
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

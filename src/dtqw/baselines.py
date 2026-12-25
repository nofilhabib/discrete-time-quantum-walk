"""Strong classical spectral & deduplicated random-walk baselines for DTQW comparisons.

Implements:
  * Regularized Spectral Clustering (Amini et al., 2013; Qin & Rohe, 2013):
      ``L_tau = D_tau^{-1/2} W D_tau^{-1/2}`` with ``D_tau = D_s + tau * I``,
      default ``tau = mean(s_i)`` (configurable via ``tau`` or ``tau_multiplier``).
  * Squared-Eigenvector Bright Kernel:
      ``K_{ij} = sum_k u_{ki}^2 u_{kj}^2`` built from eigenvectors of
      ``T_W = D_s^{-1/2} W D_s^{-1/2}`` with matching zero-diagonal post-processing
      (``A_{ii} = 0``), isolating squared-eigenmode projections from full Szegedy.
  * Deduplicated Classical / Lazy RW parameter grid eliminating identical ``T = 1``
    configurations under ``A_{ii} = 0`` (e.g., 73 distinct configs instead of 84).
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from dtqw.graph import CommunityGraph
from dtqw.metrics import (
    affinity_from_transition,
    block_contrast_metrics,
    cluster_affinity_louvain,
    per_community_block_contrast,
    per_community_f1_hungarian,
    resolve_cluster_seeds,
)
from dtqw.szegedy import _validate_weight_matrix, szegedy_spectral_decomposition
from dtqw.walk import (
    DEFAULT_DEG_TOL,
    ColumnScaleMode,
    NormalizationScheme,
    _unweighted_crw_weight_matrix,
    classical_rw_transition_matrix,
    normalize_transition_matrix,
)

LazyRWMode = Literal["instantaneous", "cesaro"]


def regularized_normalized_adjacency(
    W_or_graph: np.ndarray | CommunityGraph,
    tau: float | None = None,
    tau_multiplier: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Build the regularized normalized adjacency ``L_tau = D_tau^{-1/2} W D_tau^{-1/2}``.

    Here ``W`` has its diagonal zeroed (simple edges only), ``s_i = sum_{j != i} W_{ij}``,
    ``D_tau = diag(s_i + tau)``, and by default ``tau = tau_multiplier * mean(s_i)``.

    Returns:
        ``(L_tau, tau_used)`` where ``L_tau`` is symmetric, non-negative, with zero diagonal.
    """
    W_raw = (
        W_or_graph.weights
        if isinstance(W_or_graph, CommunityGraph)
        else np.asarray(W_or_graph, dtype=float)
    )
    W = _validate_weight_matrix(W_raw, allow_zero_strength=True).copy()
    np.fill_diagonal(W, 0.0)
    strengths = W.sum(axis=1)

    if tau is None:
        if tau_multiplier < 0.0 or not np.isfinite(tau_multiplier):
            raise ValueError(f"tau_multiplier must be finite and >= 0, got {tau_multiplier!r}.")
        tau_used = float(tau_multiplier) * float(np.mean(strengths))
    else:
        tau_used = float(tau)
        if tau_used < 0.0 or not np.isfinite(tau_used):
            raise ValueError(f"tau must be finite and >= 0, got {tau!r}.")

    reg_deg = strengths + tau_used
    if np.any(reg_deg <= 0.0):
        raise ValueError(
            "Regularized degrees s_i + tau must be strictly positive (pass tau > 0 for isolated nodes)."
        )

    inv_sqrt = 1.0 / np.sqrt(reg_deg)
    L_tau = (W * inv_sqrt[:, np.newaxis]) * inv_sqrt[np.newaxis, :]
    L_tau = np.maximum(0.5 * (L_tau + L_tau.T), 0.0)
    np.fill_diagonal(L_tau, 0.0)
    return L_tau, tau_used


def cluster_regularized_spectral(
    W_or_graph: np.ndarray | CommunityGraph,
    num_clusters: int,
    tau: float | None = None,
    tau_multiplier: float = 1.0,
    seed: int = 42,
    n_init: int = 20,
) -> np.ndarray:
    """Cluster vertices using Regularized Spectral Clustering (Qin & Rohe, 2013).

    Computes the top-``num_clusters`` eigenvectors of ``L_tau = D_tau^{-1/2} W D_tau^{-1/2}``,
    row-normalizes the embedding to unit L2 norm, and applies k-means clustering.
    """
    k = int(num_clusters)
    if k <= 0:
        raise ValueError(f"num_clusters must be >= 1, got {num_clusters}.")
    L_tau, _ = regularized_normalized_adjacency(
        W_or_graph, tau=tau, tau_multiplier=tau_multiplier
    )
    N = L_tau.shape[0]
    if k > N:
        raise ValueError(f"num_clusters ({k}) cannot exceed num_nodes ({N}).")

    _, evecs = np.linalg.eigh(L_tau)
    X = evecs[:, -k:]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X_norm = np.where(norms > 1e-12, X / np.where(norms > 1e-12, norms, 1.0), 0.0)

    km = KMeans(n_clusters=k, n_init=int(n_init), random_state=int(seed))
    return km.fit_predict(X_norm)


def evaluate_regularized_spectral(
    graph: CommunityGraph,
    *,
    tau: float | None = None,
    tau_multiplier: float = 1.0,
    seed: int = 42,
    n_cluster_seeds: int = 1,
    cluster_seeds: Sequence[int] | None = None,
    include_louvain: bool = True,
    louvain_resolution: float = 1.0,
    oracle: bool = False,
) -> dict[str, object]:
    """Evaluate Regularized Spectral Clustering on ``graph`` with canonical metrics & metadata."""
    y_true = graph.node_to_community
    num_clusters = len(graph.communities)
    seeds = resolve_cluster_seeds(seed=seed, n_seeds=n_cluster_seeds, cluster_seeds=cluster_seeds)

    L_tau, tau_used = regularized_normalized_adjacency(
        graph, tau=tau, tau_multiplier=tau_multiplier
    )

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

    for s in seeds:
        y_spec = cluster_regularized_spectral(
            graph,
            num_clusters=num_clusters,
            tau=tau_used,
            seed=s,
        )
        f1_spec = per_community_f1_hungarian(y_true, y_spec)
        ari_s_list.append(float(adjusted_rand_score(y_true, y_spec)))
        nmi_s_list.append(float(normalized_mutual_info_score(y_true, y_spec)))
        worst_f1_list.append(float(f1_spec.worst_f1))
        macro_f1_list.append(float(f1_spec.macro_f1))
        for cid, val in f1_spec.per_community_f1.items():
            per_f1_lists[int(cid)].append(float(val))

        if include_louvain:
            y_louv = cluster_affinity_louvain(L_tau, seed=s, resolution=louvain_resolution)
            f1_louv = per_community_f1_hungarian(y_true, y_louv)
            ari_l_list.append(float(adjusted_rand_score(y_true, y_louv)))
            nmi_l_list.append(float(normalized_mutual_info_score(y_true, y_louv)))
            num_l_list.append(float(len(np.unique(y_louv))))
            louv_worst_list.append(float(f1_louv.worst_f1))
            louv_macro_list.append(float(f1_louv.macro_f1))

    cm = block_contrast_metrics(L_tau, graph, column_scale="none", warn_weighted_threshold=False)
    per_c = per_community_block_contrast(L_tau, graph)
    valid_contr = {int(c): float(v) for c, v in per_c.items() if np.isfinite(v)}
    if valid_contr:
        weakest_cid = min(valid_contr.keys(), key=lambda c: valid_contr[c])
        weakest_contr = valid_contr[weakest_cid]
    else:
        weakest_cid = -1
        weakest_contr = float("nan")

    min_size = min(len(nodes) for nodes in graph.communities.values())
    smallest_candidates = sorted(
        int(c) for c, nodes in graph.communities.items() if len(nodes) == min_size
    )
    smallest_unique = len(smallest_candidates) == 1
    if smallest_unique:
        smallest_cid = smallest_candidates[0]
        smallest_contr = float(per_c[smallest_cid])
        smallest_f1 = float(np.mean(per_f1_lists[smallest_cid]))
    else:
        valid_small = [c for c in smallest_candidates if c in valid_contr]
        smallest_cid = (
            min(valid_small, key=lambda c: valid_contr[c]) if valid_small else smallest_candidates[0]
        )
        smallest_contr = float(per_c[smallest_cid])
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
        "offdiag_contrast": float(cm.offdiag_contrast_ratio),
        "per_community_contrast": per_c,
        "smallest_community_id": int(smallest_cid),
        "smallest_community_is_unique": bool(smallest_unique),
        "smallest_f1": float(smallest_f1),
        "smallest_contrast": float(smallest_contr),
        "weakest_contrast_community_id": int(weakest_cid),
        "weakest_contrast": float(weakest_contr),
        "tau": float(tau_used),
        "tau_multiplier": float(tau_multiplier),
        "normalization": "regularized_normalized_adjacency",
        "column_scale": "symmetric_strength_plus_tau",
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
    return result


def squared_eigenvector_bright_kernel(
    W_or_graph: np.ndarray | CommunityGraph,
    deg_tol: float = DEFAULT_DEG_TOL,
    block_degenerate: bool = False,
    zero_diagonal: bool = True,
) -> np.ndarray:
    """Classical squared-eigenvector Bright kernel ``K_{ij} = sum_k u_{ki}^2 u_{kj}^2``.

    Built directly from the orthonormal eigenvectors ``u_k`` of the symmetric normalized
    discriminant ``T_W = D_s^{-1/2} W D_s^{-1/2}`` (with matching ``A_{ii} = 0``
    post-processing when ``zero_diagonal=True``). Directly isolates how much of Bright-only
    Szegedy performance comes from squared eigenmode projections alone.

    Args:
        W_or_graph: Symmetric non-negative weight matrix or ``CommunityGraph``.
        deg_tol: Eigenphase degeneracy tolerance (used when ``block_degenerate=True``).
        block_degenerate: If False (default), computes exact non-degenerate formula
            ``K_{ij} = sum_k u_{ki}^2 u_{kj}^2``. If True, sums squared orthogonal cluster
            projectors ``sum_c (Pi_c)_{ij}^2`` for basis invariance on degenerate spectra.
        zero_diagonal: If True (default), returns ``affinity_from_transition(K)`` (``A_{ii}=0``).
    """
    W_raw = (
        W_or_graph.weights
        if isinstance(W_or_graph, CommunityGraph)
        else np.asarray(W_or_graph, dtype=float)
    )
    W = _validate_weight_matrix(W_raw, allow_zero_strength=False)
    spec = szegedy_spectral_decomposition(W, deg_tol=deg_tol)
    U = spec.eigenvectors

    if not block_degenerate:
        U_sq = U * U
        K = U_sq @ U_sq.T
    else:
        N = spec.num_nodes
        K = np.zeros((N, N), dtype=float)
        for cl in spec.clusters:
            Uc = U[:, cl]
            Pi_c = Uc @ Uc.T
            K += Pi_c * Pi_c

    K = np.maximum(0.5 * (K + K.T), 0.0)
    if zero_diagonal:
        return affinity_from_transition(K)
    return K


def deduplicated_lazy_rw_grid(
    T_values: Sequence[int],
    gammas: Sequence[float],
    modes: Sequence[LazyRWMode] = ("instantaneous", "cesaro"),
) -> tuple[list[tuple[float, LazyRWMode, int]], dict[str, object]]:
    """Deduplicate a ``(gamma, mode, T)`` Classical/Lazy RW grid under ``A_{ii} = 0``.

    For ``T = 1`` with ``include_t0 = False``:
      * ``cesaro`` and ``instantaneous`` are identical: ``(1/1) P_step^1 == P_step``.
      * For every ``0 <= gamma < 1``, the off-diagonal part of
        ``P_step = gamma * I + (1 - gamma) * P_RW`` is ``(1 - gamma) * P_RW``, a positive
        scalar multiple of ``P_RW`` yielding identical zero-diagonal affinities (up to scale),
        identical off-diagonal contrast ratios, and identical Spectral/Louvain partitions.

    Only one canonical ``T = 1`` configuration is retained (preferring ``gamma = 0.0``,
    ``mode = "instantaneous"`` when present). For ``T >= 2``, all ``(gamma, mode, T)``
    combinations produce distinct off-diagonal mixtures and are kept.

    Example: ``7 T-values x 6 gammas x 2 modes = 84`` Cartesian entries reduce to
    ``73`` distinct configurations (removing 11 redundant ``T = 1`` duplicates).
    """
    t_unique = sorted({int(t) for t in T_values})
    g_unique = sorted({float(g) for g in gammas})
    m_unique: list[LazyRWMode] = []
    for m in modes:
        if m not in ("instantaneous", "cesaro"):
            raise ValueError(f"Unsupported lazy RW mode: {m!r}")
        if m not in m_unique:
            m_unique.append(m)

    for t in t_unique:
        if t <= 0:
            raise ValueError(f"All T_values must be >= 1, got {t}.")
    for g in g_unique:
        if not (0.0 <= g < 1.0):
            raise ValueError(f"All gammas must satisfy 0 <= gamma < 1, got {g}.")

    total_cartesian = len(t_unique) * len(g_unique) * len(m_unique)
    configs: list[tuple[float, LazyRWMode, int]] = []
    canonical_t1: tuple[float, LazyRWMode, int] | None = None

    if 1 in t_unique:
        g_rep = 0.0 if 0.0 in g_unique else g_unique[0]
        m_rep: LazyRWMode = "instantaneous" if "instantaneous" in m_unique else m_unique[0]
        canonical_t1 = (g_rep, m_rep, 1)
        configs.append(canonical_t1)

    for g in g_unique:
        for m in m_unique:
            for t in t_unique:
                if t == 1:
                    continue
                configs.append((g, m, t))

    meta: dict[str, object] = {
        "total_cartesian": total_cartesian,
        "num_distinct": len(configs),
        "num_removed": total_cartesian - len(configs),
        "canonical_T1": canonical_t1,
        "dedup_rule": (
            "At T=1 (include_t0=False) with A_ii=0, cesaro == instantaneous and all "
            "0 <= gamma < 1 yield positive scalar multiples (1 - gamma) * P_RW."
        ),
    }
    return configs, meta


def lazy_rw_transition_matrix(
    graph: CommunityGraph,
    T: int,
    gamma: float = 0.0,
    mode: LazyRWMode = "cesaro",
    normalization: NormalizationScheme = "target_degree",
    use_edge_weights: bool = True,
    column_scale: ColumnScaleMode = "auto",
) -> np.ndarray:
    """Compute finite-horizon lazy RW matrix ``P_step^T`` or ``(1/T) sum_{t=1}^T P_step^t``.

    Uses ``P_step = gamma * I + (1 - gamma) * P_RW`` with strict ``t = 1..T``
    (``include_t0 = False``) convention.
    """
    if T <= 0:
        raise ValueError(f"T must be >= 1, got {T}.")
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must satisfy 0 <= gamma < 1, got {gamma}.")
    if mode not in ("instantaneous", "cesaro"):
        raise ValueError(f"Unknown mode: {mode!r}")

    P_rw = classical_rw_transition_matrix(graph, use_edge_weights=use_edge_weights)
    N = graph.num_nodes
    P_step = float(gamma) * np.eye(N, dtype=float) + (1.0 - float(gamma)) * P_rw

    curr = P_step.copy()
    acc = curr.copy()
    for _ in range(1, int(T)):
        curr = curr @ P_step
        acc += curr
    M_raw = curr if mode == "instantaneous" else (acc / float(T))

    if column_scale == "auto":
        scale = (
            graph.strengths
            if use_edge_weights
            else _unweighted_crw_weight_matrix(graph).sum(axis=1)
        )
    elif column_scale == "degree":
        scale = graph.degrees.astype(float)
    elif column_scale == "strength":
        scale = graph.strengths
    else:
        raise ValueError(f"Unknown column_scale: {column_scale!r}")

    return normalize_transition_matrix(
        M_raw,
        degrees=graph.degrees,
        normalization=normalization,
        strengths=scale,
    )

"""Exact O(N^3) / O(N^2)-memory Szegedy-reduced solver for Weighted Grover DTQWs.

Computes the exact infinite-time-averaged transition probability matrix ``P_bar(inf)``
and its Bright/Dark spectral decomposition directly from the N x N normalized
discriminant matrix ``T_W = D_s^{-1/2} W D_s^{-1/2}``, NEVER materializing dense
D x D matrices (D = 2M + N_loops).

Supports:
  * Arbitrary symmetric non-negative weight matrices W with optional self-loops w_ii >= 0.
  * Explicit Bright degeneracy blocking (clustering eigenvalues of T_W within ``deg_tol``).
  * All four coin initializations under unweighted node projection P_j:
      - ``"incoherent_ports"``       : rho_i(0) = (1/d_i) P_i  (Mukai-Hatano maximal-mixed)
      - ``"weighted_mixed"``         : rho_i^(w)(0) = (1/s_i) W_i
      - ``"uniform_superposition"``  : |psi_i^unif> = (1/sqrt(d_i)) sum_{j~i} |i -> j>
      - ``"weighted_superposition"`` : |w_i> = sum_{j~i} sqrt(w_{ij}/s_i) |i -> j>
  * Analytical verification utilities for dark projectors, weighted incidence / Laplacian
    effective resistance identities, Foster's theorem, and signless Laplacian Q.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from typing import Literal
import warnings

import numpy as np
from scipy.sparse.csgraph import connected_components

from dtqw.graph import CommunityGraph, from_adjacency_matrix
from dtqw.operators import (
    HilbertSpace,
    build_evolution_operator,
    build_hilbert_space,
    build_shift_operator,
)
from dtqw.walk import (
    DEFAULT_DEG_TOL,
    PROB_MIN_ENTRY_TOL,
    PROB_ROW_SUM_TOL,
    CoinInitScheme,
    NormalizationScheme,
    _validate_raw_transition_matrix,
    build_initial_density_matrices,
    circular_phase_distance,
    cluster_eigenphases_linear,
    infinite_time_average,
    normalize_transition_matrix,
    spectral_decomposition_unitary,
)

logger = logging.getLogger(__name__)

DEFAULT_GAP_TOL: float = 5e-5
DEFAULT_MAX_SCHUR_DIM: int = 4000

SzegedyInit = CoinInitScheme


def _validate_weight_matrix(
    W: np.ndarray,
    *,
    allow_zero_strength: bool = False,
) -> np.ndarray:
    """Validate that ``W`` is square, finite, symmetric, and non-negative.

    Matches ``graph.py`` validation: raises ``ValueError`` on asymmetric or negative
    weights instead of silently symmetrizing or clipping them away.
    """
    W_arr = np.asarray(W, dtype=float)
    if W_arr.ndim != 2 or W_arr.shape[0] != W_arr.shape[1] or W_arr.shape[0] == 0:
        raise ValueError(f"W must be a non-empty square matrix, got shape {W_arr.shape}.")
    if not np.all(np.isfinite(W_arr)):
        raise ValueError("W must contain only finite values.")
    if not np.allclose(W_arr, W_arr.T, atol=1e-12):
        raise ValueError("W must be symmetric (failed np.allclose(W, W.T, atol=1e-12)).")
    if np.any(W_arr < 0.0):
        raise ValueError(
            f"W must be non-negative (min entry={float(np.min(W_arr)):.3e})."
        )
    W_sym = 0.5 * (W_arr + W_arr.T)
    if not allow_zero_strength and np.any(W_sym.sum(axis=1) <= 0.0):
        raise ValueError("All vertices must have strictly positive strength s_i > 0.")
    return W_sym


def _analyze_graph_components(
    W: np.ndarray,
) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Find connected components and bipartite components (size >= 2, no self-loops) of ``W > 0``."""
    N = W.shape[0]
    visited = np.zeros(N, dtype=bool)
    color = np.zeros(N, dtype=int)
    components: list[np.ndarray] = []
    bipartite_components: list[tuple[np.ndarray, np.ndarray]] = []

    for start in range(N):
        if visited[start]:
            continue
        comp_nodes: list[int] = []
        is_bip = True
        visited[start] = True
        color[start] = 1
        queue: deque[int] = deque([start])

        while queue:
            u = queue.popleft()
            comp_nodes.append(u)
            if W[u, u] > 0.0:
                # A self-loop is an odd cycle of length 1
                is_bip = False
            nbrs = np.flatnonzero(W[u] > 0.0)
            for v_np in nbrs:
                v = int(v_np)
                if v == u:
                    continue
                if not visited[v]:
                    visited[v] = True
                    color[v] = -color[u]
                    queue.append(v)
                elif color[v] == color[u]:
                    is_bip = False

        nodes_arr = np.array(sorted(comp_nodes), dtype=int)
        components.append(nodes_arr)
        if is_bip and len(nodes_arr) >= 2:
            bipartite_components.append((nodes_arr, color[nodes_arr].astype(float)))

    return components, bipartite_components


@dataclass(frozen=True)
class SzegedySpectrum:
    """N x N spectral reduction of the Weighted Grover (Szegedy) operator U = S(2 A_W A_W^H - I)."""

    num_nodes: int
    degrees: np.ndarray
    strengths: np.ndarray
    T_W: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    clusters: tuple[np.ndarray, ...]
    plus_one_indices: np.ndarray
    minus_one_indices: np.ndarray
    interior_clusters: tuple[np.ndarray, ...]
    H_plus: np.ndarray   # (I_N - T_W)^+
    H_minus: np.ndarray  # (I_N + T_W)^+
    K_plus: np.ndarray   # D_s^{-1/2} (I_N - T_W)^+ D_s^{-1/2}
    K_minus: np.ndarray  # D_s^{-1/2} (I_N + T_W)^+ D_s^{-1/2}
    deg_tol: float
    phases: np.ndarray | None = None
    min_spectral_gap: float = float("inf")
    min_inter_cluster_phase_gap: float = float("inf")


@dataclass(frozen=True)
class SzegedyComponents:
    """Exact Bright/Dark decomposition of P_bar(inf) from the N x N Szegedy solver."""

    P_total: np.ndarray
    P_raw_total: np.ndarray
    P_raw_perron: np.ndarray
    P_raw_bright_interior: np.ndarray
    P_raw_bright_minus_one: np.ndarray
    P_raw_dark_plus: np.ndarray
    P_raw_dark_minus: np.ndarray
    spectrum: SzegedySpectrum
    used_schur_fallback: bool = False
    fallback_reason: str | None = None


def szegedy_spectral_decomposition(
    W: np.ndarray,
    deg_tol: float = DEFAULT_DEG_TOL,
) -> SzegedySpectrum:
    """Compute the N x N discriminant eigendecomposition and pseudoinverse kernels for W.

    Exact ``+1`` (Perron) and ``-1`` (bipartite) boundary multiplicities are determined
    analytically from graph connectivity and bipartiteness, and interior eigenvalues are
    clustered on Bright **eigenphases** ``theta = arccos(lambda)`` with a strict diameter
    cap ``< deg_tol`` matching ``walk.spectral_decomposition_unitary``.
    """
    if deg_tol <= 0.0:
        raise ValueError(f"deg_tol must be > 0, got {deg_tol}.")

    W_sym = _validate_weight_matrix(W, allow_zero_strength=False)
    N = W_sym.shape[0]
    strengths = W_sym.sum(axis=1)

    # Arc degree d_i counts each simple neighbor once and an optional self-loop (w_ii > 0) once.
    degrees = (W_sym > 0.0).sum(axis=1).astype(int)

    components, bipartite_components = _analyze_graph_components(W_sym)
    n_plus = len(components)
    n_minus = len(bipartite_components)

    inv_sqrt_s = 1.0 / np.sqrt(strengths)
    T_W = (W_sym * inv_sqrt_s[:, np.newaxis]) * inv_sqrt_s[np.newaxis, :]
    T_W = 0.5 * (T_W + T_W.T)

    evals, evecs = np.linalg.eigh(T_W)
    evals = np.clip(evals, -1.0, 1.0)

    # Exact Perron (+1) and bipartite (-1) eigenvalue slots from Perron-Frobenius theory
    plus_idx = np.arange(N - n_plus, N, dtype=int)
    minus_idx = np.arange(0, n_minus, dtype=int)
    interior_idx = np.arange(n_minus, N - n_plus, dtype=int)

    if len(plus_idx) > 0 and float(np.max(np.abs(evals[plus_idx] - 1.0))) > 1e-8:
        raise RuntimeError("Perron eigenvalue sanity check failed for T_W.")
    if len(minus_idx) > 0 and float(np.max(np.abs(evals[minus_idx] + 1.0))) > 1e-8:
        raise RuntimeError("Bipartite -1 eigenvalue sanity check failed for T_W.")

    # Unified eigenphase representation theta = arccos(lambda) in [0, pi]
    phases = np.arccos(evals)
    phases[plus_idx] = 0.0
    phases[minus_idx] = np.pi

    # Cluster interior eigenvalues on eigenphases theta with strict diameter cap < deg_tol
    interior_clusters, int_min_gap = cluster_eigenphases_linear(
        phases[interior_idx], deg_tol=deg_tol, indices=interior_idx
    )

    n_loops = int(np.count_nonzero(np.diag(W_sym) > 0.0))
    m_simple = int((int(np.count_nonzero(W_sym > 0.0)) - n_loops) // 2)
    dim_dark_minus = m_simple + n_loops - N + n_minus
    has_minus_one_mode = (len(minus_idx) > 0) or (dim_dark_minus > 0)

    if len(interior_idx) == 0:
        min_spectral_gap = float("inf")
        min_phase_gap = (
            float(np.pi) if (len(plus_idx) > 0 and has_minus_one_mode) else float("inf")
        )
    else:
        int_evals = evals[interior_idx]
        int_phases = phases[interior_idx]
        min_spectral_gap = float(min(np.min(1.0 - int_evals), np.min(1.0 + int_evals)))
        gap_to_zero = float(np.min(int_phases))
        gap_to_pi = float(np.pi - np.max(int_phases))
        # On the full unit circle S^1, eigenphases include {0} U {+-theta_k} U ({pi} if bipartite or Dark_- > 0)
        boundary_gaps = [gap_to_zero, 2.0 * gap_to_pi]
        if has_minus_one_mode:
            boundary_gaps.append(gap_to_pi)
        min_phase_gap = float(min(int_min_gap, min(boundary_gaps)))

    logger.debug(
        "Szegedy spectral decomposition (N=%d): n_plus=%d, n_minus=%d, interior_clusters=%d, "
        "min_spectral_gap=%.3e, min_inter_cluster_phase_gap=%.3e.",
        N,
        n_plus,
        n_minus,
        len(interior_clusters),
        min_spectral_gap,
        min_phase_gap,
    )

    all_clusters: list[np.ndarray] = []
    if len(minus_idx) > 0:
        all_clusters.append(minus_idx)
    all_clusters.extend(interior_clusters)
    if len(plus_idx) > 0:
        all_clusters.append(plus_idx)

    # Exact Moore-Penrose pseudoinverses (I_N - T_W)^+ and (I_N + T_W)^+
    inv_one_minus = np.zeros(N, dtype=float)
    non_plus_mask = np.ones(N, dtype=bool)
    non_plus_mask[plus_idx] = False
    denom_minus = 1.0 - evals[non_plus_mask]
    inv_one_minus[non_plus_mask] = np.where(denom_minus > 0.0, 1.0 / np.where(denom_minus > 0.0, denom_minus, 1.0), 0.0)

    inv_one_plus = np.zeros(N, dtype=float)
    non_minus_mask = np.ones(N, dtype=bool)
    non_minus_mask[minus_idx] = False
    denom_plus = 1.0 + evals[non_minus_mask]
    inv_one_plus[non_minus_mask] = np.where(denom_plus > 0.0, 1.0 / np.where(denom_plus > 0.0, denom_plus, 1.0), 0.0)

    H_plus = (evecs * inv_one_minus[np.newaxis, :]) @ evecs.T
    H_plus = 0.5 * (H_plus + H_plus.T)
    H_minus = (evecs * inv_one_plus[np.newaxis, :]) @ evecs.T
    H_minus = 0.5 * (H_minus + H_minus.T)

    K_plus = (H_plus * inv_sqrt_s[:, np.newaxis]) * inv_sqrt_s[np.newaxis, :]
    K_plus = 0.5 * (K_plus + K_plus.T)
    K_minus = (H_minus * inv_sqrt_s[:, np.newaxis]) * inv_sqrt_s[np.newaxis, :]
    K_minus = 0.5 * (K_minus + K_minus.T)

    return SzegedySpectrum(
        num_nodes=N,
        degrees=degrees,
        strengths=strengths,
        T_W=T_W,
        eigenvalues=evals,
        eigenvectors=evecs,
        clusters=tuple(all_clusters),
        plus_one_indices=plus_idx,
        minus_one_indices=minus_idx,
        interior_clusters=interior_clusters,
        H_plus=H_plus,
        H_minus=H_minus,
        K_plus=K_plus,
        K_minus=K_minus,
        deg_tol=deg_tol,
        phases=phases,
        min_spectral_gap=min_spectral_gap,
        min_inter_cluster_phase_gap=min_phase_gap,
    )


def _dark_sector_diagonal_rho(
    W: np.ndarray,
    Omega: np.ndarray,
    K: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Exact O(N^3) contribution Tr(P_j Pi_dark rho_i Pi_dark) for diagonal rho_i = diag(Omega[i, :]).

    Here ``sigma = -1.0`` selects ``Pi_{dark,+}`` (using ``Pi_-`` and ``K_+``), and
    ``sigma = +1.0`` selects ``Pi_{dark,-}`` (using ``Pi_+`` and ``K_-``).
    Returns matrix ``P[i, j]`` of shape ``(N, N)``.
    """
    N = W.shape[0]
    W1 = W
    W2 = Omega * W  # entry (i, m) = omega_{i, m} * w_{i, m}
    s1 = W1.sum(axis=1)
    s2 = W2.sum(axis=1)

    has_edge = W > 0.0
    has_loop = np.diag(W) > 0.0
    has_simple = has_edge.copy()
    np.fill_diagonal(has_simple, False)

    # Term 1: sum_{l, m} omega_{im} (Pi_sigma)_{(j,l),(i,m)}^2
    omega_simple = np.where(has_simple, Omega, 0.0)
    T1 = 0.25 * omega_simple
    diag_t1 = 0.25 * omega_simple.sum(axis=1)
    if sigma > 0.0:
        diag_t1 = diag_t1 + np.where(has_loop, np.diag(Omega), 0.0)
    np.fill_diagonal(T1, diag_t1)

    # Term 2: -2 sum_{l, m} omega_{im} (Pi_sigma)_{(j,l),(i,m)} (M_sigma)_{(j,l),(i,m)}
    diag_K = np.diag(K)
    pair_K = diag_K[:, np.newaxis] + 2.0 * sigma * K + diag_K[np.newaxis, :]
    W2_simple = np.where(has_simple, W2, 0.0)
    T2 = -0.5 * W2_simple * pair_K
    diag_t2 = -0.5 * np.sum(W2_simple * pair_K, axis=1)
    if sigma > 0.0:
        diag_t2 = diag_t2 - 4.0 * np.where(has_loop, np.diag(W2) * diag_K, 0.0)
    np.fill_diagonal(T2, diag_t2)

    # Term 3: (1/4) sum_{l, m} W1_{jl} W2_{im} (K_{ji} + sigma K_{jm} + sigma K_{li} + K_{lm})^2
    # Compute entry (j, i) first using B_mat = W2.T (index (m, i)), then transpose to (i, j).
    B_mat = W2.T
    K2 = K * K
    KW_b = K @ B_mat          # (j, i) = sum_m K_{jm} W2_{im}
    AW_k = W1 @ K             # (j, i) = sum_l W1_{jl} K_{li}
    AKB = W1 @ KW_b           # (j, i) = sum_{l,m} W1_{jl} K_{lm} W2_{im}

    T3_ji = (
        np.outer(s1, s2) * K2
        + s1[:, np.newaxis] * (K2 @ B_mat)
        + (W1 @ K2) * s2[np.newaxis, :]
        + (W1 @ K2 @ B_mat)
        + 2.0 * sigma * s1[:, np.newaxis] * (K * KW_b)
        + 2.0 * sigma * (K * AW_k) * s2[np.newaxis, :]
        + 2.0 * K * AKB
        + 2.0 * KW_b * AW_k
        + 2.0 * sigma * ((K * AW_k) @ B_mat)
        + 2.0 * sigma * (W1 @ (K * KW_b))
    )
    T3 = 0.25 * T3_ji.T
    return T1 + T2 + T3


def _dark_sector_uniform_pure(
    W: np.ndarray,
    degrees: np.ndarray,
    K: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Exact O(N^3) Dark contribution for uniform pure coin state |psi_i^unif>."""
    N = W.shape[0]
    s = W.sum(axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(degrees.astype(float))
    sqrt_W = np.sqrt(W)
    R = sqrt_W * inv_sqrt_d[:, np.newaxis]  # R[i, m] = sqrt(w_{im} / d_i)
    r = R.sum(axis=1)                       # r[i] = sum_m sqrt(w_{im} / d_i)

    # Phi[j, i] = r_i K_{ji} + sigma (K R^T)_{ji}
    Phi = K * r[np.newaxis, :] + sigma * (K @ R.T)

    has_edge = W > 0.0
    has_loop = np.diag(W) > 0.0
    has_simple = has_edge.copy()
    np.fill_diagonal(has_simple, False)
    d_simple = has_simple.sum(axis=1).astype(float)

    # Term 1: sum_{l ~ j} |<j->l | Pi_sigma | psi_i^unif>|^2
    T1 = 0.25 * has_simple.astype(float) * (1.0 / degrees[:, np.newaxis])
    diag_t1 = 0.25 * d_simple / degrees.astype(float)
    if sigma > 0.0:
        diag_t1 = diag_t1 + np.where(has_loop, 1.0 / degrees.astype(float), 0.0)
    np.fill_diagonal(T1, diag_t1)

    # Term 2: -2 sum_{l ~ j} <j->l | Pi_sigma | psi_i> <j->l | M_sigma | psi_i>
    # For simple l != j: <j->l | M_sigma | psi_i> = 0.5 * sqrt(w_{jl}) * (Phi_{ji} + sigma Phi_{li})
    # Off-diag (i != j, edge i~j, l=i): -2 * (sigma / (2 sqrt(d_i))) * 0.5 * sqrt(w_{ji}) * (Phi_{ji} + sigma Phi_{ii})
    diag_Phi = np.diag(Phi)
    T2_ji = np.where(
        has_simple,
        -0.5 * sigma * sqrt_W * inv_sqrt_d[np.newaxis, :] * (Phi + sigma * diag_Phi[np.newaxis, :]),
        0.0,
    )
    # Diag (j == i):
    # Simple neighbors l != i: sum_{l != i} -0.5 * (sqrt(w_{il})/sqrt(d_i)) * (Phi_{ii} + sigma Phi_{li})
    sqrt_W_simple = np.where(has_simple, sqrt_W, 0.0)
    diag_t2 = -0.5 * inv_sqrt_d * (
        sqrt_W_simple.sum(axis=1) * diag_Phi
        + sigma * np.sum(sqrt_W_simple * Phi.T, axis=1)
    )
    if sigma > 0.0:
        # Self-loop l = j = i: <i->i | Pi_+ | psi_i> = 1/sqrt(d_i), <i->i | M_+ | psi_i> = sqrt(w_ii) Phi_ii
        diag_t2 = diag_t2 - 2.0 * np.where(has_loop, inv_sqrt_d * np.sqrt(np.diag(W)) * diag_Phi, 0.0)
    np.fill_diagonal(T2_ji, diag_t2)
    T2 = T2_ji.T

    # Term 3: (1/4) sum_{l ~ j} w_{jl} (Phi_{ji} + sigma Phi_{li})^2
    T3_ji = 0.25 * (
        s[:, np.newaxis] * (Phi * Phi)
        + 2.0 * sigma * Phi * (W @ Phi)
        + (W @ (Phi * Phi))
    )
    T3 = T3_ji.T
    return T1 + T2 + T3


def _projector_transition_matrix(
    Pi: np.ndarray,
    space: HilbertSpace,
    rhos: list[np.ndarray],
) -> np.ndarray:
    """Compute exact N x N contribution ``P[i, j] = Tr(P_j Pi rho_i Pi^H)`` for projector ``Pi``."""
    N = space.num_nodes
    P = np.zeros((N, N), dtype=float)
    for i in range(N):
        sl_i = space.node_slices[i]
        Pi_i = Pi[:, sl_i]
        Pi_rho = Pi_i @ rhos[i]
        diag_probs = np.real(np.sum(Pi_rho * Pi_i.conj(), axis=1))
        for j in range(N):
            P[i, j] = float(np.sum(diag_probs[space.node_slices[j]]))
    return P


def _szegedy_schur_fallback(
    W_or_graph: np.ndarray | CommunityGraph,
    W_sym: np.ndarray,
    spec: SzegedySpectrum,
    init: SzegedyInit,
    normalization: NormalizationScheme,
    deg_tol: float,
    return_components: bool,
    reason: str,
    column_scale: Literal["degree", "strength"] = "degree",
    max_schur_dim: int = DEFAULT_MAX_SCHUR_DIM,
) -> np.ndarray | SzegedyComponents:
    """Exact D x D Schur fallback used when the N x N Szegedy solver faces small spectral gaps."""
    hilbert_dim = int(np.count_nonzero(W_sym > 0.0))
    if hilbert_dim > int(max_schur_dim):
        raise RuntimeError(
            f"Szegedy Schur fallback aborted: Hilbert space dimension D={hilbert_dim} exceeds "
            f"max_schur_dim={int(max_schur_dim)} (triggered by: {reason})."
        )
    warnings.warn(
        f"Szegedy O(N^3) solver falling back to exact D x D Schur solver: {reason}",
        RuntimeWarning,
        stacklevel=3,
    )
    g = (
        W_or_graph
        if isinstance(W_or_graph, CommunityGraph)
        else from_adjacency_matrix(W_sym, keep_self_loops=True)
    )
    U, _, _, sp = build_evolution_operator(g, coin="weighted_grover")
    spec_u = spectral_decomposition_unitary(U, deg_tol=deg_tol)
    P_raw = infinite_time_average(
        U,
        sp,
        init=init,
        normalization="none",
        deg_tol=deg_tol,
        spectrum=spec_u,
        graph=g,
    )
    norm_strengths = g.strengths if column_scale == "strength" else None
    P_norm = normalize_transition_matrix(
        P_raw, sp.degrees, normalization=normalization, strengths=norm_strengths
    )

    if not return_components:
        return P_norm

    N = g.num_nodes
    D = sp.dim
    Q = spec_u.eigenvectors
    rhos = build_initial_density_matrices(space=sp, init=init, graph=g)
    A_W = build_isometry_A_W(g, sp)
    s = g.strengths
    components, bipartite_components = _analyze_graph_components(W_sym)

    Pi_perron = np.zeros((D, D), dtype=np.complex128)
    for nodes in components:
        u_vec = np.zeros(N, dtype=float)
        u_vec[nodes] = np.sqrt(s[nodes] / float(np.sum(s[nodes])))
        v = A_W @ u_vec
        Pi_perron += np.outer(v, v)

    Pi_bright_minus = np.zeros((D, D), dtype=np.complex128)
    for nodes, colors in bipartite_components:
        u_vec = np.zeros(N, dtype=float)
        u_vec[nodes] = colors * np.sqrt(s[nodes] / float(np.sum(s[nodes])))
        v = A_W @ u_vec
        Pi_bright_minus += np.outer(v, v)

    Pi_U_plus = np.zeros((D, D), dtype=np.complex128)
    Pi_U_minus = np.zeros((D, D), dtype=np.complex128)
    P_interior = np.zeros((N, N), dtype=float)

    for cl in spec_u.clusters:
        rep_phase = float(np.angle(np.mean(spec_u.eigenvalues[cl])))
        Qc = Q[:, cl]
        Pi_c = Qc @ Qc.conj().T
        if circular_phase_distance(rep_phase, 0.0) < deg_tol:
            Pi_U_plus += Pi_c
        elif circular_phase_distance(rep_phase, np.pi) < deg_tol:
            Pi_U_minus += Pi_c
        else:
            P_interior += _projector_transition_matrix(Pi_c, sp, rhos)

    Pi_dark_plus = Pi_U_plus - Pi_perron
    Pi_dark_minus = Pi_U_minus - Pi_bright_minus

    P_perron = np.clip(_projector_transition_matrix(Pi_perron, sp, rhos), 0.0, None)
    P_minus_one = np.clip(_projector_transition_matrix(Pi_bright_minus, sp, rhos), 0.0, None)
    P_dark_plus = np.clip(_projector_transition_matrix(Pi_dark_plus, sp, rhos), 0.0, None)
    P_dark_minus = np.clip(_projector_transition_matrix(Pi_dark_minus, sp, rhos), 0.0, None)
    P_interior = np.clip(P_interior, 0.0, None)

    return SzegedyComponents(
        P_total=P_norm,
        P_raw_total=P_raw,
        P_raw_perron=P_perron,
        P_raw_bright_interior=P_interior,
        P_raw_bright_minus_one=P_minus_one,
        P_raw_dark_plus=P_dark_plus,
        P_raw_dark_minus=P_dark_minus,
        spectrum=spec,
        used_schur_fallback=True,
        fallback_reason=reason,
    )


def szegedy_infinite_time_average(
    W_or_graph: np.ndarray | CommunityGraph,
    init: SzegedyInit = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    deg_tol: float = DEFAULT_DEG_TOL,
    spectrum: SzegedySpectrum | None = None,
    return_components: bool = False,
    gap_tol: float = DEFAULT_GAP_TOL,
    allow_schur_fallback: bool = True,
    column_scale: Literal["degree", "strength"] = "degree",
    max_schur_dim: int = DEFAULT_MAX_SCHUR_DIM,
) -> np.ndarray | SzegedyComponents:
    """Compute exact Weighted Grover ``P_bar(inf)`` in O(N^3) time and O(N^2) memory.

    Never allocates any D x D matrix on well-conditioned graphs. Automatically guards
    against weak-bridge / near-bipartite cancellation (``min(1 - |lambda|) < gap_tol``)
    and verifies row-sum conservation (``1.0 ± 1e-9``) and non-negativity (``>= -1e-9``)
    before any clipping, falling back to the exact Schur solver (up to ``max_schur_dim``)
    if numerical instability is detected.
    """
    if column_scale not in ("degree", "strength"):
        raise ValueError(f"Unknown quantum column_scale: {column_scale!r}")

    W_raw = W_or_graph.weights if isinstance(W_or_graph, CommunityGraph) else np.asarray(W_or_graph, dtype=float)
    W = _validate_weight_matrix(W_raw, allow_zero_strength=False)

    spec = szegedy_spectral_decomposition(W, deg_tol=deg_tol) if spectrum is None else spectrum

    if spec.min_spectral_gap < gap_tol:
        reason = (
            f"spectral gap min(1 - |lambda|) = {spec.min_spectral_gap:.3e} < gap_tol={gap_tol:.1e}"
        )
        if allow_schur_fallback:
            return _szegedy_schur_fallback(
                W_or_graph=W_or_graph,
                W_sym=W,
                spec=spec,
                init=init,
                normalization=normalization,
                deg_tol=deg_tol,
                return_components=return_components,
                reason=reason,
                column_scale=column_scale,
                max_schur_dim=max_schur_dim,
            )
        raise RuntimeError(
            f"Szegedy O(N^3) solver aborted ({reason}) and allow_schur_fallback=False."
        )

    N = spec.num_nodes
    d = spec.degrees.astype(float)
    s = spec.strengths
    U_evec = spec.eigenvectors
    evals = spec.eigenvalues

    # Precompute common N x N operators for Bright subspace projections
    W_div_s = W / s[np.newaxis, :]  # entry (j, l) = w_{jl} / s_l
    inv_sqrt_s = 1.0 / np.sqrt(s)
    inv_sqrt_d = 1.0 / np.sqrt(d)

    if init == "weighted_mixed":
        W_sq = W * W
        q_wmix = W_sq.sum(axis=1) / (s * s)
        Z_op = ((W_sq * (inv_sqrt_s ** 3)[:, np.newaxis]) * inv_sqrt_s[np.newaxis, :])
        Y2_op = (W_sq / s[:, np.newaxis]) / s[np.newaxis, :]
    elif init == "uniform_superposition":
        sqrt_W = np.sqrt(W)
        c_scale = sqrt_W.sum(axis=1) * inv_sqrt_d * inv_sqrt_s
        D_op = (sqrt_W * inv_sqrt_d[:, np.newaxis]) * inv_sqrt_s[np.newaxis, :]

    def _edge_boundary_cluster(indices: np.ndarray) -> np.ndarray:
        """Exact contribution of lambda = +1 (Perron) or lambda = -1 (bipartite) Bright cluster."""
        if len(indices) == 0:
            return np.zeros((N, N), dtype=float)
        Uc = U_evec[:, indices]  # (N, r)
        r = Uc.shape[1]
        G = Uc[:, :, np.newaxis] * Uc[:, np.newaxis, :]  # (N, r, r)
        if init == "incoherent_ports":
            R_mat = G / d[:, np.newaxis, np.newaxis]
        elif init == "weighted_mixed":
            R_mat = G * q_wmix[:, np.newaxis, np.newaxis]
        elif init == "weighted_superposition":
            R_mat = G
        elif init == "uniform_superposition":
            R_mat = G * (c_scale * c_scale)[:, np.newaxis, np.newaxis]
        else:
            raise ValueError(f"Unsupported init: {init!r}")
        return R_mat.reshape(N, r * r) @ G.reshape(N, r * r).T

    P_perron = _edge_boundary_cluster(spec.plus_one_indices)
    P_minus_one = _edge_boundary_cluster(spec.minus_one_indices)

    # Interior Bright clusters (|lambda| < 1), explicitly blocked by degeneracy
    P_interior = np.zeros((N, N), dtype=float)

    # Vectorize all singleton interior clusters at once for O(N^3) BLAS speed
    single_idx = [int(cl[0]) for cl in spec.interior_clusters if len(cl) == 1]
    multi_clusters = [cl for cl in spec.interior_clusters if len(cl) > 1]

    if single_idx:
        lam = evals[single_idx]                  # (m,)
        U_s = U_evec[:, single_idx]              # (N, m)
        U_s2 = U_s * U_s                         # (N, m)
        denom = 2.0 * (1.0 - lam * lam)          # (m,)
        G_out = ((1.0 - 2.0 * lam * lam)[np.newaxis, :] * U_s2 + (W_div_s @ U_s2)) / denom[np.newaxis, :]

        if init == "incoherent_ports":
            R_in = G_out / d[:, np.newaxis]
        elif init == "weighted_mixed":
            Z_s = Z_op @ U_s
            Y2_s = Y2_op @ U_s2
            R_in = (q_wmix[:, np.newaxis] * U_s2 - 2.0 * lam[np.newaxis, :] * U_s * Z_s + Y2_s) / denom[np.newaxis, :]
        elif init == "weighted_superposition":
            R_in = 0.5 * U_s2
        elif init == "uniform_superposition":
            C_s = c_scale[:, np.newaxis] * U_s
            D_s_mat = D_op @ U_s
            R_in = 0.5 * (
                ((C_s + D_s_mat) ** 2) / (2.0 * (1.0 + lam))[np.newaxis, :]
                + ((C_s - D_s_mat) ** 2) / (2.0 * (1.0 - lam))[np.newaxis, :]
            )
        else:
            raise ValueError(f"Unsupported init: {init!r}")

        P_interior += 2.0 * (R_in @ G_out.T)

    # Degenerate interior clusters (r > 1): joint r x r eigenprojectors for e^{+i theta} and e^{-i theta}
    for cl in multi_clusters:
        lam = float(np.mean(evals[cl]))
        Uc = U_evec[:, cl]  # (N, r)
        r = Uc.shape[1]
        denom = 2.0 * (1.0 - lam * lam)

        U_pair = (Uc[:, :, np.newaxis] * Uc[:, np.newaxis, :]).reshape(N, r * r)
        G_cl = ((1.0 - 2.0 * lam * lam) * U_pair + (W_div_s @ U_pair)) / denom  # (N, r^2)

        if init == "incoherent_ports":
            R_cl = G_cl / d[:, np.newaxis]
        elif init == "weighted_mixed":
            Zc = Z_op @ Uc  # (N, r)
            cross = (
                Uc[:, :, np.newaxis] * Zc[:, np.newaxis, :]
                + Zc[:, :, np.newaxis] * Uc[:, np.newaxis, :]
            ).reshape(N, r * r)
            Y2_cl = Y2_op @ U_pair
            R_cl = (q_wmix[:, np.newaxis] * U_pair - lam * cross + Y2_cl) / denom
        elif init == "weighted_superposition":
            R_cl = 0.5 * U_pair
        elif init == "uniform_superposition":
            Cc = c_scale[:, np.newaxis] * Uc
            Dc = D_op @ Uc
            P_plus = Cc + Dc
            P_minus = Cc - Dc
            R_cl = 0.5 * (
                (P_plus[:, :, np.newaxis] * P_plus[:, np.newaxis, :]).reshape(N, r * r) / (2.0 * (1.0 + lam))
                + (P_minus[:, :, np.newaxis] * P_minus[:, np.newaxis, :]).reshape(N, r * r) / (2.0 * (1.0 - lam))
            )
        else:
            raise ValueError(f"Unsupported init: {init!r}")

        P_interior += 2.0 * (R_cl @ G_cl.T)

    # Dark subspaces Pi_{dark,+} (sigma=-1, K_+) and Pi_{dark,-} (sigma=+1, K_-)
    if init == "weighted_superposition":
        P_dark_plus = np.zeros((N, N), dtype=float)
        P_dark_minus = np.zeros((N, N), dtype=float)
    elif init == "incoherent_ports":
        Omega = np.where(W > 0.0, 1.0 / d[:, np.newaxis], 0.0)
        P_dark_plus = _dark_sector_diagonal_rho(W, Omega, spec.K_plus, sigma=-1.0)
        P_dark_minus = _dark_sector_diagonal_rho(W, Omega, spec.K_minus, sigma=+1.0)
    elif init == "weighted_mixed":
        Omega = W / s[:, np.newaxis]
        P_dark_plus = _dark_sector_diagonal_rho(W, Omega, spec.K_plus, sigma=-1.0)
        P_dark_minus = _dark_sector_diagonal_rho(W, Omega, spec.K_minus, sigma=+1.0)
    elif init == "uniform_superposition":
        P_dark_plus = _dark_sector_uniform_pure(W, spec.degrees, spec.K_plus, sigma=-1.0)
        P_dark_minus = _dark_sector_uniform_pure(W, spec.degrees, spec.K_minus, sigma=+1.0)
    else:
        raise ValueError(f"Unsupported init: {init!r}")

    P_raw_unclipped = P_perron + P_minus_one + P_interior + P_dark_plus + P_dark_minus

    # Strict pre-clip numerical accuracy guard: never hide cancellation failures behind np.clip
    components_list = (P_raw_unclipped, P_perron, P_minus_one, P_interior, P_dark_plus, P_dark_minus)
    all_finite = all(bool(np.all(np.isfinite(m))) for m in components_list)
    if all_finite:
        min_entry = min(float(np.min(m)) for m in components_list)
        max_row_err = float(np.max(np.abs(P_raw_unclipped.sum(axis=1) - 1.0)))
    else:
        min_entry = float("-inf")
        max_row_err = float("inf")

    if (not all_finite) or (min_entry < -PROB_MIN_ENTRY_TOL) or (max_row_err > PROB_ROW_SUM_TOL):
        reason = (
            f"pre-clip numerical accuracy guard triggered "
            f"(max_row_sum_err={max_row_err:.3e}, min_entry={min_entry:.3e}, "
            f"min_spectral_gap={spec.min_spectral_gap:.3e})"
        )
        if allow_schur_fallback:
            return _szegedy_schur_fallback(
                W_or_graph=W_or_graph,
                W_sym=W,
                spec=spec,
                init=init,
                normalization=normalization,
                deg_tol=deg_tol,
                return_components=return_components,
                reason=reason,
                column_scale=column_scale,
                max_schur_dim=max_schur_dim,
            )
        raise RuntimeError(f"Szegedy O(N^3) solver failed: {reason}.")

    P_raw = np.clip(P_raw_unclipped, 0.0, None)
    norm_strengths = spec.strengths if column_scale == "strength" else None
    P_norm = normalize_transition_matrix(
        P_raw, spec.degrees, normalization=normalization, strengths=norm_strengths
    )

    if not return_components:
        return P_norm

    return SzegedyComponents(
        P_total=P_norm,
        P_raw_total=P_raw,
        P_raw_perron=np.clip(P_perron, 0.0, None),
        P_raw_bright_interior=np.clip(P_interior, 0.0, None),
        P_raw_bright_minus_one=np.clip(P_minus_one, 0.0, None),
        P_raw_dark_plus=np.clip(P_dark_plus, 0.0, None),
        P_raw_dark_minus=np.clip(P_dark_minus, 0.0, None),
        spectrum=spec,
        used_schur_fallback=False,
        fallback_reason=None,
    )


# ---------------------------------------------------------------------------
# Explicit verification helpers (for exact mathematical identity checks on modest D)
# ---------------------------------------------------------------------------


def build_isometry_A_W(graph: CommunityGraph, space: HilbertSpace | None = None) -> np.ndarray:
    """Build the D x N Szegedy isometry A_W with A_W |i> = |w_i> = sum_{j~i} sqrt(w_{ij}/s_i) |i->j>."""
    sp = build_hilbert_space(graph) if space is None else space
    A_W = np.zeros((sp.dim, graph.num_nodes), dtype=float)
    s = graph.strengths
    for i in range(graph.num_nodes):
        for j in graph.ports[i]:
            idx = sp.arc_to_index[(i, j)]
            A_W[idx, i] = np.sqrt(float(graph.weights[i, j]) / float(s[i]))
    return A_W


def build_weighted_incidence_and_laplacians(
    graph: CommunityGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Build weighted oriented incidence B (N x M_simple), unoriented |B|, Laplacian L, and signless Q.

    Simple undirected edges ``e = (u, v)`` with ``u < v`` get column ``sqrt(w_{uv}) (e_u - e_v)``
    in ``B`` and ``sqrt(w_{uv}) (e_u + e_v)`` in ``|B|`` (self-loops excluded from B).
    Satisfies ``L = B B^T = D_s^{1/2}(I - T_W)D_s^{1/2}`` and ``Q = |B||B|^T = D_s^{1/2}(I + T_W)D_s^{1/2}``
    when there are no self-loops.
    """
    simple_edges = [(u, v) for (u, v) in graph.edges if u < v]
    N = graph.num_nodes
    M = len(simple_edges)
    B = np.zeros((N, M), dtype=float)
    B_abs = np.zeros((N, M), dtype=float)
    for col, (u, v) in enumerate(simple_edges):
        sw = np.sqrt(float(graph.weights[u, v]))
        B[u, col] = sw
        B[v, col] = -sw
        B_abs[u, col] = sw
        B_abs[v, col] = sw
    L = B @ B.T
    Q = B_abs @ B_abs.T
    return B, B_abs, L, Q, simple_edges


def compute_effective_resistances(
    W: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute combinatorial Laplacian L, Moore-Penrose L^+, and pairwise effective resistances R_eff.

    Explicitly detects connected components of the simple graph ``W_simple`` (self-loops
    ignored in ``L``), computes ``L^+`` per connected component with component-level
    gap-aware thresholding, and assigns ``R_eff[i, j] = np.inf`` for vertices in different
    components (so any ``1 / R_eff`` kernel yields ``0.0`` across disconnected components).
    """
    W_simple = _validate_weight_matrix(W, allow_zero_strength=True).copy()
    np.fill_diagonal(W_simple, 0.0)
    N = W_simple.shape[0]
    L = np.diag(W_simple.sum(axis=1)) - W_simple
    L = 0.5 * (L + L.T)

    n_comp, labels = connected_components(W_simple > 0.0, directed=False, return_labels=True)
    L_pinv = np.zeros((N, N), dtype=float)
    R_eff = np.full((N, N), np.inf, dtype=float)
    np.fill_diagonal(R_eff, 0.0)

    for comp_id in range(int(n_comp)):
        idx = np.flatnonzero(labels == comp_id)
        if len(idx) <= 1:
            continue

        L_c = L[np.ix_(idx, idx)]
        L_c = 0.5 * (L_c + L_c.T)
        evals_c = np.linalg.eigvalsh(L_c)

        # On a connected component of size >= 2, evals_c[0] is the unique zero mode (constant
        # vector) and evals_c[1:] are strictly positive. Set component-level gap-aware rcond
        # strictly below the Fiedler ratio so weak bridges are not falsely truncated.
        scale_max = float(evals_c[-1])
        fiedler = float(evals_c[1])
        if scale_max <= 0.0:
            continue

        if fiedler <= 1e-15 * scale_max:
            warnings.warn(
                f"Connected component {comp_id} has near-zero Fiedler eigenvalue "
                f"{fiedler:.3e} (max={scale_max:.3e}); L^+ may be ill-conditioned.",
                RuntimeWarning,
                stacklevel=2,
            )
            rcond_c = 1e-15
        else:
            rcond_c = min(1e-12, 0.5 * (fiedler / scale_max))

        L_c_pinv = np.linalg.pinv(L_c, rcond=rcond_c)
        L_c_pinv = 0.5 * (L_c_pinv + L_c_pinv.T)

        diag_c = np.diag(L_c_pinv)
        R_c = diag_c[:, np.newaxis] + diag_c[np.newaxis, :] - 2.0 * L_c_pinv
        R_c = np.maximum(0.5 * (R_c + R_c.T), 0.0)
        np.fill_diagonal(R_c, 0.0)

        L_pinv[np.ix_(idx, idx)] = L_c_pinv
        R_eff[np.ix_(idx, idx)] = R_c

    return L, L_pinv, R_eff


def build_explicit_dark_projectors(
    graph: CommunityGraph,
    deg_tol: float = DEFAULT_DEG_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, HilbertSpace]:
    """Construct explicit D x D dark projectors Pi_{dark,+} and Pi_{dark,-} from the single-T_W formulas.

    Intended strictly for mathematical verification on modest-size graphs (N <= 100);
    production large-N runs should use ``szegedy_infinite_time_average`` which never forms D x D.
    """
    sp = build_hilbert_space(graph)
    S = np.real(build_shift_operator(sp))
    I_D = np.eye(sp.dim, dtype=float)
    Pi_minus = 0.5 * (I_D - S)
    Pi_plus = 0.5 * (I_D + S)

    A_W = build_isometry_A_W(graph, sp)
    spec = szegedy_spectral_decomposition(graph.weights, deg_tol=deg_tol)

    Pi_dark_plus = Pi_minus - 2.0 * (Pi_minus @ A_W @ spec.H_plus @ A_W.T @ Pi_minus)
    Pi_dark_minus = Pi_plus - 2.0 * (Pi_plus @ A_W @ spec.H_minus @ A_W.T @ Pi_plus)
    Pi_dark_plus = 0.5 * (Pi_dark_plus + Pi_dark_plus.T)
    Pi_dark_minus = 0.5 * (Pi_dark_minus + Pi_dark_minus.T)
    return Pi_dark_plus, Pi_dark_minus, Pi_minus, Pi_plus, sp

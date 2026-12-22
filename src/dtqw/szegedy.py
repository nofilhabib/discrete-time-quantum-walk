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

from dataclasses import dataclass
from typing import Literal

import numpy as np

from dtqw.graph import CommunityGraph
from dtqw.operators import HilbertSpace, build_hilbert_space, build_shift_operator
from dtqw.walk import (
    DEFAULT_DEG_TOL,
    CoinInitScheme,
    NormalizationScheme,
    normalize_transition_matrix,
)

SzegedyInit = CoinInitScheme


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


def _cluster_sorted_real_eigenvalues(evals: np.ndarray, tol: float) -> tuple[np.ndarray, ...]:
    """Group sorted real eigenvalues into degenerate clusters with adjacent gap < tol."""
    n = len(evals)
    clusters: list[list[int]] = [[0]]
    for idx in range(1, n):
        if abs(float(evals[idx]) - float(evals[idx - 1])) < tol:
            clusters[-1].append(idx)
        else:
            clusters.append([idx])
    return tuple(np.array(c, dtype=int) for c in clusters)


def szegedy_spectral_decomposition(
    W: np.ndarray,
    deg_tol: float = DEFAULT_DEG_TOL,
) -> SzegedySpectrum:
    """Compute the N x N discriminant eigendecomposition and pseudoinverse kernels for W."""
    W_sym = np.asarray(W, dtype=float)
    if W_sym.ndim != 2 or W_sym.shape[0] != W_sym.shape[1]:
        raise ValueError(f"W must be square, got shape {W_sym.shape}.")
    W_sym = 0.5 * (W_sym + W_sym.T)
    if np.any(W_sym < -1e-15):
        raise ValueError("W must be non-negative.")
    W_sym = np.maximum(W_sym, 0.0)

    N = W_sym.shape[0]
    strengths = W_sym.sum(axis=1)
    if np.any(strengths <= 0.0):
        raise ValueError("All vertices must have strictly positive strength s_i > 0.")

    # Arc degree d_i counts each simple neighbor once and an optional self-loop (w_ii > 0) once.
    degrees = (W_sym > 0.0).sum(axis=1).astype(int)

    inv_sqrt_s = 1.0 / np.sqrt(strengths)
    T_W = (W_sym * inv_sqrt_s[:, np.newaxis]) * inv_sqrt_s[np.newaxis, :]
    T_W = 0.5 * (T_W + T_W.T)

    evals, evecs = np.linalg.eigh(T_W)
    evals = np.clip(evals, -1.0, 1.0)
    clusters = _cluster_sorted_real_eigenvalues(evals, tol=deg_tol)

    plus_one: list[int] = []
    minus_one: list[int] = []
    interior: list[np.ndarray] = []
    for cl in clusters:
        rep = float(np.mean(evals[cl]))
        if abs(rep - 1.0) < deg_tol:
            plus_one.extend(cl.tolist())
        elif abs(rep + 1.0) < deg_tol:
            minus_one.extend(cl.tolist())
        else:
            interior.append(cl)

    plus_idx = np.array(plus_one, dtype=int)
    minus_idx = np.array(minus_one, dtype=int)

    # Exact Moore-Penrose pseudoinverses (I_N - T_W)^+ and (I_N + T_W)^+
    one_minus = 1.0 - evals
    one_plus = 1.0 + evals
    inv_one_minus = np.where(np.abs(one_minus) > deg_tol, 1.0 / np.where(np.abs(one_minus) > deg_tol, one_minus, 1.0), 0.0)
    inv_one_plus = np.where(np.abs(one_plus) > deg_tol, 1.0 / np.where(np.abs(one_plus) > deg_tol, one_plus, 1.0), 0.0)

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
        clusters=clusters,
        plus_one_indices=plus_idx,
        minus_one_indices=minus_idx,
        interior_clusters=tuple(interior),
        H_plus=H_plus,
        H_minus=H_minus,
        K_plus=K_plus,
        K_minus=K_minus,
        deg_tol=deg_tol,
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
    return np.clip(T1 + T2 + T3, 0.0, None)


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
    return np.clip(T1 + T2 + T3, 0.0, None)


def szegedy_infinite_time_average(
    W_or_graph: np.ndarray | CommunityGraph,
    init: SzegedyInit = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    deg_tol: float = DEFAULT_DEG_TOL,
    spectrum: SzegedySpectrum | None = None,
    return_components: bool = False,
) -> np.ndarray | SzegedyComponents:
    """Compute exact Weighted Grover ``P_bar(inf)`` in O(N^3) time and O(N^2) memory.

    Never allocates any D x D matrix. Explicitly groups degenerate eigenvalues of
    ``T_W`` within ``deg_tol`` into joint Bright eigenprojectors before squaring/tracing.
    """
    W = W_or_graph.weights if isinstance(W_or_graph, CommunityGraph) else np.asarray(W_or_graph, dtype=float)
    W = 0.5 * (W + W.T)
    W = np.maximum(W, 0.0)

    spec = szegedy_spectral_decomposition(W, deg_tol=deg_tol) if spectrum is None else spectrum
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
        # For |alpha_a> = A_W |u_a>, <j->l | alpha_a> = sqrt(w_{jl}/s_j) u_{j, a}.
        # Output Gram G^(j)_{ab} = sum_{l~j} (w_{jl}/s_j) u_{j,a} u_{j,b} = u_{j,a} u_{j,b}.
        G = Uc[:, :, np.newaxis] * Uc[:, np.newaxis, :]  # (N, r, r)
        if init == "incoherent_ports":
            R_mat = G / d[:, np.newaxis, np.newaxis]
        elif init == "weighted_mixed":
            R_mat = G * q_wmix[:, np.newaxis, np.newaxis]
        elif init == "weighted_superposition":
            R_mat = G
        elif init == "uniform_superposition":
            # <alpha_a | psi_i^unif> = c_scale[i] * u_{i, a}
            R_mat = G * (c_scale * c_scale)[:, np.newaxis, np.newaxis]
        else:
            raise ValueError(f"Unsupported init: {init!r}")
        return np.clip(R_mat.reshape(N, r * r) @ G.reshape(N, r * r).T, 0.0, None)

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
        # G_out[j, a] = [(1 - 2 lam_a^2) u_{j,a}^2 + (W_div_s @ u_a^2)_j] / (2(1 - lam_a^2))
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

        # Factor of 2 accounts for both e^{+i theta} and e^{-i theta} eigenspaces
        P_interior += 2.0 * (R_in @ G_out.T)

    # Degenerate interior clusters (r > 1): joint r x r eigenprojectors for e^{+i theta} and e^{-i theta}
    for cl in multi_clusters:
        lam = float(np.mean(evals[cl]))
        Uc = U_evec[:, cl]  # (N, r)
        r = Uc.shape[1]
        denom = 2.0 * (1.0 - lam * lam)

        # Pairwise products U_pair[j, a, b] = u_{j, a} u_{j, b} -> reshape (N, r^2)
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

    P_interior = np.clip(P_interior, 0.0, None)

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

    P_raw = np.clip(P_perron + P_minus_one + P_interior + P_dark_plus + P_dark_minus, 0.0, None)
    P_norm = normalize_transition_matrix(P_raw, spec.degrees, normalization=normalization)

    if not return_components:
        return P_norm

    return SzegedyComponents(
        P_total=P_norm,
        P_raw_total=P_raw,
        P_raw_perron=P_perron,
        P_raw_bright_interior=P_interior,
        P_raw_bright_minus_one=P_minus_one,
        P_raw_dark_plus=P_dark_plus,
        P_raw_dark_minus=P_dark_minus,
        spectrum=spec,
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

    Self-loops are ignored in L (effective resistance depends only on simple edges).
    """
    W_simple = np.asarray(W, dtype=float).copy()
    W_simple = 0.5 * (W_simple + W_simple.T)
    np.fill_diagonal(W_simple, 0.0)
    L = np.diag(W_simple.sum(axis=1)) - W_simple
    L_pinv = np.linalg.pinv(L, rcond=1e-12)
    diag = np.diag(L_pinv)
    R_eff = diag[:, np.newaxis] + diag[np.newaxis, :] - 2.0 * L_pinv
    R_eff = np.maximum(0.5 * (R_eff + R_eff.T), 0.0)
    np.fill_diagonal(R_eff, 0.0)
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

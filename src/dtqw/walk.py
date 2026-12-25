"""Deterministic DTQW time evolution, spectral infinite-time averaging, and classical RW baselines.

All quantum calculations use exact linear algebra (no Monte Carlo sampling).
Degenerate eigenspaces of the unitary operator U are handled explicitly via
complex Schur decomposition (guaranteed orthonormal eigenbasis for any normal
matrix) and circular eigenvalue clustering.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Callable, Literal

import numpy as np
from scipy.linalg import schur

from dtqw.graph import CommunityGraph
from dtqw.operators import HilbertSpace

logger = logging.getLogger(__name__)

DEFAULT_DEG_TOL: float = 1e-11
PROB_ROW_SUM_TOL: float = 1e-9
PROB_MIN_ENTRY_TOL: float = 1e-9

CoinInitScheme = Literal[
    "incoherent_ports",
    "weighted_mixed",
    "uniform_superposition",
    "weighted_superposition",
]
NormalizationScheme = Literal["target_degree", "none", "symmetric_degree", "row_stochastic"]
ColumnScaleMode = Literal["auto", "degree", "strength"]
CustomInitFn = Callable[[int, HilbertSpace, CommunityGraph | None], np.ndarray]


@dataclass(frozen=True)
class UnitarySpectrum:
    """Orthonormal eigendecomposition of a unitary matrix with explicit degeneracy clusters.

    Attributes:
        eigenvalues: Array of shape ``(D,)`` sorted by phase angle in ``(-pi, pi]``.
        phases: Array of shape ``(D,)`` with ``theta_mu = angle(eigenvalues[mu])``.
        eigenvectors: Unitary matrix ``Q`` of shape ``(D, D)`` whose columns satisfy
            ``U @ Q[:, mu] = eigenvalues[mu] * Q[:, mu]`` and ``Q^H Q = I``.
        clusters: Tuple of index arrays partitioning ``0..D-1`` into degenerate eigenspaces
            under chordal distance tolerance ``deg_tol``.
        deg_tol: Numerical tolerance used to group degenerate eigenvalues.
    """

    eigenvalues: np.ndarray
    phases: np.ndarray
    eigenvectors: np.ndarray
    clusters: tuple[np.ndarray, ...]
    deg_tol: float
    min_inter_cluster_phase_gap: float = float("inf")


def circular_phase_distance(phase_a: float, phase_b: float) -> float:
    """Shortest angular distance on S^1 between two eigenphases in radians (in [0, pi])."""
    diff = abs(float(phase_a) - float(phase_b)) % (2.0 * np.pi)
    return float(min(diff, 2.0 * np.pi - diff))


def cluster_eigenphases_linear(
    phases: np.ndarray,
    deg_tol: float = DEFAULT_DEG_TOL,
    indices: np.ndarray | None = None,
) -> tuple[tuple[np.ndarray, ...], float]:
    """Cluster 1D eigenphases with a strict diameter cap ``< deg_tol`` (no single-linkage chaining).

    Args:
        phases: 1D array of real eigenphases (radians).
        deg_tol: Maximum allowed cluster diameter (complete-linkage threshold in radians).
        indices: Optional original index labels corresponding to ``phases``; defaults to
            ``0..len(phases)-1``.

    Returns:
        ``(clusters, min_inter_cluster_phase_gap)`` where each cluster is an ``int`` array
        of original indices and ``min_inter_cluster_phase_gap`` is the minimum phase gap
        between consecutive distinct clusters (``inf`` if <= 1 cluster).
    """
    if deg_tol <= 0.0:
        raise ValueError(f"deg_tol must be > 0, got {deg_tol}.")
    ph = np.asarray(phases, dtype=float)
    n = len(ph)
    if n == 0:
        return (), float("inf")

    idx_map = np.arange(n, dtype=int) if indices is None else np.asarray(indices, dtype=int)
    order = np.argsort(ph)
    s_ph = ph[order]
    s_idx = idx_map[order]

    clusters_list: list[list[int]] = [[int(s_idx[0])]]
    cluster_bounds: list[tuple[float, float]] = [(float(s_ph[0]), float(s_ph[0]))]
    cluster_start_ph = float(s_ph[0])
    chaining_splits = 0

    for k in range(1, n):
        adj_gap = float(s_ph[k] - s_ph[k - 1])
        diam = float(s_ph[k] - cluster_start_ph)
        if adj_gap < deg_tol and diam < deg_tol:
            clusters_list[-1].append(int(s_idx[k]))
            cluster_bounds[-1] = (cluster_start_ph, float(s_ph[k]))
        else:
            if adj_gap < deg_tol and diam >= deg_tol:
                chaining_splits += 1
            clusters_list.append([int(s_idx[k])])
            cluster_start_ph = float(s_ph[k])
            cluster_bounds.append((cluster_start_ph, cluster_start_ph))

    if chaining_splits > 0:
        logger.warning(
            "Prevented eigenphase single-linkage chaining (%d diameter-cap split(s) at deg_tol=%.2e).",
            chaining_splits,
            deg_tol,
        )

    if len(cluster_bounds) <= 1:
        min_gap = float("inf")
    else:
        min_gap = min(
            cluster_bounds[c + 1][0] - cluster_bounds[c][1]
            for c in range(len(cluster_bounds) - 1)
        )

    logger.debug(
        "Linear eigenphase clustering: %d clusters from %d modes (deg_tol=%.2e, min_inter_cluster_phase_gap=%.3e).",
        len(clusters_list),
        n,
        deg_tol,
        min_gap,
    )
    if np.isfinite(min_gap) and min_gap < 100.0 * deg_tol:
        logger.warning(
            "Tight inter-cluster eigenphase gap %.3e (within 100x of deg_tol=%.2e).",
            min_gap,
            deg_tol,
        )

    return tuple(np.array(c, dtype=int) for c in clusters_list), float(min_gap)


def cluster_eigenphases_circular(
    phases: np.ndarray,
    deg_tol: float = DEFAULT_DEG_TOL,
) -> tuple[tuple[np.ndarray, ...], float]:
    """Cluster eigenphases on ``S^1`` with diameter cap ``< deg_tol`` across ``±pi``.

    Accepts arbitrary (sorted or unsorted) real eigenphases, normalizes them into
    ``(-pi, pi]``, unwraps the unit circle at the largest circular gap so clusters
    straddling ``-pi / +pi`` merge seamlessly, and enforces conjugate-symmetric
    diameter-capped splitting on ``(+theta, -theta)`` pairs (scanning strictly negative
    chaining runs in order of increasing ``|theta|`` to mirror positive runs).
    """
    if deg_tol <= 0.0:
        raise ValueError(f"deg_tol must be > 0, got {deg_tol}.")
    ph_raw = np.asarray(phases, dtype=float)
    dim = len(ph_raw)
    if dim == 0:
        return (), float("inf")
    if dim == 1:
        return (np.array([0], dtype=int),), float("inf")

    # Normalize to (-pi, pi] and sort internally while tracking original indices
    ph_norm = ((ph_raw + np.pi) % (2.0 * np.pi)) - np.pi
    ph_norm = np.where(ph_norm <= -np.pi, np.pi, ph_norm)
    sort_order = np.argsort(ph_norm)
    ph = ph_norm[sort_order]

    gaps = np.empty(dim, dtype=float)
    gaps[0] = float((ph[0] + 2.0 * np.pi) - ph[-1])
    gaps[1:] = ph[1:] - ph[:-1]
    cut = int(np.argmax(gaps))

    ring_orig_idx = np.concatenate([sort_order[cut:], sort_order[:cut]])
    u_phases = np.concatenate([ph[cut:], ph[:cut] + 2.0 * np.pi])

    # Partition unwrapped phases into single-linkage runs (adjacent gap < deg_tol), then
    # apply conjugate-symmetric diameter-capped splitting to any run with diameter >= deg_tol.
    run_starts = [0]
    for k in range(1, dim):
        if float(u_phases[k] - u_phases[k - 1]) >= deg_tol:
            run_starts.append(k)
    run_starts.append(dim)

    clusters_list: list[np.ndarray] = []
    cluster_bounds: list[tuple[float, float]] = []
    chaining_splits = 0

    for r_i in range(len(run_starts) - 1):
        s0, s1 = run_starts[r_i], run_starts[r_i + 1]
        run_ph = u_phases[s0:s1]
        run_idx = ring_orig_idx[s0:s1]
        if float(run_ph[-1] - run_ph[0]) < deg_tol:
            clusters_list.append(run_idx.astype(int))
            cluster_bounds.append((float(run_ph[0]), float(run_ph[-1])))
            continue

        # Chaining run (diameter >= deg_tol): choose scan direction symmetrically around 0
        mid_wrapped = float(((0.5 * (run_ph[0] + run_ph[-1]) + np.pi) % (2.0 * np.pi)) - np.pi)
        if -np.pi + deg_tol < mid_wrapped < -deg_tol:
            # Strictly negative half-circle: scan from right to left (increasing |theta|)
            # so (-theta_3, -theta_2, -theta_1) splits as exact mirror of (+theta_1, +theta_2, +theta_3).
            sub_rev: list[tuple[list[int], float, float]] = []
            cur_idx = [int(run_idx[-1])]
            anchor = float(run_ph[-1])
            cur_lo = anchor
            for pos in range(len(run_ph) - 2, -1, -1):
                if float(anchor - run_ph[pos]) < deg_tol:
                    cur_idx.append(int(run_idx[pos]))
                    cur_lo = float(run_ph[pos])
                else:
                    chaining_splits += 1
                    sub_rev.append((cur_idx[::-1], cur_lo, anchor))
                    cur_idx = [int(run_idx[pos])]
                    anchor = float(run_ph[pos])
                    cur_lo = anchor
            sub_rev.append((cur_idx[::-1], cur_lo, anchor))
            for idxs_c, lo_c, hi_c in reversed(sub_rev):
                clusters_list.append(np.array(idxs_c, dtype=int))
                cluster_bounds.append((lo_c, hi_c))
        else:
            cur_idx = [int(run_idx[0])]
            anchor = float(run_ph[0])
            cur_hi = anchor
            for pos in range(1, len(run_ph)):
                if float(run_ph[pos] - anchor) < deg_tol:
                    cur_idx.append(int(run_idx[pos]))
                    cur_hi = float(run_ph[pos])
                else:
                    chaining_splits += 1
                    clusters_list.append(np.array(cur_idx, dtype=int))
                    cluster_bounds.append((anchor, cur_hi))
                    cur_idx = [int(run_idx[pos])]
                    anchor = float(run_ph[pos])
                    cur_hi = anchor
            clusters_list.append(np.array(cur_idx, dtype=int))
            cluster_bounds.append((anchor, cur_hi))

    if chaining_splits > 0:
        logger.warning(
            "Prevented circular eigenphase single-linkage chaining (%d diameter-cap split(s) at deg_tol=%.2e).",
            chaining_splits,
            deg_tol,
        )

    clusters = tuple(clusters_list)
    if len(clusters) <= 1:
        min_gap = float("inf")
    else:
        lin_min_gap = min(
            cluster_bounds[c + 1][0] - cluster_bounds[c][1]
            for c in range(len(cluster_bounds) - 1)
        )
        wrap_gap = float((cluster_bounds[0][0] + 2.0 * np.pi) - cluster_bounds[-1][1])
        min_gap = float(min(lin_min_gap, wrap_gap))

    logger.debug(
        "Circular eigenphase clustering: %d clusters from %d modes (deg_tol=%.2e, min_inter_cluster_phase_gap=%.3e).",
        len(clusters),
        dim,
        deg_tol,
        min_gap,
    )
    return clusters, min_gap


def _validate_raw_transition_matrix(
    P_raw: np.ndarray,
    context: str = "",
    row_sum_tol: float = PROB_ROW_SUM_TOL,
    min_entry_tol: float = PROB_MIN_ENTRY_TOL,
) -> None:
    """Assert raw transition probabilities conserve mass and have no non-trivial negative entries."""
    prefix = f"[{context}] " if context else ""
    if not np.all(np.isfinite(P_raw)):
        raise RuntimeError(f"{prefix}Transition matrix contains non-finite entries.")
    min_entry = float(np.min(P_raw))
    if min_entry < -min_entry_tol:
        raise RuntimeError(
            f"{prefix}Transition matrix has negative entry {min_entry:.3e} < -{min_entry_tol:.1e}."
        )
    row_sums = P_raw.sum(axis=1)
    max_row_err = float(np.max(np.abs(row_sums - 1.0)))
    if max_row_err > row_sum_tol:
        raise RuntimeError(
            f"{prefix}Transition matrix row sums deviate from 1.0 by {max_row_err:.3e} > {row_sum_tol:.1e}."
        )


def spectral_decomposition_unitary(
    U: np.ndarray,
    deg_tol: float = DEFAULT_DEG_TOL,
) -> UnitarySpectrum:
    """Compute an orthonormal eigendecomposition of unitary ``U`` and cluster degeneracies.

    Uses ``scipy.linalg.schur(U, output='complex')``. Because any unitary matrix is
    normal, its complex Schur form ``T = Q^H U Q`` is diagonal, so ``Q`` is guaranteed
    unitary to machine precision even inside high-multiplicity degenerate eigenspaces
    (e.g., Grover walk eigenvalues at +/-1).

    Eigenvalues are grouped into degenerate eigenspaces on circular eigenphase angle
    ``theta_mu = angle(lambda_mu)`` using complete-linkage / diameter-capped clustering
    (maximum cluster phase diameter ``< deg_tol``) across the ``-pi / +pi`` branch cut.
    """
    T_mat, Q = schur(U, output="complex")
    off_diag_norm = float(np.linalg.norm(T_mat - np.diag(np.diag(T_mat)), ord="fro"))
    if off_diag_norm > 1e-8:
        raise ValueError(
            f"Input matrix is not normal/unitary (Schur off-diagonal norm={off_diag_norm:.2e})."
        )

    evals = np.diag(T_mat)
    phases = np.angle(evals)
    order = np.argsort(phases)
    evals = evals[order]
    phases = phases[order]
    Q = Q[:, order]

    clusters, min_gap = cluster_eigenphases_circular(phases, deg_tol=deg_tol)
    return UnitarySpectrum(
        eigenvalues=evals,
        phases=phases,
        eigenvectors=Q,
        clusters=clusters,
        deg_tol=deg_tol,
        min_inter_cluster_phase_gap=min_gap,
    )


def evolve_state(
    U: np.ndarray,
    psi0: np.ndarray,
    steps: int,
) -> np.ndarray:
    """Deterministically evolve ``|psi(t+1)> = U |psi(t)>`` for ``t = 0..steps``.

    Returns an array of shape ``(steps + 1, D)`` containing ``|psi(0)>, ..., |psi(steps)>``.
    """
    psi = np.asarray(psi0, dtype=np.complex128)
    if psi.ndim != 1 or psi.shape[0] != U.shape[0]:
        raise ValueError(f"psi0 must have shape ({U.shape[0]},), got {psi.shape}.")
    traj = np.empty((steps + 1, U.shape[0]), dtype=np.complex128)
    traj[0] = psi
    for t in range(steps):
        psi = U @ psi
        traj[t + 1] = psi
    return traj


def node_probabilities_from_state(psi: np.ndarray, space: HilbertSpace) -> np.ndarray:
    """Compute node occupation probabilities ``p(i) = sum_j |psi_{i, j}|^2`` (Mukai Eq. 4)."""
    probs = np.empty(space.num_nodes, dtype=float)
    abs2 = np.abs(psi) ** 2
    for i in range(space.num_nodes):
        probs[i] = float(np.sum(abs2[space.node_slices[i]]))
    return probs


def build_initial_density_matrices(
    space: HilbertSpace,
    init: CoinInitScheme = "incoherent_ports",
    graph: CommunityGraph | None = None,
    custom_init_fn: CustomInitFn | None = None,
) -> list[np.ndarray]:
    """Build per-node initial density matrices ``rho_i`` of shape ``(k_i, k_i)`` on ``H_i``.

    Supported conventions:
      * ``"incoherent_ports"`` (default, Mukai Eq. 13): maximally mixed local coin state
        ``rho_i = (1 / k_i) I_{k_i}``, equivalently averaging transition probabilities
        uniformly over the k_i pure basis port states ``|i -> j>``.
      * ``"uniform_superposition"``: pure coherent state ``|psi_i> = (1/sqrt(k_i)) sum_j |i -> j>``.
      * ``"weighted_superposition"``: pure coherent state with amplitudes ``sqrt(w_{ij} / s_i)``.
      * ``custom_init_fn(i, space, graph)``: returns either a local state vector of shape ``(k_i,)``
        or a local density matrix of shape ``(k_i, k_i)``.
    """
    rhos: list[np.ndarray] = []
    for i in range(space.num_nodes):
        k_i = int(space.degrees[i])
        if custom_init_fn is not None:
            raw = np.asarray(custom_init_fn(i, space, graph), dtype=np.complex128)
            if raw.ndim == 1:
                if raw.shape != (k_i,):
                    raise ValueError(f"Custom state at node {i} must have length {k_i}.")
                norm = np.linalg.norm(raw)
                if norm == 0.0:
                    raise ValueError(f"Custom state at node {i} has zero norm.")
                vec = raw / norm
                rho_i = np.outer(vec, vec.conj())
            elif raw.ndim == 2:
                if raw.shape != (k_i, k_i):
                    raise ValueError(f"Custom density matrix at node {i} must have shape {(k_i, k_i)}.")
                rho_i = raw
            else:
                raise ValueError("custom_init_fn must return a 1D vector or 2D density matrix.")
        elif init == "incoherent_ports":
            rho_i = np.eye(k_i, dtype=np.complex128) / float(k_i)
        elif init == "weighted_mixed":
            if graph is None:
                raise ValueError("init='weighted_mixed' requires `graph` for edge weights.")
            w = np.array([graph.weights[i, j] for j in graph.ports[i]], dtype=float)
            rho_i = np.diag((w / np.sum(w)).astype(np.complex128))
        elif init == "uniform_superposition":
            vec = np.ones(k_i, dtype=np.complex128) / np.sqrt(k_i)
            rho_i = np.outer(vec, vec.conj())
        elif init == "weighted_superposition":
            if graph is None:
                raise ValueError("init='weighted_superposition' requires `graph` for edge weights.")
            w = np.array([graph.weights[i, j] for j in graph.ports[i]], dtype=float)
            vec = np.sqrt(w / np.sum(w)).astype(np.complex128)
            rho_i = np.outer(vec, vec.conj())
        else:
            raise ValueError(f"Unknown coin initialization scheme: {init!r}")
        rhos.append(rho_i)
    return rhos


def normalize_transition_matrix(
    P_raw: np.ndarray,
    degrees: np.ndarray,
    normalization: NormalizationScheme = "target_degree",
    strengths: np.ndarray | None = None,
) -> np.ndarray:
    """Apply a configurable normalization to an N x N raw transition probability matrix ``p(i -> l)``.

    Rows index the initial node ``i`` and columns index the target node ``l``.

    Schemes:
      * ``"target_degree"`` (Mukai & Hatano Eq. 17/18): ``P(i -> l) = p(i -> l) / k_l``.
        Normalizes out degree bias so the stationary classical RW becomes flat ``1 / D``.
      * ``"none"``: return ``p(i -> l)`` unchanged (row sums equal 1; highlights hubs).
      * ``"symmetric_degree"``: ``p(i -> l) / sqrt(k_i * k_l)`` (or weighted strengths if given).
      * ``"row_stochastic"``: divide by ``k_l`` then renormalize each row to sum to 1.
    """
    P = np.asarray(P_raw, dtype=float)
    scale = np.asarray(degrees if strengths is None else strengths, dtype=float)
    if np.any(scale <= 0.0):
        raise ValueError("Node degrees/strengths must be strictly positive.")

    if normalization == "none":
        return P.copy()
    if normalization == "target_degree":
        return P / scale[np.newaxis, :]
    if normalization == "symmetric_degree":
        return P / np.sqrt(np.outer(scale, scale))
    if normalization == "row_stochastic":
        scaled = P / scale[np.newaxis, :]
        row_sums = scaled.sum(axis=1, keepdims=True)
        return scaled / row_sums
    raise ValueError(f"Unknown normalization scheme: {normalization!r}")


def _node_eigenbasis_operators(
    spectrum: UnitarySpectrum,
    space: HilbertSpace,
    init: CoinInitScheme = "incoherent_ports",
    graph: CommunityGraph | None = None,
    custom_init_fn: CustomInitFn | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute eigenbasis Gram matrices G^(l) = Q^H P_l Q and initial states R^(i) = Q^H rho_i Q.

    Returns ``(G_all, R_all)`` each of shape ``(N, D, D)``.
    """
    Q = spectrum.eigenvectors
    N = space.num_nodes
    D = space.dim
    rhos = build_initial_density_matrices(
        space=space, init=init, graph=graph, custom_init_fn=custom_init_fn
    )

    G_all = np.empty((N, D, D), dtype=np.complex128)
    R_all = np.empty((N, D, D), dtype=np.complex128)
    for node in range(N):
        Q_node = Q[space.node_slices[node], :]  # (k_node, D)
        G_all[node] = Q_node.conj().T @ Q_node
        if init == "incoherent_ports" and custom_init_fn is None:
            R_all[node] = G_all[node] / float(space.degrees[node])
        else:
            R_all[node] = Q_node.conj().T @ rhos[node] @ Q_node
    return G_all, R_all


def _resolve_quantum_column_scale(
    space: HilbertSpace,
    graph: CommunityGraph | None,
    column_scale: Literal["degree", "strength"],
) -> np.ndarray | None:
    if column_scale == "degree":
        return None
    if column_scale == "strength":
        if graph is None:
            raise ValueError("column_scale='strength' requires `graph` for vertex strengths.")
        return graph.strengths
    raise ValueError(f"Unknown quantum column_scale: {column_scale!r}")


def transition_matrix_at_step(
    U_pow: np.ndarray,
    space: HilbertSpace,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "none",
    graph: CommunityGraph | None = None,
    custom_init_fn: CustomInitFn | None = None,
    column_scale: Literal["degree", "strength"] = "degree",
) -> np.ndarray:
    """Compute exact N x N transition matrix ``P(i -> l; t)`` directly from ``U_pow = U^t``."""
    N = space.num_nodes
    rhos = build_initial_density_matrices(
        space=space, init=init, graph=graph, custom_init_fn=custom_init_fn
    )
    P_raw = np.zeros((N, N), dtype=float)

    if init == "incoherent_ports" and custom_init_fn is None:
        abs2 = np.abs(U_pow) ** 2
        for i in range(N):
            sl_i = space.node_slices[i]
            k_i = float(space.degrees[i])
            for l in range(N):
                sl_l = space.node_slices[l]
                P_raw[i, l] = float(np.sum(abs2[sl_l, sl_i])) / k_i
    else:
        for i in range(N):
            sl_i = space.node_slices[i]
            U_i = U_pow[:, sl_i]  # (D, k_i)
            # rho_out_diag[a] = (U_i @ rho_i @ U_i^H)_{a, a}
            U_rho = U_i @ rhos[i]
            diag_probs = np.real(np.sum(U_rho * U_i.conj(), axis=1))
            for l in range(N):
                P_raw[i, l] = float(np.sum(diag_probs[space.node_slices[l]]))

    strengths = _resolve_quantum_column_scale(space, graph, column_scale)
    return normalize_transition_matrix(
        P_raw, space.degrees, normalization=normalization, strengths=strengths
    )


def finite_time_average_direct(
    U: np.ndarray,
    space: HilbertSpace,
    T: int,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    include_t0: bool = True,
    graph: CommunityGraph | None = None,
    custom_init_fn: CustomInitFn | None = None,
    column_scale: Literal["degree", "strength"] = "degree",
) -> np.ndarray:
    """Compute exact finite-time average ``P_bar(T)`` by explicit iterative multiplication ``U^t``.

    Averages over ``t = 0, ..., T-1`` when ``include_t0=True`` (matching Mukai Eq. 14),
    or ``t = 1, ..., T`` when ``include_t0=False``. Useful for small T and cross-checking
    the spectral implementation.
    """
    if T <= 0:
        raise ValueError(f"T must be >= 1, got {T}.")
    D = space.dim
    U_pow = np.eye(D, dtype=np.complex128) if include_t0 else U.copy()
    acc = np.zeros((space.num_nodes, space.num_nodes), dtype=float)
    for step in range(T):
        acc += transition_matrix_at_step(
            U_pow=U_pow,
            space=space,
            init=init,
            normalization="none",
            graph=graph,
            custom_init_fn=custom_init_fn,
        )
        if step < T - 1:
            U_pow = U @ U_pow
    P_raw = acc / float(T)
    strengths = _resolve_quantum_column_scale(space, graph, column_scale)
    return normalize_transition_matrix(
        P_raw, space.degrees, normalization=normalization, strengths=strengths
    )


def finite_time_average(
    U: np.ndarray,
    space: HilbertSpace,
    T: int,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    include_t0: bool = True,
    deg_tol: float = DEFAULT_DEG_TOL,
    spectrum: UnitarySpectrum | None = None,
    graph: CommunityGraph | None = None,
    custom_init_fn: CustomInitFn | None = None,
    column_scale: Literal["degree", "strength"] = "degree",
) -> np.ndarray:
    """Compute exact finite-time average ``P_bar(T)`` via spectral geometric-series summation.

    Uses the closed-form time-averaging kernel

        Phi_T(mu, nu) = (1 / T) * sum_{t=t0}^{t0+T-1} (lambda_mu * conj(lambda_nu))^t

    so arbitrarily large horizons (e.g. ``T = 10^6``) are evaluated in O(N * D^2) time
    with no accumulated step-by-step rounding drift.
    """
    if T <= 0:
        raise ValueError(f"T must be >= 1, got {T}.")
    spec = spectral_decomposition_unitary(U, deg_tol=deg_tol) if spectrum is None else spectrum
    G_all, R_all = _node_eigenbasis_operators(
        spectrum=spec, space=space, init=init, graph=graph, custom_init_fn=custom_init_fn
    )

    # Pairwise ratio r_{mu, nu} = lambda_mu * conj(lambda_nu)
    ratio = np.outer(spec.eigenvalues, spec.eigenvalues.conj())
    is_unit = np.abs(ratio - 1.0) < 1e-12
    safe_denom = np.where(is_unit, 1.0, 1.0 - ratio)
    t0 = 0 if include_t0 else 1
    prefactor = 1.0 if t0 == 0 else ratio
    Phi_T = np.where(
        is_unit,
        1.0 + 0.0j,
        prefactor * (1.0 - ratio ** T) / (float(T) * safe_denom),
    )

    # P_raw[i, l] = Re sum_{mu, nu} conj(G_all[l, mu, nu]) * R_all[i, mu, nu] * Phi_T[mu, nu]
    N = space.num_nodes
    weighted_R = (R_all * Phi_T[np.newaxis, :, :]).reshape(N, -1)
    G_flat_conj = G_all.conj().reshape(N, -1)
    P_raw = np.real(weighted_R @ G_flat_conj.T)
    _validate_raw_transition_matrix(P_raw, context="finite_time_average")
    P_raw = np.clip(P_raw, 0.0, None)
    strengths = _resolve_quantum_column_scale(space, graph, column_scale)
    return normalize_transition_matrix(
        P_raw, space.degrees, normalization=normalization, strengths=strengths
    )


def infinite_time_average(
    U: np.ndarray,
    space: HilbertSpace,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    deg_tol: float = DEFAULT_DEG_TOL,
    naive_nondegenerate: bool = False,
    spectrum: UnitarySpectrum | None = None,
    graph: CommunityGraph | None = None,
    custom_init_fn: CustomInitFn | None = None,
    column_scale: Literal["degree", "strength"] = "degree",
) -> np.ndarray:
    """Compute exact infinite-time-averaged transition probability matrix ``P_bar(inf)``.

    Explicitly accounts for degenerate eigenspaces via orthogonal eigenprojectors:

        p_bar(i -> l) = sum_alpha Tr(P_l Pi_alpha rho_i Pi_alpha),

    where ``{Pi_alpha}`` are the orthogonal projectors onto the distinct eigenspaces
    of ``U`` (grouped within eigenphase diameter ``deg_tol``).

    When ``U`` is non-degenerate (e.g., Fourier walk on the 21-node Mukai network),
    this reduces identically to Mukai & Hatano Eq. (15). When ``U`` has degeneracies
    (e.g., Grover walk with +/-1 multiplicities 20 and 18), proper projector summation
    is basis-independent and agrees with ``lim_{T->inf} P_bar(T)``, whereas setting
    ``naive_nondegenerate=True`` reproduces the diagonal-only Eq. (15) approximation
    for comparison.
    """
    spec = spectral_decomposition_unitary(U, deg_tol=deg_tol) if spectrum is None else spectrum
    strengths = _resolve_quantum_column_scale(space, graph, column_scale)

    # Fast, low-memory exact block-projector path for incoherent port initialization (Mukai Eq. 13).
    if init == "incoherent_ports" and custom_init_fn is None:
        Q = spec.eigenvectors
        N = space.num_nodes
        starts = np.array([sl.start for sl in space.node_slices], dtype=int)
        acc = np.zeros((N, N), dtype=float)

        if naive_nondegenerate:
            M = np.add.reduceat(np.abs(Q) ** 2, starts, axis=0)
            acc += M @ M.T
        else:
            single_cols: list[int] = []
            deg_clusters: list[np.ndarray] = []
            for cluster in spec.clusters:
                if len(cluster) == 1:
                    single_cols.append(int(cluster[0]))
                else:
                    deg_clusters.append(cluster)

            if single_cols:
                Q_s = Q[:, single_cols]
                M_s = np.add.reduceat(np.abs(Q_s) ** 2, starts, axis=0)
                acc += M_s @ M_s.T

            for cluster in deg_clusters:
                Q_c = Q[:, cluster]
                Pi_c = Q_c @ Q_c.conj().T
                abs2 = np.abs(Pi_c) ** 2
                block_sum = np.add.reduceat(np.add.reduceat(abs2, starts, axis=0), starts, axis=1)
                acc += block_sum

        P_raw = acc / space.degrees[:, np.newaxis].astype(float)
        _validate_raw_transition_matrix(P_raw, context="infinite_time_average(incoherent_ports)")
        P_raw = np.clip(P_raw, 0.0, None)
        return normalize_transition_matrix(
            P_raw, space.degrees, normalization=normalization, strengths=strengths
        )

    G_all, R_all = _node_eigenbasis_operators(
        spectrum=spec, space=space, init=init, graph=graph, custom_init_fn=custom_init_fn
    )

    D = space.dim
    if naive_nondegenerate:
        mask = np.eye(D, dtype=float)
    else:
        mask = np.zeros((D, D), dtype=float)
        for cluster in spec.clusters:
            mask[np.ix_(cluster, cluster)] = 1.0

    N = space.num_nodes
    weighted_R = (R_all * mask[np.newaxis, :, :]).reshape(N, -1)
    G_flat_conj = G_all.conj().reshape(N, -1)
    P_raw = np.real(weighted_R @ G_flat_conj.T)
    _validate_raw_transition_matrix(P_raw, context=f"infinite_time_average({init})")
    P_raw = np.clip(P_raw, 0.0, None)
    return normalize_transition_matrix(
        P_raw, space.degrees, normalization=normalization, strengths=strengths
    )


# ---------------------------------------------------------------------------
# Classical random walk (CRW) baseline
# ---------------------------------------------------------------------------


def _unweighted_crw_weight_matrix(graph: CommunityGraph) -> np.ndarray:
    """Build symmetric unweighted CRW weight matrix respecting lazy self-loop ratios ``alpha_i``.

    Simple edges have unit weight ``1.0`` (``graph.adjacency`` excludes self-loops).
    When vertex ``i`` has a self-loop ``w_ii > 0`` with laziness ratio
    ``alpha_i = w_ii / sum_{j != i} w_ij``, its diagonal entry is set to
    ``alpha_i * k_i^{simple}`` so the stay probability is exactly ``alpha_i / (1 + alpha_i)``
    (matching the weighted lazy walk's ``alpha / (1 + alpha)`` diagonal instead of
    collapsing to ``1 / (k_i + 1)``).
    """
    A_simple = graph.adjacency  # zero diagonal
    k_simple = A_simple.sum(axis=1)
    diag_w = np.diag(graph.weights)
    off_s = graph.weights.sum(axis=1) - diag_w

    W_unw = A_simple.copy()
    for i in range(graph.num_nodes):
        if diag_w[i] > 0.0:
            if off_s[i] > 0.0 and k_simple[i] > 0.0:
                alpha_i = float(diag_w[i] / off_s[i])
                W_unw[i, i] = alpha_i * float(k_simple[i])
            else:
                # Pure self-loop vertex with no simple neighbors
                W_unw[i, i] = 1.0
    return W_unw


def classical_rw_transition_matrix(
    graph: CommunityGraph,
    use_edge_weights: bool = False,
) -> np.ndarray:
    """Build row-stochastic 1-step classical random walk transition matrix ``T[i, l] = P(i -> l)``."""
    W = graph.weights if use_edge_weights else _unweighted_crw_weight_matrix(graph)
    row_sums = W.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("Graph contains an isolated vertex with zero degree/strength.")
    return W / row_sums


def _resolve_crw_column_scale(
    graph: CommunityGraph,
    stationary_scale: np.ndarray,
    column_scale: ColumnScaleMode,
) -> np.ndarray:
    if column_scale == "auto":
        return stationary_scale
    if column_scale == "degree":
        return graph.degrees.astype(float)
    if column_scale == "strength":
        return graph.strengths
    raise ValueError(f"Unknown classical column_scale: {column_scale!r}")


def classical_rw_stationary(
    graph: CommunityGraph,
    normalization: NormalizationScheme = "target_degree",
    use_edge_weights: bool = False,
    column_scale: ColumnScaleMode = "auto",
) -> np.ndarray:
    """Exact stationary transition matrix ``P^CRW_inf(i -> l) = pi_l`` on a connected graph.

    For an unweighted connected simple graph, ``pi_l = k_l / D``, so under Mukai's
    ``"target_degree"`` normalization every entry equals ``1 / D`` (flat distribution).
    For lazy walks (``alpha > 0``), ``pi`` is the exact stationary distribution of
    ``classical_rw_transition_matrix(graph, use_edge_weights=use_edge_weights)``.

    Args:
        column_scale: Controls column scaling under ``target_degree``/``symmetric_degree``:
            ``"auto"`` (default) uses vertex strengths ``s_j`` when ``use_edge_weights=True``
            and unweighted effective degrees ``(1 + alpha_j) k_j^{simple}`` when False;
            ``"degree"`` forces unweighted ``d_j``; ``"strength"`` forces ``s_j``.
    """
    W_eff = graph.weights if use_edge_weights else _unweighted_crw_weight_matrix(graph)
    stat_scale = W_eff.sum(axis=1)
    if np.any(stat_scale <= 0.0):
        raise ValueError("Graph contains an isolated vertex with zero degree/strength.")
    pi = stat_scale / np.sum(stat_scale)
    P_raw = np.tile(pi[np.newaxis, :], (graph.num_nodes, 1))
    norm_scale = _resolve_crw_column_scale(graph, stat_scale, column_scale)
    return normalize_transition_matrix(
        P_raw,
        degrees=graph.degrees,
        normalization=normalization,
        strengths=norm_scale,
    )


def classical_rw_finite_average(
    graph: CommunityGraph,
    T: int,
    normalization: NormalizationScheme = "target_degree",
    include_t0: bool = False,
    use_edge_weights: bool = False,
    column_scale: ColumnScaleMode = "auto",
) -> np.ndarray:
    """Exact finite-time Cesaro average ``(1/T) sum_{t=1}^T T_crw^t`` for the classical random walk.

    Standardizes on ``include_t0=False`` (``t = 1..T``) so ``T=1`` is the genuine 1-step
    transition matrix ``T_crw`` rather than the identity matrix ``I``.
    """
    if T <= 0:
        raise ValueError(f"T must be >= 1, got {T}.")
    W_eff = graph.weights if use_edge_weights else _unweighted_crw_weight_matrix(graph)
    stat_scale = W_eff.sum(axis=1)
    if np.any(stat_scale <= 0.0):
        raise ValueError("Graph contains an isolated vertex with zero degree/strength.")
    T_mat = W_eff / stat_scale[:, np.newaxis]
    N = graph.num_nodes
    curr = np.eye(N, dtype=float) if include_t0 else T_mat.copy()
    acc = np.zeros((N, N), dtype=float)
    for step in range(T):
        acc += curr
        if step < T - 1:
            curr = curr @ T_mat
    P_raw = acc / float(T)
    norm_scale = _resolve_crw_column_scale(graph, stat_scale, column_scale)
    return normalize_transition_matrix(
        P_raw,
        degrees=graph.degrees,
        normalization=normalization,
        strengths=norm_scale,
    )

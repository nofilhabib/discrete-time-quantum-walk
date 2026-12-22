"""Deterministic DTQW time evolution, spectral infinite-time averaging, and classical RW baselines.

All quantum calculations use exact linear algebra (no Monte Carlo sampling).
Degenerate eigenspaces of the unitary operator U are handled explicitly via
complex Schur decomposition (guaranteed orthonormal eigenbasis for any normal
matrix) and circular eigenvalue clustering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from scipy.linalg import schur

from dtqw.graph import CommunityGraph
from dtqw.operators import HilbertSpace

DEFAULT_DEG_TOL: float = 1e-11

CoinInitScheme = Literal[
    "incoherent_ports",
    "weighted_mixed",
    "uniform_superposition",
    "weighted_superposition",
]
NormalizationScheme = Literal["target_degree", "none", "symmetric_degree", "row_stochastic"]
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


def spectral_decomposition_unitary(
    U: np.ndarray,
    deg_tol: float = DEFAULT_DEG_TOL,
) -> UnitarySpectrum:
    """Compute an orthonormal eigendecomposition of unitary ``U`` and cluster degeneracies.

    Uses ``scipy.linalg.schur(U, output='complex')``. Because any unitary matrix is
    normal, its complex Schur form ``T = Q^H U Q`` is diagonal, so ``Q`` is guaranteed
    unitary to machine precision even inside high-multiplicity degenerate eigenspaces
    (e.g., Grover walk eigenvalues at +/-1).

    Eigenvalues are grouped into degenerate eigenspaces if consecutive eigenvalues in
    circular phase order have chordal distance ``|lambda_a - lambda_b| < deg_tol``.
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

    dim = len(evals)
    clusters_list: list[list[int]] = [[0]]
    for idx in range(1, dim):
        if abs(evals[idx] - evals[idx - 1]) < deg_tol:
            clusters_list[-1].append(idx)
        else:
            clusters_list.append([idx])

    # Check wrap-around across the -pi / +pi branch cut (e.g., eigenvalue -1)
    if len(clusters_list) > 1 and abs(evals[-1] - evals[0]) < deg_tol:
        clusters_list[0] = clusters_list[-1] + clusters_list[0]
        clusters_list.pop()

    clusters = tuple(np.array(c, dtype=int) for c in clusters_list)
    return UnitarySpectrum(
        eigenvalues=evals,
        phases=phases,
        eigenvectors=Q,
        clusters=clusters,
        deg_tol=deg_tol,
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


def transition_matrix_at_step(
    U_pow: np.ndarray,
    space: HilbertSpace,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "none",
    graph: CommunityGraph | None = None,
    custom_init_fn: CustomInitFn | None = None,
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

    return normalize_transition_matrix(P_raw, space.degrees, normalization=normalization)


def finite_time_average_direct(
    U: np.ndarray,
    space: HilbertSpace,
    T: int,
    init: CoinInitScheme = "incoherent_ports",
    normalization: NormalizationScheme = "target_degree",
    include_t0: bool = True,
    graph: CommunityGraph | None = None,
    custom_init_fn: CustomInitFn | None = None,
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
    return normalize_transition_matrix(P_raw, space.degrees, normalization=normalization)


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
    P_raw = np.clip(P_raw, 0.0, None)
    return normalize_transition_matrix(P_raw, space.degrees, normalization=normalization)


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
) -> np.ndarray:
    """Compute exact infinite-time-averaged transition probability matrix ``P_bar(inf)``.

    Explicitly accounts for degenerate eigenspaces via orthogonal eigenprojectors:

        p_bar(i -> l) = sum_alpha Tr(P_l Pi_alpha rho_i Pi_alpha),

    where ``{Pi_alpha}`` are the orthogonal projectors onto the distinct eigenspaces
    of ``U`` (grouped within chordal distance ``deg_tol``).

    When ``U`` is non-degenerate (e.g., Fourier walk on the 21-node Mukai network),
    this reduces identically to Mukai & Hatano Eq. (15). When ``U`` has degeneracies
    (e.g., Grover walk with +/-1 multiplicities 20 and 18), proper projector summation
    is basis-independent and agrees with ``lim_{T->inf} P_bar(T)``, whereas setting
    ``naive_nondegenerate=True`` reproduces the diagonal-only Eq. (15) approximation
    for comparison.
    """
    spec = spectral_decomposition_unitary(U, deg_tol=deg_tol) if spectrum is None else spectrum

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
        P_raw = np.clip(P_raw, 0.0, None)
        return normalize_transition_matrix(P_raw, space.degrees, normalization=normalization)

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
    P_raw = np.clip(P_raw, 0.0, None)
    return normalize_transition_matrix(P_raw, space.degrees, normalization=normalization)


# ---------------------------------------------------------------------------
# Classical random walk (CRW) baseline
# ---------------------------------------------------------------------------


def classical_rw_transition_matrix(
    graph: CommunityGraph,
    use_edge_weights: bool = False,
) -> np.ndarray:
    """Build row-stochastic 1-step classical random walk transition matrix ``T[i, l] = P(i -> l)``."""
    W = graph.weights if use_edge_weights else graph.adjacency
    row_sums = W.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("Graph contains an isolated vertex with zero degree/strength.")
    return W / row_sums


def classical_rw_stationary(
    graph: CommunityGraph,
    normalization: NormalizationScheme = "target_degree",
    use_edge_weights: bool = False,
) -> np.ndarray:
    """Exact stationary transition matrix ``P^CRW_inf(i -> l) = pi_l`` on a connected graph.

    For an unweighted connected undirected graph, ``pi_l = k_l / D``, so under Mukai's
    ``"target_degree"`` normalization every entry equals ``1 / D`` (flat distribution).
    """
    scale = graph.strengths if use_edge_weights else graph.degrees.astype(float)
    pi = scale / np.sum(scale)
    P_raw = np.tile(pi[np.newaxis, :], (graph.num_nodes, 1))
    return normalize_transition_matrix(
        P_raw,
        degrees=graph.degrees,
        normalization=normalization,
        strengths=scale if use_edge_weights else None,
    )


def classical_rw_finite_average(
    graph: CommunityGraph,
    T: int,
    normalization: NormalizationScheme = "target_degree",
    include_t0: bool = True,
    use_edge_weights: bool = False,
) -> np.ndarray:
    """Exact finite-time average ``(1/T) sum_t T_crw^t`` for the classical random walk."""
    if T <= 0:
        raise ValueError(f"T must be >= 1, got {T}.")
    T_mat = classical_rw_transition_matrix(graph, use_edge_weights=use_edge_weights)
    N = graph.num_nodes
    curr = np.eye(N, dtype=float) if include_t0 else T_mat.copy()
    acc = np.zeros((N, N), dtype=float)
    for step in range(T):
        acc += curr
        if step < T - 1:
            curr = curr @ T_mat
    P_raw = acc / float(T)
    scale = graph.strengths if use_edge_weights else None
    return normalize_transition_matrix(
        P_raw,
        degrees=graph.degrees,
        normalization=normalization,
        strengths=scale,
    )

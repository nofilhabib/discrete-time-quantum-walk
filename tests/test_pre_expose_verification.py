"""Rigorous pre-expose verification tests for the N x N Szegedy formalism and stress tests."""

from __future__ import annotations

import numpy as np
import pytest

from dtqw.graph import (
    add_lazy_self_loops,
    build_mukai_three_community_graph,
    from_adjacency_matrix,
)
from dtqw.metrics import eigenvalue_degeneracy_summary
from dtqw.multiscale import build_multiscale_network
from dtqw.operators import build_evolution_operator, build_hilbert_space
from dtqw.szegedy import (
    build_explicit_dark_projectors,
    build_isometry_A_W,
    build_weighted_incidence_and_laplacians,
    compute_effective_resistances,
    szegedy_infinite_time_average,
    szegedy_spectral_decomposition,
)
from dtqw.walk import infinite_time_average, spectral_decomposition_unitary


def _antisymmetric_and_symmetric_edge_bases(graph, space):
    """Build D x M_simple orthonormal bases E_minus (antisymmetric) and E_plus (symmetric)."""
    simple_edges = [(u, v) for (u, v) in graph.edges if u < v]
    M = len(simple_edges)
    E_minus = np.zeros((space.dim, M), dtype=float)
    E_plus = np.zeros((space.dim, M), dtype=float)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for col, (u, v) in enumerate(simple_edges):
        idx_uv = space.arc_to_index[(u, v)]
        idx_vu = space.arc_to_index[(v, u)]
        E_minus[idx_uv, col] = inv_sqrt2
        E_minus[idx_vu, col] = -inv_sqrt2
        E_plus[idx_uv, col] = inv_sqrt2
        E_plus[idx_vu, col] = inv_sqrt2
    return E_minus, E_plus, simple_edges


def test_dark_subspace_dimensions_splitting_and_single_TW_projectors() -> None:
    """Verify exact dark dimensions, +1/-1 splitting, and single-T_W projector formulas vs Schur."""
    g, _ = build_multiscale_network((5, 15, 40), seed=0, weighted=True)
    N = g.num_nodes
    M = g.num_edges
    D = g.num_directed_edges
    assert D == 2 * M

    Pi_dark_p, Pi_dark_m, Pi_minus, Pi_plus, sp = build_explicit_dark_projectors(g)

    # 1. Exact dimensions: total dark = D - 2N + 1 = (M - N + 1) + (M - N)
    dim_p = int(round(float(np.trace(Pi_dark_p))))
    dim_m = int(round(float(np.trace(Pi_dark_m))))
    assert dim_p == M - N + 1
    assert dim_m == M - N
    assert dim_p + dim_m == D - 2 * N + 1

    # Verify idempotence & mutual orthogonality
    assert np.linalg.norm(Pi_dark_p @ Pi_dark_p - Pi_dark_p, ord="fro") < 1e-11
    assert np.linalg.norm(Pi_dark_m @ Pi_dark_m - Pi_dark_m, ord="fro") < 1e-11
    assert np.linalg.norm(Pi_dark_p @ Pi_dark_m, ord="fro") < 1e-11

    # 2. Verify against full D x D Schur eigenprojectors of U = S C^(w)
    U, _, _, _ = build_evolution_operator(g, coin="weighted_grover")
    spec_u = spectral_decomposition_unitary(U, deg_tol=1e-9)
    Q_u = spec_u.eigenvectors

    # Full +1 projector (adds Perron state |pi> -> dim M - N + 2) and -1 projector (dim M - N)
    plus_cols = np.concatenate([c for c in spec_u.clusters if abs(np.mean(spec_u.eigenvalues[c]) - 1.0) < 1e-8])
    minus_cols = np.concatenate([c for c in spec_u.clusters if abs(np.mean(spec_u.eigenvalues[c]) + 1.0) < 1e-8])
    assert len(plus_cols) == M - N + 2
    assert len(minus_cols) == M - N

    Pi_u_plus = np.real(Q_u[:, plus_cols] @ Q_u[:, plus_cols].conj().T)
    Pi_u_minus = np.real(Q_u[:, minus_cols] @ Q_u[:, minus_cols].conj().T)

    # Construct Perron state |pi> = A_W |u_+>
    A_W = build_isometry_A_W(g, sp)
    u_perron = np.sqrt(g.strengths / np.sum(g.strengths))
    pi_state = A_W @ u_perron
    Pi_perron = np.outer(pi_state, pi_state)

    assert np.linalg.norm((Pi_dark_p + Pi_perron) - Pi_u_plus, ord="fro") < 1e-11
    assert np.linalg.norm(Pi_dark_m - Pi_u_minus, ord="fro") < 1e-11

    # Verify ker(B) and ker(|B|) correspondence in antisymmetric / symmetric edge bases
    B, B_abs, _, _, _ = build_weighted_incidence_and_laplacians(g)
    E_minus, E_plus, _ = _antisymmetric_and_symmetric_edge_bases(g, sp)
    assert np.linalg.norm(B @ (E_minus.T @ Pi_dark_p @ E_minus), ord="fro") < 1e-11
    assert np.linalg.norm(B_abs @ (E_plus.T @ Pi_dark_m @ E_plus), ord="fro") < 1e-11


def test_effective_resistance_pseudoinverse_foster_and_signless_laplacian() -> None:
    """Verify (I-T_W)^+ != D_s^{1/2} L^+ D_s^{1/2}, yet 2 Pi_- A_W (I-T_W)^+ A_W^H Pi_- == B^T L^+ B."""
    g, _ = build_multiscale_network((5, 15, 40), seed=1, weighted=True)
    N = g.num_nodes
    M = g.num_edges
    spec = szegedy_spectral_decomposition(g.weights)
    B, B_abs, L, Q, simple_edges = build_weighted_incidence_and_laplacians(g)
    L_check, L_pinv, R_eff = compute_effective_resistances(g.weights)
    assert np.allclose(L, L_check, atol=1e-12)

    # 1. Confirm pseudoinverse discrepancy on non-regular graph
    sqrt_s = np.sqrt(g.strengths)
    scaled_L_pinv = (L_pinv * sqrt_s[:, np.newaxis]) * sqrt_s[np.newaxis, :]
    pinv_diff = float(np.linalg.norm(spec.H_plus - scaled_L_pinv, ord="fro"))
    assert pinv_diff > 1e-2, f"Expected nonzero pseudoinverse discrepancy, got {pinv_diff:.2e}"

    # 2. Yet in the antisymmetric edge space, 2 Pi_- A_W (I - T_W)^+ A_W^H Pi_- == B^T L^+ B
    Pi_dark_p, Pi_dark_m, Pi_minus, Pi_plus, sp = build_explicit_dark_projectors(g)
    E_minus, E_plus, _ = _antisymmetric_and_symmetric_edge_bases(g, sp)
    A_W = build_isometry_A_W(g, sp)

    active_minus_edge = E_minus.T @ (2.0 * Pi_minus @ A_W @ spec.H_plus @ A_W.T @ Pi_minus) @ E_minus
    proj_B = B.T @ L_pinv @ B
    assert np.linalg.norm(active_minus_edge - proj_B, ord="fro") < 1e-11

    # 3. Every undirected edge e = (i, j) satisfies (Pi_{dark,+})_{ee} = 1 - w_{ij} R_eff(i, j)
    Pi_dp_edge = E_minus.T @ Pi_dark_p @ E_minus
    diag_dp = np.diag(Pi_dp_edge)
    expected_diag = np.array([1.0 - float(g.weights[u, v]) * float(R_eff[u, v]) for (u, v) in simple_edges])
    assert np.max(np.abs(diag_dp - expected_diag)) < 1e-12
    # Foster's theorem: sum_e (1 - w_e R_eff(e)) = M - N + 1
    assert abs(float(np.sum(expected_diag)) - (M - N + 1)) < 1e-11

    # 4. -1-Dark sector uses signless Laplacian Q = |B||B|^T = D_s^{1/2}(I + T_W)D_s^{1/2}
    Q_from_TW = (np.eye(N) + spec.T_W) * sqrt_s[:, np.newaxis] * sqrt_s[np.newaxis, :]
    assert np.linalg.norm(Q - Q_from_TW, ord="fro") < 1e-12
    Q_pinv = np.linalg.pinv(Q, rcond=1e-12)
    active_plus_edge = E_plus.T @ (2.0 * Pi_plus @ A_W @ spec.H_minus @ A_W.T @ Pi_plus) @ E_plus
    proj_B_abs = B_abs.T @ Q_pinv @ B_abs
    assert np.linalg.norm(active_plus_edge - proj_B_abs, ord="fro") < 1e-11


def test_zero_bright_dark_cross_interference_at_plus_one() -> None:
    """Verify Pi_{dark,+} P_j |pi> = 0 to <= 1e-13 for every node j."""
    g, _ = build_multiscale_network((5, 15, 40), seed=2, weighted=True)
    Pi_dark_p, Pi_dark_m, _, _, sp = build_explicit_dark_projectors(g)
    A_W = build_isometry_A_W(g, sp)
    pi_state = A_W @ np.sqrt(g.strengths / np.sum(g.strengths))

    max_norm_p = 0.0
    max_norm_m = 0.0
    for j in range(g.num_nodes):
        pj_pi = np.zeros(sp.dim, dtype=float)
        sl = sp.node_slices[j]
        pj_pi[sl] = pi_state[sl]
        max_norm_p = max(max_norm_p, float(np.linalg.norm(Pi_dark_p @ pj_pi)))
        max_norm_m = max(max_norm_m, float(np.linalg.norm(Pi_dark_m @ pj_pi)))

    assert max_norm_p <= 1e-13
    assert max_norm_m <= 1e-13


@pytest.mark.parametrize("init", ["incoherent_ports", "weighted_mixed", "uniform_superposition", "weighted_superposition"])
def test_nxn_szegedy_bright_degeneracy_blocking_matches_schur(init: str) -> None:
    """Verify N x N solver with Bright degeneracy blocking matches D x D Schur to <= 1e-11."""
    # Construct a [5, 15, 40] graph where K_5 has 4 unbridged twin nodes -> guaranteed 3-fold Bright degeneracy at -1/4!
    g_base, _ = build_multiscale_network((5, 15, 40), seed=0, weighted=False)
    W_deg = g_base.weights.copy()
    # Keep bridges out of K_5 (0..4) only on node 0 so nodes 1..4 are exact twins in K_5
    W_deg[1:5, 5:] = 0.0
    W_deg[5:, 1:5] = 0.0
    W_deg[0, 5] = W_deg[5, 0] = 1.0
    W_deg[0, 20] = W_deg[20, 0] = 1.0
    g_k5_deg = from_adjacency_matrix(W_deg)
    spec_k5 = szegedy_spectral_decomposition(g_k5_deg.weights, deg_tol=1e-11)
    assert any(len(cl) >= 3 for cl in spec_k5.interior_clusters), "K_5 twin graph must have Bright degeneracies."

    # Mukai 21-node graph also has multiple degenerate Bright clusters (e.g., 3-fold degeneracy)
    g_mukai = build_mukai_three_community_graph()
    spec_mukai = szegedy_spectral_decomposition(g_mukai.weights, deg_tol=1e-11)
    assert any(len(cl) > 1 for cl in spec_mukai.interior_clusters), "Mukai graph must have Bright degeneracies."

    for g in (g_k5_deg, g_mukai, g_base):
        U, _, _, sp = build_evolution_operator(g, coin="weighted_grover")
        P_schur = infinite_time_average(U, sp, init=init, normalization="target_degree", graph=g)  # type: ignore[arg-type]
        P_nxn = szegedy_infinite_time_average(g, init=init, normalization="target_degree", deg_tol=1e-11)  # type: ignore[arg-type]
        assert np.linalg.norm(P_nxn - P_schur, ord="fro") <= 1e-11


def test_four_initializations_dark_activation_and_detailed_balance() -> None:
    """Verify Dark activation rules and detailed balance across all four initializations."""
    # 1. Weighted triangle w12 = w23 = 1, w13 = 100
    W_tri = np.array(
        [
            [0.0, 1.0, 100.0],
            [1.0, 0.0, 1.0],
            [100.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    g_tri = from_adjacency_matrix(W_tri)
    Pi_dp, Pi_dm, _, _, sp = build_explicit_dark_projectors(g_tri)
    A_W = build_isometry_A_W(g_tri, sp)

    # (a) Weighted pure |w_i>: zero Dark projection
    for i in range(3):
        w_i = A_W[:, i]
        assert np.linalg.norm(Pi_dp @ w_i) <= 1e-13
        assert np.linalg.norm(Pi_dm @ w_i) <= 1e-13
    comp_wp = szegedy_infinite_time_average(g_tri, init="weighted_superposition", normalization="none", return_components=True)
    assert np.max(comp_wp.P_raw_dark_plus) == 0.0
    assert np.max(comp_wp.P_raw_dark_minus) == 0.0

    # (b) Uniform pure |psi_i^unif>: vanishes at node 1 (weights [1, 1] uniform!), activates at nodes 0, 2 (weights [1, 100])
    comp_up = szegedy_infinite_time_average(g_tri, init="uniform_superposition", normalization="none", return_components=True)
    dark_row_sums = (comp_up.P_raw_dark_plus + comp_up.P_raw_dark_minus).sum(axis=1)
    assert dark_row_sums[1] <= 1e-14
    assert dark_row_sums[0] > 0.1
    assert dark_row_sums[2] > 0.1

    # (c) Maximal-mixed (Mukai-Hatano): topological Dark activation + exact unweighted-degree detailed balance
    comp_mm = szegedy_infinite_time_average(g_tri, init="incoherent_ports", normalization="none", return_components=True)
    assert float((comp_mm.P_raw_dark_plus + comp_mm.P_raw_dark_minus).sum()) > 0.5
    d = g_tri.degrees.astype(float)
    D_mat = d[:, np.newaxis] * comp_mm.P_raw_total
    assert np.max(np.abs(D_mat - D_mat.T)) <= 1e-12

    # (d) Weighted-mixed: s_i detailed balance FAILS; Perron ratio equals 10001 / 101
    comp_wm = szegedy_infinite_time_average(g_tri, init="weighted_mixed", normalization="none", return_components=True)
    s = g_tri.strengths
    perron = comp_wm.P_raw_perron
    ratio = (s[0] * perron[0, 1]) / (s[1] * perron[1, 0])
    assert abs(ratio - (10001.0 / 101.0)) <= 1e-11
    S_mat = s[:, np.newaxis] * comp_wm.P_raw_total
    assert np.max(np.abs(S_mat - S_mat.T)) > 1.0


def test_phase_grover_continuity_and_dark_invariance_around_pi() -> None:
    """Verify Pi_{dark,+} invariance, degeneracy lift, and continuity of P_bar(inf; theta) as theta -> pi."""
    g, _ = build_multiscale_network((5, 15, 40), seed=0, weighted=True)
    U_pi, _, _, sp = build_evolution_operator(g, coin="weighted_phase_grover", phase_theta=np.pi)
    P_pi = infinite_time_average(U_pi, sp, normalization="target_degree", graph=g)
    deg_pi = eigenvalue_degeneracy_summary(U_pi).num_distinct

    Pi_dp, _, _, _, _ = build_explicit_dark_projectors(g)

    diffs: list[float] = []
    for eps in (1e-1, 1e-2, 1e-3, 1e-4):
        theta = np.pi + eps
        U_th, _, _, _ = build_evolution_operator(g, coin="weighted_phase_grover", phase_theta=theta)
        # Pi_{dark,+} is an exact +1 eigenprojector of U(theta) for ALL theta
        assert np.linalg.norm(U_th @ Pi_dp - Pi_dp, ord="fro") < 1e-11
        deg_th = eigenvalue_degeneracy_summary(U_th).num_distinct
        assert deg_th > deg_pi
        P_th = infinite_time_average(U_th, sp, normalization="target_degree", graph=g)
        diffs.append(float(np.linalg.norm(P_th - P_pi, ord="fro")))

    # Continuity: ||P(pi + eps) - P(pi)||_F -> 0 smoothly as eps -> 0 (already tiny at eps=1e-4)
    assert diffs[-1] < 1e-3
    assert diffs[-1] <= diffs[0] + 1e-9


def test_self_loop_dark_plus_invariance_uniform_and_random() -> None:
    """Verify Pi_{dark,+} is strictly invariant under both strength-scaled and random self-loops, while dim(Pi_{dark,-}) grows by N."""
    g0, _ = build_multiscale_network((5, 15, 40), seed=0, weighted=True)
    N = g0.num_nodes
    Pi_dp0, Pi_dm0, _, _, sp0 = build_explicit_dark_projectors(g0)
    E_m0, _, _ = _antisymmetric_and_symmetric_edge_bases(g0, sp0)
    Pi_dp0_edge = E_m0.T @ Pi_dp0 @ E_m0
    dim_dm0 = int(round(float(np.trace(Pi_dm0))))

    # 1. Strength-scaled self-loops w_ii = alpha * s_i
    g_scaled = add_lazy_self_loops(g0, self_loop_alpha=0.5)
    Pi_dp1, Pi_dm1, _, _, sp1 = build_explicit_dark_projectors(g_scaled)
    E_m1, _, _ = _antisymmetric_and_symmetric_edge_bases(g_scaled, sp1)
    assert np.linalg.norm((E_m1.T @ Pi_dp1 @ E_m1) - Pi_dp0_edge, ord="fro") <= 1e-12
    assert int(round(float(np.trace(Pi_dm1)))) == dim_dm0 + N

    # 2. Arbitrary non-uniform random self-loops w_ii > 0
    rng = np.random.default_rng(77)
    W_rand = g0.weights.copy()
    np.fill_diagonal(W_rand, rng.uniform(0.05, 5.0, size=N))
    # Construct CommunityGraph directly preserving diagonal self-loops
    g_rand = add_lazy_self_loops(g0, self_loop_alpha=0.1)
    g_rand = type(g_rand)(
        num_nodes=g_rand.num_nodes,
        edges=g_rand.edges,
        communities=g_rand.communities,
        node_to_community=g_rand.node_to_community,
        hubs=g_rand.hubs,
        weights=W_rand,
        ports=g_rand.ports,
        port_ordering=g_rand.port_ordering,
        labels_1based=g_rand.labels_1based,
        community_colors=g_rand.community_colors,
        positions=g_rand.positions,
        node_names=g_rand.node_names,
        community_names=g_rand.community_names,
    )
    Pi_dp2, Pi_dm2, _, _, sp2 = build_explicit_dark_projectors(g_rand)
    E_m2, _, _ = _antisymmetric_and_symmetric_edge_bases(g_rand, sp2)
    assert np.linalg.norm((E_m2.T @ Pi_dp2 @ E_m2) - Pi_dp0_edge, ord="fro") <= 1e-12
    assert int(round(float(np.trace(Pi_dm2)))) == dim_dm0 + N


@pytest.mark.parametrize("w_bridge", [1e-3, 1.0, 1e3])
def test_single_bridge_cut_edge_has_zero_dark_plus_support(w_bridge: float) -> None:
    """On two cliques joined by a single bridge edge e, 1 - w_e R_eff(e) == 0 for all w_e."""
    # Two K_5 cliques (0..4 and 5..9) connected by single bridge (4, 5)
    W = np.zeros((10, 10), dtype=float)
    for base in (0, 5):
        for i in range(base, base + 5):
            for j in range(i + 1, base + 5):
                W[i, j] = W[j, i] = 1.0
    W[4, 5] = W[5, 4] = w_bridge
    g = from_adjacency_matrix(W)

    _, _, R_eff = compute_effective_resistances(W)
    leverage_complement = 1.0 - w_bridge * float(R_eff[4, 5])
    assert abs(leverage_complement) <= 1e-12

    Pi_dp, _, _, _, sp = build_explicit_dark_projectors(g)
    E_m, _, simple_edges = _antisymmetric_and_symmetric_edge_bases(g, sp)
    bridge_col = simple_edges.index((4, 5))
    Pi_dp_edge = E_m.T @ Pi_dp @ E_m
    assert abs(float(Pi_dp_edge[bridge_col, bridge_col])) <= 1e-11


def test_standalone_bruteforce_2M_vs_nxn_szegedy_all_graphs_and_inits() -> None:
    """Independent brute-force 2M x 2M U = S C verification (no dtqw operator/walk helpers reused).

    Verifies unitarity (U^H U = I), exact P_bar(inf) across all 4 initializations,
    (Pi_{dark,+})_{ee} = 1 - w_e R_eff(e), and ||Pi_dark |w_i>|| = 0 on:
      1. Path-3 (unweighted and weighted, bipartite)
      2. Weighted triangle (non-bipartite)
      3. Weighted mini-barbell (two triangles joined by a weak bridge)
      4. Random weighted non-bipartite graph (N=8)
    """
    from scipy.linalg import schur as _scipy_schur

    def _brute_force(W: np.ndarray, init: str) -> dict[str, object]:
        N = W.shape[0]
        arcs: list[tuple[int, int]] = []
        arc_idx: dict[tuple[int, int], int] = {}
        node_arcs: list[list[int]] = [[] for _ in range(N)]
        for i in range(N):
            for j in range(N):
                if W[i, j] > 0.0:
                    idx = len(arcs)
                    arcs.append((i, j))
                    arc_idx[(i, j)] = idx
                    node_arcs[i].append(idx)
        D = len(arcs)
        degrees = np.array([len(a) for a in node_arcs], dtype=int)
        strengths = W.sum(axis=1)

        # Build block-diagonal weighted Grover coin C = (+) (2|w_i><w_i| - I)
        C = np.zeros((D, D), dtype=np.complex128)
        for i in range(N):
            idxs = node_arcs[i]
            w_vec = np.array([W[i, arcs[a][1]] for a in idxs], dtype=float)
            amp = np.sqrt(w_vec / np.sum(w_vec))
            Ci = 2.0 * np.outer(amp, amp) - np.eye(len(idxs))
            for r_l, r_g in enumerate(idxs):
                for c_l, c_g in enumerate(idxs):
                    C[r_g, c_g] = Ci[r_l, c_l]

        # Build flip-flop shift S: S |i -> j> = |j -> i>
        S = np.zeros((D, D), dtype=np.complex128)
        for a, (i, j) in enumerate(arcs):
            S[arc_idx[(j, i)], a] = 1.0

        U = S @ C
        unitarity_err = float(np.max(np.abs(U.conj().T @ U - np.eye(D))))

        T_mat, Q = _scipy_schur(U, output="complex")
        assert float(np.linalg.norm(T_mat - np.diag(np.diag(T_mat)))) < 1e-11
        evals = np.diag(T_mat)

        # Group degenerate eigenvalues directly by chordal distance < 1e-10
        visited = [False] * D
        projectors: list[np.ndarray] = []
        cluster_evals: list[complex] = []
        for i in range(D):
            if visited[i]:
                continue
            cl = [i]
            visited[i] = True
            for j in range(i + 1, D):
                if not visited[j] and abs(evals[i] - evals[j]) < 1e-10:
                    cl.append(j)
                    visited[j] = True
            Qc = Q[:, cl]
            projectors.append(Qc @ Qc.conj().T)
            cluster_evals.append(complex(np.mean(evals[cl])))

        P_raw = np.zeros((N, N), dtype=float)
        for i in range(N):
            idxs_i = node_arcs[i]
            d_i = len(idxs_i)
            rho_i = np.zeros((D, D), dtype=np.complex128)
            if init == "incoherent_ports":
                for a in idxs_i:
                    rho_i[a, a] = 1.0 / d_i
            elif init == "weighted_mixed":
                for a in idxs_i:
                    rho_i[a, a] = W[i, arcs[a][1]] / strengths[i]
            elif init == "uniform_superposition":
                psi = np.zeros(D, dtype=np.complex128)
                for a in idxs_i:
                    psi[a] = 1.0 / np.sqrt(d_i)
                rho_i = np.outer(psi, psi.conj())
            elif init == "weighted_superposition":
                psi = np.zeros(D, dtype=np.complex128)
                for a in idxs_i:
                    psi[a] = np.sqrt(W[i, arcs[a][1]] / strengths[i])
                rho_i = np.outer(psi, psi.conj())
            else:
                raise ValueError(init)

            rho_inf = np.zeros((D, D), dtype=np.complex128)
            for Pi in projectors:
                rho_inf += Pi @ rho_i @ Pi
            diag_inf = np.real(np.diag(rho_inf))
            for j in range(N):
                P_raw[i, j] = float(np.sum(diag_inf[node_arcs[j]]))

        P_norm = P_raw / degrees[np.newaxis, :]

        # Independent Pi_{dark,+} = Pi_{U,+1} - |pi><pi| and Pi_{dark,-} = Pi_{U,-1} - Pi_{bright,-1}
        plus_proj = sum((Pi for ev, Pi in zip(cluster_evals, projectors) if abs(ev - 1.0) < 1e-7), np.zeros((D, D), dtype=np.complex128))
        minus_proj = sum((Pi for ev, Pi in zip(cluster_evals, projectors) if abs(ev + 1.0) < 1e-7), np.zeros((D, D), dtype=np.complex128))
        total_W = float(np.sum(W))
        pi_vec = np.array([np.sqrt(W[i, j] / total_W) for (i, j) in arcs], dtype=np.complex128)
        Pi_dp = np.real(plus_proj - np.outer(pi_vec, pi_vec.conj()))

        # Subtract bipartite Bright -1 mode if present
        T_W = (W / np.sqrt(strengths)[:, None]) / np.sqrt(strengths)[None, :]
        tw_ev, tw_q = np.linalg.eigh(T_W)
        Pi_bm = np.zeros((D, D), dtype=np.complex128)
        for k in range(N):
            if abs(tw_ev[k] + 1.0) < 1e-8:
                vk = np.array([np.sqrt(W[i, j] / strengths[i]) * tw_q[i, k] for (i, j) in arcs], dtype=np.complex128)
                Pi_bm += np.outer(vk, vk.conj())
        Pi_dm = np.real(minus_proj - Pi_bm)

        # Effective resistance check
        L = np.diag(strengths) - W
        Lp = np.linalg.pinv(L, rcond=1e-13)
        max_reff_err = 0.0
        for u in range(N):
            for v in range(u + 1, N):
                if W[u, v] > 0.0:
                    e_vec = np.zeros(D, dtype=float)
                    e_vec[arc_idx[(u, v)]] = 1.0 / np.sqrt(2.0)
                    e_vec[arc_idx[(v, u)]] = -1.0 / np.sqrt(2.0)
                    diag_ee = float(e_vec @ Pi_dp @ e_vec)
                    r_eff = float(Lp[u, u] + Lp[v, v] - 2.0 * Lp[u, v])
                    max_reff_err = max(max_reff_err, abs(diag_ee - (1.0 - W[u, v] * r_eff)))

        # Zero overlap of |w_i> with total Dark subspace
        Pi_dark = Pi_dp + Pi_dm
        max_wp_overlap = 0.0
        for i in range(N):
            psi_w = np.zeros(D, dtype=float)
            for a in node_arcs[i]:
                psi_w[a] = np.sqrt(W[i, arcs[a][1]] / strengths[i])
            max_wp_overlap = max(max_wp_overlap, float(np.linalg.norm(Pi_dark @ psi_w)))

        return {
            "P": P_norm,
            "unitarity_err": unitarity_err,
            "max_reff_err": max_reff_err,
            "max_wp_overlap": max_wp_overlap,
        }

    # Test graphs: Path-3 (unweighted & weighted), weighted triangle, mini-barbell, random N=8
    W_mb = np.zeros((6, 6), dtype=float)
    for u, v, w in [(0, 1, 1.0), (1, 2, 1.4), (0, 2, 0.9), (3, 4, 1.2), (4, 5, 0.8), (3, 5, 1.1), (2, 3, 0.12)]:
        W_mb[u, v] = W_mb[v, u] = w

    rng = np.random.default_rng(2026)
    W_r8 = np.zeros((8, 8), dtype=float)
    for i in range(8):
        j = (i + 1) % 8
        W_r8[i, j] = W_r8[j, i] = float(rng.uniform(0.3, 2.0))
    W_r8[0, 2] = W_r8[2, 0] = float(rng.uniform(0.3, 2.0))
    for i in range(8):
        for j in range(i + 2, 8):
            if W_r8[i, j] == 0.0 and rng.random() < 0.35:
                W_r8[i, j] = W_r8[j, i] = float(rng.uniform(0.1, 3.0))

    test_cases = [
        np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float),
        np.array([[0, 2.5, 0], [2.5, 0, 0.4], [0, 0.4, 0]], dtype=float),
        np.array([[0, 1.0, 7.5], [1.0, 0, 2.3], [7.5, 2.3, 0]], dtype=float),
        W_mb,
        W_r8,
    ]

    for W in test_cases:
        for init in ("incoherent_ports", "weighted_mixed", "uniform_superposition", "weighted_superposition"):
            bf = _brute_force(W, init=init)
            red = szegedy_infinite_time_average(W, init=init, normalization="target_degree")  # type: ignore[arg-type]
            assert bf["unitarity_err"] <= 1e-14
            assert bf["max_reff_err"] <= 1e-12
            assert bf["max_wp_overlap"] <= 1e-13
            assert float(np.max(np.abs(red - bf["P"]))) <= 1e-12

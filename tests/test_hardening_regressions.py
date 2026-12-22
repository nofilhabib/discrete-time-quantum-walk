"""Strict value-level regression tests locking in Steps 1-3 hardening fixes.

Designed so that injecting mutations into solver math, lazy self-loop terms,
effective resistance, geometric port ordering, eigenphase clustering, CRW
time-indexing, contrast computation, classical baselines, finance RMT/precision
pipelines, or SEC 13F cleaning/non-circularity causes immediate test failures.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import schur as scipy_schur

from dtqw.baselines import (
    cluster_regularized_spectral,
    deduplicated_lazy_rw_grid,
    evaluate_regularized_spectral,
    regularized_normalized_adjacency,
    squared_eigenvector_bright_kernel,
)
from dtqw.finance import (
    build_partial_corr_graph,
    build_stage1_denoised_graph,
    generate_factor_returns,
    marchenko_pastur_clip,
    remove_market_mode,
    sparsify_mst_topk,
)
from dtqw.graph import (
    CommunityGraph,
    add_lazy_self_loops,
    build_mukai_three_community_graph,
    from_adjacency_matrix,
    rewire_degree_preserving,
    with_port_ordering,
)
from dtqw.metrics import (
    affinity_from_transition,
    block_contrast_metrics,
    cluster_affinity_spectral,
    eigenvalue_degeneracy_summary,
    per_community_block_contrast,
    score_community_kernel,
)
from dtqw.operators import build_evolution_operator
from dtqw.sec13f import (
    EXTERNAL_GICS_BY_CUSIP,
    SEC_USER_AGENT_ENV_VAR,
    _resolve_sec_user_agent,
    align_13f_reporting_quarter,
    build_13f_stock_graphs,
    clean_13f_equity_universe,
    manager_idf_cosine,
    parse_13f_infotable_xml,
    run_13f_label_permutation_null_test,
)
from dtqw.szegedy import (
    compute_effective_resistances,
    szegedy_infinite_time_average,
    szegedy_spectral_decomposition,
)
from dtqw.walk import (
    classical_rw_finite_average,
    classical_rw_stationary,
    classical_rw_transition_matrix,
    cluster_eigenphases_circular,
    cluster_eigenphases_linear,
    infinite_time_average,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _two_triangles_with_bridge(eps: float) -> np.ndarray:
    W = np.zeros((6, 6), dtype=float)
    for u, v in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
        W[u, v] = W[v, u] = 1.0
    if eps > 0.0:
        W[2, 3] = W[3, 2] = eps
    return W


def _standalone_bruteforce_weighted_grover_with_loops(W: np.ndarray, init: str) -> np.ndarray:
    """Completely independent D x D (D = 2M + N_loops) brute-force P_raw(inf) solver."""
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

    C = np.zeros((D, D), dtype=np.complex128)
    for i in range(N):
        idxs = node_arcs[i]
        w_vec = np.array([W[i, arcs[a][1]] for a in idxs], dtype=float)
        amp = np.sqrt(w_vec / np.sum(w_vec))
        Ci = 2.0 * np.outer(amp, amp) - np.eye(len(idxs))
        for rl, rg in enumerate(idxs):
            for cl, cg in enumerate(idxs):
                C[rg, cg] = Ci[rl, cl]

    S = np.zeros((D, D), dtype=np.complex128)
    for a, (i, j) in enumerate(arcs):
        S[arc_idx[(j, i)], a] = 1.0

    U = S @ C
    assert float(np.max(np.abs(U.conj().T @ U - np.eye(D)))) < 1e-13

    T_mat, Q = scipy_schur(U, output="complex")
    assert float(np.linalg.norm(T_mat - np.diag(np.diag(T_mat)))) < 1e-11
    evals = np.diag(T_mat)

    visited = [False] * D
    projectors: list[np.ndarray] = []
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
    return P_raw


# ---------------------------------------------------------------------------
# 1. Solver & Math Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eps", [1e-8, 1e-10])
@pytest.mark.parametrize(
    "init",
    ["incoherent_ports", "weighted_mixed", "uniform_superposition", "weighted_superposition"],
)
def test_weak_bridge_szegedy_guard_and_schur_fallback(eps: float, init: str) -> None:
    """Two triangles + weak bridge (eps=1e-8, 1e-10) must trigger Schur fallback and stay exact."""
    W = _two_triangles_with_bridge(eps)
    g = from_adjacency_matrix(W)
    U, _, _, sp = build_evolution_operator(g, coin="weighted_grover")
    P_schur = infinite_time_average(U, sp, init=init, normalization="none", graph=g)  # type: ignore[arg-type]

    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        comp = szegedy_infinite_time_average(
            g, init=init, normalization="none", return_components=True  # type: ignore[arg-type]
        )

    assert comp.used_schur_fallback is True
    assert len(wrec) >= 1
    assert np.all(comp.P_raw_total >= 0.0)
    assert float(np.max(np.abs(comp.P_raw_total.sum(axis=1) - 1.0))) < 1e-12
    assert float(np.max(np.abs(comp.P_raw_total - P_schur))) < 1e-12

    # Disabling fallback must raise RuntimeError rather than returning garbage
    with pytest.raises(RuntimeError):
        szegedy_infinite_time_average(
            g, init=init, normalization="none", allow_schur_fallback=False  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("alpha", [0.15, 0.5, 1.5])
@pytest.mark.parametrize(
    "init",
    ["incoherent_ports", "weighted_mixed", "uniform_superposition", "weighted_superposition"],
)
def test_szegedy_lazy_self_loop_bruteforce_value_regression(alpha: float, init: str) -> None:
    """Exact N x N Szegedy with lazy self-loops must match independent brute-force 2M+N solver."""
    # Asymmetric-weight 5-node non-bipartite graph so every lazy Dark term is strictly non-zero
    W_base = np.array(
        [
            [0.0, 1.2, 0.9, 0.0, 0.0],
            [1.2, 0.0, 1.7, 0.35, 0.0],
            [0.9, 1.7, 0.0, 0.6, 0.2],
            [0.0, 0.35, 0.6, 0.0, 2.1],
            [0.0, 0.0, 0.2, 2.1, 0.0],
        ],
        dtype=float,
    )
    g_base = from_adjacency_matrix(W_base)
    g_lazy = add_lazy_self_loops(g_base, self_loop_alpha=alpha)

    P_bf = _standalone_bruteforce_weighted_grover_with_loops(g_lazy.weights, init=init)
    comp = szegedy_infinite_time_average(
        g_lazy, init=init, normalization="none", return_components=True  # type: ignore[arg-type]
    )
    assert comp.used_schur_fallback is False
    assert float(np.max(np.abs(comp.P_raw_total.sum(axis=1) - 1.0))) < 1e-12
    assert float(np.max(np.abs(comp.P_raw_total - P_bf))) < 1e-11
    # Confirm non-zero Dark- contribution for Dark-active inits (sensitive to self-loop diag terms)
    if init != "weighted_superposition":
        assert float(np.sum(np.diag(comp.P_raw_dark_minus))) > 0.05


def test_disconnected_effective_resistance_is_inf_across_components() -> None:
    """Disconnected components must have R_eff == inf across components and 1/R_eff == 0."""
    # Two triangles (0-2 and 3-5) plus an isolated vertex (6)
    W = np.zeros((7, 7), dtype=float)
    for u, v in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
        W[u, v] = W[v, u] = 1.0

    L, L_pinv, R_eff = compute_effective_resistances(W)

    # Moore-Penrose identities on L
    assert float(np.linalg.norm(L @ L_pinv @ L - L, ord="fro")) < 1e-12
    assert float(np.linalg.norm(L_pinv @ L @ L_pinv - L_pinv, ord="fro")) < 1e-12

    # Diagonal == 0, intra-triangle == exact 2/3
    assert np.all(np.diag(R_eff) == 0.0)
    for u, v in [(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)]:
        assert np.isclose(R_eff[u, v], 2.0 / 3.0, atol=1e-13)

    # Cross-component & isolated node pairs == np.inf
    for i in range(3):
        for j in range(3, 7):
            assert np.isinf(R_eff[i, j]) and np.isinf(R_eff[j, i])
    for i in range(6):
        assert np.isinf(R_eff[i, 6]) and np.isinf(R_eff[6, i])

    # 1 / R_eff kernel has exact 0.0 across components
    with np.errstate(divide="ignore"):
        inv_R = np.where(np.eye(7, dtype=bool), 0.0, 1.0 / R_eff)
    assert np.all(inv_R[:3, 3:] == 0.0)
    assert np.all(inv_R[3:, :3] == 0.0)
    assert np.all(inv_R[:, 6] == 0.0)


def test_geometric_ccw_port_ordering_branch_cut_stability() -> None:
    """±1e-15 y-perturbations on horizontal edges must never flip geometric CCW port ordering."""
    g_ref = build_mukai_three_community_graph(port_ordering="geometric")
    U_ref, _, _, sp_ref = build_evolution_operator(g_ref, coin="fourier")
    P_ref = infinite_time_average(U_ref, sp_ref, normalization="target_degree")
    m_ref = block_contrast_metrics(P_ref, g_ref)

    # Value-level lock on canonical CCW contrast (not the old branch-cut-corrupted 3.40 / 3.19)
    assert np.isclose(m_ref.contrast_ratio, 2.7775, atol=1e-3)
    assert np.isclose(m_ref.offdiag_contrast_ratio, 2.6173, atol=1e-3)

    assert g_ref.positions is not None
    rng = np.random.default_rng(12345)
    for _ in range(5):
        pert_pos = {
            k: (x, y + float(rng.uniform(-1e-15, 1e-15)))
            for k, (x, y) in g_ref.positions.items()
        }
        g_base_pert = CommunityGraph(
            num_nodes=g_ref.num_nodes,
            edges=g_ref.edges,
            communities=g_ref.communities,
            node_to_community=g_ref.node_to_community.copy(),
            hubs=g_ref.hubs,
            weights=g_ref.weights.copy(),
            ports=g_ref.ports,
            port_ordering=g_ref.port_ordering,
            labels_1based=g_ref.labels_1based,
            community_colors=dict(g_ref.community_colors),
            positions=pert_pos,
        )
        g_pert = with_port_ordering(g_base_pert, port_ordering="geometric")
        assert g_pert.ports == g_ref.ports


def test_eigenphase_degeneracy_clustering_prevents_single_linkage_chaining() -> None:
    """Closely spaced non-degenerate phases must not chain beyond cluster diameter deg_tol."""
    deg_tol = 1e-11
    # 10 phases spaced by 0.6 * deg_tol: single-linkage would collapse all 10 into 1 cluster!
    phases_lin = np.arange(10, dtype=float) * (0.6 * deg_tol)
    clusters_lin, min_gap_lin = cluster_eigenphases_linear(phases_lin, deg_tol=deg_tol)
    assert len(clusters_lin) > 1
    for cl in clusters_lin:
        assert float(np.max(phases_lin[cl]) - np.min(phases_lin[cl])) < deg_tol
    assert np.isfinite(min_gap_lin) and min_gap_lin > 0.0

    # Circular clustering across ±pi branch cut with a chain straddling -pi/+pi
    phases_wrap = np.sort(
        np.concatenate(
            [
                [-np.pi + k * 0.6 * deg_tol for k in range(5)],
                [0.0],
                [np.pi - k * 0.6 * deg_tol for k in range(1, 5)],
            ]
        )
    )
    clusters_circ, _ = cluster_eigenphases_circular(phases_wrap, deg_tol=deg_tol)
    # 9 phases spanning ~4.8 * deg_tol around ±pi + 1 phase at 0 -> must split, never 1 mega-cluster
    assert len(clusters_circ) >= 3

    # Metrics ±1 detection must use deg_tol (not 1e-7), so e^{±i 1e-8} is NOT collapsed into +1
    U_near = np.diag([1.0 + 0.0j, np.exp(1j * 1e-8), np.exp(-1j * 1e-8), -1.0 + 0.0j])
    deg = eigenvalue_degeneracy_summary(U_near, deg_tol=1e-11)
    assert deg.num_distinct == 4
    assert deg.multiplicity_plus_one == 1
    assert deg.multiplicity_minus_one == 1


def test_community_graph_validation_and_determinism() -> None:
    """Reject duplicate ports, negative/asymmetric weights, unseeded random ordering, weighted rewiring."""
    W_ok = np.array([[0.0, 1.0], [1.0, 0.0]])
    # Duplicate ports rejected
    with pytest.raises(ValueError, match="Duplicate port"):
        CommunityGraph(
            num_nodes=2,
            edges=((0, 1),),
            communities={0: (0, 1)},
            node_to_community=np.array([0, 0]),
            hubs=(),
            weights=W_ok,
            ports=((1, 1), (0,)),
        )
    # Negative weights rejected in CommunityGraph, from_adjacency_matrix, and szegedy
    W_neg = np.array([[0.0, -0.5], [-0.5, 0.0]])
    with pytest.raises(ValueError, match="non-negative"):
        from_adjacency_matrix(W_neg)
    with pytest.raises(ValueError, match="non-negative"):
        szegedy_spectral_decomposition(W_neg)
    # Asymmetric weights rejected in szegedy
    with pytest.raises(ValueError, match="symmetric"):
        szegedy_spectral_decomposition(np.array([[0.0, 1.0], [2.0, 0.0]]))

    # Random port ordering without explicit integer seed rejected
    g_mukai = build_mukai_three_community_graph()
    with pytest.raises(ValueError, match="seed"):
        with_port_ordering(g_mukai, port_ordering="random")

    # Rewiring rejects weighted and self-loop graphs
    g_w = build_mukai_three_community_graph(edge_weights={(1, 2): 2.5})
    with pytest.raises(ValueError, match="unweighted"):
        rewire_degree_preserving(g_w, seed=42)
    with pytest.raises(ValueError, match="self-loops"):
        rewire_degree_preserving(add_lazy_self_loops(g_mukai, 0.5), seed=42)

    # Positive diagonal self-loops warn when dropped and are preserved with keep_self_loops=True
    W_loop = np.array([[0.4, 1.0], [1.0, 0.4]])
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        g_dropped = from_adjacency_matrix(W_loop)
    assert len(wrec) == 1
    assert np.all(np.diag(g_dropped.weights) == 0.0)
    g_kept = from_adjacency_matrix(W_loop, keep_self_loops=True)
    assert np.allclose(np.diag(g_kept.weights), 0.4)


# ---------------------------------------------------------------------------
# 2. CRW, Metrics & Baseline Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.1, 0.5, 2.0])
def test_unweighted_lazy_crw_diagonal_respects_alpha(alpha: float) -> None:
    """Unweighted lazy CRW diagonal must equal alpha / (1 + alpha), not constant 1/(k_i+1)."""
    g = build_mukai_three_community_graph()
    g_lazy = add_lazy_self_loops(g, self_loop_alpha=alpha)

    T_unw = classical_rw_transition_matrix(g_lazy, use_edge_weights=False)
    expected_diag = alpha / (1.0 + alpha)
    assert np.allclose(np.diag(T_unw), expected_diag, atol=1e-14)
    assert np.allclose(T_unw.sum(axis=1), 1.0, atol=1e-14)
    # Explicitly rule out the old buggy constant 1 / (k_i + 1) (mean ~0.195 on Mukai)
    assert abs(float(np.mean(np.diag(T_unw))) - 0.195) > 0.05 or alpha == pytest.approx(0.242, abs=0.02)

    # Stationary distribution matches exact limit of finite average
    P_stat = classical_rw_stationary(g_lazy, normalization="target_degree", use_edge_weights=False)
    P_fin = classical_rw_finite_average(g_lazy, T=4000, normalization="target_degree", use_edge_weights=False)
    assert float(np.max(np.abs(P_fin - P_stat))) < 1e-3


def test_crw_include_t0_false_default_and_t1_t3_distinction() -> None:
    """Default include_t0=False (t=1..T) must match exact (T+..+T^k)/k and differ from include_t0=True."""
    g = build_mukai_three_community_graph()
    T1 = classical_rw_transition_matrix(g, use_edge_weights=False)

    # T = 1: default must be exact T1 (not identity I)
    P_t1_default = classical_rw_finite_average(g, T=1, normalization="none", use_edge_weights=False)
    P_t1_with_t0 = classical_rw_finite_average(
        g, T=1, normalization="none", include_t0=True, use_edge_weights=False
    )
    assert np.allclose(P_t1_default, T1, atol=1e-14)
    assert np.allclose(P_t1_with_t0, np.eye(g.num_nodes), atol=1e-14)
    assert float(np.linalg.norm(P_t1_default - P_t1_with_t0, ord="fro")) > 4.0

    # T = 3: exact hand-calculated comparison
    expected_t3_no_t0 = (T1 + T1 @ T1 + T1 @ T1 @ T1) / 3.0
    expected_t3_with_t0 = (np.eye(g.num_nodes) + T1 + T1 @ T1) / 3.0
    P_t3_default = classical_rw_finite_average(g, T=3, normalization="none", use_edge_weights=False)
    P_t3_with_t0 = classical_rw_finite_average(
        g, T=3, normalization="none", include_t0=True, use_edge_weights=False
    )
    assert np.allclose(P_t3_default, expected_t3_no_t0, atol=1e-14)
    assert np.allclose(P_t3_with_t0, expected_t3_with_t0, atol=1e-14)
    assert float(np.linalg.norm(P_t3_default - P_t3_with_t0, ord="fro")) > 1.0


def test_hand_calculated_contrast_and_asymmetric_affinity_consistency() -> None:
    """Verify exact contrast values on a hand-calculated 4-node asymmetric matrix & weakest-sector fix."""
    # 4 nodes, 2 equal-sized communities: {0, 1} and {2, 3}
    W_dummy = np.ones((4, 4), dtype=float) - np.eye(4)
    g = from_adjacency_matrix(W_dummy, communities={0: [0, 1], 1: [2, 3]})

    # Asymmetric matrix P whose symmetrized zero-diag A has:
    #   A[0,1]=3.0 (comm 0), A[2,3]=4.0 (comm 1), all inter A[i,j]=1.0
    #   diag(P) = [10, 6, 8, 4] -> mean = 7.0
    P = np.array(
        [
            [10.0, 4.0, 2.0, 0.0],
            [2.0, 6.0, 0.0, 2.0],
            [0.0, 2.0, 8.0, 6.0],
            [2.0, 0.0, 2.0, 4.0],
        ],
        dtype=float,
    )
    A = affinity_from_transition(P)

    cm_P = block_contrast_metrics(P, g)
    cm_A = block_contrast_metrics(A, g)
    assert np.isclose(cm_P.intra_offdiag_mean, 3.5, atol=1e-14)
    assert np.isclose(cm_P.inter_mean, 1.0, atol=1e-14)
    assert np.isclose(cm_P.offdiag_contrast_ratio, 3.5, atol=1e-14)
    assert np.isclose(cm_P.offdiag_contrast_ratio, cm_A.offdiag_contrast_ratio, atol=1e-14)
    assert np.isclose(cm_P.diagonal_mean, 7.0, atol=1e-14)
    assert np.isclose(cm_P.self_localization_ratio, 2.0, atol=1e-14)

    pc_P = per_community_block_contrast(P, g)
    pc_A = per_community_block_contrast(A, g)
    assert np.isclose(pc_P[0], 3.0, atol=1e-14)
    assert np.isclose(pc_P[1], 4.0, atol=1e-14)
    assert np.isclose(pc_P[0], pc_A[0], atol=1e-14) and np.isclose(pc_P[1], pc_A[1], atol=1e-14)

    # Swap so community 1 is weaker (contrast 2.0 vs comm 0 contrast 5.0) -> weakest MUST be cid=1!
    P_swap = np.array(
        [
            [0.0, 5.0, 1.0, 1.0],
            [5.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 2.0],
            [1.0, 1.0, 2.0, 0.0],
        ],
        dtype=float,
    )
    sc = score_community_kernel(P_swap, g, include_louvain=False)
    assert sc["weakest_contrast_community_id"] == 1
    assert np.isclose(float(sc["weakest_contrast"]), 2.0, atol=1e-14)  # type: ignore[arg-type]
    assert sc["smallest_community_id"] == 1
    assert np.isclose(float(sc["smallest_contrast"]), 2.0, atol=1e-14)  # type: ignore[arg-type]


def test_weighted_threshold_q_guard_singleton_and_allzero_row() -> None:
    """Verify q=1/D guard on weighted graphs, singleton NaN warning, and all-zero affinity row safety."""
    W_w = np.array(
        [
            [0.0, 3.0, 3.0, 0.2],
            [3.0, 0.0, 3.0, 0.0],
            [3.0, 3.0, 0.0, 0.2],
            [0.2, 0.0, 0.2, 0.0],
        ],
        dtype=float,
    )
    g_w = from_adjacency_matrix(W_w, communities={0: [0, 1, 2], 1: [3]})

    # Weighted graph under degree scale must warn about q=1/D
    with warnings.catch_warnings(record=True) as wq:
        warnings.simplefilter("always")
        cm_deg = block_contrast_metrics(W_w, g_w, column_scale="degree")
    assert cm_deg.threshold_q_is_exact_flat_baseline is False
    assert cm_deg.num_singleton_communities == 1
    assert len(wq) >= 1

    # Under strength scale, q == 1 / sum(s_i) with no warning
    with warnings.catch_warnings(record=True) as wq_str:
        warnings.simplefilter("always")
        cm_str = block_contrast_metrics(W_w, g_w, column_scale="strength")
    assert cm_str.threshold_q_is_exact_flat_baseline is True
    assert np.isclose(cm_str.threshold_q, 1.0 / float(np.sum(g_w.strengths)), atol=1e-14)
    assert len(wq_str) == 0

    # Singleton community emits warning and returns NaN (never silent 0.0)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        pc = per_community_block_contrast(W_w, g_w)
    assert np.isnan(pc[1]) and np.isfinite(pc[0]) and len(ws) >= 1

    # All-zero affinity row must not crash SpectralClustering or score_community_kernel
    A_zero_row = np.array(
        [
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    labels = cluster_affinity_spectral(A_zero_row, num_clusters=2, seed=42)
    assert labels.shape == (4,)


def test_regularized_spectral_squared_eigenvector_baselines_and_determinism() -> None:
    """Value-level checks for Regularized Spectral, Squared-Eigenvector Bright, dedup grid, and determinism."""
    # Clean weighted non-degenerate 2-clique block graph (two K_6 cliques joined by weak bridge 0.05)
    rng = np.random.default_rng(123)
    W = np.zeros((12, 12), dtype=float)
    for base in (0, 6):
        for i in range(base, base + 6):
            for j in range(i + 1, base + 6):
                W[i, j] = W[j, i] = float(rng.uniform(0.8, 1.2))
    W[5, 6] = W[6, 5] = 0.05
    g = from_adjacency_matrix(W, communities={0: list(range(6)), 1: list(range(6, 12))})

    # 1. Regularized normalized adjacency exact formula check
    L_tau, tau_val = regularized_normalized_adjacency(g, tau_multiplier=1.0)
    s = W.sum(axis=1)
    assert np.isclose(tau_val, float(np.mean(s)), atol=1e-14)
    d_tau_inv_sqrt = 1.0 / np.sqrt(s + tau_val)
    L_tau_expected = (W * d_tau_inv_sqrt[:, None]) * d_tau_inv_sqrt[None, :]
    assert np.allclose(L_tau, L_tau_expected, atol=1e-14)
    assert np.all(np.diag(L_tau) == 0.0)

    y_rs1 = cluster_regularized_spectral(g, num_clusters=2, seed=7)
    y_rs2 = cluster_regularized_spectral(g, num_clusters=2, seed=7)
    assert np.array_equal(y_rs1, y_rs2)  # exact seed determinism
    sc_rs = evaluate_regularized_spectral(g, n_cluster_seeds=3)
    assert np.isclose(float(sc_rs["ari_spectral"]), 1.0, atol=1e-12)  # type: ignore[arg-type]

    # 2. Squared-eigenvector Bright kernel exact formula check (non-degenerate spectrum)
    K_sq_full = squared_eigenvector_bright_kernel(g, zero_diagonal=False)
    K_sq_zero = squared_eigenvector_bright_kernel(g, zero_diagonal=True)
    T_W = (W / np.sqrt(s)[:, None]) / np.sqrt(s)[None, :]
    T_W = 0.5 * (T_W + T_W.T)
    _, U_tw = np.linalg.eigh(T_W)
    K_expected = (U_tw ** 2) @ (U_tw ** 2).T
    assert np.allclose(K_sq_full.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(K_sq_zero, affinity_from_transition(K_expected), atol=1e-12)
    sc_sq = score_community_kernel(K_sq_zero, g, n_cluster_seeds=3)
    assert np.isclose(float(sc_sq["ari_spectral"]), 1.0, atol=1e-12)  # type: ignore[arg-type]

    # Also verify block_degenerate=True is permutation/basis-invariant on an unweighted degenerate 2-clique graph
    W_unw = (W > 0.0).astype(float)
    W_unw[5, 6] = W_unw[6, 5] = 0.05
    perm = np.array([3, 1, 5, 0, 4, 2, 9, 6, 11, 7, 10, 8])
    K_deg = squared_eigenvector_bright_kernel(W_unw, block_degenerate=True, zero_diagonal=True)
    K_deg_perm = squared_eigenvector_bright_kernel(
        W_unw[np.ix_(perm, perm)], block_degenerate=True, zero_diagonal=True
    )
    assert np.allclose(K_deg_perm, K_deg[np.ix_(perm, perm)], atol=1e-13)

    # 3. Deduplicated Lazy RW grid: 84 -> 73
    cfgs, meta = deduplicated_lazy_rw_grid([1, 2, 3, 5, 10, 15, 30], [0.0, 0.1, 0.3, 0.5, 0.7, 0.9])
    assert meta["total_cartesian"] == 84
    assert meta["num_distinct"] == 73
    assert len(cfgs) == 73


# ---------------------------------------------------------------------------
# 3. Finance & SEC 13F Pipeline Value-Level Regression Tests
# ---------------------------------------------------------------------------


def test_finance_rmt_market_removal_and_mst_fallback_value_level() -> None:
    """Verify MP clipping, market removal, and MST dynamic fallback have measurable value-level effects."""
    # 1. remove_market_mode must strip dominant common factor
    returns_mkt, _, _, _ = generate_factor_returns(
        num_assets=20, num_sectors=4, obs_ratio=15.0, beta_m=2.0, beta_s=0.0, sigma_eps=0.5, seed=9
    )
    raw_corr = np.corrcoef(returns_mkt, rowvar=False)
    off = ~np.eye(20, dtype=bool)
    assert float(np.mean(raw_corr[off])) > 0.85

    for mode in ("residualize", "top_eigenmode"):
        c_res = remove_market_mode(returns_mkt, mode=mode)  # type: ignore[arg-type]
        assert abs(float(np.mean(c_res[off]))) < 0.08, f"remove_market_mode({mode}) failed to strip market mode"

    # 2. marchenko_pastur_clip must compress bulk noise eigenvalues (no-op fails immediately!)
    rng = np.random.default_rng(101)
    # 30 assets, T=120 -> q=0.25, lambda+=(1+0.5)^2=2.25; embed 2 strong spikes + noise
    Z = rng.standard_normal((120, 30))
    f1 = rng.standard_normal((120, 1))
    f2 = rng.standard_normal((120, 1))
    Z[:, :10] += 1.5 * f1
    Z[:, 10:20] += 1.5 * f2
    C_noisy = np.corrcoef(Z, rowvar=False)
    ev_raw = np.linalg.eigvalsh(C_noisy)

    C_clip_u, info_u = marchenko_pastur_clip(C_noisy, num_obs=120, fit_sigma2="unit")
    ev_clip_u = np.linalg.eigvalsh(C_clip_u)
    assert np.isclose(info_u["sigma2"], 1.0)
    assert int(info_u["num_signal_modes"]) == 2
    # Bulk eigenvalue spread must drop sharply & smallest bulk eigenvalue must lift cleanly
    assert float(np.std(ev_clip_u[:-2])) < 0.60 * float(np.std(ev_raw[:-2]))
    assert float(np.min(ev_clip_u)) > 3.0 * float(np.min(ev_raw))
    assert float(np.linalg.norm(C_clip_u - C_noisy, ord="fro")) > 1.0

    # Laloux fitting must produce sigma2 < 1.0 when strong signal modes exist
    _, info_l = marchenko_pastur_clip(C_noisy, num_obs=120, fit_sigma2="laloux")
    assert info_l["sigma2"] < 0.85
    assert info_l["lambda_plus"] < info_u["lambda_plus"]

    # 3. sparsify_mst_topk dynamic fallback weight (0.05 * min_pos, not hardcoded 1e-6)
    W_disc = _two_triangles_with_bridge(0.0) * 0.4
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        W_sp = sparsify_mst_topk(W_disc, top_k=2)
    assert len(wrec) == 1
    assert np.isclose(float(W_sp[W_sp > 0.0].min()), 0.05 * 0.4, atol=1e-13)


def test_stage2_partial_corr_negative_handling_clip_zero_vs_abs() -> None:
    """Negative cross-sector partial correlations must be clipped under clip_zero and kept under abs."""
    rng = np.random.default_rng(77)
    T = 400
    f_a = rng.standard_normal((T, 1))
    # Anti-correlated second sector factor -> strong negative cross-sector partial correlations
    f_b = -0.85 * f_a + 0.52 * rng.standard_normal((T, 1))
    f_c = rng.standard_normal((T, 1))
    X = np.hstack(
        [
            1.2 * f_a + 0.4 * rng.standard_normal((T, 6)),
            1.2 * f_b + 0.4 * rng.standard_normal((T, 6)),
            1.2 * f_c + 0.4 * rng.standard_normal((T, 6)),
        ]
    )
    comms = {0: list(range(6)), 1: list(range(6, 12)), 2: list(range(12, 18))}

    g_clip, d_clip = build_partial_corr_graph(X, communities=comms, top_k=5, negative_handling="clip_zero")
    g_abs, d_abs = build_partial_corr_graph(X, communities=comms, top_k=5, negative_handling="abs")

    assert d_clip["negative_handling"] == "clip_zero"
    assert d_abs["negative_handling"] == "abs"
    assert d_clip["num_neg_pcorr_cross"] > 10
    assert d_clip["num_neg_selected_edges_cross"] == 0
    assert d_abs["num_neg_selected_edges_cross"] > 0
    assert float(np.max(np.abs(g_clip.weights - g_abs.weights))) > 0.05


def test_sec13f_hardening_pipeline_regressions() -> None:
    """Verify quarter alignment, SH-only & Baupost units, ETF/dual-class cleaning, manager-IDF, and external GICS."""
    # 1. SEC User-Agent env var required when unset
    old_ua = os.environ.pop(SEC_USER_AGENT_ENV_VAR, None)
    try:
        with pytest.raises(ValueError, match=SEC_USER_AGENT_ENV_VAR):
            _resolve_sec_user_agent(None)
    finally:
        if old_ua is not None:
            os.environ[SEC_USER_AGENT_ENV_VAR] = old_ua

    # 2. XML SH-only filter (drops PRN debt) & schema + implied-price Baupost unit fix
    xml_prn_and_usd = b"""<informationTable>
      <infoTable><nameOfIssuer>APPLE INC</nameOfIssuer><cusip>037833100</cusip><value>250000</value>
        <shrsOrPrnAmt><sshPrnamt>1000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt></infoTable>
      <infoTable><nameOfIssuer>APPLE CONV NOTE</nameOfIssuer><cusip>037833AA0</cusip><value>500000</value>
        <shrsOrPrnAmt><sshPrnamt>500000</sshPrnamt><sshPrnamtType>PRN</sshPrnamtType></shrsOrPrnAmt></infoTable>
    </informationTable>"""
    df_usd = parse_13f_infotable_xml(xml_prn_and_usd, report_date="2026-09-30")
    assert len(df_usd) == 1
    assert df_usd.iloc[0]["cusip"] == "037833100"
    assert np.isclose(df_usd.iloc[0]["value_usd_k"], 250.0)

    # Legacy $1,000s in post-2023 filing (Baupost pattern: raw_value / shares < 1.0)
    xml_baupost = b"""<informationTable>
      <infoTable><nameOfIssuer>AMAZON COM INC</nameOfIssuer><cusip>023135106</cusip><value>932781</value>
        <shrsOrPrnAmt><sshPrnamt>5000000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt></infoTable>
    </informationTable>"""
    df_bau = parse_13f_infotable_xml(xml_baupost, report_date="2026-09-30")
    assert len(df_bau) == 1 and np.isclose(df_bau.iloc[0]["value_usd_k"], 932781.0)

    # 3. Single-quarter alignment & equity cleaning (debt CUSIP, ETFs, REIT preserved, dual classes merged)
    rows = [
        # Stale filer on 2025-12-31 (must be dropped)
        {"cik": "1", "manager_name": "StaleFund", "archetype": "Passive_Giants", "report_date": "2025-12-31",
         "cusip": "037833100", "issuer_name": "APPLE INC", "value_usd_k": 100.0, "portfolio_weight": 1.0},
        # Aligned filers on 2026-09-30
        {"cik": "2", "manager_name": "FundA", "archetype": "Passive_Giants", "report_date": "2026-09-30",
         "cusip": "02079K305", "issuer_name": "ALPHABET INC", "value_usd_k": 60.0, "portfolio_weight": 0.30},
        {"cik": "2", "manager_name": "FundA", "archetype": "Passive_Giants", "report_date": "2026-09-30",
         "cusip": "02079K107", "issuer_name": "ALPHABET INC", "value_usd_k": 40.0, "portfolio_weight": 0.20},
        {"cik": "2", "manager_name": "FundA", "archetype": "Passive_Giants", "report_date": "2026-09-30",
         "cusip": "464287200", "issuer_name": "ISHARES TR", "value_usd_k": 50.0, "portfolio_weight": 0.25},
        {"cik": "2", "manager_name": "FundA", "archetype": "Passive_Giants", "report_date": "2026-09-30",
         "cusip": "01609WBG6", "issuer_name": "ALIBABA GROUP HLDG LTD", "value_usd_k": 30.0, "portfolio_weight": 0.15},
        {"cik": "2", "manager_name": "FundA", "archetype": "Passive_Giants", "report_date": "2026-09-30",
         "cusip": "03064D108", "issuer_name": "AMERICOLD REALTY TRUST INC", "value_usd_k": 20.0, "portfolio_weight": 0.10},
        {"cik": "3", "manager_name": "FundB", "archetype": "Value_Activist", "report_date": "2026-09-30",
         "cusip": "530909308", "issuer_name": "LIBERTY LIVE HOLDINGS INC", "value_usd_k": 70.0, "portfolio_weight": 0.70},
        {"cik": "3", "manager_name": "FundB", "archetype": "Value_Activist", "report_date": "2026-09-30",
         "cusip": "530909100", "issuer_name": "LIBERTY LIVE HOLDINGS INC", "value_usd_k": 30.0, "portfolio_weight": 0.30},
    ]
    df_mix = pd.DataFrame(rows)
    aligned, ainfo = align_13f_reporting_quarter(df_mix)
    assert ainfo["aligned_report_date"] == "2026-09-30"
    assert ainfo["dropped_stale_filers"] == {"StaleFund": "2025-12-31"}
    assert set(aligned["manager_name"]) == {"FundA", "FundB"}

    cleaned, cinfo = clean_13f_equity_universe(aligned)
    assert cinfo["debt_cusip_rows_dropped"] == 1
    assert cinfo["etf_rows_dropped"] == 1
    assert cinfo["dual_class_groups_merged"] == 2
    assert set(cleaned["cusip"]) == {"02079K305", "03064D108", "530909308"}
    # Weights renormalized to 1.0 per manager after dropping ETF & debt
    for _, grp in cleaned.groupby("manager_name"):
        assert np.isclose(float(grp["portfolio_weight"].sum()), 1.0, atol=1e-12)

    # 4. manager_idf_cosine invariance to stock-side scalar scaling (inert stock-IDF removed)
    P_demo = np.array([[0.5, 0.2, 0.0], [0.1, 0.4, 0.6], [0.0, 0.3, 0.4]], dtype=float)
    idf_m = np.array([1.1, 3.5, 4.2], dtype=float)
    sim1, Xn1 = manager_idf_cosine(P_demo, idf_m)
    sim2, Xn2 = manager_idf_cosine(P_demo * np.array([[10.0, 0.01, 7.0]]), idf_m)
    assert np.allclose(sim1, sim2, atol=1e-14)
    assert np.allclose(Xn1, Xn2, atol=1e-14)
    assert np.allclose(np.linalg.norm(Xn1, axis=0), 1.0, atol=1e-14)

    # 5. External GICS non-circularity & permutation null test on offline real-CUSIP panel
    bio_cusips = [c for c, (_, _, sub) in EXTERNAL_GICS_BY_CUSIP.items() if sub == "Biotechnology"][:6]
    tech_cusips = [c for c, (_, sec, _) in EXTERNAL_GICS_BY_CUSIP.items() if sec == "Information_Technology"][:6]
    fin_cusips = [c for c, (_, sec, _) in EXTERNAL_GICS_BY_CUSIP.items() if sec == "Financials"][:6]
    oth_cusips = [c for c, (_, sec, _) in EXTERNAL_GICS_BY_CUSIP.items() if sec == "Consumer_Discretionary"][:6]

    rng = np.random.default_rng(2026)
    panel_rows: list[dict[str, object]] = []
    def _add_mgr(name: str, arch: str, wmap: dict[str, float]) -> None:
        tot = sum(wmap.values())
        for c, v in wmap.items():
            panel_rows.append(
                {
                    "cik": name,
                    "manager_name": name,
                    "archetype": arch,
                    "report_date": "2026-09-30",
                    "cusip": c,
                    "issuer_name": EXTERNAL_GICS_BY_CUSIP[c][0],
                    "value_usd_k": v * 1000.0,
                    "portfolio_weight": v / tot,
                }
            )

    all_c = bio_cusips + tech_cusips + fin_cusips + oth_cusips
    for idx in range(2):
        _add_mgr(f"Passive_{idx}", "Passive_Giants", {c: float(rng.uniform(0.5, 1.0)) for c in all_c})
    for idx in range(3):
        w = {c: float(rng.uniform(0.8, 1.2)) for c in bio_cusips}
        w[tech_cusips[idx]] = 0.05
        _add_mgr(f"BioSpec_{idx}", "Biotech_Specialists", w)
    for idx in range(3):
        w = {c: float(rng.uniform(0.8, 1.2)) for c in tech_cusips + fin_cusips + oth_cusips}
        _add_mgr(f"Generalist_{idx}", "Tech_Tiger_Cubs", w)

    df_ext = pd.DataFrame(panel_rows)
    _, g_ext, diag_ext = build_13f_stock_graphs(df_ext, top_k=4, gamma=2.0, label_source="external_gics_biotech")
    assert diag_ext["external_label_coverage"] == 1.0
    assert diag_ext["label_source"] == "external_gics_biotech"
    assert diag_ext["passive_energy_share_manager_idf"] < diag_ext["passive_energy_share_raw"]

    null_res = run_13f_label_permutation_null_test(df_ext, n_permutations=20, seed=42, top_k_stock=4, top_k_manager=2)
    assert null_res["external_stock_graph_max_diff_under_archetype_shuffle"] <= 1e-14
    assert null_res["external_stock_labels_invariant_under_archetype_shuffle"] is True
    assert null_res["stock_biotech_gics_null_test"]["observed_ari"] > 0.80  # type: ignore[index]
    assert abs(float(null_res["stock_biotech_gics_null_test"]["null_ari_mean"])) < 0.25  # type: ignore[index]

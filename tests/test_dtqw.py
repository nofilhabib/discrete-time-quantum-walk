"""Unit tests verifying physics, linear algebra invariants, and null-model behavior."""

from __future__ import annotations

import numpy as np
import pytest

from dtqw.graph import (
    build_mukai_three_community_graph,
    from_adjacency_matrix,
    rewire_degree_preserving,
)
from dtqw.metrics import (
    block_contrast_metrics,
    eigenvalue_degeneracy_summary,
    null_model_rewiring_benchmark,
    run_port_ordering_sweep,
)
from dtqw.operators import build_evolution_operator
from dtqw.walk import (
    classical_rw_finite_average,
    classical_rw_stationary,
    evolve_state,
    finite_time_average,
    finite_time_average_direct,
    infinite_time_average,
    node_probabilities_from_state,
    transition_matrix_at_step,
)


def test_mukai_graph_topology() -> None:
    """Verify N=21, |E|=39, D=78, hubs, communities, and degree sequence of Mukai Fig. 3(a)."""
    g = build_mukai_three_community_graph()
    assert g.num_nodes == 21
    assert g.num_edges == 39
    assert g.num_directed_edges == 78
    assert g.is_connected()
    assert g.hubs == (0, 12, 20)  # 1-based: 1, 13, 21

    degrees = g.degrees
    # Hubs have degree 6; bridge endpoints (6, 7, 8, 14, 15, 20) have degree 4; other rim nodes have degree 3.
    for h in g.hubs:
        assert degrees[h] == 6
    bridge_nodes_0based = {5, 6, 7, 13, 14, 19}
    for node in range(g.num_nodes):
        if node in g.hubs:
            assert degrees[node] == 6
        elif node in bridge_nodes_0based:
            assert degrees[node] == 4
        else:
            assert degrees[node] == 3


def test_disconnected_bridge_typo_raises_by_default() -> None:
    """Verify passing (7,8),(6,14),(20,15) flags disconnection unless explicitly allowed."""
    with pytest.raises(ValueError, match="disconnected"):
        build_mukai_three_community_graph(bridge_edges_1based=[(7, 8), (6, 14), (20, 15)])


@pytest.mark.parametrize("coin", ["fourier", "grover", "weighted_grover"])
def test_operator_unitarity(coin: str) -> None:
    """Verify U^H U = I, C^H C = I, S^H S = I, and S^2 = I."""
    g = build_mukai_three_community_graph(
        edge_weights={(1, 2): 2.5, (7, 8): 0.4, (13, 14): 1.8}
    )
    U, S, C, space = build_evolution_operator(g, coin=coin)  # type: ignore[arg-type]
    eye = np.eye(space.dim, dtype=np.complex128)

    assert np.allclose(S.conj().T @ S, eye, atol=1e-12)
    assert np.allclose(S @ S, eye, atol=1e-12)
    assert np.allclose(C.conj().T @ C, eye, atol=1e-12)
    assert np.allclose(U.conj().T @ U, eye, atol=1e-12)
    assert np.allclose(U @ U.conj().T, eye, atol=1e-12)


@pytest.mark.parametrize("coin", ["fourier", "grover"])
@pytest.mark.parametrize("init", ["incoherent_ports", "uniform_superposition"])
def test_probability_conservation(coin: str, init: str) -> None:
    """Verify sum_l p(i -> l; t) = 1 at every t and sum_l p_bar(i -> l) = 1."""
    g = build_mukai_three_community_graph()
    U, _, _, space = build_evolution_operator(g, coin=coin)  # type: ignore[arg-type]

    # Single-state deterministic evolution norm conservation
    psi0 = np.zeros(space.dim, dtype=np.complex128)
    psi0[0] = 1.0
    traj = evolve_state(U, psi0, steps=10)
    for t in range(traj.shape[0]):
        probs = node_probabilities_from_state(traj[t], space)
        assert np.isclose(np.sum(probs), 1.0, atol=1e-12)
        assert np.all(probs >= -1e-15)

    # Full N x N raw transition matrix conservation at t=0, 1, 5
    U_pow = np.eye(space.dim, dtype=np.complex128)
    for step in range(6):
        if step in (0, 1, 5):
            P_t = transition_matrix_at_step(U_pow, space, init=init, normalization="none", graph=g)  # type: ignore[arg-type]
            assert np.allclose(P_t.sum(axis=1), np.ones(g.num_nodes), atol=1e-12)
            assert np.all(P_t >= -1e-15)
        U_pow = U @ U_pow

    # Infinite-time average conservation (unnormalized)
    P_inf_raw = infinite_time_average(U, space, init=init, normalization="none", graph=g)  # type: ignore[arg-type]
    assert np.allclose(P_inf_raw.sum(axis=1), np.ones(g.num_nodes), atol=1e-11)
    assert np.all(P_inf_raw >= -1e-15)


@pytest.mark.parametrize("coin", ["fourier", "grover"])
def test_normalized_infinite_average_symmetry(coin: str) -> None:
    """Under Mukai Eq. 17 (incoherent_ports + target_degree), P_bar(i -> l) == P_bar(l -> i)."""
    g = build_mukai_three_community_graph()
    U, _, _, space = build_evolution_operator(g, coin=coin)  # type: ignore[arg-type]
    P_inf = infinite_time_average(U, space, init="incoherent_ports", normalization="target_degree")
    assert np.allclose(P_inf, P_inf.T, atol=1e-12)


def test_mukai_degeneracy_counts() -> None:
    """Match Mukai & Hatano (2020) Fig. 3(b)-(c): Fourier non-degenerate; Grover +/-1 mult 20 & 18."""
    g = build_mukai_three_community_graph(port_ordering="ascending")

    U_f, _, _, _ = build_evolution_operator(g, coin="fourier")
    deg_f = eigenvalue_degeneracy_summary(U_f)
    assert deg_f.dim == 78
    assert deg_f.num_distinct == 78
    assert deg_f.max_multiplicity == 1

    U_g, _, _, _ = build_evolution_operator(g, coin="grover")
    deg_g = eigenvalue_degeneracy_summary(U_g)
    assert deg_g.dim == 78
    assert deg_g.multiplicity_plus_one == 20
    assert deg_g.multiplicity_minus_one == 18


@pytest.mark.parametrize("coin", ["fourier", "grover"])
def test_spectral_matches_direct_and_converges_to_projector_limit(coin: str) -> None:
    """Verify spectral finite-T average equals direct U^t stepping and converges to P_bar(inf).

    Crucially tests that degenerate Grover eigenspaces converge to the projector-based
    P_bar(inf) (whereas naive Eq. 15 does not).
    """
    g = build_mukai_three_community_graph()
    U, _, _, space = build_evolution_operator(g, coin=coin)  # type: ignore[arg-type]

    P_direct = finite_time_average_direct(U, space, T=25, init="incoherent_ports", normalization="target_degree")
    P_spectral = finite_time_average(U, space, T=25, init="incoherent_ports", normalization="target_degree")
    assert np.allclose(P_direct, P_spectral, atol=1e-12)

    P_inf = infinite_time_average(U, space, init="incoherent_ports", normalization="target_degree")
    P_large_T = finite_time_average(U, space, T=50_000, init="incoherent_ports", normalization="target_degree")
    assert np.linalg.norm(P_large_T - P_inf, ord="fro") < 1e-3


def test_classical_rw_stationary_is_flat_one_over_D() -> None:
    """Under target_degree normalization, stationary CRW is flat 1/D = 1/78 and P_bar(T) -> P_inf."""
    g = build_mukai_three_community_graph()
    P_crw_inf = classical_rw_stationary(g, normalization="target_degree")
    assert np.allclose(P_crw_inf, np.full((21, 21), 1.0 / 78.0), atol=1e-14)

    P_crw_T = classical_rw_finite_average(g, T=2000, normalization="target_degree")
    assert np.linalg.norm(P_crw_T - P_crw_inf, ord="fro") < 5e-3


def test_fourier_outperforms_grover_and_crw_on_community_spread() -> None:
    """Verify key Mukai finding: Fourier spreads across communities; Grover self-localizes."""
    g = build_mukai_three_community_graph()

    U_f, _, _, space_f = build_evolution_operator(g, coin="fourier")
    P_f = infinite_time_average(U_f, space_f, normalization="target_degree")
    m_f = block_contrast_metrics(P_f, g)

    U_g, _, _, space_g = build_evolution_operator(g, coin="grover")
    P_g = infinite_time_average(U_g, space_g, normalization="target_degree")
    m_g = block_contrast_metrics(P_g, g)

    P_c = classical_rw_stationary(g, normalization="target_degree")
    m_c = block_contrast_metrics(P_c, g)

    # Fourier reveals community blocks strongly
    assert m_f.offdiag_contrast_ratio > 2.5
    assert m_f.threshold_accuracy > 0.90
    # Grover has much stronger self-node localization than Fourier
    assert m_g.self_localization_ratio > m_f.self_localization_ratio
    # Classical RW stationary is flat (contrast ratio == 1)
    assert np.isclose(m_c.contrast_ratio, 1.0, atol=1e-12)


def test_null_model_rewiring_reduces_block_contrast() -> None:
    """Degree-preserving rewiring must substantially reduce Fourier block-diagonal contrast."""
    g = build_mukai_three_community_graph()
    g_rewired = rewire_degree_preserving(g, seed=123)
    assert np.array_equal(g.degrees, g_rewired.degrees)
    assert g_rewired.is_connected()

    bench = null_model_rewiring_benchmark(g, coin="fourier", num_trials=8, base_seed=200)
    assert bench["orig_offdiag_contrast_ratio"] > 2.0 * bench["null_offdiag_contrast_ratio_mean"]
    assert bench["orig_modularity_like"] > bench["null_modularity_like_mean"] + 0.1


def test_port_ordering_and_weighted_adjacency_hooks() -> None:
    """Verify port ordering invariance for Grover, sensitivity for Fourier, and custom matrix hook."""
    g_asc = build_mukai_three_community_graph(port_ordering="ascending")
    g_rnd = build_mukai_three_community_graph(port_ordering="random", seed=7)

    # Grover is invariant under port permutations
    U_g1, _, _, sp_g1 = build_evolution_operator(g_asc, coin="grover")
    U_g2, _, _, sp_g2 = build_evolution_operator(g_rnd, coin="grover")
    P_g1 = infinite_time_average(U_g1, sp_g1)
    P_g2 = infinite_time_average(U_g2, sp_g2)
    assert np.allclose(P_g1, P_g2, atol=1e-12)

    # Fourier depends on port ordering (Mukai Sec. II remark after Eq. 10)
    U_f1, _, _, sp_f1 = build_evolution_operator(g_asc, coin="fourier")
    U_f2, _, _, sp_f2 = build_evolution_operator(g_rnd, coin="fourier")
    P_f1 = infinite_time_average(U_f1, sp_f1)
    P_f2 = infinite_time_average(U_f2, sp_f2)
    assert not np.allclose(P_f1, P_f2, atol=1e-4)

    # Arbitrary symmetric positive weight matrix (e.g., correlation/exposure graph)
    W = np.array(
        [
            [0.0, 0.9, 0.8, 0.1],
            [0.9, 0.0, 0.7, 0.0],
            [0.8, 0.7, 0.0, 0.2],
            [0.1, 0.0, 0.2, 0.0],
        ]
    )
    g_w = from_adjacency_matrix(W, communities={0: [0, 1, 2], 1: [3]})
    U_w, _, _, sp_w = build_evolution_operator(g_w, coin="weighted_grover")
    P_w_raw = infinite_time_average(U_w, sp_w, normalization="none", graph=g_w)
    assert np.allclose(P_w_raw.sum(axis=1), np.ones(4), atol=1e-12)


def test_port_ordering_sweep_helper() -> None:
    """Verify port-ordering sweep captures Fourier dispersion and Grover invariance."""
    g = build_mukai_three_community_graph()
    sweep = run_port_ordering_sweep(g, coin="fourier", num_random_seeds=6, base_seed=0)
    assert sweep.random_P_stack.shape == (6, 21, 21)
    assert sweep.grover_max_diff_across_seeds < 1e-12
    assert sweep.mean_relative_matrix_dispersion > 0.05
    assert np.allclose(sweep.ensemble_mean_P, sweep.ensemble_mean_P.T, atol=1e-12)

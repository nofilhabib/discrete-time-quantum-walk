"""Offline-safe unit tests for weighted Phase-Grover coin, lazy self-loops, and finance pipelines."""

from __future__ import annotations

import numpy as np
import pytest

from dtqw.finance import (
    US_SECTOR_UNIVERSE,
    build_partial_corr_graph,
    build_stage0_raw_graph,
    build_stage1_denoised_graph,
    generate_factor_returns,
    get_us_sector_metadata,
)
from dtqw.graph import add_lazy_self_loops, with_port_ordering
from dtqw.metrics import evaluate_community_kernel
from dtqw.operators import build_evolution_operator, grover_coin, weighted_phase_grover_coin
from dtqw.walk import infinite_time_average


@pytest.mark.parametrize("theta", [0.1, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi, 1.5 * np.pi, 1.9 * np.pi])
def test_weighted_phase_grover_coin_unitarity_and_pi_equivalence(theta: float) -> None:
    """Verify C^{(w)}(theta) is unitary for all theta in (0, 2*pi) and matches Grover at pi."""
    weights = np.array([0.15, 0.85, 2.4, 0.5, 1.1])
    k = len(weights)
    C = weighted_phase_grover_coin(k, weights=weights, theta=theta)
    eye = np.eye(k, dtype=np.complex128)

    assert np.allclose(C.conj().T @ C, eye, atol=1e-12)
    assert np.allclose(C @ C.conj().T, eye, atol=1e-12)

    if np.isclose(theta, np.pi):
        C_grover = grover_coin(k, weights=weights)
        assert np.allclose(C, C_grover, atol=1e-13)


def test_weighted_phase_grover_evolution_unitarity_and_port_invariance() -> None:
    """Full operator U = S C with weighted Phase-Grover is unitary and port-permutation invariant."""
    returns, communities, sector_names, asset_names = generate_factor_returns(
        num_assets=16, num_sectors=4, obs_ratio=10.0, beta_m=0.5, beta_s=0.7, seed=11
    )
    g1, _ = build_stage1_denoised_graph(
        returns, communities=communities, top_k=4, port_ordering="weight_desc",
        node_names=asset_names, community_names=sector_names
    )
    g2 = with_port_ordering(g1, port_ordering="random", seed=99)

    for theta in (np.pi / 3.0, 2.0 * np.pi / 3.0, np.pi):
        U1, S1, C1, sp1 = build_evolution_operator(g1, coin="weighted_phase_grover", phase_theta=theta)
        U2, _, _, sp2 = build_evolution_operator(g2, coin="weighted_phase_grover", phase_theta=theta)
        eye = np.eye(sp1.dim, dtype=np.complex128)
        assert np.allclose(S1.conj().T @ S1, eye, atol=1e-12)
        assert np.allclose(C1.conj().T @ C1, eye, atol=1e-12)
        assert np.allclose(U1.conj().T @ U1, eye, atol=1e-12)

        P1_raw = infinite_time_average(U1, sp1, normalization="none")
        P2_raw = infinite_time_average(U2, sp2, normalization="none")
        assert np.allclose(P1_raw.sum(axis=1), np.ones(g1.num_nodes), atol=1e-11)
        assert np.allclose(P1_raw, P2_raw, atol=1e-11)


def test_lazy_self_loops_preserve_unitarity_and_weights() -> None:
    """Verify lazy self-loop w_ii = alpha * s_i works cleanly without breaking alpha=0 default."""
    returns, communities, _, _ = generate_factor_returns(
        num_assets=12, num_sectors=3, obs_ratio=8.0, seed=5
    )
    g_base, _ = build_stage1_denoised_graph(returns, communities=communities, top_k=3)
    base_strengths = g_base.strengths.copy()
    base_dim = g_base.num_directed_edges

    g_zero = add_lazy_self_loops(g_base, self_loop_alpha=0.0)
    assert g_zero.num_directed_edges == base_dim
    assert np.allclose(np.diag(g_zero.weights), 0.0)

    alpha = 0.5
    g_lazy = add_lazy_self_loops(g_base, self_loop_alpha=alpha)
    assert g_lazy.num_directed_edges == base_dim + g_base.num_nodes
    assert np.allclose(np.diag(g_lazy.weights), alpha * base_strengths, atol=1e-12)

    U, S, C, sp = build_evolution_operator(g_lazy, coin="weighted_phase_grover", phase_theta=np.pi / 2.0)
    eye = np.eye(sp.dim, dtype=np.complex128)
    assert np.allclose(S.conj().T @ S, eye, atol=1e-12)
    assert np.allclose(S @ S, eye, atol=1e-12)
    assert np.allclose(U.conj().T @ U, eye, atol=1e-12)
    P_raw = infinite_time_average(U, sp, normalization="none")
    assert np.allclose(P_raw.sum(axis=1), np.ones(g_lazy.num_nodes), atol=1e-11)


def test_finance_graph_pipelines_properties_and_metadata() -> None:
    """Verify Stage 0, Stage 1, and Partial Correlation graphs are connected, symmetric, non-negative."""
    tickers, communities_us, sector_names_us = get_us_sector_metadata()
    assert len(US_SECTOR_UNIVERSE) == 6
    assert len(tickers) == 60
    assert len(set(tickers)) == 60
    assert len(communities_us) == 6
    assert len(sector_names_us) == 6

    returns, communities, sector_names, asset_names = generate_factor_returns(
        num_assets=24, num_sectors=4, obs_ratio=4.0, beta_m=0.6, beta_s=0.5, seed=7
    )

    for builder in (build_stage0_raw_graph, build_stage1_denoised_graph, build_partial_corr_graph):
        g, diag = builder(
            returns,
            communities=communities,
            top_k=5,
            node_names=asset_names,
            community_names=sector_names,
        )
        assert g.num_nodes == 24
        assert g.is_connected()
        assert np.allclose(g.weights, g.weights.T, atol=1e-12)
        assert np.all(g.weights >= 0.0)
        assert np.allclose(np.diag(g.weights), 0.0)
        assert diag["num_edges"] == g.num_edges


def test_low_noise_synthetic_factor_recovery() -> None:
    """Verify high sector recovery (ARI > 0.85) on low-noise synthetic factor data."""
    returns, communities, sector_names, asset_names = generate_factor_returns(
        num_assets=32,
        num_sectors=4,
        obs_ratio=15.0,
        beta_m=0.6,
        beta_s=0.7,
        sigma_eps=0.5,
        seed=123,
    )
    g1, _ = build_stage1_denoised_graph(
        returns,
        communities=communities,
        top_k=6,
        gamma=2.0,
        node_names=asset_names,
        community_names=sector_names,
    )

    # Direct W, Weighted Grover, Weighted Phase-Grover (pi/2), and Fourier should all recover sectors cleanly
    row_direct = evaluate_community_kernel("DirectW", g1.weights, g1, runtime_sec=0.0, seed=42)
    assert row_direct.ari_spectral > 0.85

    for coin, theta in [("fourier", np.pi), ("weighted_grover", np.pi), ("weighted_phase_grover", np.pi / 2.0)]:
        U, _, _, sp = build_evolution_operator(g1, coin=coin, phase_theta=theta)  # type: ignore[arg-type]
        P = infinite_time_average(U, sp, graph=g1)
        row = evaluate_community_kernel(coin, P, g1, runtime_sec=0.0, seed=42)
        assert row.ari_spectral > 0.85, f"{coin} (theta={theta}) achieved ARI={row.ari_spectral:.3f}"

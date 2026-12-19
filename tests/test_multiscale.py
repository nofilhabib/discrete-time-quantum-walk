"""Offline-safe unit tests for lazy self-loops, multiscale network topology, and Hungarian F1."""

from __future__ import annotations

import numpy as np
import pytest

from dtqw.graph import add_lazy_self_loops
from dtqw.metrics import (
    affinity_from_transition,
    per_community_block_contrast,
    per_community_f1_hungarian,
)
from dtqw.multiscale import build_multiscale_network
from dtqw.operators import build_evolution_operator
from dtqw.walk import infinite_time_average


@pytest.mark.parametrize("alpha", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("coin", ["weighted_grover", "fourier"])
def test_self_loop_unitarity_shift_invariance_and_conservation(alpha: float, coin: str) -> None:
    """Verify S|i->i>=|i->i>, S^2=I, U^H U=I, probability conservation, and zeroed affinity diag."""
    g, _ = build_multiscale_network(sizes=(5, 15, 40), seed=3, weighted=True)
    g_lazy = add_lazy_self_loops(g, self_loop_alpha=alpha)

    U, S, C, sp = build_evolution_operator(g_lazy, coin=coin)  # type: ignore[arg-type]
    eye = np.eye(sp.dim, dtype=np.complex128)

    assert np.allclose(S @ S, eye, atol=1e-12)
    assert np.allclose(S.conj().T @ S, eye, atol=1e-12)
    assert np.allclose(C.conj().T @ C, eye, atol=1e-12)
    assert np.allclose(U.conj().T @ U, eye, atol=1e-12)

    # Every self-loop basis vector |i -> i> must be fixed by flip-flop shift S
    for i in range(g_lazy.num_nodes):
        idx = sp.arc_to_index[(i, i)]
        assert np.isclose(S[idx, idx], 1.0, atol=1e-14)
        assert np.isclose(np.sum(np.abs(S[:, idx])), 1.0, atol=1e-14)

    P_raw = infinite_time_average(U, sp, normalization="none", graph=g_lazy)
    assert np.allclose(P_raw.sum(axis=1), np.ones(g_lazy.num_nodes), atol=1e-11)
    assert np.all(P_raw >= -1e-15)

    P_norm = infinite_time_average(U, sp, normalization="target_degree", graph=g_lazy)
    aff = affinity_from_transition(P_norm)
    assert np.allclose(np.diag(aff), 0.0, atol=1e-15)
    assert np.allclose(aff, aff.T, atol=1e-14)


@pytest.mark.parametrize("weighted", [True, False])
def test_multiscale_graph_sizes_connectivity_and_path_length_separation(weighted: bool) -> None:
    """Verify (5, 15, 40) community sizes, connectivity, and ASPL(40) > ASPL(15) > ASPL(5)."""
    g, diag = build_multiscale_network(sizes=(5, 15, 40), seed=42, weighted=weighted)
    assert g.num_nodes == 60
    assert g.is_connected()
    assert len(g.communities[0]) == 5
    assert len(g.communities[1]) == 15
    assert len(g.communities[2]) == 40

    # K_5 has ASPL == 1.0; sparse Watts-Strogatz (n=40, k=4, p=0.08) has much longer path length
    assert np.isclose(diag["aspl_small"], 1.0, atol=1e-12)
    assert diag["aspl_medium"] > diag["aspl_small"]
    assert diag["aspl_large"] > diag["aspl_medium"]
    assert diag["aspl_large"] > 2.5

    if not weighted:
        nz = g.weights[g.weights > 0]
        assert np.allclose(nz, 1.0)
    else:
        contr = per_community_block_contrast(g.weights, g)
        assert contr[0] > 1.0 and contr[2] > 1.0


def test_hungarian_per_community_f1_sanity() -> None:
    """Verify per-community Hungarian F1: perfect=1.0, permuted=1.0, merged small cluster < 1.0."""
    y_true = np.array([0] * 5 + [1] * 15 + [2] * 40)

    # Exact match under arbitrary label permutation
    y_perm = np.array([2] * 5 + [0] * 15 + [1] * 40)
    res_perf = per_community_f1_hungarian(y_true, y_perm)
    assert np.isclose(res_perf.macro_f1, 1.0)
    assert np.isclose(res_perf.worst_f1, 1.0)
    assert all(np.isclose(v, 1.0) for v in res_perf.per_community_f1.values())

    # Small cluster (n=5) completely merged into medium cluster (n=15) -> only 2 predicted clusters
    y_merged = np.array([1] * 5 + [1] * 15 + [2] * 40)
    res_merged = per_community_f1_hungarian(y_true, y_merged)
    assert res_merged.per_community_f1[0] == 0.0
    assert res_merged.worst_f1 == 0.0
    assert res_merged.per_community_f1[1] < 1.0
    assert np.isclose(res_merged.per_community_f1[2], 1.0)
    assert res_merged.macro_f1 < 0.7

    # Large cluster split into two equal halves (4 predicted clusters total)
    y_split = np.array([0] * 5 + [1] * 15 + [2] * 20 + [3] * 20)
    res_split = per_community_f1_hungarian(y_true, y_split)
    assert np.isclose(res_split.per_community_f1[0], 1.0)
    assert np.isclose(res_split.per_community_f1[1], 1.0)
    assert np.isclose(res_split.per_community_f1[2], 2.0 * 20 / (40 + 20))
    assert res_split.worst_f1 < 0.7

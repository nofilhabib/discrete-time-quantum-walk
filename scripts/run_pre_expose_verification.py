#!/usr/bin/env python3
"""Run the complete Pre-Expose Mathematical Verification, N x N Scaling & Stress-Test Suite.

Outputs CSV/JSON artifacts and 5 publication-style figures into
``outputs/pre_expose_verification/``:
  1. scaling_nxn_vs_schur.png
  2. phase_grover_continuity.png
  3. self_loop_lazy_sweep.png
  4. bridge_coupling_collapse.png
  5. classical_lazy_rw_baseline.png
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _experiment_utils import json_sanitize, provenance_metadata, summarize_samples

from dtqw.baselines import deduplicated_lazy_rw_grid
from dtqw.finance import (
    DEFAULT_CACHE_PATH,
    build_partial_corr_graph,
    build_stage1_denoised_graph,
    load_or_download_sector_returns,
)
from dtqw.graph import (
    CommunityGraph,
    add_lazy_self_loops,
    build_mukai_three_community_graph,
    from_adjacency_matrix,
)
from dtqw.metrics import (
    eigenvalue_degeneracy_summary,
    score_community_kernel,
)
from dtqw.multiscale import build_multiscale_network
from dtqw.operators import build_evolution_operator
from dtqw.szegedy import (
    build_explicit_dark_projectors,
    build_isometry_A_W,
    build_weighted_incidence_and_laplacians,
    compute_effective_resistances,
    szegedy_infinite_time_average,
    szegedy_spectral_decomposition,
)
from dtqw.walk import (
    classical_rw_transition_matrix,
    infinite_time_average,
    normalize_transition_matrix,
    spectral_decomposition_unitary,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "pre_expose_verification"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 150,
        "savefig.dpi": 220,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _antisymmetric_and_symmetric_edge_bases(graph: CommunityGraph, space):
    simple_edges = [(u, v) for (u, v) in graph.edges if u < v]
    M = len(simple_edges)
    E_minus = np.zeros((space.dim, M), dtype=float)
    E_plus = np.zeros((space.dim, M), dtype=float)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for col, (u, v) in enumerate(simple_edges):
        i_uv = space.arc_to_index[(u, v)]
        i_vu = space.arc_to_index[(v, u)]
        E_minus[i_uv, col] = inv_sqrt2
        E_minus[i_vu, col] = -inv_sqrt2
        E_plus[i_uv, col] = inv_sqrt2
        E_plus[i_vu, col] = inv_sqrt2
    return E_minus, E_plus, simple_edges


def _score_matrix_strict(
    M: np.ndarray,
    graph: CommunityGraph,
    cluster_seed: int = 42,
) -> dict[str, float]:
    """Delegate to canonical ``dtqw.metrics.score_community_kernel`` (strict A_ii = 0)."""
    sc = score_community_kernel(M, graph, seed=cluster_seed, include_louvain=False)
    return {
        "ari": float(sc["ari"]),  # type: ignore[arg-type]
        "worst_f1": float(sc["worst_f1"]),  # type: ignore[arg-type]
        "macro_f1": float(sc["macro_f1"]),  # type: ignore[arg-type]
        "smallest_f1": float(sc["smallest_f1"]),  # type: ignore[arg-type]
        "smallest_contrast": float(sc["smallest_contrast"]),  # type: ignore[arg-type]
        "weakest_contrast": float(sc["weakest_contrast"]),  # type: ignore[arg-type]
    }


# ---------------------------------------------------------------------------
# 1. Exact Mathematical Identities & Initialization Audit
# ---------------------------------------------------------------------------


def run_identity_and_init_audit(g_ms: CommunityGraph, g_stage1: CommunityGraph, g_stage2: CommunityGraph) -> dict:
    print("\n[1/6] Running exact mathematical identity & initialization audit...")
    results: dict[str, object] = {}

    # A. Exact dark dimensions, single-T_W projectors, pseudoinverse, effective resistance, Foster, Q, cross-interference
    for label, g in [("multiscale_5_15_40", g_ms), ("equity_stage1", g_stage1), ("equity_stage2", g_stage2)]:
        N, M, D = g.num_nodes, g.num_edges, g.num_directed_edges
        Pi_dp, Pi_dm, Pi_minus, Pi_plus, sp = build_explicit_dark_projectors(g)
        U, _, _, _ = build_evolution_operator(g, coin="weighted_grover")
        spec_u = spectral_decomposition_unitary(U, deg_tol=1e-9)
        Q_u = spec_u.eigenvectors

        plus_cols = np.concatenate([c for c in spec_u.clusters if abs(np.mean(spec_u.eigenvalues[c]) - 1.0) < 1e-8])
        minus_cols = np.concatenate([c for c in spec_u.clusters if abs(np.mean(spec_u.eigenvalues[c]) + 1.0) < 1e-8])
        Pi_u_plus = np.real(Q_u[:, plus_cols] @ Q_u[:, plus_cols].conj().T)
        Pi_u_minus = np.real(Q_u[:, minus_cols] @ Q_u[:, minus_cols].conj().T)

        A_W = build_isometry_A_W(g, sp)
        pi_state = A_W @ np.sqrt(g.strengths / np.sum(g.strengths))
        Pi_perron = np.outer(pi_state, pi_state)

        spec_sz = szegedy_spectral_decomposition(g.weights)
        B, B_abs, L, Q_mat, simple_edges = build_weighted_incidence_and_laplacians(g)
        _, L_pinv, R_eff = compute_effective_resistances(g.weights)
        sqrt_s = np.sqrt(g.strengths)
        scaled_L_pinv = (L_pinv * sqrt_s[:, np.newaxis]) * sqrt_s[np.newaxis, :]

        E_minus, E_plus, _ = _antisymmetric_and_symmetric_edge_bases(g, sp)
        active_minus_edge = E_minus.T @ (2.0 * Pi_minus @ A_W @ spec_sz.H_plus @ A_W.T @ Pi_minus) @ E_minus
        proj_B = B.T @ L_pinv @ B

        Pi_dp_edge = E_minus.T @ Pi_dp @ E_minus
        expected_diag = np.array([1.0 - float(g.weights[u, v]) * float(R_eff[u, v]) for (u, v) in simple_edges])

        Q_pinv = np.linalg.pinv(Q_mat, rcond=1e-12)
        active_plus_edge = E_plus.T @ (2.0 * Pi_plus @ A_W @ spec_sz.H_minus @ A_W.T @ Pi_plus) @ E_plus
        proj_B_abs = B_abs.T @ Q_pinv @ B_abs

        max_cross = 0.0
        for j in range(N):
            pj_pi = np.zeros(D, dtype=float)
            sl = sp.node_slices[j]
            pj_pi[sl] = pi_state[sl]
            max_cross = max(max_cross, float(np.linalg.norm(Pi_dp @ pj_pi)))

        # N x N vs Schur across all 4 initializations
        init_errs = {}
        for init in ("incoherent_ports", "weighted_mixed", "uniform_superposition", "weighted_superposition"):
            P_schur = infinite_time_average(U, sp, init=init, normalization="target_degree", spectrum=spec_u, graph=g)
            P_nxn = szegedy_infinite_time_average(g, init=init, normalization="target_degree", spectrum=spec_sz)
            init_errs[init] = {
                "frob_err": float(np.linalg.norm(P_nxn - P_schur, ord="fro")),
                "max_err": float(np.max(np.abs(P_nxn - P_schur))),
            }

        results[label] = {
            "N": N,
            "M": M,
            "D": D,
            "dim_dark_plus": int(round(float(np.trace(Pi_dp)))),
            "expected_M_minus_N_plus_1": M - N + 1,
            "dim_full_plus_one": int(len(plus_cols)),
            "expected_M_minus_N_plus_2": M - N + 2,
            "dim_dark_minus": int(round(float(np.trace(Pi_dm)))),
            "expected_M_minus_N": M - N,
            "dim_total_dark": int(round(float(np.trace(Pi_dp + Pi_dm)))),
            "expected_D_minus_2N_plus_1": D - 2 * N + 1,
            "err_Pi_dark_plus_vs_schur_frob": float(np.linalg.norm((Pi_dp + Pi_perron) - Pi_u_plus, ord="fro")),
            "err_Pi_dark_minus_vs_schur_frob": float(np.linalg.norm(Pi_dm - Pi_u_minus, ord="fro")),
            "pseudoinverse_discrepancy_frob": float(np.linalg.norm(spec_sz.H_plus - scaled_L_pinv, ord="fro")),
            "err_edge_proj_vs_Bt_Lpinv_B_frob": float(np.linalg.norm(active_minus_edge - proj_B, ord="fro")),
            "err_effective_resistance_diag_max": float(np.max(np.abs(np.diag(Pi_dp_edge) - expected_diag))),
            "err_foster_sum": float(abs(float(np.sum(expected_diag)) - (M - N + 1))),
            "err_signless_Q_proj_frob": float(np.linalg.norm(active_plus_edge - proj_B_abs, ord="fro")),
            "max_bright_dark_cross_interference": max_cross,
            "nxn_vs_schur_by_init": init_errs,
        }

    # B. Bright degeneracy blocking check on K_5-twin [5, 15, 40] and Mukai 21-node
    g_unw, _ = build_multiscale_network((5, 15, 40), seed=0, weighted=False)
    W_deg = g_unw.weights.copy()
    W_deg[1:5, 5:] = 0.0
    W_deg[5:, 1:5] = 0.0
    W_deg[0, 5] = W_deg[5, 0] = 1.0
    W_deg[0, 20] = W_deg[20, 0] = 1.0
    g_k5_deg = from_adjacency_matrix(W_deg)
    deg_checks = {}
    for name, g_d in [("k5_twin_multiscale", g_k5_deg), ("mukai_21", build_mukai_three_community_graph())]:
        spec_d = szegedy_spectral_decomposition(g_d.weights, deg_tol=1e-11)
        deg_sizes = [len(c) for c in spec_d.interior_clusters if len(c) > 1]
        U_d, _, _, sp_d = build_evolution_operator(g_d, coin="weighted_grover")
        spec_u = spectral_decomposition_unitary(U_d, deg_tol=1e-9)
        errs = {}
        for init in ("incoherent_ports", "weighted_mixed", "uniform_superposition", "weighted_superposition"):
            P_s = infinite_time_average(U_d, sp_d, init=init, normalization="target_degree", spectrum=spec_u, graph=g_d)
            P_n = szegedy_infinite_time_average(g_d, init=init, normalization="target_degree", spectrum=spec_d)
            errs[init] = float(np.linalg.norm(P_n - P_s, ord="fro"))
        deg_checks[name] = {"bright_degenerate_cluster_sizes": deg_sizes, "frob_errors": errs}
    results["bright_degeneracy_blocking"] = deg_checks

    # C. Initialization & Detailed Balance audit (including weighted triangle 1, 1, 100)
    W_tri = np.array([[0.0, 1.0, 100.0], [1.0, 0.0, 1.0], [100.0, 1.0, 0.0]])
    g_tri = from_adjacency_matrix(W_tri)
    Pi_dp_t, Pi_dm_t, _, _, sp_t = build_explicit_dark_projectors(g_tri)
    A_W_t = build_isometry_A_W(g_tri, sp_t)
    wp_dark_norm = max(float(np.linalg.norm((Pi_dp_t + Pi_dm_t) @ A_W_t[:, i])) for i in range(3))

    init_audit = {}
    d_t = g_tri.degrees.astype(float)
    s_t = g_tri.strengths
    for init in ("weighted_superposition", "uniform_superposition", "incoherent_ports", "weighted_mixed"):
        comp = szegedy_infinite_time_average(g_tri, init=init, normalization="none", return_components=True)
        dark_rows = (comp.P_raw_dark_plus + comp.P_raw_dark_minus).sum(axis=1)
        D_bal = d_t[:, np.newaxis] * comp.P_raw_total
        S_bal = s_t[:, np.newaxis] * comp.P_raw_total
        entry = {
            "dark_mass_per_node": [float(x) for x in dark_rows],
            "total_dark_fraction": float(np.mean(dark_rows)),
            "max_d_detailed_balance_err": float(np.max(np.abs(D_bal - D_bal.T))),
            "max_s_detailed_balance_err": float(np.max(np.abs(S_bal - S_bal.T))),
        }
        if init == "weighted_mixed":
            perron = comp.P_raw_perron
            ratio = float((s_t[0] * perron[0, 1]) / (s_t[1] * perron[1, 0]))
            entry["perron_s_balance_ratio_12_over_21"] = ratio
            entry["analytical_ratio_10001_over_101"] = 10001.0 / 101.0
            entry["ratio_abs_err"] = abs(ratio - 10001.0 / 101.0)
        init_audit[init] = entry
    init_audit["weighted_pure_max_dark_vec_norm"] = wp_dark_norm
    results["triangle_init_and_detailed_balance"] = init_audit

    # Also evaluate detailed balance on Stage 1 (N=60) across all 4 inits
    d_s1 = g_stage1.degrees.astype(float)
    s_s1 = g_stage1.strengths
    stage1_inits = {}
    for init in ("weighted_superposition", "uniform_superposition", "incoherent_ports", "weighted_mixed"):
        comp = szegedy_infinite_time_average(g_stage1, init=init, normalization="target_degree", return_components=True)
        D_bal = d_s1[:, np.newaxis] * comp.P_raw_total
        S_bal = s_s1[:, np.newaxis] * comp.P_raw_total
        sc = _score_matrix_strict(comp.P_total, g_stage1)
        stage1_inits[init] = {
            "dark_fraction_mean": float(np.mean((comp.P_raw_dark_plus + comp.P_raw_dark_minus).sum(axis=1))),
            "max_d_detailed_balance_err": float(np.max(np.abs(D_bal - D_bal.T))),
            "max_s_detailed_balance_err": float(np.max(np.abs(S_bal - S_bal.T))),
            **sc,
        }
    results["stage1_four_initializations"] = stage1_inits

    # D. Self-loop invariance check (uniform alpha=0.5 & random non-uniform w_ii > 0) on [5, 15, 40]
    Pi_dp0, Pi_dm0, _, _, sp0 = build_explicit_dark_projectors(g_ms)
    Em0, _, _ = _antisymmetric_and_symmetric_edge_bases(g_ms, sp0)
    Pi_dp0_e = Em0.T @ Pi_dp0 @ Em0
    dim_dm0 = int(round(float(np.trace(Pi_dm0))))

    g_sc = add_lazy_self_loops(g_ms, 0.5)
    Pi_dp1, Pi_dm1, _, _, sp1 = build_explicit_dark_projectors(g_sc)
    Em1, _, _ = _antisymmetric_and_symmetric_edge_bases(g_sc, sp1)

    rng = np.random.default_rng(123)
    W_rn = g_ms.weights.copy()
    np.fill_diagonal(W_rn, rng.uniform(0.05, 5.0, size=g_ms.num_nodes))
    g_rn = type(g_sc)(
        num_nodes=g_sc.num_nodes,
        edges=g_sc.edges,
        communities=g_sc.communities,
        node_to_community=g_sc.node_to_community,
        hubs=g_sc.hubs,
        weights=W_rn,
        ports=g_sc.ports,
        port_ordering=g_sc.port_ordering,
        labels_1based=g_sc.labels_1based,
        community_colors=dict(g_sc.community_colors),
        positions=g_sc.positions,
        node_names=g_sc.node_names,
        community_names=dict(g_sc.community_names) if g_sc.community_names else None,
    )
    Pi_dp2, Pi_dm2, _, _, sp2 = build_explicit_dark_projectors(g_rn)
    Em2, _, _ = _antisymmetric_and_symmetric_edge_bases(g_rn, sp2)

    results["self_loop_dark_invariance"] = {
        "uniform_alpha_0.5_err_frob": float(np.linalg.norm((Em1.T @ Pi_dp1 @ Em1) - Pi_dp0_e, ord="fro")),
        "random_nonuniform_err_frob": float(np.linalg.norm((Em2.T @ Pi_dp2 @ Em2) - Pi_dp0_e, ord="fro")),
        "dim_dark_minus_base": dim_dm0,
        "dim_dark_minus_uniform": int(round(float(np.trace(Pi_dm1)))),
        "dim_dark_minus_random": int(round(float(np.trace(Pi_dm2)))),
        "expected_dim_increase": g_ms.num_nodes,
    }

    # E. Single-bridge cut-edge sanity check across w_e in [1e-3, 1e3]
    single_bridge = {}
    for w_e in (1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3):
        W_b = np.zeros((10, 10), dtype=float)
        for base in (0, 5):
            for i in range(base, base + 5):
                for j in range(i + 1, base + 5):
                    W_b[i, j] = W_b[j, i] = 1.0
        W_b[4, 5] = W_b[5, 4] = w_e
        _, _, R_b = compute_effective_resistances(W_b)
        g_b = from_adjacency_matrix(W_b)
        Pi_dp_b, _, _, _, sp_b = build_explicit_dark_projectors(g_b)
        Em_b, _, se_b = _antisymmetric_and_symmetric_edge_bases(g_b, sp_b)
        col = se_b.index((4, 5))
        single_bridge[f"{w_e:g}"] = {
            "one_minus_w_Reff": float(1.0 - w_e * R_b[4, 5]),
            "Pi_dark_plus_ee": float((Em_b.T @ Pi_dp_b @ Em_b)[col, col]),
        }
    results["single_bridge_cut_edge"] = single_bridge
    return results


# ---------------------------------------------------------------------------
# 2. Scalability Benchmark (N in {60, 200, 500, 1000}, density ~12%)
# ---------------------------------------------------------------------------


def _run_isolated_scaling_worker(N: int, seed: int, num_trials: int) -> dict[str, object]:
    """Run scaling benchmark for a single graph size ``N`` in clean isolated subprocesses.

    Pass 1 (timing + pure RSS): runs ``num_trials`` timings with ``tracemalloc`` disabled
    so timing and ``ru_maxrss`` are free of allocator tracing and earlier Schur runs.
    Pass 2 (traced memory): measures Python ``tracemalloc`` peak on a fresh subprocess.
    Pass 3 (Schur cross-check for N <= 60): measures dense D x D Schur time, peak, and error.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC_DIR)
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")

    def _run_sub(code: str) -> dict[str, object]:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip().splitlines()[-1])

    graph_gen = f"""
import json, resource, sys, time, tracemalloc
import numpy as np
from dtqw.szegedy import szegedy_infinite_time_average

rng = np.random.default_rng({seed})
N = {N}
p = 0.12
mask = rng.random((N, N)) < p
mask = np.triu(mask, k=1)
for i in range(N):
    mask[min(i, (i + 1) % N), max(i, (i + 1) % N)] = True
W = np.where(mask, rng.uniform(0.2, 1.0, size=(N, N)), 0.0)
W = W + W.T
M = int(np.count_nonzero(np.triu(W, k=1)))
D = 2 * M
density = 2.0 * M / (N * (N - 1))
"""

    code_timing = graph_gen + f"""
trial_times = []
P_nxn = None
for _ in range({num_trials}):
    t0 = time.perf_counter()
    P_nxn = szegedy_infinite_time_average(W, init="incoherent_ports", normalization="target_degree")
    trial_times.append(time.perf_counter() - t0)
assert P_nxn is not None and P_nxn.shape == (N, N)
ru = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
rss_mb = ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0
print(json.dumps({{"M": M, "D": D, "density": density, "trial_times": trial_times, "rss_mb": rss_mb}}))
"""

    code_mem = graph_gen + """
tracemalloc.start()
P_nxn = szegedy_infinite_time_average(W, init="incoherent_ports", normalization="target_degree")
_, peak_nxn = tracemalloc.get_traced_memory()
tracemalloc.stop()
assert P_nxn.shape == (N, N)
print(json.dumps({"nxn_peak_mb": peak_nxn / (1024.0 * 1024.0)}))
"""

    res_t = _run_sub(code_timing)
    res_m = _run_sub(code_mem)

    M = int(res_t["M"])  # type: ignore[arg-type]
    D = int(res_t["D"])  # type: ignore[arg-type]
    density = float(res_t["density"])  # type: ignore[arg-type]
    t_stats = summarize_samples(res_t["trial_times"])  # type: ignore[arg-type]
    rss_peak_mb = float(res_t["rss_mb"])  # type: ignore[arg-type]
    nxn_peak_mb = float(res_m["nxn_peak_mb"])  # type: ignore[arg-type]

    t_schur = float("nan")
    peak_schur_mb = float("nan")
    frob_err = float("nan")
    schur_checked = False

    if N <= 60:
        schur_checked = True
        code_schur = graph_gen + """
from dtqw.graph import from_adjacency_matrix
from dtqw.operators import build_evolution_operator
from dtqw.walk import infinite_time_average

P_nxn = szegedy_infinite_time_average(W, init="incoherent_ports", normalization="target_degree")
g_tmp = from_adjacency_matrix(W)
t0 = time.perf_counter()
U, _, _, sp = build_evolution_operator(g_tmp, coin="weighted_grover")
P_schur = infinite_time_average(U, sp, init="incoherent_ports", normalization="target_degree", graph=g_tmp)
t_schur = time.perf_counter() - t0
frob_err = float(np.linalg.norm(P_nxn - P_schur, ord="fro"))

tracemalloc.start()
U2, _, _, sp2 = build_evolution_operator(g_tmp, coin="weighted_grover")
_ = infinite_time_average(U2, sp2, init="incoherent_ports", normalization="target_degree", graph=g_tmp)
_, peak_s = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(json.dumps({"schur_time_sec": t_schur, "schur_peak_mb": peak_s / (1024.0 * 1024.0), "frob_err": frob_err}))
"""
        res_s = _run_sub(code_schur)
        t_schur = float(res_s["schur_time_sec"])  # type: ignore[arg-type]
        peak_schur_mb = float(res_s["schur_peak_mb"])  # type: ignore[arg-type]
        frob_err = float(res_s["frob_err"])  # type: ignore[arg-type]

    return {
        "N": N,
        "M": M,
        "D": D,
        "density": density,
        "num_trials": num_trials,
        "nxn_time_sec": t_stats["median"],
        "nxn_time_median_sec": t_stats["median"],
        "nxn_time_iqr_sec": t_stats["iqr"],
        "nxn_time_mean_sec": t_stats["mean"],
        "nxn_time_std_sec": t_stats["std"],
        "nxn_peak_mb": nxn_peak_mb,
        "process_rss_peak_mb": rss_peak_mb,
        "isolated_subprocess": True,
        "tracemalloc_disabled_during_timing": True,
        "schur_cross_checked": schur_checked,
        "schur_cross_check_max_N": 60,
        "schur_time_sec": t_schur,
        "schur_peak_mb": peak_schur_mb,
        "schur_dense_est_gb": (D * D * 16.0) / (1024.0 ** 3),
        "frob_err_vs_schur": frob_err,
    }


def run_scaling_benchmark(num_trials: int = 5) -> pd.DataFrame:
    print(f"[2/6] Running isolated-subprocess N x N Szegedy scalability benchmark (N = 60, 200, 500, 1000; {num_trials} trials each)...")
    rows = []
    for idx, N in enumerate((60, 200, 500, 1000)):
        rows.append(_run_isolated_scaling_worker(N=N, seed=42 + idx, num_trials=num_trials))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "scaling_benchmark.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
    ax = axes[0]
    ax.loglog(df["N"], df["nxn_time_median_sec"], "o-", color="#2b6cb0", lw=2.2, ms=6.5, label=f"$N\\times N$ Szegedy median ({num_trials} trials)")
    n_arr = df["N"].to_numpy(dtype=float)
    ref_n3 = float(df.loc[df["N"] == 200, "nxn_time_median_sec"].iloc[0]) * (n_arr / 200.0) ** 3
    ax.loglog(n_arr, ref_n3, ":", color="#64748b", lw=1.4, label="$O(N^3)$ reference")
    d_arr = df["D"].to_numpy(dtype=float)
    t60_s = float(df.loc[df["N"] == 60, "schur_time_sec"].iloc[0])
    d60 = float(df.loc[df["N"] == 60, "D"].iloc[0])
    ax.scatter([60], [t60_s], s=65, marker="s", color="#c53030", zorder=4, label="Dense $D\\times D$ Schur (checked $N\\leq 60$)")
    ax.loglog(n_arr, t60_s * (d_arr / d60) ** 3, "--", color="#c53030", alpha=0.65, lw=1.6, label="Dense $D\\times D$ Schur ($O(D^3)$ extrap.)")
    ax.set_xlabel("Number of vertices $N$ (density $\\approx 12\\%$)")
    ax.set_ylabel("Wall-clock runtime (s)")
    ax.set_title("(a) Exact $\\bar{P}(\\infty)$ Runtime Scaling", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=8.0, loc="upper left")

    ax = axes[1]
    ax.loglog(df["N"], df["nxn_peak_mb"], "o-", color="#0d9488", lw=2.2, ms=6.5, label="$N\\times N$ Szegedy tracemalloc peak")
    ax.loglog(df["N"], df["process_rss_peak_mb"], "d-.", color="#2563eb", lw=1.8, ms=5.5, label="Process RSS peak (getrusage)")
    ax.loglog(df["N"], df["schur_dense_est_gb"] * 1024.0, "--", color="#c53030", lw=1.8, label="Single dense $D\\times D$ complex128 matrix")
    ax.axhline(16 * 1024.0, color="#64748b", ls=":", lw=1.2, label="16 GB RAM ceiling")
    ax.set_xlabel("Number of vertices $N$ (density $\\approx 12\\%$)")
    ax.set_ylabel("Memory (MB)")
    ax.set_title("(b) Memory Footprint: $O(N^2)$ vs. $O(D^2)$", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=7.8, loc="upper left")

    fig.suptitle("Exact $N\\times N$ Szegedy Solver Scaling (Zero Dense $D\\times D$ Allocation)", fontweight="bold", y=1.03)
    fig.savefig(OUT_DIR / "scaling_nxn_vs_schur.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return df


# ---------------------------------------------------------------------------
# 3. Phase-Grover Continuity Check around theta = pi
# ---------------------------------------------------------------------------


def run_phase_grover_continuity(g_ms: CommunityGraph, g_stage1: CommunityGraph) -> pd.DataFrame:
    print("[3/6] Running Phase-Grover continuity sweep around theta = pi...")
    fine_offsets = [(-10.0 ** (-k)) for k in range(1, 7)] + [(10.0 ** (-k)) for k in range(6, 0, -1)]
    coarse_thetas = [c * np.pi for c in (0.125, 0.25, 0.5, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 1.75)]

    rows = []
    for graph_name, g in [("multiscale_5_15_40", g_ms), ("equity_stage1", g_stage1)]:
        U_pi, _, _, sp = build_evolution_operator(g, coin="weighted_phase_grover", phase_theta=np.pi)
        spec_pi = spectral_decomposition_unitary(U_pi)
        P_pi = infinite_time_average(U_pi, sp, normalization="target_degree", spectrum=spec_pi, graph=g)
        deg_pi = eigenvalue_degeneracy_summary(U_pi, spectrum=spec_pi).num_distinct
        Pi_dp, _, _, _, _ = build_explicit_dark_projectors(g)

        all_points = [("coarse", th) for th in coarse_thetas] + [("fine", np.pi + eps) for eps in fine_offsets]
        for grid_type, th in all_points:
            U_th, _, _, _ = build_evolution_operator(g, coin="weighted_phase_grover", phase_theta=float(th))
            spec_th = spectral_decomposition_unitary(U_th)
            P_th = infinite_time_average(U_th, sp, normalization="target_degree", spectrum=spec_th, graph=g)
            deg_th = eigenvalue_degeneracy_summary(U_th, spectrum=spec_th).num_distinct
            dark_inv_err = float(np.linalg.norm(U_th @ Pi_dp - Pi_dp, ord="fro"))
            frob_diff = float(np.linalg.norm(P_th - P_pi, ord="fro"))
            max_diff = float(np.max(np.abs(P_th - P_pi)))
            rows.append(
                {
                    "graph": graph_name,
                    "grid": grid_type,
                    "theta": float(th),
                    "theta_over_pi": float(th / np.pi),
                    "abs_delta_theta": float(abs(th - np.pi)),
                    "frob_diff_from_pi": frob_diff,
                    "max_diff_from_pi": max_diff,
                    "distinct_evals": int(deg_th),
                    "distinct_evals_at_pi": int(deg_pi),
                    "hilbert_dim": int(sp.dim),
                    "dark_plus_invariance_err": dark_inv_err,
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "phase_grover_continuity.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), constrained_layout=True)

    # Panel (a): Log-log continuity ||P(pi +/- eps) - P(pi)||_F vs |theta - pi|
    ax = axes[0]
    for gname, col, marker, lbl in [
        ("multiscale_5_15_40", "#2b6cb0", "o", "Multiscale [5, 15, 40]"),
        ("equity_stage1", "#c53030", "s", "Equity Stage 1 (N=60, D=490)"),
    ]:
        sub = df[(df["graph"] == gname) & (df["grid"] == "fine") & (df["theta"] > np.pi)].sort_values("abs_delta_theta")
        ax.loglog(sub["abs_delta_theta"], np.maximum(sub["frob_diff_from_pi"], 1e-16), f"{marker}-", color=col, lw=2.0, ms=5.5, label=f"{lbl} ($\\pi + \\epsilon$)")
        sub_m = df[(df["graph"] == gname) & (df["grid"] == "fine") & (df["theta"] < np.pi)].sort_values("abs_delta_theta")
        ax.loglog(sub_m["abs_delta_theta"], np.maximum(sub_m["frob_diff_from_pi"], 1e-16), f"{marker}:", color=col, lw=1.4, ms=4.5, alpha=0.75, label=f"{lbl} ($\\pi - \\epsilon$)")
    ax.set_xlabel("$|\\theta - \\pi|$")
    ax.set_ylabel("$\\|\\bar{P}(\\infty; \\theta) - \\bar{P}(\\infty; \\pi)\\|_F$")
    ax.set_title("(a) Smooth Continuity as $\\theta \\to \\pi$ (No Jump)", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=7.8)

    # Panel (b): Coarse sweep over (0, 2*pi) showing distinct evals & Frobenius difference
    ax = axes[1]
    sub_s1 = df[(df["graph"] == "equity_stage1") & (df["grid"] == "coarse")].sort_values("theta_over_pi")
    sub_ms = df[(df["graph"] == "multiscale_5_15_40") & (df["grid"] == "coarse")].sort_values("theta_over_pi")
    l1 = ax.plot(sub_s1["theta_over_pi"], sub_s1["frob_diff_from_pi"], "s-", color="#c53030", lw=2.0, ms=5.5, label="Stage 1 $\\|\\bar{P}(\\theta)-\\bar{P}(\\pi)\\|_F$")
    l2 = ax.plot(sub_ms["theta_over_pi"], sub_ms["frob_diff_from_pi"], "o-", color="#2b6cb0", lw=2.0, ms=5.5, label="[5,15,40] $\\|\\bar{P}(\\theta)-\\bar{P}(\\pi)\\|_F$")
    ax.set_xlabel("Phase angle $\\theta / \\pi$")
    ax.set_ylabel("$\\|\\bar{P}(\\infty; \\theta) - \\bar{P}(\\infty; \\pi)\\|_F$")
    ax.grid(True, ls=":", color="#e2e8f0")

    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color("#0f766e")
    l3 = ax2.plot(sub_s1["theta_over_pi"], sub_s1["distinct_evals"], "^--", color="#0f766e", lw=1.6, ms=5.0, label="Stage 1 distinct evals (120$\\to$121)")
    ax2.set_ylabel("Distinct eigenvalues (Stage 1)", color="#0f766e")
    ax2.tick_params(axis="y", labelcolor="#0f766e")
    ax2.set_ylim(118.5, 122.5)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], frameon=True, facecolor="white", fontsize=7.6, loc="lower center")
    ax.set_title("(b) Global $\\theta \\in (0, 2\\pi)$ Variation & Degeneracy Lift", fontweight="bold")

    fig.suptitle("Rank-1 Weighted Phase-Grover Continuity & Dark-Subspace Invariance Check", fontweight="bold", y=1.03)
    fig.savefig(OUT_DIR / "phase_grover_continuity.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return df


# ---------------------------------------------------------------------------
# 4. Self-Loop / Lazy Sweep (alpha in [0, 1], p_lazy = alpha / (1 + alpha))
# ---------------------------------------------------------------------------


def run_self_loop_lazy_sweep(g_stage1: CommunityGraph) -> pd.DataFrame:
    print("[4/6] Running self-loop / lazy sweep (alpha in [0, 1], p_lazy in [0, 0.5])...")
    alphas = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    ms_graphs = [build_multiscale_network((5, 15, 40), seed=s, weighted=True)[0] for s in range(5)]

    rows = []
    for alpha in alphas:
        p_lazy = alpha / (1.0 + alpha)

        # Stage 1 equity graph
        g1_a = add_lazy_self_loops(g_stage1, self_loop_alpha=alpha)
        comp1 = szegedy_infinite_time_average(g1_a, init="incoherent_ports", normalization="target_degree", return_components=True)
        evals1 = comp1.spectrum.eigenvalues
        gap1 = float(1.0 - evals1[-2])
        sc1 = _score_matrix_strict(comp1.P_total, g1_a)
        bright_w1 = float(np.mean((comp1.P_raw_perron + comp1.P_raw_bright_interior + comp1.P_raw_bright_minus_one).sum(axis=1)))
        dark_p1 = float(np.mean(comp1.P_raw_dark_plus.sum(axis=1)))
        dark_m1 = float(np.mean(comp1.P_raw_dark_minus.sum(axis=1)))
        rows.append(
            {
                "graph": "equity_stage1",
                "alpha": alpha,
                "p_lazy": p_lazy,
                "spectral_gap_TW": gap1,
                "bright_share": bright_w1,
                "dark_plus_share": dark_p1,
                "dark_minus_share": dark_m1,
                "dark_total_share": dark_p1 + dark_m1,
                "ari": sc1["ari"],
                "worst_f1": sc1["worst_f1"],
                "macro_f1": sc1["macro_f1"],
            }
        )

        # Multiscale [5, 15, 40] (5-seed average)
        gaps, bws, dps, dms, aris, wf1s, mf1s = [], [], [], [], [], [], []
        for gm in ms_graphs:
            gm_a = add_lazy_self_loops(gm, self_loop_alpha=alpha)
            cm = szegedy_infinite_time_average(gm_a, init="incoherent_ports", normalization="target_degree", return_components=True)
            gaps.append(float(1.0 - cm.spectrum.eigenvalues[-2]))
            bws.append(float(np.mean((cm.P_raw_perron + cm.P_raw_bright_interior + cm.P_raw_bright_minus_one).sum(axis=1))))
            dps.append(float(np.mean(cm.P_raw_dark_plus.sum(axis=1))))
            dms.append(float(np.mean(cm.P_raw_dark_minus.sum(axis=1))))
            scm = _score_matrix_strict(cm.P_total, gm_a)
            aris.append(scm["ari"])
            wf1s.append(scm["worst_f1"])
            mf1s.append(scm["macro_f1"])
        rows.append(
            {
                "graph": "multiscale_5_15_40",
                "alpha": alpha,
                "p_lazy": p_lazy,
                "spectral_gap_TW": float(np.mean(gaps)),
                "bright_share": float(np.mean(bws)),
                "dark_plus_share": float(np.mean(dps)),
                "dark_minus_share": float(np.mean(dms)),
                "dark_total_share": float(np.mean(dps) + np.mean(dms)),
                "ari": float(np.mean(aris)),
                "worst_f1": float(np.mean(wf1s)),
                "macro_f1": float(np.mean(mf1s)),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "self_loop_lazy_sweep.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8), constrained_layout=True)
    sub_ms = df[df["graph"] == "multiscale_5_15_40"]
    sub_s1 = df[df["graph"] == "equity_stage1"]

    def _add_plazy_top_axis(ax):
        ax_top = ax.twiny()
        ax_top.spines["top"].set_visible(True)
        ax_top.set_xlim(ax.get_xlim())
        ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
        ax_top.set_xticks(ticks)
        ax_top.set_xticklabels([f"{t / (1 + t):.2f}" for t in ticks], fontsize=7.8)
        ax_top.set_xlabel("Effective self-loop weight share $p_{\\mathrm{lazy}} = \\alpha/(1+\\alpha)$", fontsize=8.5, labelpad=4)

    # Panel (a): Spectral gap of T_W
    ax = axes[0]
    ax.plot(sub_ms["alpha"], sub_ms["spectral_gap_TW"], "o-", color="#2b6cb0", lw=2.0, ms=5.5, label="Multiscale [5, 15, 40]")
    ax.plot(sub_s1["alpha"], sub_s1["spectral_gap_TW"], "s-", color="#c53030", lw=2.0, ms=5.5, label="Equity Stage 1 (N=60)")
    ax.set_xlabel("Strength-scaled self-loop $\\alpha$ ($w_{ii} = \\alpha s_i$)")
    ax.set_ylabel("Spectral gap $1 - \\lambda_2(T_W)$")
    ax.set_title("(a) $T_W$ Spectral Gap Contraction", fontweight="bold", pad=12)
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=8.0)
    _add_plazy_top_axis(ax)

    # Panel (b): Bright vs Dark (+1 and -1) probability mass share
    ax = axes[1]
    ax.plot(sub_s1["alpha"], sub_s1["bright_share"], "s-", color="#2b6cb0", lw=2.0, ms=5.2, label="Stage 1: Bright share")
    ax.plot(sub_s1["alpha"], sub_s1["dark_plus_share"], "^-", color="#0d9488", lw=2.0, ms=5.2, label="Stage 1: $+1$-Dark share")
    ax.plot(sub_s1["alpha"], sub_s1["dark_minus_share"], "v-", color="#c53030", lw=2.0, ms=5.2, label="Stage 1: $-1$-Dark share")
    ax.plot(sub_ms["alpha"], sub_ms["dark_total_share"], "o--", color="#7c3aed", lw=1.7, ms=4.8, label="[5,15,40]: Total Dark share")
    ax.set_xlabel("Strength-scaled self-loop $\\alpha$")
    ax.set_ylabel("Mean raw probability mass share")
    ax.set_ylim(0.0, 0.85)
    ax.set_title("(b) Bright vs. Dark Subspace Mass", fontweight="bold", pad=12)
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=7.6)
    _add_plazy_top_axis(ax)

    # Panel (c): ARI & Worst-F1 (zero clipped points)
    ax = axes[2]
    ax.plot(sub_s1["alpha"], sub_s1["ari"], "s-", color="#c53030", lw=2.0, ms=5.2, label="Stage 1 ARI")
    ax.plot(sub_s1["alpha"], sub_s1["worst_f1"], "s--", color="#f97316", lw=1.8, ms=4.8, label="Stage 1 Worst-F1")
    ax.plot(sub_ms["alpha"], sub_ms["ari"], "o-", color="#2b6cb0", lw=2.0, ms=5.2, label="[5,15,40] ARI")
    ax.plot(sub_ms["alpha"], sub_ms["worst_f1"], "o--", color="#0d9488", lw=1.8, ms=4.8, label="[5,15,40] Worst-F1")
    min_c = min(
        float(sub_s1["ari"].min()),
        float(sub_s1["worst_f1"].min()),
        float(sub_ms["ari"].min()),
        float(sub_ms["worst_f1"].min()),
    )
    ax.set_xlabel("Strength-scaled self-loop $\\alpha$")
    ax.set_ylabel("Score")
    ax.set_ylim(max(0.0, min(0.65, min_c - 0.05)), 1.03)
    ax.set_title("(c) Recovery Stability vs. $\\alpha$ ($p_{\\mathrm{lazy}}$)", fontweight="bold", pad=12)
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=7.6, loc="lower left")
    _add_plazy_top_axis(ax)

    fig.suptitle("Self-Loop / Lazy Weighted Grover Sweep ($w_{ii}=\\alpha s_i$, $p_{\\mathrm{lazy}}=\\alpha/(1+\\alpha) \\in [0, 0.5]$)", fontweight="bold", y=1.04)
    fig.savefig(OUT_DIR / "self_loop_lazy_sweep.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return df


# ---------------------------------------------------------------------------
# 5. Upward Multi-Edge Inter-Cluster Coupling Stress Test
# ---------------------------------------------------------------------------


def run_bridge_coupling_collapse(num_seeds: int = 15) -> pd.DataFrame:
    print(f"[5/6] Running upward multi-edge inter-cluster coupling sweep ({num_seeds} seeds, intra=(0.6, 1.0))...")
    ratios = [0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0]
    rows = []

    for r in ratios:
        rec = {
            "total_cut_ratio": [],
            "reff_comp_small": [],
            "reff_comp_large": [],
            "reff_comp_inter": [],
            "dark_leakage_small": [],
            "dark_plus_leakage_small": [],
            "grover_ari": [],
            "grover_worst_f1": [],
            "direct_ari": [],
            "direct_worst_f1": [],
            "crw3_ari": [],
            "crw3_worst_f1": [],
        }
        for seed in range(num_seeds):
            # Consistent intra_weight_range=(0.6, 1.0), inter_weight_range=(0.6*r, 1.0*r) -> mean ratio == r
            g_base, _ = build_multiscale_network(
                (5, 15, 40),
                seed=seed,
                weighted=True,
                intra_weight_range=(0.6, 1.0),
                inter_weight_range=(0.6 * r, 1.0 * r),
            )
            comm = g_base.node_to_community
            _, _, R_eff = compute_effective_resistances(g_base.weights)

            small_vals, large_vals, inter_vals = [], [], []
            intra_sum, inter_sum = 0.0, 0.0
            for u, v in g_base.edges:
                if u == v:
                    continue
                w_uv = float(g_base.weights[u, v])
                val = 1.0 - w_uv * float(R_eff[u, v])
                if comm[u] == comm[v]:
                    intra_sum += w_uv
                    if comm[u] == 0:
                        small_vals.append(val)
                    elif comm[u] == 2:
                        large_vals.append(val)
                else:
                    inter_sum += w_uv
                    inter_vals.append(val)
            rec["total_cut_ratio"].append(inter_sum / max(intra_sum, 1e-15))
            rec["reff_comp_small"].append(float(np.mean(small_vals)))
            rec["reff_comp_large"].append(float(np.mean(large_vals)))
            rec["reff_comp_inter"].append(float(np.mean(inter_vals)))

            comp = szegedy_infinite_time_average(
                g_base, init="incoherent_ports", normalization="target_degree", return_components=True
            )
            P_dark = comp.P_raw_dark_plus + comp.P_raw_dark_minus
            in_small = comm == 0
            leak_tot = float(P_dark[np.ix_(in_small, ~in_small)].sum()) / max(float(P_dark[in_small, :].sum()), 1e-15)
            leak_p = float(comp.P_raw_dark_plus[np.ix_(in_small, ~in_small)].sum()) / max(
                float(comp.P_raw_dark_plus[in_small, :].sum()), 1e-15
            )
            rec["dark_leakage_small"].append(leak_tot)
            rec["dark_plus_leakage_small"].append(leak_p)

            sc_g = _score_matrix_strict(comp.P_total, g_base)
            sc_w = _score_matrix_strict(g_base.weights, g_base)

            T_crw = classical_rw_transition_matrix(g_base, use_edge_weights=True)
            P_c3 = normalize_transition_matrix(
                (T_crw + T_crw @ T_crw + T_crw @ T_crw @ T_crw) / 3.0,
                g_base.degrees,
                normalization="target_degree",
                strengths=g_base.strengths,
            )
            sc_c = _score_matrix_strict(P_c3, g_base)

            rec["grover_ari"].append(sc_g["ari"])
            rec["grover_worst_f1"].append(sc_g["worst_f1"])
            rec["direct_ari"].append(sc_w["ari"])
            rec["direct_worst_f1"].append(sc_w["worst_f1"])
            rec["crw3_ari"].append(sc_c["ari"])
            rec["crw3_worst_f1"].append(sc_c["worst_f1"])

        row = {"w_out_over_w_in": r}
        for k, vals in rec.items():
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_std"] = float(np.std(vals))
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "bridge_coupling_collapse.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), constrained_layout=True)
    x = df["w_out_over_w_in"].to_numpy()

    # Panel (a): 1 - w_e R_eff(e) on intra small, intra large, and inter bridges
    ax = axes[0]
    ax.semilogx(x, df["reff_comp_small_mean"], "o-", color="#e11d48", lw=2.0, ms=5.5, label="Intra Small ($n=5$, $K_5$)")
    ax.semilogx(x, df["reff_comp_large_mean"], "^-", color="#2563eb", lw=2.0, ms=5.5, label="Intra Large ($n=40$, WS)")
    ax.semilogx(x, df["reff_comp_inter_mean"], "s--", color="#0f766e", lw=2.0, ms=5.5, label="Inter-cluster bridges")
    ax.set_xlabel("Inter-cluster coupling ratio $w_{\\mathrm{out}} / w_{\\mathrm{in}}$")
    ax.set_ylabel("Mean $+1$-Dark edge support $1 - w_e R_{\\mathrm{eff}}(e)$")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("(a) $+1$-Dark Effective Resistance Support", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=8.0)

    # Panel (b): Dark-subspace leakage out of small cluster
    ax = axes[1]
    ax.semilogx(x, df["dark_leakage_small_mean"], "o-", color="#7c3aed", lw=2.0, ms=5.5, label="Total Dark leakage ($C_5 \\to \\overline{C}_5$)")
    ax.semilogx(x, df["dark_plus_leakage_small_mean"], "s--", color="#0d9488", lw=2.0, ms=5.2, label="$+1$-Dark leakage ($C_5 \\to \\overline{C}_5$)")
    ax.fill_between(
        x,
        np.clip(df["dark_leakage_small_mean"] - df["dark_leakage_small_std"], 0, 1),
        np.clip(df["dark_leakage_small_mean"] + df["dark_leakage_small_std"], 0, 1),
        color="#7c3aed",
        alpha=0.14,
    )
    ax.set_xlabel("Inter-cluster coupling ratio $w_{\\mathrm{out}} / w_{\\mathrm{in}}$")
    ax.set_ylabel("Boundary leakage fraction from $n=5$ cluster")
    ax.set_title("(b) Dark-Subspace Boundary Leakage", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=8.0)

    # Panel (c): ARI & Worst-F1 collapse curve
    ax = axes[2]
    ax.semilogx(x, df["grover_worst_f1_mean"], "o-", color="#c53030", lw=2.2, ms=5.5, label="Weighted Grover Worst-F1")
    ax.semilogx(x, df["grover_ari_mean"], "o:", color="#ef4444", lw=1.6, ms=4.5, label="Weighted Grover ARI")
    ax.semilogx(x, df["direct_worst_f1_mean"], "s--", color="#334155", lw=1.8, ms=5.0, label="Direct $W$ Worst-F1")
    ax.semilogx(x, df["crw3_worst_f1_mean"], "^-.", color="#0d9488", lw=1.8, ms=5.0, label="Classical RW ($T=3$) Worst-F1")
    ax.set_xlabel("Inter-cluster coupling ratio $w_{\\mathrm{out}} / w_{\\mathrm{in}}$")
    ax.set_ylabel("Score")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("(c) Critical Coupling Breakdown Threshold", fontweight="bold")
    ax.grid(True, which="both", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=7.8, loc="lower left")

    fig.suptitle(f"Upward Multi-Edge Inter-Cluster Coupling Stress Test ([5, 15, 40], {num_seeds} Seeds)", fontweight="bold", y=1.03)
    fig.savefig(OUT_DIR / "bridge_coupling_collapse.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return df


# ---------------------------------------------------------------------------
# 6. Classical Lazy Random Walk Referee-Blocker Baseline (Strict A_ii = 0)
# ---------------------------------------------------------------------------


def _eval_rw_grid_on_graphs(
    graphs: list[CommunityGraph],
    T_values: list[int],
    gammas: list[float],
    benchmark_name: str,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, object]]:
    # Weighted Grover reference
    wg_scores = []
    for g in graphs:
        P_wg = szegedy_infinite_time_average(g, init="incoherent_ports", normalization="target_degree")
        wg_scores.append(_score_matrix_strict(P_wg, g))
    wg_summary = {
        k: float(np.mean([s[k] for s in wg_scores])) for k in wg_scores[0].keys()
    }
    wg_summary.update({f"{k}_std": float(np.std([s[k] for s in wg_scores])) for k in wg_scores[0].keys()})

    distinct_configs, grid_meta = deduplicated_lazy_rw_grid(T_values, gammas, ("instantaneous", "cesaro"))
    distinct_set = set(distinct_configs)

    rows = []
    for gamma in gammas:
        for mode in ("instantaneous", "cesaro"):
            # Only evaluate distinct (gamma, mode, T) configurations (e.g., 73 instead of 84)
            target_Ts = [T for T in T_values if (float(gamma), mode, int(T)) in distinct_set]
            if not target_Ts:
                continue
            max_T = max(target_Ts)
            acc_by_T: dict[int, list[dict[str, float]]] = {T: [] for T in target_Ts}
            for g in graphs:
                P_rw = classical_rw_transition_matrix(g, use_edge_weights=True)
                N = g.num_nodes
                P_step = gamma * np.eye(N, dtype=float) + (1.0 - gamma) * P_rw
                curr = np.eye(N, dtype=float)
                csum = np.zeros((N, N), dtype=float)
                for t in range(1, max_T + 1):
                    curr = curr @ P_step
                    csum += curr
                    if t in acc_by_T:
                        M_raw = curr if mode == "instantaneous" else (csum / float(t))
                        M_norm = normalize_transition_matrix(
                            M_raw, g.degrees, normalization="target_degree", strengths=g.strengths
                        )
                        acc_by_T[t].append(_score_matrix_strict(M_norm, g))
            for T in target_Ts:
                sc_list = acc_by_T[T]
                row = {
                    "benchmark": benchmark_name,
                    "gamma": gamma,
                    "mode": mode,
                    "T": T,
                    "column_scale": "strength",
                    "oracle": False,
                }
                for k in sc_list[0].keys():
                    row[k] = float(np.mean([s[k] for s in sc_list]))
                    row[f"{k}_std"] = float(np.std([s[k] for s in sc_list]))
                rows.append(row)

    return pd.DataFrame(rows), wg_summary, grid_meta


def run_classical_lazy_rw_baseline(g_stage1: CommunityGraph) -> tuple[pd.DataFrame, dict]:
    print("[6/6] Running Classical RW & Classical Lazy RW referee-blocker baseline (strict A_ii = 0)...")
    T_values = [1, 2, 3, 5, 10, 15, 30]
    gammas = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]

    ms_graphs = [build_multiscale_network((5, 15, 40), seed=s, weighted=True)[0] for s in range(15)]
    df_ms, wg_ms, grid_meta = _eval_rw_grid_on_graphs(ms_graphs, T_values, gammas, "multiscale_5_15_40")
    df_s1, wg_s1, _ = _eval_rw_grid_on_graphs([g_stage1], T_values, gammas, "equity_stage1")

    df_all = pd.concat([df_ms, df_s1], ignore_index=True)
    df_all.to_csv(OUT_DIR / "classical_lazy_rw_baseline.csv", index=False)

    # Plot 2x2: Top row [5, 15, 40] (ARI & Worst-F1 vs T across gammas), Bottom row Stage 1 (ARI & Worst-F1)
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.0), constrained_layout=True)
    cmap_g = {
        0.0: ("#0f172a", "o", "-"),
        0.1: ("#2563eb", "s", "--"),
        0.3: ("#0d9488", "^", "-."),
        0.5: ("#16a34a", "D", ":"),
        0.7: ("#d97706", "v", "--"),
        0.9: ("#9333ea", "P", "-."),
    }

    for row_idx, (bname, df_b, wg_b, title_pfx) in enumerate(
        [
            ("multiscale_5_15_40", df_ms, wg_ms, "Multiscale [5, 15, 40] (15 seeds)"),
            ("equity_stage1", df_s1, wg_s1, "Equity Stage 1 (N=60, D=490)"),
        ]
    ):
        sub_ces = df_b[df_b["mode"] == "cesaro"]
        sub_inst = df_b[df_b["mode"] == "instantaneous"]
        t1_ref = df_b[df_b["T"] == 1].iloc[0]

        for col_idx, (metric, ylabel) in enumerate([("ari", "Global Spectral ARI ($A_{ii}=0$)"), ("worst_f1", "Worst-Community F1 ($A_{ii}=0$)")]):
            ax = axes[row_idx, col_idx]
            for gamma in gammas:
                col, marker, ls = cmap_g[gamma]
                s_c = sub_ces[sub_ces["gamma"] == gamma].sort_values("T")
                ts_plot = np.concatenate([[1], s_c["T"].to_numpy()])
                ys_plot = np.concatenate([[float(t1_ref[metric])], s_c[metric].to_numpy()])
                lbl = f"CRW $\\gamma={gamma:g}$ (Cesàro)" if gamma > 0 else "Std CRW $\\gamma=0$ (Cesàro)"
                ax.plot(ts_plot, ys_plot, marker=marker, ls=ls, color=col, lw=1.6, ms=4.5, label=lbl)
            # Also overlay instantaneous std CRW curve (gamma=0.0)
            s_i0 = sub_inst[sub_inst["gamma"] == 0.0].sort_values("T")
            ax.plot(s_i0["T"], s_i0[metric], "x:", color="#64748b", lw=1.3, ms=5.0, label="Std CRW $P^T$ (inst.)")

            ax.axhline(
                wg_b[metric],
                color="#c53030",
                ls="-",
                lw=2.4,
                label=f"Weighted Grover $\\bar{{P}}(\\infty)$ ({wg_b[metric]:.3f})",
            )
            ax.set_xscale("log")
            ax.set_xticks(T_values)
            ax.set_xticklabels([str(t) for t in T_values])
            ax.set_xlabel("Stopping horizon $T$")
            ax.set_ylabel(ylabel)
            # Dynamic lower limit so ZERO data points (including 0.333 or lower) are clipped
            min_data = min(float(df_b[metric].min()), float(wg_b[metric]))
            y_lo = max(0.0, min(0.25 if row_idx == 0 else 0.70, min_data - 0.06))
            ax.set_ylim(y_lo, 1.04)
            ax.set_title(f"{title_pfx} — {ylabel}", fontweight="bold")
            ax.grid(True, which="both", ls=":", color="#e2e8f0")
            ax.legend(
                frameon=True,
                facecolor="white",
                framealpha=0.95,
                fontsize=7.3,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.18),
                ncol=2,
            )

    fig.suptitle("Referee-Blocker Baseline: Weighted Grover $\\bar{P}(\\infty)$ vs. Classical RW & Lazy RW ($P_{\\mathrm{lazy}}(\\gamma)$, strict $A_{ii}=0$)", fontweight="bold", y=1.02)
    fig.savefig(OUT_DIR / "classical_lazy_rw_baseline.png", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    summary = {
        "grid_deduplication": grid_meta,
        "multiscale_5_15_40": {
            "weighted_grover": {**wg_ms, "column_scale": "degree", "oracle": False},
            "best_crw_any_gamma_T_by_worst_f1": {**df_ms.loc[df_ms["worst_f1"].idxmax()].to_dict(), "oracle": True},
            "best_crw_any_gamma_T_by_ari": {**df_ms.loc[df_ms["ari"].idxmax()].to_dict(), "oracle": True},
        },
        "equity_stage1": {
            "weighted_grover": {**wg_s1, "column_scale": "degree", "oracle": False},
            "best_crw_any_gamma_T_by_worst_f1": {**df_s1.loc[df_s1["worst_f1"].idxmax()].to_dict(), "oracle": True},
            "best_crw_any_gamma_T_by_ari": {**df_s1.loc[df_s1["ari"].idxmax()].to_dict(), "oracle": True},
        },
    }
    return df_all, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load Stage 1 & Stage 2 equity graphs strictly separated
    returns_df, communities, sector_names = load_or_download_sector_returns(cache_path=PROJECT_ROOT / DEFAULT_CACHE_PATH)
    tickers = list(returns_df.columns)
    g_stage1, _ = build_stage1_denoised_graph(
        returns_df, communities=communities, top_k=6, gamma=2.0,
        market_removal="residualize", port_ordering="weight_desc",
        node_names=tickers, community_names=sector_names,
    )
    g_stage2, _ = build_partial_corr_graph(
        returns_df, communities=communities, top_k=6,
        port_ordering="weight_desc", node_names=tickers, community_names=sector_names,
    )
    g_ms, _ = build_multiscale_network((5, 15, 40), seed=0, weighted=True)

    identities = run_identity_and_init_audit(g_ms, g_stage1, g_stage2)
    df_scale = run_scaling_benchmark()
    df_pg = run_phase_grover_continuity(g_ms, g_stage1)
    df_sl = run_self_loop_lazy_sweep(g_stage1)
    bridge_num_seeds = 15
    df_br = run_bridge_coupling_collapse(num_seeds=bridge_num_seeds)
    df_lazy, lazy_summary = run_classical_lazy_rw_baseline(g_stage1)

    identities["provenance"] = provenance_metadata(
        "run_pre_expose_verification.py",
        seeds={"scaling_seed": 42, "cluster_seed": 42, "bridge_seeds": bridge_num_seeds, "lazy_rw_ms_seeds": 15},
        extra={
            "scaling_num_trials": 5,
            "scaling_isolated_subprocess": True,
            "schur_cross_check_max_N": 60,
            "stage2_negative_handling": "clip_zero",
            "crw_include_t0": False,
        },
    )
    identities["scaling_benchmark"] = df_scale.to_dict(orient="records")
    identities["lazy_rw_baseline_summary"] = lazy_summary
    with open(OUT_DIR / "verification_summary.json", "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(identities), fh, indent=2)

    print("\n" + "=" * 96)
    print("PRE-EXPOSE VERIFICATION SUITE COMPLETE")
    print("=" * 96)
    print("\n--- Scaling Benchmark (N x N Szegedy Solver, Isolated Subprocesses) ---")
    print(df_scale.to_string(index=False))
    print(f"\n--- Upward Multi-Edge Coupling Collapse ([5, 15, 40], {bridge_num_seeds} seeds) ---")
    print(
        df_br[
            [
                "w_out_over_w_in",
                "reff_comp_small_mean",
                "reff_comp_large_mean",
                "reff_comp_inter_mean",
                "dark_leakage_small_mean",
                "grover_worst_f1_mean",
                "direct_worst_f1_mean",
                "crw3_worst_f1_mean",
            ]
        ].to_string(index=False)
    )
    gmeta = lazy_summary["grid_deduplication"]
    print(
        f"\n--- Classical Lazy RW Referee-Blocker Summary (Strict A_ii = 0; "
        f"{gmeta['num_distinct']} distinct configs deduplicated from {gmeta['total_cartesian']}) ---"
    )
    for bname in ("multiscale_5_15_40", "equity_stage1"):
        info = lazy_summary[bname]
        wg = info["weighted_grover"]
        best = info["best_crw_any_gamma_T_by_worst_f1"]
        print(
            f"  {bname:<20}: W.Grover ARI={wg['ari']:.3f}, WorstF1={wg['worst_f1']:.3f}, "
            f"WeakContr={wg['weakest_contrast']:.2f} (SmallContr={wg['smallest_contrast']:.2f}) | "
            f"Best Lazy/Std CRW [oracle={best['oracle']}] ({best['mode']}, gamma={best['gamma']}, T={int(best['T'])}) "
            f"ARI={best['ari']:.3f}, WorstF1={best['worst_f1']:.3f}, "
            f"WeakContr={best['weakest_contrast']:.2f} (SmallContr={best['smallest_contrast']:.2f})"
        )


if __name__ == "__main__":
    main()

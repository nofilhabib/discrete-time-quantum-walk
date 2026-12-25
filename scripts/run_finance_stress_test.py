#!/usr/bin/env python3
"""Run the 60-stock US equity financial correlation network stress-test.

Evaluates Stage 0 (Raw Pearson), Stage 1 (Market-removed + Marchenko-Pastur RMT +
power sharpening), and Stage 2 (Ledoit-Wolf Partial Correlation under primary
``negative_handling='clip_zero'`` plus ``'abs'`` sensitivity) across:
  - Fourier DTQW (weight_desc & 10-seed port-avg)
  - Weighted Grover (Szegedy, theta=pi)
  - Weighted Phase-Grover sweep over theta in (0, 2*pi)
  - Classical RW (T=15 & oracle best-T)
  - Regularized Spectral Clustering (tau=mean_s, 2*mean_s)
  - Squared-Eigenvector Bright Kernel
  - Direct Spectral Clustering & Louvain on W

Also runs:
  - 100-iteration moving block bootstrap over the 752 trading days (Stage 1)
  - top-k sensitivity grid (k in {3, 4, 5, 6, 8}) on Stage 1
  - Lazy self-loop diagnostic (alpha in {0, 0.25, 0.5, 1.0})
  - Louvain resolution diagnostic explicitly marking resolution != 1.0 as oracle=True

Persists full structured provenance to ``outputs/finance_stress_test_summary.json``
and ``outputs/finance_stress_test_summary.csv``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _experiment_utils import (
    json_sanitize,
    provenance_metadata,
)
from dtqw.baselines import evaluate_regularized_spectral, squared_eigenvector_bright_kernel
from dtqw.finance import (
    DEFAULT_CACHE_PATH,
    build_partial_corr_graph,
    build_stage0_raw_graph,
    build_stage1_denoised_graph,
    load_or_download_sector_returns,
)
from dtqw.graph import CommunityGraph, add_lazy_self_loops
from dtqw.metrics import (
    KernelBenchmarkRow,
    affinity_from_transition,
    benchmark_weighted_network,
    cluster_affinity_louvain,
    eigenvalue_degeneracy_summary,
    evaluate_community_kernel,
    score_community_kernel,
)
from dtqw.operators import build_evolution_operator
from dtqw.plots import (
    plot_finance_benchmark_bars,
    plot_finance_heatmaps,
    plot_phase_grover_sweep,
)
from dtqw.szegedy import szegedy_infinite_time_average
from dtqw.walk import (
    classical_rw_finite_average,
    infinite_time_average,
    spectral_decomposition_unitary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 60-stock US sector financial correlation DTQW stress-test."
    )
    parser.add_argument("--cache-path", type=Path, default=PROJECT_ROOT / DEFAULT_CACHE_PATH)
    parser.add_argument("--start", type=str, default="2022-01-01")
    parser.add_argument("--end", type=str, default="2025-01-01")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--port-avg-seeds", type=int, default=10)
    parser.add_argument("--bootstrap-iters", type=int, default=500)
    parser.add_argument("--block-length", type=int, default=15)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def _row_to_dict(stage: str, r: KernelBenchmarkRow) -> dict[str, object]:
    return {
        "stage": stage,
        "model": r.name,
        "ari_spectral": float(r.ari_spectral),
        "nmi_spectral": float(r.nmi_spectral),
        "ari_louvain": float(r.ari_louvain),
        "nmi_louvain": float(r.nmi_louvain),
        "louvain_num_clusters": int(r.louvain_num_clusters),
        "offdiag_contrast_ratio": float(r.offdiag_contrast_ratio),
        "self_localization_ratio": float(r.self_localization_ratio),
        "distinct_eigenvalues": r.distinct_eigenvalues,
        "hilbert_dim": r.hilbert_dim,
        "runtime_sec": float(r.runtime_sec),
        "oracle": bool(r.oracle),
        "normalization": r.normalization,
        "column_scale": r.column_scale,
    }


def _augment_stage_rows(graph: CommunityGraph, rows: list[KernelBenchmarkRow]) -> list[KernelBenchmarkRow]:
    """Append Regularized Spectral (tau=mean_s, 2*mean_s) and Squared-Eigenvector Bright rows."""
    augmented = list(rows)
    for mult, label in ((1.0, "Reg. Spectral (tau=mean_s)"), (2.0, "Reg. Spectral (tau=2*mean_s)")):
        t0 = time.perf_counter()
        sc = evaluate_regularized_spectral(graph, tau_multiplier=mult, seed=42, include_louvain=True)
        dt = time.perf_counter() - t0
        augmented.append(
            KernelBenchmarkRow(
                name=label,
                ari_spectral=float(sc["ari_spectral"]),  # type: ignore[arg-type]
                nmi_spectral=float(sc["nmi_spectral"]),  # type: ignore[arg-type]
                ari_louvain=float(sc["ari_louvain"]),  # type: ignore[arg-type]
                nmi_louvain=float(sc["nmi_louvain"]),  # type: ignore[arg-type]
                louvain_num_clusters=int(round(float(sc["num_louv"]))),  # type: ignore[arg-type]
                offdiag_contrast_ratio=float(sc["offdiag_contrast"]),  # type: ignore[arg-type]
                self_localization_ratio=0.0,
                distinct_eigenvalues=None,
                hilbert_dim=None,
                runtime_sec=dt,
                matrix=np.zeros((graph.num_nodes, graph.num_nodes)),
                extra={"tau": float(sc["tau"])},  # type: ignore[arg-type]
                oracle=False,
                normalization="regularized_normalized_adjacency",
                column_scale="symmetric_strength_plus_tau",
            )
        )

    t0 = time.perf_counter()
    K_sq = squared_eigenvector_bright_kernel(graph, block_degenerate=False)
    dt = time.perf_counter() - t0
    augmented.append(
        evaluate_community_kernel(
            name="Squared-Evec Bright",
            matrix=K_sq,
            graph=graph,
            runtime_sec=dt,
            seed=42,
            normalization="none",
            column_scale="none",
            oracle=False,
        )
    )
    return augmented


def print_markdown_table(title: str, rows: list[KernelBenchmarkRow]) -> None:
    print(f"\n### {title}")
    print(
        "| Model | ARI (Spec) | NMI (Spec) | ARI (Louv) | NMI (Louv) | #Louv | OffContr | SelfLoc | Oracle | Distinct / D |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        eig_str = (
            f"{r.distinct_eigenvalues}/{r.hilbert_dim}"
            if r.distinct_eigenvalues is not None and r.hilbert_dim is not None
            else "—"
        )
        print(
            f"| {r.name} | {r.ari_spectral:.3f} | {r.nmi_spectral:.3f} | "
            f"{r.ari_louvain:.3f} | {r.nmi_louvain:.3f} | {r.louvain_num_clusters} | "
            f"{r.offdiag_contrast_ratio:.2f} | {r.self_localization_ratio:.2f} | "
            f"{r.oracle} | {eig_str} |"
        )


def _score_five_models_stage1(g: CommunityGraph, crw_T: int = 15) -> dict[str, dict[str, float]]:
    """Fast evaluation of the 5 core models on a Stage 1 equity graph."""
    P_wg = szegedy_infinite_time_average(g, init="incoherent_ports", normalization="target_degree")
    P_br = szegedy_infinite_time_average(g, init="weighted_superposition", normalization="target_degree")
    P_crw = classical_rw_finite_average(
        g, T=crw_T, normalization="target_degree", include_t0=False, use_edge_weights=True
    )
    W_dir = g.weights.copy()
    np.fill_diagonal(W_dir, 0.0)

    def _pack(sc: dict[str, object]) -> dict[str, float]:
        return {
            "ari": float(sc["ari_spectral"]),  # type: ignore[arg-type]
            "nmi": float(sc["nmi_spectral"]),  # type: ignore[arg-type]
            "worst_f1": float(sc["worst_f1"]),  # type: ignore[arg-type]
            "macro_f1": float(sc["macro_f1"]),  # type: ignore[arg-type]
            "offdiag_contrast": float(sc["offdiag_contrast"]),  # type: ignore[arg-type]
            "weakest_contrast": float(sc["weakest_contrast"]),  # type: ignore[arg-type]
        }

    return {
        "Weighted Grover": _pack(score_community_kernel(P_wg, g, seed=42, include_louvain=False, column_scale="degree")),
        "Bright-Only (|w_i>)": _pack(score_community_kernel(P_br, g, seed=42, include_louvain=False, column_scale="degree")),
        "Direct on W": _pack(score_community_kernel(W_dir, g, seed=42, include_louvain=False, column_scale="none")),
        f"Classical RW (T={crw_T})": _pack(score_community_kernel(P_crw, g, seed=42, include_louvain=False, column_scale="strength")),
        "Reg. Spectral (tau=mean_s)": _pack(evaluate_regularized_spectral(g, tau_multiplier=1.0, seed=42, include_louvain=False)),
    }


def _summarize_block_bootstrap(values: list[float]) -> dict[str, float]:
    """Summarize moving-block bootstrap replicates using empirical 2.5%-97.5% quantiles."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {
            "n": 0.0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "iqr": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    q025, q25, q75, q975 = np.quantile(arr, [0.025, 0.25, 0.75, 0.975])
    return {
        "n": float(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "ci95_low": float(q025),
        "ci95_high": float(q975),
    }


def _paired_bootstrap_diff(x: list[float], y: list[float]) -> dict[str, float]:
    """Compute paired bootstrap difference stats (mean, 2.5%-97.5% CI, two-sided p-value)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    diff = xa[mask] - ya[mask]
    n_iters = int(len(diff))
    if n_iters == 0:
        return {
            "n_iters": 0.0,
            "mean_diff": float("nan"),
            "median_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "p_value": float("nan"),
        }
    q025, q975 = np.quantile(diff, [0.025, 0.975])
    p_le = float(np.mean(diff <= 0.0))
    p_ge = float(np.mean(diff >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "n_iters": float(n_iters),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "ci95_low": float(q025),
        "ci95_high": float(q975),
        "p_value": p_val,
    }


def _run_block_bootstrap(
    returns_df: pd.DataFrame,
    communities: dict[int, list[int]],
    sector_names: dict[int, str],
    top_k: int,
    gamma: float,
    n_iters: int = 500,
    block_length: int = 15,
    seed: int = 42,
) -> dict[str, object]:
    """Run moving-block bootstrap over trading days for Stage 1 equity clustering."""
    X = returns_df.to_numpy(dtype=float)
    T_obs, _ = X.shape
    tickers = list(returns_df.columns)
    rng = np.random.default_rng(int(seed))
    n_blocks = int(np.ceil(T_obs / float(block_length)))
    max_start = max(1, T_obs - block_length + 1)

    model_names = (
        "Weighted Grover",
        "Bright-Only (|w_i>)",
        "Direct on W",
        "Classical RW (T=15)",
        "Reg. Spectral (tau=mean_s)",
    )
    metrics = ("ari", "nmi", "worst_f1", "macro_f1", "offdiag_contrast", "weakest_contrast")
    records: dict[str, dict[str, list[float]]] = {
        m: {k: [] for k in metrics} for m in model_names
    }

    for _ in range(n_iters):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, s + block_length) for s in starts])[:T_obs]
        X_boot = X[idx]
        g_b, _ = build_stage1_denoised_graph(
            X_boot,
            communities=communities,
            top_k=top_k,
            gamma=gamma,
            market_removal="residualize",
            port_ordering="weight_desc",
            node_names=tickers,
            community_names=sector_names,
        )
        sc_b = _score_five_models_stage1(g_b, crw_T=15)
        for m in model_names:
            for k in metrics:
                records[m][k].append(sc_b[m][k])

    summary = {
        m: {k: _summarize_block_bootstrap(records[m][k]) for k in metrics} for m in model_names
    }
    paired_diff = {}
    for other in model_names[1:]:
        paired_diff[f"Weighted_Grover_vs_{other}"] = {
            k: _paired_bootstrap_diff(records["Weighted Grover"][k], records[other][k])
            for k in ("ari", "worst_f1", "macro_f1", "offdiag_contrast", "weakest_contrast")
        }

    return {
        "n_iters": int(n_iters),
        "block_length": int(block_length),
        "seed": int(seed),
        "top_k": int(top_k),
        "gamma": float(gamma),
        "ci_method": "empirical_block_bootstrap_quantiles_2.5_97.5",
        "diff_method": "paired_block_bootstrap_diff_quantiles",
        "models": summary,
        "paired_bootstrap_diff": paired_diff,
    }


def _run_topk_sensitivity(
    returns_df: pd.DataFrame,
    communities: dict[int, list[int]],
    sector_names: dict[int, str],
    gamma: float,
    k_values: tuple[int, ...] = (3, 4, 5, 6, 8),
) -> dict[str, dict[str, dict[str, float]]]:
    """Evaluate top-k sensitivity grid on Stage 1 US equities."""
    tickers = list(returns_df.columns)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for k in k_values:
        g_k, _ = build_stage1_denoised_graph(
            returns_df,
            communities=communities,
            top_k=int(k),
            gamma=gamma,
            market_removal="residualize",
            port_ordering="weight_desc",
            node_names=tickers,
            community_names=sector_names,
        )
        out[str(k)] = _score_five_models_stage1(g_k, crw_T=15)
    return out


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    returns_df, communities, sector_names = load_or_download_sector_returns(
        cache_path=args.cache_path,
        start=args.start,
        end=args.end,
        force_download=args.force_download,
    )
    tickers = list(returns_df.columns)
    print("=" * 102)
    print("Financial Correlation Network Stress-Test (60 US Equities, 6 GICS Sectors)")
    print("=" * 102)
    print(
        f"Data: T_obs={len(returns_df)} trading days ({returns_df.index[0].date()} to {returns_df.index[-1].date()}), "
        f"N={len(tickers)}, cache={args.cache_path.relative_to(PROJECT_ROOT)}"
    )

    g0, diag0 = build_stage0_raw_graph(
        returns_df,
        communities=communities,
        top_k=args.top_k,
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )
    g1, diag1 = build_stage1_denoised_graph(
        returns_df,
        communities=communities,
        top_k=args.top_k,
        gamma=args.gamma,
        market_removal="residualize",
        fit_sigma2="unit",
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )
    _, diag1_laloux = build_stage1_denoised_graph(
        returns_df,
        communities=communities,
        top_k=args.top_k,
        gamma=args.gamma,
        market_removal="residualize",
        fit_sigma2="laloux",
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )
    g2_clip, diag2_clip = build_partial_corr_graph(
        returns_df,
        communities=communities,
        top_k=args.top_k,
        negative_handling="clip_zero",
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )
    g2_abs, diag2_abs = build_partial_corr_graph(
        returns_df,
        communities=communities,
        top_k=args.top_k,
        negative_handling="abs",
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )

    print(
        f"Stage 0 (Raw)            : |E|={g0.num_edges}, D={g0.num_directed_edges}, "
        f"mean_corr={diag0['mean_offdiag_corr']:.3f}, lambda_max={diag0['max_eigenvalue']:.2f}"
    )
    print(
        f"Stage 1 (Denoised, unit) : |E|={g1.num_edges}, D={g1.num_directed_edges}, "
        f"sigma2={diag1['sigma2']:.3f}, MP lambda+={diag1['lambda_plus']:.2f}, "
        f"signal_modes={int(diag1['num_signal_modes'])} "
        f"(Laloux sigma2={diag1_laloux['sigma2']:.3f}, modes={int(diag1_laloux['num_signal_modes'])})"
    )
    print(
        f"Stage 2 (clip_zero)      : |E|={g2_clip.num_edges}, D={g2_clip.num_directed_edges}, "
        f"lw_shrink={diag2_clip['lw_shrinkage']:.4f}, "
        f"neg_pcorr_intra={int(diag2_clip['num_neg_pcorr_intra'])}, "
        f"neg_pcorr_cross={int(diag2_clip['num_neg_pcorr_cross'])}, "
        f"neg_sel_intra={int(diag2_clip['num_neg_selected_edges_intra'])}, "
        f"neg_sel_cross={int(diag2_clip['num_neg_selected_edges_cross'])}"
    )
    print(
        f"Stage 2 (abs, sensitiv.) : |E|={g2_abs.num_edges}, D={g2_abs.num_directed_edges}, "
        f"neg_sel_intra={int(diag2_abs['num_neg_selected_edges_intra'])}, "
        f"neg_sel_cross={int(diag2_abs['num_neg_selected_edges_cross'])}"
    )

    bench_thetas = (np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0, 5.0 * np.pi / 6.0, np.pi)
    res0 = benchmark_weighted_network(g0, phase_thetas=bench_thetas, fourier_port_avg_seeds=args.port_avg_seeds)
    res1 = benchmark_weighted_network(g1, phase_thetas=bench_thetas, fourier_port_avg_seeds=args.port_avg_seeds)
    res2_clip = benchmark_weighted_network(g2_clip, phase_thetas=bench_thetas, fourier_port_avg_seeds=args.port_avg_seeds)
    res2_abs = benchmark_weighted_network(g2_abs, phase_thetas=bench_thetas, fourier_port_avg_seeds=args.port_avg_seeds)

    rows0 = _augment_stage_rows(g0, res0["rows"])  # type: ignore[arg-type]
    rows1 = _augment_stage_rows(g1, res1["rows"])  # type: ignore[arg-type]
    rows2_clip = _augment_stage_rows(g2_clip, res2_clip["rows"])  # type: ignore[arg-type]
    rows2_abs = _augment_stage_rows(g2_abs, res2_abs["rows"])  # type: ignore[arg-type]

    print_markdown_table("Stage 0: Untuned / Raw Positive Correlation (MST + Top-6)", rows0)
    print_markdown_table("Stage 1: Market-Removed + Marchenko-Pastur RMT + Sharpened (gamma=2)", rows1)
    print_markdown_table("Stage 2 (Primary): Ledoit-Wolf Partial Correlation (clip_zero, MST + Top-6)", rows2_clip)
    print_markdown_table("Stage 2 (Sensitivity): Ledoit-Wolf Partial Correlation (abs, MST + Top-6)", rows2_abs)

    # Full theta sweep on Stage 1 over (0, 2*pi)
    full_thetas = (
        np.pi / 8.0,
        np.pi / 4.0,
        3.0 * np.pi / 8.0,
        np.pi / 2.0,
        5.0 * np.pi / 8.0,
        3.0 * np.pi / 4.0,
        5.0 * np.pi / 6.0,
        np.pi,
        7.0 * np.pi / 6.0,
        5.0 * np.pi / 4.0,
        3.0 * np.pi / 2.0,
        7.0 * np.pi / 4.0,
    )
    full_phase_sweep: list[tuple[float, KernelBenchmarkRow]] = []
    phase_sweep_json: list[dict[str, object]] = []
    for theta in full_thetas:
        U_p, _, _, sp_p = build_evolution_operator(g1, coin="weighted_phase_grover", phase_theta=float(theta))
        spec_p = spectral_decomposition_unitary(U_p)
        P_p = infinite_time_average(U_p, sp_p, spectrum=spec_p, graph=g1)
        deg_p = eigenvalue_degeneracy_summary(U_p, spectrum=spec_p)
        row_p = evaluate_community_kernel(
            name=f"theta={theta / np.pi:.3f}pi",
            matrix=P_p,
            graph=g1,
            runtime_sec=0.0,
            distinct_eigenvalues=deg_p.num_distinct,
            hilbert_dim=deg_p.dim,
            extra={"theta": float(theta)},
        )
        full_phase_sweep.append((float(theta), row_p))
        phase_sweep_json.append({"theta_over_pi": float(theta / np.pi), **_row_to_dict("stage1_phase_sweep", row_p)})

    # Lazy self-loop diagnostic on Stage 1 Weighted Grover
    lazy_diag_json: list[dict[str, object]] = []
    for alpha in (0.0, 0.25, 0.5, 1.0):
        g_lazy = add_lazy_self_loops(g1, self_loop_alpha=alpha)
        P_l = szegedy_infinite_time_average(g_lazy, init="incoherent_ports", normalization="target_degree")
        r_l = evaluate_community_kernel(name=f"alpha={alpha}", matrix=P_l, graph=g_lazy, runtime_sec=0.0)
        lazy_diag_json.append({"alpha": float(alpha), **_row_to_dict("stage1_lazy_diag", r_l)})

    # Louvain resolution diagnostic on Stage 1 Weighted Grover (oracle=True for res != 1.0)
    P_wg1 = res1["by_name"]["Weighted Grover (Szegedy, pi)"].matrix  # type: ignore[index]
    aff_wg1 = affinity_from_transition(P_wg1)
    louv_res_diag: list[dict[str, object]] = []
    for res in (0.8, 1.0, 1.15, 1.3, 1.5):
        yl = cluster_affinity_louvain(aff_wg1, seed=42, resolution=res)
        louv_res_diag.append(
            {
                "resolution": float(res),
                "ari_louvain": float(adjusted_rand_score(g1.node_to_community, yl)),
                "nmi_louvain": float(normalized_mutual_info_score(g1.node_to_community, yl)),
                "num_louv": int(len(np.unique(yl))),
                "oracle": bool(not np.isclose(res, 1.0)),
            }
        )

    # 100-iteration moving block bootstrap on Stage 1
    print(f"\n### Stage 1: {args.bootstrap_iters}-Iteration Moving Block Bootstrap (block_length={args.block_length} days)")
    boot_res = _run_block_bootstrap(
        returns_df,
        communities=communities,
        sector_names=sector_names,
        top_k=args.top_k,
        gamma=args.gamma,
        n_iters=args.bootstrap_iters,
        block_length=args.block_length,
        seed=42,
    )
    print("| Model | ARI Mean | ARI 95% CI | WorstF1 Mean | WorstF1 95% CI | OffContr Mean |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for m, md in boot_res["models"].items():  # type: ignore[union-attr]
        print(
            f"| {m} | {md['ari']['mean']:.3f} | "
            f"[{md['ari']['ci95_low']:.3f}, {md['ari']['ci95_high']:.3f}] | "
            f"{md['worst_f1']['mean']:.3f} | "
            f"[{md['worst_f1']['ci95_low']:.3f}, {md['worst_f1']['ci95_high']:.3f}] | "
            f"{md['offdiag_contrast']['mean']:.2f} |"
        )
    print("\nPaired Block-Bootstrap Differences (Weighted Grover - Baseline, ARI):")
    print("| Comparison | Mean Diff | 95% Diff CI | Two-Sided Boot p |")
    print("| :--- | :---: | :---: | :---: |")
    for comp_lbl, cd in boot_res["paired_bootstrap_diff"].items():  # type: ignore[union-attr]
        a = cd["ari"]
        print(
            f"| {comp_lbl} | {a['mean_diff']:+.3f} | [{a['ci95_low']:+.3f}, {a['ci95_high']:+.3f}] | {a['p_value']:.4f} |"
        )

    # Top-k sensitivity grid on Stage 1
    k_values = (3, 4, 5, 6, 8)
    print(f"\n### Stage 1: Top-k Sensitivity Grid (k in {k_values})")
    topk_res = _run_topk_sensitivity(
        returns_df,
        communities=communities,
        sector_names=sector_names,
        gamma=args.gamma,
        k_values=k_values,
    )
    print("| k | W.Grover ARI | Bright-Only ARI | Direct W ARI | CRW(T=15) ARI | Reg.Spec ARI |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for k in k_values:
        tk = topk_res[str(k)]
        print(
            f"| {k} | {tk['Weighted Grover']['ari']:.3f} | {tk['Bright-Only (|w_i>)']['ari']:.3f} | "
            f"{tk['Direct on W']['ari']:.3f} | {tk['Classical RW (T=15)']['ari']:.3f} | "
            f"{tk['Reg. Spectral (tau=mean_s)']['ari']:.3f} |"
        )

    # Save structured JSON & CSV
    csv_rows: list[dict[str, object]] = []
    for stage_key, rlist in (
        ("stage0_raw", rows0),
        ("stage1_denoised", rows1),
        ("stage2_partial_clip_zero", rows2_clip),
        ("stage2_partial_abs_sensitivity", rows2_abs),
    ):
        for r in rlist:
            csv_rows.append(_row_to_dict(stage_key, r))

    payload = {
        "provenance": provenance_metadata(
            "run_finance_stress_test.py",
            seeds={
                "cluster_seed": 42,
                "port_avg_seeds": args.port_avg_seeds,
                "block_bootstrap_seed": 42,
                "block_bootstrap_iters": args.bootstrap_iters,
            },
            extra={
                "T_obs": len(returns_df),
                "num_assets": len(tickers),
                "date_start": str(returns_df.index[0].date()),
                "date_end": str(returns_df.index[-1].date()),
                "top_k": args.top_k,
                "gamma": args.gamma,
                "crw_include_t0": False,
                "stage2_primary_negative_handling": "clip_zero",
            },
        ),
        "diagnostics": {
            "stage0": diag0,
            "stage1_unit_sigma2": diag1,
            "stage1_laloux_sigma2": diag1_laloux,
            "stage2_clip_zero": diag2_clip,
            "stage2_abs_sensitivity": diag2_abs,
        },
        "stages": {
            "stage0_raw": [_row_to_dict("stage0_raw", r) for r in rows0],
            "stage1_denoised": [_row_to_dict("stage1_denoised", r) for r in rows1],
            "stage2_partial_clip_zero": [_row_to_dict("stage2_partial_clip_zero", r) for r in rows2_clip],
            "stage2_partial_abs_sensitivity": [_row_to_dict("stage2_partial_abs_sensitivity", r) for r in rows2_abs],
        },
        "stage1_phase_grover_sweep": phase_sweep_json,
        "stage1_lazy_self_loop_diagnostic": lazy_diag_json,
        "stage1_louvain_resolution_diagnostic": louv_res_diag,
        "stage1_block_bootstrap": boot_res,
        "stage1_topk_sensitivity": topk_res,
    }

    json_path = out_dir / "finance_stress_test_summary.json"
    csv_path = out_dir / "finance_stress_test_summary.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(payload), fh, indent=2)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # Save figures (using primary Stage 2 clip_zero)
    p1 = plot_finance_heatmaps(
        stage0_by_name=res0["by_name"],  # type: ignore[arg-type]
        stage1_by_name=res1["by_name"],  # type: ignore[arg-type]
        graph0=g0,
        graph1=g1,
        output_path=out_dir / "finance_heatmaps.png",
    )
    p2 = plot_phase_grover_sweep(
        phase_sweep=full_phase_sweep,
        fourier_row=res1["by_name"]["Fourier DTQW (weight_desc)"],  # type: ignore[index]
        direct_row=res1["by_name"]["Direct Baseline on W"],  # type: ignore[index]
        output_path=out_dir / "finance_phase_grover_sweep.png",
    )
    p3 = plot_finance_benchmark_bars(
        stage_benchmarks={
            "Stage 0: Raw Correlation": rows0,
            "Stage 1: Market-Rem. + RMT": rows1,
            "Stage 2: Partial Corr. (clip_zero)": rows2_clip,
        },
        output_path=out_dir / "finance_benchmark_bars.png",
    )

    print("\nSaved artifacts:")
    for p in (json_path, csv_path, p1, p2, p3):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

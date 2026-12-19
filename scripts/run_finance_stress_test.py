#!/usr/bin/env python3
"""Run the 60-stock US equity financial correlation network stress-test.

Evaluates Stage 0 (Raw Pearson), Stage 1 (Market-removed + Marchenko-Pastur RMT +
power sharpening), and Stage 2 (Ledoit-Wolf Partial Correlation) across:
  - Fourier DTQW (weight_desc & 10-seed port-avg)
  - Weighted Grover (Szegedy, theta=pi)
  - Weighted Phase-Grover sweep over theta in (0, 2*pi)
  - Classical RW (T=15 & tuned best-T)
  - Direct Spectral Clustering & Louvain on W (no walk)

Also runs an optional lazy self-loop diagnostic (alpha = 0 vs alpha = 0.5) on Stage 1.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dtqw.finance import (
    DEFAULT_CACHE_PATH,
    build_partial_corr_graph,
    build_stage0_raw_graph,
    build_stage1_denoised_graph,
    load_or_download_sector_returns,
)
from dtqw.graph import add_lazy_self_loops
from dtqw.metrics import (
    KernelBenchmarkRow,
    benchmark_weighted_network,
    eigenvalue_degeneracy_summary,
    evaluate_community_kernel,
)
from dtqw.operators import build_evolution_operator
from dtqw.plots import (
    plot_finance_benchmark_bars,
    plot_finance_heatmaps,
    plot_phase_grover_sweep,
)
from dtqw.walk import infinite_time_average, spectral_decomposition_unitary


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
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def print_markdown_table(title: str, rows: list[KernelBenchmarkRow]) -> None:
    print(f"\n### {title}")
    print(
        "| Model | ARI (Spec) | NMI (Spec) | ARI (Louv) | NMI (Louv) | #Louv | OffContr | SelfLoc | Distinct / D | Time (s) |"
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
            f"{eig_str} | {r.runtime_sec:.2f} |"
        )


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
    print("=" * 98)
    print("Financial Correlation Network Stress-Test (60 US Equities, 6 GICS Sectors)")
    print("=" * 98)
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
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )
    g2, diag2 = build_partial_corr_graph(
        returns_df,
        communities=communities,
        top_k=args.top_k,
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )

    print(
        f"Stage 0 (Raw)      : |E|={g0.num_edges}, D={g0.num_directed_edges}, "
        f"mean_corr={diag0['mean_offdiag_corr']:.3f}, lambda_max={diag0['max_eigenvalue']:.2f}"
    )
    print(
        f"Stage 1 (Denoised) : |E|={g1.num_edges}, D={g1.num_directed_edges}, "
        f"MP lambda+={diag1['lambda_plus']:.2f}, signal_modes={int(diag1['num_signal_modes'])}, gamma={args.gamma}"
    )
    print(
        f"Stage 2 (Partial)  : |E|={g2.num_edges}, D={g2.num_directed_edges}, "
        f"Ledoit-Wolf shrinkage={diag2['lw_shrinkage']:.4f}"
    )

    bench_thetas = (np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0, 5.0 * np.pi / 6.0, np.pi)
    res0 = benchmark_weighted_network(
        g0, phase_thetas=bench_thetas, fourier_port_avg_seeds=args.port_avg_seeds
    )
    res1 = benchmark_weighted_network(
        g1, phase_thetas=bench_thetas, fourier_port_avg_seeds=args.port_avg_seeds
    )
    res2 = benchmark_weighted_network(
        g2, phase_thetas=bench_thetas, fourier_port_avg_seeds=args.port_avg_seeds
    )

    print_markdown_table("Stage 0: Untuned / Raw Positive Correlation (MST + Top-6)", res0["rows"])  # type: ignore[arg-type]
    print_markdown_table("Stage 1: Market-Removed + Marchenko-Pastur RMT + Sharpened (gamma=2)", res1["rows"])  # type: ignore[arg-type]
    print_markdown_table("Stage 2: Ledoit-Wolf Shrinkage Partial Correlation (MST + Top-6)", res2["rows"])  # type: ignore[arg-type]

    # Full theta sweep on Stage 1 over (0, 2*pi) for the diagnostic curve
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
    print("\n### Stage 1: Weighted Phase-Grover Sweep over theta in (0, 2*pi)")
    print("| theta / pi | ARI (Spec) | NMI (Spec) | ARI (Louv) | OffContr | SelfLoc | Distinct / D |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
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
        print(
            f"| {theta / np.pi:.3f} | {row_p.ari_spectral:.3f} | {row_p.nmi_spectral:.3f} | "
            f"{row_p.ari_louvain:.3f} | {row_p.offdiag_contrast_ratio:.2f} | "
            f"{row_p.self_localization_ratio:.2f} | {deg_p.num_distinct}/{deg_p.dim} |"
        )

    # Quick lazy self-loop diagnostic on Stage 1 Weighted Grover
    print("\n### Stage 1: Lazy Self-Loop Check (Weighted Grover, theta=pi)")
    print("| self_loop_alpha | D | ARI (Spec) | NMI (Spec) | OffContr | SelfLoc | Distinct / D |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for alpha in (0.0, 0.25, 0.5, 1.0):
        g_lazy = add_lazy_self_loops(g1, self_loop_alpha=alpha)
        U_l, _, _, sp_l = build_evolution_operator(g_lazy, coin="weighted_grover")
        spec_l = spectral_decomposition_unitary(U_l)
        P_l = infinite_time_average(U_l, sp_l, spectrum=spec_l, graph=g_lazy)
        deg_l = eigenvalue_degeneracy_summary(U_l, spectrum=spec_l)
        r_l = evaluate_community_kernel(
            name=f"alpha={alpha}",
            matrix=P_l,
            graph=g_lazy,
            runtime_sec=0.0,
            distinct_eigenvalues=deg_l.num_distinct,
            hilbert_dim=deg_l.dim,
        )
        print(
            f"| {alpha:.2f} | {g_lazy.num_directed_edges} | {r_l.ari_spectral:.3f} | "
            f"{r_l.nmi_spectral:.3f} | {r_l.offdiag_contrast_ratio:.2f} | "
            f"{r_l.self_localization_ratio:.2f} | {deg_l.num_distinct}/{deg_l.dim} |"
        )

    # Save figures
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
            "Stage 0: Raw Correlation": res0["rows"],  # type: ignore[dict-item]
            "Stage 1: Market-Rem. + RMT": res1["rows"],  # type: ignore[dict-item]
            "Stage 2: Partial Correlation": res2["rows"],  # type: ignore[dict-item]
        },
        output_path=out_dir / "finance_benchmark_bars.png",
    )

    print("\nSaved figures:")
    for p in (p1, p2, p3):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

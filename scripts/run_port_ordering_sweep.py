#!/usr/bin/env python3
"""Run a port-ordering sensitivity sweep for Fourier DTQW (vs. permutation-invariant Grover).

Compares deterministic orderings (ascending IDs, geometric CCW, descending neighbor degree),
50 random port-permutation seeds, and the ensemble-averaged matrix <P_bar_random(inf)>.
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

from dtqw.graph import build_mukai_three_community_graph
from dtqw.metrics import run_port_ordering_sweep
from dtqw.plots import plot_port_ordering_sensitivity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test Fourier DTQW sensitivity to local port ordering across random seeds."
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=50,
        help="Number of random port-ordering seeds (default: 50).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=0,
        help="Starting seed for random port permutations (default: 0).",
    )
    parser.add_argument(
        "--coin-init",
        choices=("incoherent_ports", "uniform_superposition"),
        default="incoherent_ports",
        help="Initial local coin state convention (default: incoherent_ports).",
    )
    parser.add_argument(
        "--normalization",
        choices=("target_degree", "none", "symmetric_degree", "row_stochastic"),
        default="target_degree",
        help="Transition probability normalization (default: target_degree).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "port_ordering_sensitivity.png",
        help="Output figure path (default: outputs/port_ordering_sensitivity.png).",
    )
    return parser.parse_args()


def _summarize(values: np.ndarray) -> str:
    return (
        f"{np.mean(values):.4f} +/- {np.std(values):.4f} "
        f"[min={np.min(values):.4f}, med={np.median(values):.4f}, max={np.max(values):.4f}]"
    )


def main() -> None:
    args = parse_args()
    graph = build_mukai_three_community_graph(port_ordering="ascending")

    sweep = run_port_ordering_sweep(
        graph=graph,
        coin="fourier",
        num_random_seeds=args.num_seeds,
        base_seed=args.base_seed,
        deterministic_orderings=("ascending", "geometric", "degree_desc"),
        init=args.coin_init,
        normalization=args.normalization,
    )

    off_ratios = np.array([m.offdiag_contrast_ratio for m in sweep.random_metrics])
    contrast_ratios = np.array([m.contrast_ratio for m in sweep.random_metrics])
    self_locs = np.array([m.self_localization_ratio for m in sweep.random_metrics])
    mod_likes = np.array([m.modularity_like_score for m in sweep.random_metrics])
    accs = np.array([m.threshold_accuracy for m in sweep.random_metrics])
    precs = np.array([m.threshold_precision for m in sweep.random_metrics])
    recs = np.array([m.threshold_recall for m in sweep.random_metrics])

    print("=" * 94)
    print(f"Fourier DTQW Port-Ordering Sensitivity Sweep ({args.num_seeds} Random Seeds)")
    print("=" * 94)
    print(f"Config: coin_init={args.coin_init}, normalization={args.normalization}, q=1/D={1/graph.num_directed_edges:.5f}")
    print()

    header = (
        f"{'Ordering / Baseline':<24} | {'Distinct':>8} | {'OffRatio':>8} | "
        f"{'SelfLoc':>7} | {'ModLike':>7} | {'Acc(q)':>6} | {'Prec':>6} | {'Rec':>6}"
    )
    print(header)
    print("-" * len(header))

    for name in ("ascending", "geometric", "degree_desc"):
        if name in sweep.deterministic_metrics:
            m = sweep.deterministic_metrics[name]
            d = sweep.deterministic_distinct_evals[name]
            print(
                f"{'Fourier (' + name + ')':<24} | {d:>5}/78 | {m.offdiag_contrast_ratio:8.2f} | "
                f"{m.self_localization_ratio:7.2f} | {m.modularity_like_score:7.4f} | "
                f"{m.threshold_accuracy:6.3f} | {m.threshold_precision:6.3f} | {m.threshold_recall:6.3f}"
            )

    print(
        f"{'Random mean (n=' + str(args.num_seeds) + ')':<24} | "
        f"{np.mean(sweep.random_distinct_evals):>5.1f}/78 | {np.mean(off_ratios):8.2f} | "
        f"{np.mean(self_locs):7.2f} | {np.mean(mod_likes):7.4f} | "
        f"{np.mean(accs):6.3f} | {np.mean(precs):6.3f} | {np.mean(recs):6.3f}"
    )

    me = sweep.ensemble_mean_metrics
    print(
        f"{'Port-avg <P_random>':<24} | {'(avg)':>8} | {me.offdiag_contrast_ratio:8.2f} | "
        f"{me.self_localization_ratio:7.2f} | {me.modularity_like_score:7.4f} | "
        f"{me.threshold_accuracy:6.3f} | {me.threshold_precision:6.3f} | {me.threshold_recall:6.3f}"
    )

    mg = sweep.grover_metrics
    print(
        f"{'Grover (port-invariant)':<24} | {'26/78':>8} | {mg.offdiag_contrast_ratio:8.2f} | "
        f"{mg.self_localization_ratio:7.2f} | {mg.modularity_like_score:7.4f} | "
        f"{mg.threshold_accuracy:6.3f} | {mg.threshold_precision:6.3f} | {mg.threshold_recall:6.3f}"
    )
    print()

    print(f"Random-Seed Spread Diagnostics (n={args.num_seeds}):")
    print(f"  Off-diag contrast ratio : {_summarize(off_ratios)}")
    print(f"  Full contrast ratio     : {_summarize(contrast_ratios)}")
    print(f"  Modularity-like score   : {_summarize(mod_likes)}")
    print(f"  Threshold Acc(q=1/D)    : {_summarize(accs)}")
    print(f"  Distinct eigenvalues    : min={int(np.min(sweep.random_distinct_evals))}, max={int(np.max(sweep.random_distinct_evals))} / 78")
    print(f"  Mean rel. matrix disp.  : ||P^(s) - <P>||_F / ||<P>||_F = {sweep.mean_relative_matrix_dispersion:.4f}")
    print(f"  Max entrywise Std[P]    : {float(np.max(sweep.ensemble_std_P)):.5f}")
    print(f"  Grover max |diff| check : {sweep.grover_max_diff_across_seeds:.2e} (exact permutation invariance)")
    print()

    saved = plot_port_ordering_sensitivity(sweep, graph, args.output)
    print(f"Saved figure: {saved.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

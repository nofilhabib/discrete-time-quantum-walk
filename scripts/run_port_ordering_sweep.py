#!/usr/bin/env python3
"""Run a port-ordering sensitivity sweep for Fourier DTQW (vs. permutation-invariant Grover).

Compares deterministic orderings (ascending IDs, geometric CCW, descending neighbor degree),
50 random port-permutation seeds, and the ensemble-averaged matrix <P_bar_random(inf)>.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _experiment_utils import json_sanitize, provenance_metadata, summarize_samples
from dtqw.finance import (
    DEFAULT_CACHE_PATH,
    build_stage1_denoised_graph,
    load_or_download_sector_returns,
)
from dtqw.graph import build_mukai_three_community_graph, with_port_ordering
from dtqw.metrics import run_port_ordering_sweep, score_community_kernel
from dtqw.multiscale import build_multiscale_network
from dtqw.operators import build_evolution_operator
from dtqw.plots import plot_port_ordering_sensitivity
from dtqw.szegedy import szegedy_infinite_time_average
from dtqw.walk import infinite_time_average, spectral_decomposition_unitary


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
        "--nonplanar-seeds",
        type=int,
        default=50,
        help="Number of random port-ordering seeds for non-planar multiscale [5,15,40] sweep (default: 50).",
    )
    parser.add_argument(
        "--equity-seeds",
        type=int,
        default=25,
        help="Number of random port-ordering seeds for non-planar Equity Stage 1 sweep (default: 25).",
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


def _run_weighted_nonplanar_equity_sweep(
    num_seeds: int,
    base_seed: int,
) -> dict[str, object]:
    """Run Fourier port-ordering sweep on the non-planar 60-stock US Equity Stage 1 graph."""
    ret_df, comms, sec_names = load_or_download_sector_returns(
        cache_path=PROJECT_ROOT / DEFAULT_CACHE_PATH
    )
    g_eq, _ = build_stage1_denoised_graph(
        ret_df,
        communities=comms,
        top_k=6,
        gamma=2.0,
        market_removal="residualize",
        port_ordering="weight_desc",
        node_names=list(ret_df.columns),
        community_names=sec_names,
    )
    is_planar = bool(nx.is_planar(g_eq.to_networkx()))

    det_results: dict[str, dict[str, object]] = {}
    for ordering in ("weight_desc", "ascending", "degree_desc"):
        g_ord = with_port_ordering(g_eq, port_ordering=ordering)  # type: ignore[arg-type]
        U, _, _, sp = build_evolution_operator(g_ord, coin="fourier")
        spec = spectral_decomposition_unitary(U)
        P_inf = infinite_time_average(U, sp, spectrum=spec, graph=g_ord)
        sc = score_community_kernel(P_inf, g_ord, seed=42, include_louvain=False)
        det_results[ordering] = {
            "ari": float(sc["ari"]),  # type: ignore[arg-type]
            "worst_f1": float(sc["worst_f1"]),  # type: ignore[arg-type]
            "macro_f1": float(sc["macro_f1"]),  # type: ignore[arg-type]
            "offdiag_contrast": float(sc["offdiag_contrast"]),  # type: ignore[arg-type]
        }

    # Weighted Grover reference (strictly port-invariant — verified across all random port seeds below)
    P_wg_ref = szegedy_infinite_time_average(
        g_eq, init="incoherent_ports", normalization="target_degree"
    )
    sc_wg = score_community_kernel(P_wg_ref, g_eq, seed=42, include_louvain=False)
    grover_max_diff = 0.0

    N = g_eq.num_nodes
    rand_stack = np.empty((num_seeds, N, N), dtype=float)
    rand_aris: list[float] = []
    rand_wf1s: list[float] = []
    rand_contrs: list[float] = []
    for idx in range(num_seeds):
        g_rnd = with_port_ordering(g_eq, port_ordering="random", seed=base_seed + idx)
        U, _, _, sp = build_evolution_operator(g_rnd, coin="fourier")
        spec = spectral_decomposition_unitary(U)
        P_inf = infinite_time_average(U, sp, spectrum=spec, graph=g_rnd)
        rand_stack[idx] = P_inf
        sc = score_community_kernel(P_inf, g_rnd, seed=42, include_louvain=False)
        rand_aris.append(float(sc["ari"]))  # type: ignore[arg-type]
        rand_wf1s.append(float(sc["worst_f1"]))  # type: ignore[arg-type]
        rand_contrs.append(float(sc["offdiag_contrast"]))  # type: ignore[arg-type]

        # Verify Weighted Grover permutation invariance on every random port seed (explicit D x D U)
        U_wg, _, _, sp_wg = build_evolution_operator(g_rnd, coin="weighted_grover")
        P_wg_rnd = infinite_time_average(
            U_wg, sp_wg, init="incoherent_ports", normalization="target_degree", graph=g_rnd
        )
        grover_max_diff = max(grover_max_diff, float(np.max(np.abs(P_wg_rnd - P_wg_ref))))

    ens_mean = np.mean(rand_stack, axis=0)
    sc_ens = score_community_kernel(ens_mean, g_eq, seed=42, include_louvain=False)
    mean_norm = float(np.linalg.norm(ens_mean, ord="fro"))
    rel_disp = float(
        np.mean(
            [
                float(np.linalg.norm(rand_stack[i] - ens_mean, ord="fro")) / max(mean_norm, 1e-15)
                for i in range(num_seeds)
            ]
        )
    )
    return {
        "graph_name": "equity_stage1_60",
        "num_nodes": g_eq.num_nodes,
        "num_edges": g_eq.num_edges,
        "hilbert_dim": g_eq.num_directed_edges,
        "is_planar": is_planar,
        "num_random_seeds": num_seeds,
        "base_seed": base_seed,
        "deterministic": det_results,
        "random_summary": {
            "ari": summarize_samples(rand_aris),
            "worst_f1": summarize_samples(rand_wf1s),
            "offdiag_contrast": summarize_samples(rand_contrs),
            "mean_relative_matrix_dispersion": rel_disp,
        },
        "ensemble_mean": {
            "ari": float(sc_ens["ari"]),  # type: ignore[arg-type]
            "worst_f1": float(sc_ens["worst_f1"]),  # type: ignore[arg-type]
            "macro_f1": float(sc_ens["macro_f1"]),  # type: ignore[arg-type]
            "offdiag_contrast": float(sc_ens["offdiag_contrast"]),  # type: ignore[arg-type]
        },
        "weighted_grover_invariant": {
            "ari": float(sc_wg["ari"]),  # type: ignore[arg-type]
            "worst_f1": float(sc_wg["worst_f1"]),  # type: ignore[arg-type]
            "macro_f1": float(sc_wg["macro_f1"]),  # type: ignore[arg-type]
            "offdiag_contrast": float(sc_wg["offdiag_contrast"]),  # type: ignore[arg-type]
            "grover_max_diff_across_seeds": float(grover_max_diff),
        },
    }


def main() -> None:
    args = parse_args()
    out_dir = args.output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = build_mukai_three_community_graph(port_ordering="ascending")
    mukai_is_planar = bool(nx.is_planar(graph.to_networkx()))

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
    print(
        f"Mukai-21 (is_planar={mukai_is_planar}): coin_init={args.coin_init}, "
        f"normalization={args.normalization}, q=1/D={1/graph.num_directed_edges:.5f}"
    )
    print()

    header = (
        f"{'Ordering / Baseline':<24} | {'Distinct':>8} | {'OffRatio':>8} | "
        f"{'SelfLoc':>7} | {'ModLike':>7} | {'Acc(q)':>6} | {'Prec':>6} | {'Rec':>6}"
    )
    print(header)
    print("-" * len(header))

    dim = sweep.hilbert_dim
    for name in ("ascending", "geometric", "degree_desc"):
        if name in sweep.deterministic_metrics:
            m = sweep.deterministic_metrics[name]
            d = sweep.deterministic_distinct_evals[name]
            print(
                f"{'Fourier (' + name + ')':<24} | {d:>5}/{dim} | {m.offdiag_contrast_ratio:8.2f} | "
                f"{m.self_localization_ratio:7.2f} | {m.modularity_like_score:7.4f} | "
                f"{m.threshold_accuracy:6.3f} | {m.threshold_precision:6.3f} | {m.threshold_recall:6.3f}"
            )

    print(
        f"{'Random mean (n=' + str(args.num_seeds) + ')':<24} | "
        f"{np.mean(sweep.random_distinct_evals):>5.1f}/{dim} | {np.mean(off_ratios):8.2f} | "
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
    grover_deg_str = f"{sweep.grover_distinct_evals}/{dim}"
    print(
        f"{'Grover (port-invariant)':<24} | {grover_deg_str:>8} | {mg.offdiag_contrast_ratio:8.2f} | "
        f"{mg.self_localization_ratio:7.2f} | {mg.modularity_like_score:7.4f} | "
        f"{mg.threshold_accuracy:6.3f} | {mg.threshold_precision:6.3f} | {mg.threshold_recall:6.3f}"
    )
    print()

    print(f"Random-Seed Spread Diagnostics (n={args.num_seeds}):")
    print(f"  Off-diag contrast ratio : {_summarize(off_ratios)}")
    print(f"  Full contrast ratio     : {_summarize(contrast_ratios)}")
    print(f"  Modularity-like score   : {_summarize(mod_likes)}")
    print(f"  Threshold Acc(q=1/D)    : {_summarize(accs)}")
    print(f"  Distinct eigenvalues    : min={int(np.min(sweep.random_distinct_evals))}, max={int(np.max(sweep.random_distinct_evals))} / {dim}")
    print(f"  Mean rel. matrix disp.  : ||P^(s) - <P>||_F / ||<P>||_F = {sweep.mean_relative_matrix_dispersion:.4f}")
    print(f"  Max entrywise Std[P]    : {float(np.max(sweep.ensemble_std_P)):.5f}")
    print(f"  Grover max |diff| check : {sweep.grover_max_diff_across_seeds:.2e} (verified across all {args.num_seeds} seeds)")
    print()

    # Non-planar sweep 1: Unweighted multiscale [5, 15, 40] (contains K_5 -> guaranteed non-planar)
    g_np, _ = build_multiscale_network((5, 15, 40), seed=0, weighted=False)
    np_is_planar = bool(nx.is_planar(g_np.to_networkx()))
    assert not np_is_planar, "Multiscale [5,15,40] contains K_5 and must be non-planar."
    sweep_np = run_port_ordering_sweep(
        graph=g_np,
        coin="fourier",
        num_random_seeds=args.nonplanar_seeds,
        base_seed=args.base_seed,
        deterministic_orderings=("ascending", "degree_desc"),
        init=args.coin_init,
        normalization=args.normalization,
    )
    np_off = np.array([m.offdiag_contrast_ratio for m in sweep_np.random_metrics])
    np_aris = np.array(
        [
            float(score_community_kernel(sweep_np.random_P_stack[i], g_np, seed=42, include_louvain=False)["ari"])
            for i in range(args.nonplanar_seeds)
        ]
    )
    np_wf1s = np.array(
        [
            float(score_community_kernel(sweep_np.random_P_stack[i], g_np, seed=42, include_louvain=False)["worst_f1"])
            for i in range(args.nonplanar_seeds)
        ]
    )
    np_det_scores = {
        ord_name: {
            "offdiag_contrast": float(sweep_np.deterministic_metrics[ord_name].offdiag_contrast_ratio),
            "ari": float(score_community_kernel(sweep_np.deterministic_P[ord_name], g_np, seed=42, include_louvain=False)["ari"]),
            "worst_f1": float(score_community_kernel(sweep_np.deterministic_P[ord_name], g_np, seed=42, include_louvain=False)["worst_f1"]),
            "distinct_evals": int(sweep_np.deterministic_distinct_evals[ord_name]),
        }
        for ord_name in sweep_np.deterministic_P
    }
    np_grover_P = szegedy_infinite_time_average(
        g_np, init=args.coin_init, normalization=args.normalization
    )
    np_grover_sc = score_community_kernel(np_grover_P, g_np, seed=42, include_louvain=False)
    np_ens_sc = score_community_kernel(sweep_np.ensemble_mean_P, g_np, seed=42, include_louvain=False)

    print("=" * 94)
    print(f"Non-Planar Multiscale [5, 15, 40] (Unweighted, is_planar={np_is_planar}, {args.nonplanar_seeds} Seeds)")
    print("=" * 94)
    print(
        f"  Fourier random OffContr : {_summarize(np_off)} | ARI={np.mean(np_aris):.3f}+/-{np.std(np_aris):.3f}, "
        f"WorstF1={np.mean(np_wf1s):.3f}+/-{np.std(np_wf1s):.3f}"
    )
    print(
        f"  Fourier rel. disp.      : {sweep_np.mean_relative_matrix_dispersion:.4f} | "
        f"Grover max |diff|={sweep_np.grover_max_diff_across_seeds:.2e}"
    )
    print(
        f"  Grover (port-invariant) : OffContr={sweep_np.grover_metrics.offdiag_contrast_ratio:.2f}, "
        f"ARI={float(np_grover_sc['ari']):.3f}, WorstF1={float(np_grover_sc['worst_f1']):.3f}"
    )

    # Non-planar sweep 2: Weighted 60-stock US Equity Stage 1
    eq_sweep = _run_weighted_nonplanar_equity_sweep(
        num_seeds=args.equity_seeds, base_seed=args.base_seed
    )
    print("=" * 94)
    print(
        f"Non-Planar US Equity Stage 1 (Weighted, is_planar={eq_sweep['is_planar']}, "
        f"{args.equity_seeds} Seeds)"
    )
    print("=" * 94)
    print(
        f"  Fourier random ARI      : {eq_sweep['random_summary']['ari']['mean']:.3f} +/- "  # type: ignore[index]
        f"{eq_sweep['random_summary']['ari']['std']:.3f} | "  # type: ignore[index]
        f"OffContr={eq_sweep['random_summary']['offdiag_contrast']['mean']:.2f} +/- "  # type: ignore[index]
        f"{eq_sweep['random_summary']['offdiag_contrast']['std']:.2f} | "  # type: ignore[index]
        f"rel_disp={eq_sweep['random_summary']['mean_relative_matrix_dispersion']:.4f}"  # type: ignore[index]
    )
    print(
        f"  Fourier weight_desc     : ARI={eq_sweep['deterministic']['weight_desc']['ari']:.3f}, "  # type: ignore[index]
        f"OffContr={eq_sweep['deterministic']['weight_desc']['offdiag_contrast']:.2f}"  # type: ignore[index]
    )
    print(
        f"  Weighted Grover (inv.)  : ARI={eq_sweep['weighted_grover_invariant']['ari']:.3f}, "  # type: ignore[index]
        f"OffContr={eq_sweep['weighted_grover_invariant']['offdiag_contrast']:.2f}, "  # type: ignore[index]
        f"max |diff|={eq_sweep['weighted_grover_invariant']['grover_max_diff_across_seeds']:.2e}"  # type: ignore[index]
    )

    # Save structured JSON & CSV
    payload = {
        "provenance": provenance_metadata(
            "run_port_ordering_sweep.py",
            seeds={
                "base_seed": args.base_seed,
                "mukai_num_seeds": args.num_seeds,
                "nonplanar_multiscale_seeds": args.nonplanar_seeds,
                "nonplanar_equity_seeds": args.equity_seeds,
                "multiscale_graph_seed": 0,
                "cluster_seed": 42,
            },
            extra={
                "coin_init": args.coin_init,
                "normalization": args.normalization,
            },
        ),
        "mukai_21_planar": {
            "num_nodes": graph.num_nodes,
            "num_edges": graph.num_edges,
            "hilbert_dim": sweep.hilbert_dim,
            "is_planar": mukai_is_planar,
            "q_threshold": 1.0 / graph.num_directed_edges,
            "deterministic": {
                k: {**asdict(v), "distinct_evals": int(sweep.deterministic_distinct_evals[k])}
                for k, v in sweep.deterministic_metrics.items()
            },
            "random_summary": {
                "offdiag_contrast_ratio": summarize_samples(off_ratios),
                "contrast_ratio": summarize_samples(contrast_ratios),
                "self_localization_ratio": summarize_samples(self_locs),
                "modularity_like_score": summarize_samples(mod_likes),
                "threshold_accuracy": summarize_samples(accs),
                "threshold_precision": summarize_samples(precs),
                "threshold_recall": summarize_samples(recs),
                "distinct_evals_min": int(np.min(sweep.random_distinct_evals)),
                "distinct_evals_max": int(np.max(sweep.random_distinct_evals)),
                "distinct_evals_mean": float(np.mean(sweep.random_distinct_evals)),
                "mean_relative_matrix_dispersion": float(sweep.mean_relative_matrix_dispersion),
                "max_entrywise_std": float(np.max(sweep.ensemble_std_P)),
            },
            "ensemble_mean": asdict(me),
            "grover_invariant": {
                **asdict(mg),
                "distinct_evals": int(sweep.grover_distinct_evals),
                "max_diff_across_all_seeds": float(sweep.grover_max_diff_across_seeds),
            },
        },
        "multiscale_5_15_40_nonplanar": {
            "num_nodes": g_np.num_nodes,
            "num_edges": g_np.num_edges,
            "hilbert_dim": sweep_np.hilbert_dim,
            "is_planar": np_is_planar,
            "num_random_seeds": args.nonplanar_seeds,
            "deterministic": np_det_scores,
            "random_summary": {
                "offdiag_contrast_ratio": summarize_samples(np_off),
                "ari": summarize_samples(np_aris),
                "worst_f1": summarize_samples(np_wf1s),
                "mean_relative_matrix_dispersion": float(sweep_np.mean_relative_matrix_dispersion),
                "max_entrywise_std": float(np.max(sweep_np.ensemble_std_P)),
            },
            "ensemble_mean": {
                "offdiag_contrast": float(sweep_np.ensemble_mean_metrics.offdiag_contrast_ratio),
                "ari": float(np_ens_sc["ari"]),  # type: ignore[arg-type]
                "worst_f1": float(np_ens_sc["worst_f1"]),  # type: ignore[arg-type]
            },
            "grover_invariant": {
                "offdiag_contrast": float(sweep_np.grover_metrics.offdiag_contrast_ratio),
                "ari": float(np_grover_sc["ari"]),  # type: ignore[arg-type]
                "worst_f1": float(np_grover_sc["worst_f1"]),  # type: ignore[arg-type]
                "distinct_evals": int(sweep_np.grover_distinct_evals),
                "max_diff_across_all_seeds": float(sweep_np.grover_max_diff_across_seeds),
            },
        },
        "equity_stage1_nonplanar": eq_sweep,
    }

    csv_rows: list[dict[str, object]] = []
    for ord_name, m in sweep.deterministic_metrics.items():
        csv_rows.append(
            {
                "graph": "mukai_21_planar",
                "is_planar": mukai_is_planar,
                "ordering": f"Fourier ({ord_name})",
                "offdiag_contrast": m.offdiag_contrast_ratio,
                "self_loc": m.self_localization_ratio,
                "modularity_like": m.modularity_like_score,
                "threshold_accuracy": m.threshold_accuracy,
                "distinct_evals": int(sweep.deterministic_distinct_evals[ord_name]),
                "ari": None,
                "worst_f1": None,
            }
        )
    csv_rows.append(
        {
            "graph": "mukai_21_planar",
            "is_planar": mukai_is_planar,
            "ordering": f"Fourier random mean (n={args.num_seeds})",
            "offdiag_contrast": float(np.mean(off_ratios)),
            "self_loc": float(np.mean(self_locs)),
            "modularity_like": float(np.mean(mod_likes)),
            "threshold_accuracy": float(np.mean(accs)),
            "distinct_evals": float(np.mean(sweep.random_distinct_evals)),
            "ari": None,
            "worst_f1": None,
        }
    )
    csv_rows.append(
        {
            "graph": "mukai_21_planar",
            "is_planar": mukai_is_planar,
            "ordering": "Grover (port-invariant)",
            "offdiag_contrast": mg.offdiag_contrast_ratio,
            "self_loc": mg.self_localization_ratio,
            "modularity_like": mg.modularity_like_score,
            "threshold_accuracy": mg.threshold_accuracy,
            "distinct_evals": int(sweep.grover_distinct_evals),
            "ari": None,
            "worst_f1": None,
        }
    )
    for ord_name, d_sc in np_det_scores.items():
        csv_rows.append(
            {
                "graph": "multiscale_5_15_40_nonplanar",
                "is_planar": np_is_planar,
                "ordering": f"Fourier ({ord_name})",
                "offdiag_contrast": d_sc["offdiag_contrast"],
                "self_loc": None,
                "modularity_like": None,
                "threshold_accuracy": None,
                "distinct_evals": d_sc["distinct_evals"],
                "ari": d_sc["ari"],
                "worst_f1": d_sc["worst_f1"],
            }
        )
    csv_rows.append(
        {
            "graph": "multiscale_5_15_40_nonplanar",
            "is_planar": np_is_planar,
            "ordering": f"Fourier random mean (n={args.nonplanar_seeds})",
            "offdiag_contrast": float(np.mean(np_off)),
            "self_loc": None,
            "modularity_like": None,
            "threshold_accuracy": None,
            "distinct_evals": float(np.mean(sweep_np.random_distinct_evals)),
            "ari": float(np.mean(np_aris)),
            "worst_f1": float(np.mean(np_wf1s)),
        }
    )
    csv_rows.append(
        {
            "graph": "multiscale_5_15_40_nonplanar",
            "is_planar": np_is_planar,
            "ordering": "Grover (port-invariant)",
            "offdiag_contrast": float(sweep_np.grover_metrics.offdiag_contrast_ratio),
            "self_loc": None,
            "modularity_like": None,
            "threshold_accuracy": None,
            "distinct_evals": int(sweep_np.grover_distinct_evals),
            "ari": float(np_grover_sc["ari"]),  # type: ignore[arg-type]
            "worst_f1": float(np_grover_sc["worst_f1"]),  # type: ignore[arg-type]
        }
    )
    for ord_name, d_sc in eq_sweep["deterministic"].items():  # type: ignore[union-attr]
        csv_rows.append(
            {
                "graph": "equity_stage1_nonplanar",
                "is_planar": eq_sweep["is_planar"],
                "ordering": f"Fourier ({ord_name})",
                "offdiag_contrast": d_sc["offdiag_contrast"],
                "self_loc": None,
                "modularity_like": None,
                "threshold_accuracy": None,
                "distinct_evals": None,
                "ari": d_sc["ari"],
                "worst_f1": d_sc["worst_f1"],
            }
        )
    csv_rows.append(
        {
            "graph": "equity_stage1_nonplanar",
            "is_planar": eq_sweep["is_planar"],
            "ordering": f"Fourier random mean (n={args.equity_seeds})",
            "offdiag_contrast": eq_sweep["random_summary"]["offdiag_contrast"]["mean"],  # type: ignore[index]
            "self_loc": None,
            "modularity_like": None,
            "threshold_accuracy": None,
            "distinct_evals": None,
            "ari": eq_sweep["random_summary"]["ari"]["mean"],  # type: ignore[index]
            "worst_f1": eq_sweep["random_summary"]["worst_f1"]["mean"],  # type: ignore[index]
        }
    )
    csv_rows.append(
        {
            "graph": "equity_stage1_nonplanar",
            "is_planar": eq_sweep["is_planar"],
            "ordering": "Weighted Grover (port-invariant)",
            "offdiag_contrast": eq_sweep["weighted_grover_invariant"]["offdiag_contrast"],  # type: ignore[index]
            "self_loc": None,
            "modularity_like": None,
            "threshold_accuracy": None,
            "distinct_evals": None,
            "ari": eq_sweep["weighted_grover_invariant"]["ari"],  # type: ignore[index]
            "worst_f1": eq_sweep["weighted_grover_invariant"]["worst_f1"],  # type: ignore[index]
        }
    )

    json_path = out_dir / "port_ordering_sensitivity.json"
    csv_path = out_dir / "port_ordering_sensitivity.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(payload), fh, indent=2)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    saved = plot_port_ordering_sensitivity(sweep, graph, args.output)
    print("\nSaved artifacts:")
    for p in (json_path, csv_path, saved):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

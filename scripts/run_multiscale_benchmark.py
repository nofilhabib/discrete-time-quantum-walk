#!/usr/bin/env python3
"""Run the Multiscale [5, 15, 40] Heterogeneous-Community Benchmark (100 Seeds).

Compares time-scale-invariant DTQW P_bar(inf) (Weighted Grover, Lazy Weighted Grover,
Bright-Only, Fourier) and classical baselines (Regularized Spectral, Squared-Eigenvector
Bright, Dense 1/R_eff, Direct on W) against Classical Random Walk swept over
T in {1, 2, 3, 5, 8, 12, 20, 35, 60, 100}, averaged over 100 random graph seeds.

Evaluates both weighted=True (primary benchmark) and weighted=False (unweighted check),
reporting mean, std, 95% bootstrap CI, and paired Wilcoxon p-values.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _experiment_utils import (
    json_sanitize,
    paired_wilcoxon_test,
    provenance_metadata,
    summarize_samples,
)
from dtqw.baselines import evaluate_regularized_spectral, squared_eigenvector_bright_kernel
from dtqw.graph import CommunityGraph, add_lazy_self_loops
from dtqw.metrics import score_community_kernel
from dtqw.multiscale import build_multiscale_network
from dtqw.operators import build_evolution_operator
from dtqw.plots import plot_multiscale_heatmaps, plot_multiscale_rw_vs_dtqw
from dtqw.szegedy import compute_effective_resistances, szegedy_infinite_time_average
from dtqw.walk import (
    classical_rw_finite_average,
    infinite_time_average,
    spectral_decomposition_unitary,
)

METRIC_KEYS = (
    "ari_spectral",
    "nmi_spectral",
    "ari_louvain",
    "num_louv",
    "f1_small",
    "f1_medium",
    "f1_large",
    "worst_f1",
    "macro_f1",
    "louv_worst_f1",
    "louv_macro_f1",
    "contrast_small",
    "contrast_medium",
    "contrast_large",
    "offdiag_contrast",
)

BASELINE_SPECS: tuple[tuple[str, str], ...] = (
    ("Weighted Grover (a=0)", "degree"),
    ("Lazy Grover (a=0.5)", "degree"),
    ("Lazy Grover (a=1.0)", "degree"),
    ("Bright-Only (|w_i>)", "degree"),
    ("Squared-Evec Bright", "none"),
    ("Reg. Spectral (tau=mean_s)", "symmetric_strength_plus_tau"),
    ("Reg. Spectral (tau=2*mean_s)", "symmetric_strength_plus_tau"),
    ("Dense 1/R_eff Kernel", "none"),
    ("Fourier (weight_desc)", "degree"),
    ("Direct on W", "none"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multiscale [5, 15, 40] heterogeneous-community DTQW vs. Classical RW benchmark."
    )
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def _extract_scores(sc: dict[str, object]) -> dict[str, float]:
    per_f1 = sc["per_community_f1"]  # type: ignore[assignment]
    per_c = sc["per_community_contrast"]  # type: ignore[assignment]
    return {
        "ari_spectral": float(sc["ari_spectral"]),  # type: ignore[arg-type]
        "nmi_spectral": float(sc["nmi_spectral"]),  # type: ignore[arg-type]
        "ari_louvain": float(sc["ari_louvain"]),  # type: ignore[arg-type]
        "num_louv": float(sc["num_louv"]),  # type: ignore[arg-type]
        "f1_small": float(per_f1[0]),  # type: ignore[index]
        "f1_medium": float(per_f1[1]),  # type: ignore[index]
        "f1_large": float(per_f1[2]),  # type: ignore[index]
        "worst_f1": float(sc["worst_f1"]),  # type: ignore[arg-type]
        "macro_f1": float(sc["macro_f1"]),  # type: ignore[arg-type]
        "louv_worst_f1": float(sc["louv_worst_f1"]),  # type: ignore[arg-type]
        "louv_macro_f1": float(sc["louv_macro_f1"]),  # type: ignore[arg-type]
        "contrast_small": float(per_c[0]),  # type: ignore[index]
        "contrast_medium": float(per_c[1]),  # type: ignore[index]
        "contrast_large": float(per_c[2]),  # type: ignore[index]
        "offdiag_contrast": float(sc["offdiag_contrast"]),  # type: ignore[arg-type]
    }


def _score_matrix(
    P: np.ndarray,
    graph: CommunityGraph,
    cluster_seed: int = 42,
    column_scale: str = "degree",
) -> dict[str, float]:
    """Delegate to canonical ``dtqw.metrics.score_community_kernel`` (strict A_ii = 0)."""
    sc = score_community_kernel(
        P,
        graph,
        seed=cluster_seed,
        include_louvain=True,
        louvain_resolution=1.0,
        column_scale=column_scale,  # type: ignore[arg-type]
    )
    return _extract_scores(sc)


def _coupling_ratios(graph: CommunityGraph) -> tuple[float, float]:
    """Return (per_edge_mean_ratio, total_cut_weight_ratio) on simple edges."""
    W = graph.weights
    comm = graph.node_to_community
    intra_w: list[float] = []
    inter_w: list[float] = []
    for u, v in graph.edges:
        if u == v:
            continue
        w = float(W[u, v])
        if comm[u] == comm[v]:
            intra_w.append(w)
        else:
            inter_w.append(w)
    per_edge_ratio = float(np.mean(inter_w)) / max(float(np.mean(intra_w)), 1e-15)
    total_cut_ratio = float(np.sum(inter_w)) / max(float(np.sum(intra_w)), 1e-15)
    return per_edge_ratio, total_cut_ratio


def _run_suite(
    weighted: bool,
    num_seeds: int,
    base_seed: int,
    T_values: tuple[int, ...],
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, dict[str, tuple[float, float]]],
    dict[str, object],
    tuple[CommunityGraph, list[tuple[str, np.ndarray]]],
]:
    baseline_names = tuple(name for name, _ in BASELINE_SPECS)

    crw_raw = {k: np.zeros((len(T_values), num_seeds), dtype=float) for k in METRIC_KEYS}
    base_raw = {
        name: {k: np.zeros(num_seeds, dtype=float) for k in METRIC_KEYS}
        for name in baseline_names
    }

    aspls = {"small": [], "medium": [], "large": []}
    per_edge_ratios: list[float] = []
    total_cut_ratios: list[float] = []
    rep_graph: CommunityGraph | None = None
    rep_matrices: list[tuple[str, np.ndarray]] = []

    for s_idx in range(num_seeds):
        seed = base_seed + s_idx
        g, diag = build_multiscale_network((5, 15, 40), seed=seed, weighted=weighted)
        aspls["small"].append(diag["aspl_small"])
        aspls["medium"].append(diag["aspl_medium"])
        aspls["large"].append(diag["aspl_large"])
        pe_r, tc_r = _coupling_ratios(g)
        per_edge_ratios.append(pe_r)
        total_cut_ratios.append(tc_r)

        # Classical RW sweep over T (include_t0=False)
        P_crw_3 = None
        P_crw_40 = None
        for t_idx, T in enumerate(T_values):
            P_crw = classical_rw_finite_average(
                g, T=T, normalization="target_degree", include_t0=False, use_edge_weights=weighted
            )
            sc = _score_matrix(P_crw, g, column_scale="strength" if weighted else "degree")
            for k in METRIC_KEYS:
                crw_raw[k][t_idx, s_idx] = sc[k]
            if s_idx == 0 and T == 3:
                P_crw_3 = P_crw
            if s_idx == 0 and T == 35:
                P_crw_40 = classical_rw_finite_average(
                    g, T=40, normalization="target_degree", include_t0=False, use_edge_weights=weighted
                )

        # Weighted Grover (alpha=0) via exact O(N^3) Szegedy solver
        P_wg = szegedy_infinite_time_average(
            g, init="incoherent_ports", normalization="target_degree"
        )
        sc_wg = _score_matrix(P_wg, g, column_scale="degree")
        for k in METRIC_KEYS:
            base_raw["Weighted Grover (a=0)"][k][s_idx] = sc_wg[k]

        # Lazy Weighted Grover (alpha=0.5 & alpha=1.0) via exact O(N^3) Szegedy solver
        for alpha, label in ((0.5, "Lazy Grover (a=0.5)"), (1.0, "Lazy Grover (a=1.0)")):
            g_lazy = add_lazy_self_loops(g, self_loop_alpha=alpha)
            P_lg = szegedy_infinite_time_average(
                g_lazy, init="incoherent_ports", normalization="target_degree"
            )
            sc_lg = _score_matrix(P_lg, g_lazy, column_scale="degree")
            for k in METRIC_KEYS:
                base_raw[label][k][s_idx] = sc_lg[k]

        # Bright-Only (|w_i> pure)
        P_br = szegedy_infinite_time_average(
            g, init="weighted_superposition", normalization="target_degree"
        )
        sc_br = _score_matrix(P_br, g, column_scale="degree")
        for k in METRIC_KEYS:
            base_raw["Bright-Only (|w_i>)"][k][s_idx] = sc_br[k]

        # Squared-Eigenvector Bright Kernel
        K_sq = squared_eigenvector_bright_kernel(g, block_degenerate=not weighted)
        sc_sq = _score_matrix(K_sq, g, column_scale="none")
        for k in METRIC_KEYS:
            base_raw["Squared-Evec Bright"][k][s_idx] = sc_sq[k]

        # Regularized Spectral Clustering (tau = mean_s and 2 * mean_s)
        sc_rs1 = _extract_scores(
            evaluate_regularized_spectral(g, tau_multiplier=1.0, seed=42, include_louvain=True)
        )
        sc_rs2 = _extract_scores(
            evaluate_regularized_spectral(g, tau_multiplier=2.0, seed=42, include_louvain=True)
        )
        for k in METRIC_KEYS:
            base_raw["Reg. Spectral (tau=mean_s)"][k][s_idx] = sc_rs1[k]
            base_raw["Reg. Spectral (tau=2*mean_s)"][k][s_idx] = sc_rs2[k]

        # Dense 1/R_eff Kernel
        _, _, R_eff = compute_effective_resistances(g.weights)
        K_reff = np.where(np.isfinite(R_eff) & (R_eff > 1e-12), 1.0 / np.where(np.isfinite(R_eff) & (R_eff > 1e-12), R_eff, 1.0), 0.0)
        np.fill_diagonal(K_reff, 0.0)
        sc_re = _score_matrix(K_reff, g, column_scale="none")
        for k in METRIC_KEYS:
            base_raw["Dense 1/R_eff Kernel"][k][s_idx] = sc_re[k]

        # Fourier DTQW (weight_desc)
        U_f, _, _, sp_f = build_evolution_operator(g, coin="fourier")
        spec_f = spectral_decomposition_unitary(U_f)
        P_f = infinite_time_average(
            U_f, sp_f, normalization="target_degree", spectrum=spec_f, graph=g
        )
        sc_f = _score_matrix(P_f, g, column_scale="degree")
        for k in METRIC_KEYS:
            base_raw["Fourier (weight_desc)"][k][s_idx] = sc_f[k]

        # Direct Baseline on W
        W_dir = g.weights.copy()
        np.fill_diagonal(W_dir, 0.0)
        sc_w = _score_matrix(W_dir, g, column_scale="none")
        for k in METRIC_KEYS:
            base_raw["Direct on W"][k][s_idx] = sc_w[k]

        if s_idx == 0:
            rep_graph = g
            assert P_crw_3 is not None and P_crw_40 is not None
            rep_matrices = [
                ("Weighted Grover $\\bar{P}(\\infty)$", P_wg),
                ("Fourier $\\bar{P}(\\infty)$", P_f),
                ("Classical RW $\\bar{P}(T=3)$", P_crw_3),
                ("Classical RW $\\bar{P}(T=40)$", P_crw_40),
            ]

    crw_curves = {
        k: (np.mean(crw_raw[k], axis=1), np.std(crw_raw[k], axis=1)) for k in METRIC_KEYS
    }
    baselines = {
        name: {k: (float(np.mean(base_raw[name][k])), float(np.std(base_raw[name][k]))) for k in METRIC_KEYS}
        for name in baseline_names
    }

    # Detailed statistical summaries (mean, std, median, IQR, 95% bootstrap CI)
    crw_stats_json = {
        str(T): {k: summarize_samples(crw_raw[k][idx]) for k in METRIC_KEYS}
        for idx, T in enumerate(T_values)
    }
    base_stats_json = {
        name: {k: summarize_samples(base_raw[name][k]) for k in METRIC_KEYS}
        for name in baseline_names
    }

    best_t_worst_idx = int(np.argmax(crw_curves["worst_f1"][0]))
    best_t_louv_idx = int(np.argmax(crw_curves["ari_louvain"][0]))

    # Paired Wilcoxon tests: Weighted Grover vs key baselines
    wilcoxon_tests: dict[str, dict[str, dict[str, float]]] = {}
    wg_label = "Weighted Grover (a=0)"
    for comp_name in (
        "Bright-Only (|w_i>)",
        "Squared-Evec Bright",
        "Reg. Spectral (tau=mean_s)",
        "Reg. Spectral (tau=2*mean_s)",
        "Dense 1/R_eff Kernel",
        "Direct on W",
    ):
        wilcoxon_tests[f"Weighted_Grover_vs_{comp_name}"] = {
            m: paired_wilcoxon_test(base_raw[wg_label][m], base_raw[comp_name][m])
            for m in ("ari_spectral", "worst_f1", "macro_f1", "contrast_small", "offdiag_contrast")
        }
    wilcoxon_tests[f"Weighted_Grover_vs_CRW_oracle_T{T_values[best_t_worst_idx]}"] = {
        m: paired_wilcoxon_test(base_raw[wg_label][m], crw_raw[m][best_t_worst_idx])
        for m in ("ari_spectral", "worst_f1", "macro_f1", "contrast_small", "offdiag_contrast")
    }

    suite_json: dict[str, object] = {
        "weighted": weighted,
        "coupling_diagnostics": {
            "per_edge_mean_ratio": summarize_samples(per_edge_ratios),
            "total_cut_weight_ratio": summarize_samples(total_cut_ratios),
        },
        "aspl_means": {k: float(np.mean(v)) for k, v in aspls.items()},
        "crw_by_T": crw_stats_json,
        "oracle_crw": {
            "best_worst_f1": {
                "T": int(T_values[best_t_worst_idx]),
                "oracle": True,
                **crw_stats_json[str(T_values[best_t_worst_idx])],
            },
            "best_louvain_ari": {
                "T": int(T_values[best_t_louv_idx]),
                "oracle": True,
                **crw_stats_json[str(T_values[best_t_louv_idx])],
            },
        },
        "baselines": base_stats_json,
        "paired_wilcoxon": wilcoxon_tests,
    }

    mode_lbl = "WEIGHTED (primary)" if weighted else "UNWEIGHTED (pure topology)"
    print(f"\n{'=' * 116}")
    print(f"Multiscale [5, 15, 40] Benchmark — {mode_lbl} ({num_seeds} Seeds)")
    print(f"{'=' * 116}")
    print(
        f"Mean internal ASPL: Small(n=5)={np.mean(aspls['small']):.2f}, "
        f"Medium(n=15)={np.mean(aspls['medium']):.2f}, Large(n=40)={np.mean(aspls['large']):.2f} | "
        f"w_out/w_in={np.mean(per_edge_ratios):.3f}, cut_ratio={np.mean(total_cut_ratios):.3f}"
    )

    print("\n### Classical Random Walk Sweep across Stopping Time T")
    print(
        "| T | ARI(Spec) | ARI(Louv) | #Louv | F1(n=5) | F1(n=15) | F1(n=40) | WorstF1 | MacroF1 | Contr(5) | Contr(40) |"
    )
    print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for idx, T in enumerate(T_values):
        print(
            f"| {T:3d} | {crw_curves['ari_spectral'][0][idx]:.3f}+/-{crw_curves['ari_spectral'][1][idx]:.2f} | "
            f"{crw_curves['ari_louvain'][0][idx]:.3f}+/-{crw_curves['ari_louvain'][1][idx]:.2f} | "
            f"{crw_curves['num_louv'][0][idx]:.1f} | "
            f"{crw_curves['f1_small'][0][idx]:.3f} | {crw_curves['f1_medium'][0][idx]:.3f} | "
            f"{crw_curves['f1_large'][0][idx]:.3f} | "
            f"{crw_curves['worst_f1'][0][idx]:.3f} | {crw_curves['macro_f1'][0][idx]:.3f} | "
            f"{crw_curves['contrast_small'][0][idx]:.1f} | {crw_curves['contrast_large'][0][idx]:.1f} |"
        )

    print("\n### Time-Scale-Invariant DTQWs & Classical Baselines (vs. Oracle Best Fixed-T CRW)")
    print(
        "| Model | ARI(Spec) | ARI 95% CI | ARI(Louv) | WorstF1 | WorstF1 95% CI | MacroF1 | Contr(5) | Contr(40) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for label, tidx in (
        (f"CRW [oracle WorstF1, T={T_values[best_t_worst_idx]}]", best_t_worst_idx),
        (f"CRW [oracle LouvARI, T={T_values[best_t_louv_idx]}]", best_t_louv_idx),
    ):
        st = crw_stats_json[str(T_values[tidx])]
        print(
            f"| {label} | {st['ari_spectral']['mean']:.3f} | "
            f"[{st['ari_spectral']['ci95_low']:.3f}, {st['ari_spectral']['ci95_high']:.3f}] | "
            f"{st['ari_louvain']['mean']:.3f} | {st['worst_f1']['mean']:.3f} | "
            f"[{st['worst_f1']['ci95_low']:.3f}, {st['worst_f1']['ci95_high']:.3f}] | "
            f"{st['macro_f1']['mean']:.3f} | {st['contrast_small']['mean']:.1f} | {st['contrast_large']['mean']:.1f} |"
        )

    for name in baseline_names:
        st = base_stats_json[name]
        print(
            f"| {name} | {st['ari_spectral']['mean']:.3f} | "
            f"[{st['ari_spectral']['ci95_low']:.3f}, {st['ari_spectral']['ci95_high']:.3f}] | "
            f"{st['ari_louvain']['mean']:.3f} | {st['worst_f1']['mean']:.3f} | "
            f"[{st['worst_f1']['ci95_low']:.3f}, {st['worst_f1']['ci95_high']:.3f}] | "
            f"{st['macro_f1']['mean']:.3f} | {st['contrast_small']['mean']:.1f} | {st['contrast_large']['mean']:.1f} |"
        )

    assert rep_graph is not None
    return crw_curves, baselines, suite_json, (rep_graph, rep_matrices)


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    T_values = (1, 2, 3, 5, 8, 12, 20, 35, 60, 100)

    # Primary benchmark: weighted=True
    crw_w, base_w, json_w, (rep_g, rep_mats) = _run_suite(
        weighted=True, num_seeds=args.num_seeds, base_seed=args.base_seed, T_values=T_values
    )

    # Secondary check: weighted=False (purely topological)
    crw_u, base_u, json_u, _ = _run_suite(
        weighted=False, num_seeds=args.num_seeds, base_seed=args.base_seed, T_values=T_values
    )

    summary_json: dict[str, object] = {
        "provenance": provenance_metadata(
            "run_multiscale_benchmark.py",
            seeds={
                "base_seed": args.base_seed,
                "num_seeds": args.num_seeds,
                "cluster_seed": 42,
                "bootstrap_seed": 42,
            },
            extra={
                "sizes": [5, 15, 40],
                "intra_weight_range": [0.6, 1.0],
                "inter_weight_range": [0.15, 0.30],
                "T_values": list(T_values),
                "crw_include_t0": False,
            },
        ),
        "num_seeds": args.num_seeds,
        "base_seed": args.base_seed,
        "T_values": list(T_values),
        "crw_include_t0": False,
        "weighted": json_w,
        "unweighted": json_u,
    }

    csv_rows: list[dict[str, object]] = []
    col_scale_map = dict(BASELINE_SPECS)
    for regime, regime_json in (("weighted", json_w), ("unweighted", json_u)):
        crw_by_T = regime_json["crw_by_T"]  # type: ignore[index]
        for T in T_values:
            st_dict = crw_by_T[str(T)]
            row: dict[str, object] = {
                "regime": regime,
                "model": f"Classical RW (T={T})",
                "T": int(T),
                "oracle": False,
                "column_scale": "strength" if regime == "weighted" else "degree",
            }
            for k in METRIC_KEYS:
                row[f"{k}_mean"] = st_dict[k]["mean"]
                row[f"{k}_std"] = st_dict[k]["std"]
                row[f"{k}_ci95_low"] = st_dict[k]["ci95_low"]
                row[f"{k}_ci95_high"] = st_dict[k]["ci95_high"]
            csv_rows.append(row)

        base_stats = regime_json["baselines"]  # type: ignore[index]
        for name, st_dict in base_stats.items():
            row = {
                "regime": regime,
                "model": name,
                "T": None,
                "oracle": False,
                "column_scale": col_scale_map.get(name, "degree"),
            }
            for k in METRIC_KEYS:
                row[f"{k}_mean"] = st_dict[k]["mean"]
                row[f"{k}_std"] = st_dict[k]["std"]
                row[f"{k}_ci95_low"] = st_dict[k]["ci95_low"]
                row[f"{k}_ci95_high"] = st_dict[k]["ci95_high"]
            csv_rows.append(row)

    json_path = out_dir / "multiscale_benchmark_summary.json"
    csv_path = out_dir / "multiscale_benchmark_summary.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(summary_json), fh, indent=2)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    p1 = plot_multiscale_rw_vs_dtqw(
        T_values=T_values,
        crw_curves=crw_w,
        baselines=base_w,
        output_path=out_dir / "multiscale_rw_vs_dtqw.png",
        weighted=True,
        num_seeds=args.num_seeds,
    )
    p2 = plot_multiscale_heatmaps(
        matrices=rep_mats,
        graph=rep_g,
        output_path=out_dir / "multiscale_heatmaps.png",
    )
    print("\nSaved artifacts:")
    for p in (json_path, csv_path, p1, p2):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproducible Bright-Only vs. Dark-Only vs. Full Bright+Dark & Classical Baselines Ablation Suite.

Evaluates the exact division of labor between the Bright Szegedy sector, the
(D - 2N + 1)-dimensional Dark Subspace, and strong classical spectral/resistance/RW
baselines across all regimes (100 seeds for synthetic sweeps):
  1. Weighted [5, 15, 40] (100 seeds, intra_weight_range=(0.6, 1.0))
  2. Unweighted [5, 15, 40] (100 seeds)
  3. Upward multi-edge coupling sweep w_out / w_in in {0.35, 1.0, 2.0, 3.0}
     (100 seeds each, consistent intra_weight_range=(0.6, 1.0), logging both per-edge
     mean ratio and total cut-weight ratio)
  4. Equity Stage 1 (60 US equities, 6 GICS sectors, RMT-cleaned)
  5. SEC EDGAR 13F Stage 1 Manager-IDF (82 true equities, aligned single-quarter 23 filers):
     both 4-group external GICS AND binary Biotech external GICS.

Models compared (all evaluated under identical symmetrized A = 0.5*(M+M^T), A_ii = 0
Spectral Clustering):
  - Full Bright+Dark (incoherent_ports: rho_i = (1/d_i) P_i)
  - Full Bright+Dark (weighted_mixed:   rho_i = (1/s_i) W_i)
  - Bright-Only (weighted_superposition |w_i>, zero Dark overlap)
  - Bright Component (incoherent_ports)
  - Dark-Only (+1 & -1 combined, incoherent_ports)
  - Dark+ Only (+1 ker(B), incoherent_ports)
  - Dark- Only (-1 ker(|B|), incoherent_ports)
  - Reg. Spectral (tau = mean_s)
  - Reg. Spectral (tau = 2 * mean_s)
  - Squared-Eigenvector Bright (sum u^2 u^2)
  - Dense 1/R_eff Kernel (classical commute-time / resistance affinity)
  - Direct on W
  - Plus deduplicated 73-config Classical/Lazy RW best reference (oracle=True) on multiscale weighted.

Outputs:
  - outputs/bright_dark_ablation.json
  - outputs/bright_dark_ablation.csv
  - outputs/bright_dark_ablation.png
"""

from __future__ import annotations

import argparse
import json
import sys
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

from _experiment_utils import (
    json_sanitize,
    paired_wilcoxon_test,
    provenance_metadata,
    summarize_samples,
)
from dtqw.baselines import (
    deduplicated_lazy_rw_grid,
    evaluate_regularized_spectral,
    squared_eigenvector_bright_kernel,
)
from dtqw.finance import (
    DEFAULT_CACHE_PATH,
    build_stage1_denoised_graph,
    load_or_download_sector_returns,
)
from dtqw.graph import CommunityGraph
from dtqw.metrics import score_community_kernel
from dtqw.multiscale import build_multiscale_network
from dtqw.sec13f import (
    DEFAULT_13F_CACHE_PATH,
    build_13f_stock_graphs,
    load_or_download_13f_holdings,
)
from dtqw.szegedy import compute_effective_resistances, szegedy_infinite_time_average
from dtqw.walk import classical_rw_transition_matrix, normalize_transition_matrix

OUT_DIR = PROJECT_ROOT / "outputs"

MODEL_ORDER: tuple[str, ...] = (
    "Full Bright+Dark (incoherent_ports)",
    "Full Bright+Dark (weighted_mixed)",
    "Bright-Only (|w_i> pure)",
    "Bright Component (incoherent_ports)",
    "Dark-Only (+1 & -1, incoherent)",
    "Dark+ Only (+1 ker(B), incoherent)",
    "Dark- Only (-1 ker(|B|), incoherent)",
    "Reg. Spectral (tau=mean_s)",
    "Reg. Spectral (tau=2*mean_s)",
    "Squared-Eigenvector Bright (sum u^2 u^2)",
    "Dense 1/R_eff Kernel",
    "Direct on W",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 100-seed Bright/Dark & classical baseline ablation suite.")
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--base-seed", type=int, default=0)
    return parser.parse_args()


def _extract_flat_score(sc: dict[str, object]) -> dict[str, float]:
    out: dict[str, float] = {
        "ari": float(sc["ari"]),  # type: ignore[arg-type]
        "nmi": float(sc["nmi"]),  # type: ignore[arg-type]
        "worst_f1": float(sc["worst_f1"]),  # type: ignore[arg-type]
        "macro_f1": float(sc["macro_f1"]),  # type: ignore[arg-type]
        "offdiag_contrast": float(sc["offdiag_contrast"]),  # type: ignore[arg-type]
        "smallest_f1": float(sc["smallest_f1"]),  # type: ignore[arg-type]
        "smallest_contrast": float(sc["smallest_contrast"]),  # type: ignore[arg-type]
        "weakest_contrast": float(sc["weakest_contrast"]),  # type: ignore[arg-type]
    }
    per_f1 = sc["per_community_f1"]  # type: ignore[assignment]
    for cid, score in per_f1.items():  # type: ignore[union-attr]
        out[f"f1_c{cid}"] = float(score)
    return out


def _score_matrix(
    M: np.ndarray,
    graph: CommunityGraph,
    cluster_seed: int = 42,
    column_scale: str = "degree",
) -> dict[str, float]:
    """Delegate to canonical ``dtqw.metrics.score_community_kernel`` (strict A_ii = 0)."""
    sc = score_community_kernel(
        M,
        graph,
        seed=cluster_seed,
        include_louvain=False,
        column_scale=column_scale,  # type: ignore[arg-type]
    )
    return _extract_flat_score(sc)


def _coupling_stats(graphs: list[CommunityGraph]) -> dict[str, dict[str, float]]:
    per_edge_ratios: list[float] = []
    total_cut_ratios: list[float] = []
    for g in graphs:
        W = g.weights
        comm = g.node_to_community
        intra_w: list[float] = []
        inter_w: list[float] = []
        for u, v in g.edges:
            if u == v:
                continue
            w = float(W[u, v])
            if comm[u] == comm[v]:
                intra_w.append(w)
            else:
                inter_w.append(w)
        per_edge_ratios.append(float(np.mean(inter_w)) / max(float(np.mean(intra_w)), 1e-15))
        total_cut_ratios.append(float(np.sum(inter_w)) / max(float(np.sum(intra_w)), 1e-15))
    return {
        "per_edge_mean_ratio": summarize_samples(per_edge_ratios),
        "total_cut_weight_ratio": summarize_samples(total_cut_ratios),
    }


def _evaluate_all_models_single_graph(
    graph: CommunityGraph,
    block_degenerate_sq: bool = False,
) -> dict[str, dict[str, float]]:
    """Compute and score all 12 ablation models on a single graph."""
    d = graph.degrees.astype(float)
    comp_incoh = szegedy_infinite_time_average(
        graph, init="incoherent_ports", normalization="target_degree", return_components=True
    )
    spec = comp_incoh.spectrum
    P_wmix = szegedy_infinite_time_average(
        graph, init="weighted_mixed", normalization="target_degree", spectrum=spec
    )
    P_wpure = szegedy_infinite_time_average(
        graph, init="weighted_superposition", normalization="target_degree", spectrum=spec
    )

    P_bright_comp = (
        comp_incoh.P_raw_perron
        + comp_incoh.P_raw_bright_interior
        + comp_incoh.P_raw_bright_minus_one
    ) / d[np.newaxis, :]
    P_dark_both = (comp_incoh.P_raw_dark_plus + comp_incoh.P_raw_dark_minus) / d[np.newaxis, :]
    P_dark_plus = comp_incoh.P_raw_dark_plus / d[np.newaxis, :]
    P_dark_minus = comp_incoh.P_raw_dark_minus / d[np.newaxis, :]

    K_sq = squared_eigenvector_bright_kernel(graph, block_degenerate=block_degenerate_sq)

    _, _, R_eff = compute_effective_resistances(graph.weights)
    valid_r = np.isfinite(R_eff) & (R_eff > 1e-12)
    K_reff = np.where(valid_r, 1.0 / np.where(valid_r, R_eff, 1.0), 0.0)
    np.fill_diagonal(K_reff, 0.0)

    W_dir = graph.weights.copy()
    np.fill_diagonal(W_dir, 0.0)

    scores: dict[str, dict[str, float]] = {
        "Full Bright+Dark (incoherent_ports)": _score_matrix(comp_incoh.P_total, graph, column_scale="degree"),
        "Full Bright+Dark (weighted_mixed)": _score_matrix(P_wmix, graph, column_scale="degree"),
        "Bright-Only (|w_i> pure)": _score_matrix(P_wpure, graph, column_scale="degree"),
        "Bright Component (incoherent_ports)": _score_matrix(P_bright_comp, graph, column_scale="degree"),
        "Dark-Only (+1 & -1, incoherent)": _score_matrix(P_dark_both, graph, column_scale="degree"),
        "Dark+ Only (+1 ker(B), incoherent)": _score_matrix(P_dark_plus, graph, column_scale="degree"),
        "Dark- Only (-1 ker(|B|), incoherent)": _score_matrix(P_dark_minus, graph, column_scale="degree"),
        "Reg. Spectral (tau=mean_s)": _extract_flat_score(
            evaluate_regularized_spectral(graph, tau_multiplier=1.0, seed=42, include_louvain=False)
        ),
        "Reg. Spectral (tau=2*mean_s)": _extract_flat_score(
            evaluate_regularized_spectral(graph, tau_multiplier=2.0, seed=42, include_louvain=False)
        ),
        "Squared-Eigenvector Bright (sum u^2 u^2)": _score_matrix(K_sq, graph, column_scale="none"),
        "Dense 1/R_eff Kernel": _score_matrix(K_reff, graph, column_scale="none"),
        "Direct on W": _score_matrix(W_dir, graph, column_scale="none"),
    }
    return scores


def _evaluate_dedup_lazy_rw_oracle(
    graphs: list[CommunityGraph],
    T_values: tuple[int, ...] = (1, 2, 3, 5, 10, 15, 30),
    gammas: tuple[float, ...] = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9),
) -> dict[str, object]:
    """Evaluate all 73 distinct Classical/Lazy RW configs and return oracle-best summaries."""
    distinct_configs, grid_meta = deduplicated_lazy_rw_grid(T_values, gammas, ("instantaneous", "cesaro"))
    distinct_set = set(distinct_configs)
    config_records: list[dict[str, object]] = []

    for gamma in gammas:
        for mode in ("instantaneous", "cesaro"):
            target_Ts = [T for T in T_values if (float(gamma), mode, int(T)) in distinct_set]
            if not target_Ts:
                continue
            max_T = max(target_Ts)
            per_T: dict[int, list[dict[str, float]]] = {T: [] for T in target_Ts}
            for g in graphs:
                P_rw = classical_rw_transition_matrix(g, use_edge_weights=True)
                N = g.num_nodes
                P_step = float(gamma) * np.eye(N, dtype=float) + (1.0 - float(gamma)) * P_rw
                curr = np.eye(N, dtype=float)
                csum = np.zeros((N, N), dtype=float)
                for t in range(1, max_T + 1):
                    curr = curr @ P_step
                    csum += curr
                    if t in per_T:
                        M_raw = curr if mode == "instantaneous" else (csum / float(t))
                        M_norm = normalize_transition_matrix(
                            M_raw, g.degrees, normalization="target_degree", strengths=g.strengths
                        )
                        per_T[t].append(_score_matrix(M_norm, g, column_scale="strength"))
            for T in target_Ts:
                recs = per_T[T]
                config_records.append(
                    {
                        "gamma": float(gamma),
                        "mode": mode,
                        "T": int(T),
                        "oracle": False,
                        "column_scale": "strength",
                        "ari": summarize_samples([r["ari"] for r in recs]),
                        "worst_f1": summarize_samples([r["worst_f1"] for r in recs]),
                        "macro_f1": summarize_samples([r["macro_f1"] for r in recs]),
                        "smallest_contrast": summarize_samples([r["smallest_contrast"] for r in recs]),
                        "offdiag_contrast": summarize_samples([r["offdiag_contrast"] for r in recs]),
                    }
                )

    best_wf1 = max(config_records, key=lambda r: float(r["worst_f1"]["mean"]))  # type: ignore[index]
    best_ari = max(config_records, key=lambda r: float(r["ari"]["mean"]))  # type: ignore[index]
    return {
        "grid_meta": grid_meta,
        "best_by_worst_f1": {**best_wf1, "oracle": True},
        "best_by_ari": {**best_ari, "oracle": True},
    }


def _evaluate_regime(
    regime_key: str,
    title: str,
    graphs: list[CommunityGraph],
    *,
    block_degenerate_sq: bool = False,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Evaluate all 12 models across ``graphs`` with bootstrap CIs & paired Wilcoxon p-values."""
    per_model: dict[str, list[dict[str, float]]] = {m: [] for m in MODEL_ORDER}
    for g in graphs:
        sc_map = _evaluate_all_models_single_graph(g, block_degenerate_sq=block_degenerate_sq)
        for m in MODEL_ORDER:
            per_model[m].append(sc_map[m])

    models_summary: dict[str, dict[str, dict[str, float]]] = {}
    csv_rows: list[dict[str, object]] = []
    metric_keys = list(per_model[MODEL_ORDER[0]][0].keys())

    print(f"\n### {title} (n_graphs={len(graphs)})")
    is_13f = regime_key.startswith("sec13f_")
    if is_13f:
        print("| Model | ARI | NMI | WorstF1 | MacroF1 | F1(Biotech) | OffContr |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        print("| Model | ARI | ARI 95% CI | WorstF1 | WorstF1 95% CI | MacroF1 | OffContr | SmallContr |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for m in MODEL_ORDER:
        agg: dict[str, dict[str, float]] = {}
        row: dict[str, object] = {"regime": regime_key, "model": m, "num_graphs": len(graphs), "oracle": False}
        for k in metric_keys:
            vals = [r[k] for r in per_model[m]]
            st = summarize_samples(vals)
            agg[k] = st
            row[f"{k}_mean"] = st["mean"]
            row[f"{k}_std"] = st["std"]
            row[f"{k}_ci95_low"] = st["ci95_low"]
            row[f"{k}_ci95_high"] = st["ci95_high"]
        models_summary[m] = agg
        csv_rows.append(row)

        if is_13f:
            bio_k = "f1_c1" if "f1_c1" in agg else "smallest_f1"
            print(
                f"| {m} | {agg['ari']['mean']:.3f} | {agg['nmi']['mean']:.3f} | "
                f"{agg['worst_f1']['mean']:.3f} | {agg['macro_f1']['mean']:.3f} | "
                f"{agg[bio_k]['mean']:.3f} | {agg['offdiag_contrast']['mean']:.2f} |"
            )
        else:
            print(
                f"| {m} | {agg['ari']['mean']:.3f} | "
                f"[{agg['ari']['ci95_low']:.3f}, {agg['ari']['ci95_high']:.3f}] | "
                f"{agg['worst_f1']['mean']:.3f} | "
                f"[{agg['worst_f1']['ci95_low']:.3f}, {agg['worst_f1']['ci95_high']:.3f}] | "
                f"{agg['macro_f1']['mean']:.3f} | {agg['offdiag_contrast']['mean']:.2f} | "
                f"{agg['smallest_contrast']['mean']:.2f} |"
            )

    # Paired Wilcoxon tests when n_graphs > 1
    wilcoxon_dict: dict[str, dict[str, dict[str, float]]] = {}
    if len(graphs) > 1:
        full_incoh = "Full Bright+Dark (incoherent_ports)"
        for target_name, label in (
            ("Bright-Only (|w_i> pure)", "Full_incoh_vs_Bright_Only"),
            ("Bright Component (incoherent_ports)", "Full_incoh_vs_Bright_Component"),
            ("Reg. Spectral (tau=mean_s)", "Full_incoh_vs_Reg_Spectral_tau1"),
            ("Squared-Eigenvector Bright (sum u^2 u^2)", "Full_incoh_vs_Squared_Evec"),
            ("Dense 1/R_eff Kernel", "Full_incoh_vs_Dense_Reff"),
        ):
            wilcoxon_dict[label] = {
                mk: paired_wilcoxon_test(
                    [r[mk] for r in per_model[full_incoh]],
                    [r[mk] for r in per_model[target_name]],
                )
                for mk in ("ari", "worst_f1", "macro_f1", "smallest_contrast", "offdiag_contrast")
            }

    regime_out: dict[str, object] = {
        "num_graphs": len(graphs),
        "coupling_diagnostics": _coupling_stats(graphs),
        "models": models_summary,
        "paired_wilcoxon": wilcoxon_dict,
    }
    return regime_out, csv_rows


def _plot_ablation(
    all_summary: dict[str, dict[str, object]],
    num_seeds: int,
) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), constrained_layout=True)

    # Panel (a): Weighted & Unweighted [5, 15, 40] Worst-F1 comparison (y starts at 0.0!)
    ax = axes[0]
    short_models = [
        ("Full Bright+Dark (incoherent_ports)", "Full\n(incoh)", "#c53030"),
        ("Bright-Only (|w_i> pure)", "Bright\n(|w_i>)", "#2563eb"),
        ("Dark-Only (+1 & -1, incoherent)", "Dark\nOnly", "#7c3aed"),
        ("Reg. Spectral (tau=mean_s)", "Reg.\nSpec.", "#d97706"),
        ("Squared-Eigenvector Bright (sum u^2 u^2)", "Sq.Evec\nBright", "#0284c7"),
        ("Dense 1/R_eff Kernel", "1/R_eff\nKernel", "#0f766e"),
        ("Direct on W", "Direct\non W", "#475569"),
    ]
    x = np.arange(len(short_models))
    w = 0.36
    mw_models = all_summary["multiscale_weighted"]["models"]  # type: ignore[index]
    mu_models = all_summary["multiscale_unweighted"]["models"]  # type: ignore[index]
    vals_w = [mw_models[m]["worst_f1"]["mean"] for m, _, _ in short_models]
    vals_u = [mu_models[m]["worst_f1"]["mean"] for m, _, _ in short_models]
    ax.bar(x - w / 2, vals_w, width=w, color=[c for _, _, c in short_models], alpha=0.92, label="Weighted [5,15,40]")
    ax.bar(
        x + w / 2,
        vals_u,
        width=w,
        color=[c for _, _, c in short_models],
        alpha=0.42,
        hatch="//",
        edgecolor="#1e293b",
        label="Unweighted [5,15,40]",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in short_models], fontsize=7.6)
    ax.set_ylabel(f"Worst-Community F1 ({num_seeds} seeds)")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("(a) Multiscale [5, 15, 40]: Subspace & Classical Baselines", fontweight="bold")
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        fontsize=7.8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
    )

    # Panel (b): Upward coupling sweep w_out/w_in in {0.35, 1.0, 2.0, 3.0} (zero clipped points!)
    ax = axes[1]
    ratios = [0.35, 1.0, 2.0, 3.0]
    r_keys = [f"coupling_{r:g}" for r in ratios]
    min_y_b = 1.0
    for m, lbl, col, mk, ls in (
        ("Full Bright+Dark (incoherent_ports)", "Full (incoh)", "#c53030", "o", "-"),
        ("Full Bright+Dark (weighted_mixed)", "Full (w-mix)", "#ea580c", "D", "--"),
        ("Bright-Only (|w_i> pure)", "Bright-Only ($|w_i\\rangle$)", "#2563eb", "s", "-."),
        ("Dark-Only (+1 & -1, incoherent)", "Dark-Only (+1 & -1)", "#7c3aed", "^", ":"),
        ("Reg. Spectral (tau=mean_s)", "Reg. Spectral ($\\tau=\\bar{s}$)", "#d97706", "P", "--"),
        ("Dense 1/R_eff Kernel", "Dense $1/R_{\\mathrm{eff}}$", "#0f766e", "v", "--"),
    ):
        ys = [all_summary[rk]["models"][m]["ari"]["mean"] for rk in r_keys]  # type: ignore[index]
        min_y_b = min(min_y_b, min(ys))
        ax.plot(ratios, ys, marker=mk, ls=ls, color=col, lw=1.9, ms=5.5, label=lbl)
    ax.set_xlabel("Inter-cluster coupling ratio $w_{\\mathrm{out}} / w_{\\mathrm{in}}$")
    ax.set_ylabel(f"Global Spectral ARI ({num_seeds} seeds)")
    ax.set_ylim(min(0.0, min_y_b - 0.06), 1.05)
    ax.set_title("(b) Two-Regime Transition Under Over-Coupling", fontweight="bold")
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        fontsize=7.4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
    )

    # Panel (c): SEC 13F Stage 1 External GICS (y starts at 0.0!)
    ax = axes[2]
    s13_4 = all_summary["sec13f_stage1_gics4"]["models"]  # type: ignore[index]
    s13_b = all_summary["sec13f_stage1_biotech"]["models"]  # type: ignore[index]
    vals_mf1 = [s13_4[m]["macro_f1"]["mean"] for m, _, _ in short_models]
    vals_bio = [s13_b[m]["f1_c1"]["mean"] for m, _, _ in short_models]
    ax.bar(x - w / 2, vals_mf1, width=w, color=[c for _, _, c in short_models], alpha=0.92, label="4-Group GICS MacroF1")
    ax.bar(
        x + w / 2,
        vals_bio,
        width=w,
        color=[c for _, _, c in short_models],
        alpha=0.45,
        hatch="..",
        edgecolor="#1e293b",
        label="Biotech (Binary GICS) F1",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in short_models], fontsize=7.6)
    ax.set_ylabel("F1 Score (SEC 13F Stage 1)")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("(c) SEC 13F Stage 1 (External GICS, Manager-IDF)", fontweight="bold")
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    ax.legend(
        frameon=True,
        facecolor="white",
        fontsize=7.8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
    )

    fig.suptitle(
        f"Bright vs. Dark Subspace Ablation & Classical Baselines ({num_seeds} Seeds, Strict $A_{{ii}}=0$)",
        fontweight="bold",
        y=1.03,
    )
    out_path = OUT_DIR / "bright_dark_ablation.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    regimes: dict[str, dict[str, object]] = {}
    all_csv_rows: list[dict[str, object]] = []

    print("=" * 110)
    print(f"Bright-Only vs. Dark-Only vs. Full Bright+Dark & Classical Baselines Ablation ({args.num_seeds} Seeds)")
    print("=" * 110)

    # 1. Weighted [5, 15, 40] (100 seeds, intra=(0.6, 1.0), inter=(0.15, 0.30))
    g_ms_w = [
        build_multiscale_network((5, 15, 40), seed=args.base_seed + s, weighted=True)[0]
        for s in range(args.num_seeds)
    ]
    s_mw, r_mw = _evaluate_regime(
        "multiscale_weighted", f"Weighted [5, 15, 40] ({args.num_seeds} seeds)", g_ms_w
    )
    # Attach 73-config deduplicated Classical/Lazy RW oracle reference
    s_mw["lazy_rw_73_configs"] = _evaluate_dedup_lazy_rw_oracle(g_ms_w)
    regimes["multiscale_weighted"] = s_mw
    all_csv_rows.extend(r_mw)

    # 2. Unweighted [5, 15, 40] (100 seeds)
    g_ms_u = [
        build_multiscale_network((5, 15, 40), seed=args.base_seed + s, weighted=False)[0]
        for s in range(args.num_seeds)
    ]
    s_mu, r_mu = _evaluate_regime(
        "multiscale_unweighted",
        f"Unweighted [5, 15, 40] ({args.num_seeds} seeds)",
        g_ms_u,
        block_degenerate_sq=True,
    )
    regimes["multiscale_unweighted"] = s_mu
    all_csv_rows.extend(r_mu)

    # 3. Upward coupling sweep w_out/w_in in {0.35, 1.0, 2.0, 3.0} (100 seeds each, consistent intra=(0.6, 1.0))
    for r in (0.35, 1.0, 2.0, 3.0):
        g_r = [
            build_multiscale_network(
                (5, 15, 40),
                seed=args.base_seed + s,
                weighted=True,
                intra_weight_range=(0.6, 1.0),
                inter_weight_range=(0.6 * r, 1.0 * r),
            )[0]
            for s in range(args.num_seeds)
        ]
        key = f"coupling_{r:g}"
        sr, rr = _evaluate_regime(
            key, f"Upward Coupling [5, 15, 40] w_out/w_in={r:g} ({args.num_seeds} seeds)", g_r
        )
        regimes[key] = sr
        all_csv_rows.extend(rr)

    # 4. Equity Stage 1 (60 US stocks)
    ret_df, comms, sec_names = load_or_download_sector_returns(
        cache_path=PROJECT_ROOT / DEFAULT_CACHE_PATH
    )
    g_s1, _ = build_stage1_denoised_graph(
        ret_df,
        communities=comms,
        top_k=6,
        gamma=2.0,
        market_removal="residualize",
        port_ordering="weight_desc",
        node_names=list(ret_df.columns),
        community_names=sec_names,
    )
    s_eq, r_eq = _evaluate_regime(
        "equity_stage1", "Equity Stage 1 (60 US Stocks, 6 GICS Sectors)", [g_s1]
    )
    regimes["equity_stage1"] = s_eq
    all_csv_rows.extend(r_eq)

    # 5. SEC 13F Stage 1 Manager-IDF (82 true equities, aligned single-quarter 23 filers, external GICS)
    df_13f = load_or_download_13f_holdings(cache_path=PROJECT_ROOT / DEFAULT_13F_CACHE_PATH)
    _, g_13f_4, _ = build_13f_stock_graphs(
        df_13f, top_k=6, gamma=2.0, label_source="external_gics_4group"
    )
    s_13f_4, r_13f_4 = _evaluate_regime(
        "sec13f_stage1_gics4",
        "SEC 13F Stage 1 Manager-IDF (82 Equities, 4 External GICS Groups)",
        [g_13f_4],
    )
    regimes["sec13f_stage1_gics4"] = s_13f_4
    all_csv_rows.extend(r_13f_4)

    _, g_13f_bio, _ = build_13f_stock_graphs(
        df_13f, top_k=6, gamma=2.0, label_source="external_gics_biotech"
    )
    s_13f_b, r_13f_b = _evaluate_regime(
        "sec13f_stage1_biotech",
        "SEC 13F Stage 1 Manager-IDF (82 Equities, Binary External GICS Biotech)",
        [g_13f_bio],
    )
    regimes["sec13f_stage1_biotech"] = s_13f_b
    all_csv_rows.extend(r_13f_b)

    payload = {
        "provenance": provenance_metadata(
            "run_bright_dark_ablation.py",
            seeds={
                "base_seed": args.base_seed,
                "num_seeds": args.num_seeds,
                "cluster_seed": 42,
                "bootstrap_seed": 42,
            },
            extra={
                "intra_weight_range": [0.6, 1.0],
                "coupling_ratios": [0.35, 1.0, 2.0, 3.0],
                "model_order": list(MODEL_ORDER),
                "strict_zero_diagonal": True,
            },
        ),
        "regimes": regimes,
    }

    json_path = OUT_DIR / "bright_dark_ablation.json"
    csv_path = OUT_DIR / "bright_dark_ablation.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(payload), fh, indent=2)
    pd.DataFrame(all_csv_rows).to_csv(csv_path, index=False)
    plot_path = _plot_ablation(regimes, num_seeds=args.num_seeds)

    print("\nSaved artifacts:")
    for p in (json_path, csv_path, plot_path):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

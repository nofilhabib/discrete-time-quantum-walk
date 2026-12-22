#!/usr/bin/env python3
"""Reproducible Bright-Only vs. Dark-Only vs. Full Bright+Dark & 1/R_eff Ablation Suite.

Evaluates the exact division of labor between the Bright Szegedy sector and the
(D - 2N + 1)-dimensional Dark Subspace across all regimes:
  1. Weighted [5, 15, 40] (15 seeds)
  2. Unweighted [5, 15, 40] (15 seeds)
  3. Upward multi-edge coupling sweep w_out / w_in in {0.35, 1.0, 2.0, 3.0} (5 seeds)
  4. Equity Stage 1 (60 US equities, 6 GICS sectors, RMT-cleaned)
  5. SEC EDGAR 13F Stage 1 TF-IDF (82 curated stocks, 4 crowd groups incl. Biotech_Clique)

Models compared (all evaluated under identical symmetrized A = 0.5*(M+M^T), A_ii = 0
Spectral Clustering):
  - Full Bright+Dark (incoherent_ports: rho_i = (1/d_i) P_i)
  - Full Bright+Dark (weighted_mixed:   rho_i = (1/s_i) W_i)
  - Bright-Only (weighted_superposition |w_i>, zero Dark overlap)
  - Bright-Only Component (incoherent_ports)
  - Dark-Only (+1 & -1 combined, incoherent_ports)
  - Dark+ Only (+1 ker(B), incoherent_ports)
  - Dark- Only (-1 ker(|B|), incoherent_ports)
  - Dense 1/R_eff Kernel (classical commute-time / resistance affinity)
  - Direct Baseline on W

Outputs:
  - outputs/bright_dark_ablation.json
  - outputs/bright_dark_ablation.csv
  - outputs/bright_dark_ablation.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dtqw.finance import (
    DEFAULT_CACHE_PATH,
    build_stage1_denoised_graph,
    load_or_download_sector_returns,
)
from dtqw.graph import CommunityGraph
from dtqw.metrics import (
    affinity_from_transition,
    block_contrast_metrics,
    cluster_affinity_spectral,
    per_community_block_contrast,
    per_community_f1_hungarian,
)
from dtqw.multiscale import build_multiscale_network
from dtqw.sec13f import (
    DEFAULT_13F_CACHE_PATH,
    build_13f_stock_graphs,
    load_or_download_13f_holdings,
)
from dtqw.szegedy import compute_effective_resistances, szegedy_infinite_time_average

OUT_DIR = PROJECT_ROOT / "outputs"

MODEL_ORDER: tuple[str, ...] = (
    "Full Bright+Dark (incoherent_ports)",
    "Full Bright+Dark (weighted_mixed)",
    "Bright-Only (|w_i> pure)",
    "Bright Component (incoherent_ports)",
    "Dark-Only (+1 & -1, incoherent)",
    "Dark+ Only (+1 ker(B), incoherent)",
    "Dark- Only (-1 ker(|B|), incoherent)",
    "Dense 1/R_eff Kernel",
    "Direct on W",
)


def _score_matrix(M: np.ndarray, graph: CommunityGraph, cluster_seed: int = 42) -> dict[str, float]:
    """Evaluate affinity A = 0.5*(M+M^T), A_ii = 0 via Spectral Clustering + contrast metrics."""
    y_true = graph.node_to_community
    K = len(graph.communities)
    aff = affinity_from_transition(M)
    assert np.all(np.diag(aff) == 0.0)

    y_spec = cluster_affinity_spectral(aff, num_clusters=K, seed=cluster_seed)
    f1 = per_community_f1_hungarian(y_true, y_spec)
    cm = block_contrast_metrics(aff, graph)
    per_c = per_community_block_contrast(aff, graph)

    smallest_cid = min(graph.communities.keys(), key=lambda c: len(graph.communities[c]))
    out: dict[str, float] = {
        "ari": float(adjusted_rand_score(y_true, y_spec)),
        "nmi": float(normalized_mutual_info_score(y_true, y_spec)),
        "worst_f1": float(f1.worst_f1),
        "macro_f1": float(f1.macro_f1),
        "offdiag_contrast": float(cm.offdiag_contrast_ratio),
        "smallest_f1": float(f1.per_community_f1[smallest_cid]),
        "smallest_contrast": float(per_c[smallest_cid]),
    }
    for cid, score in f1.per_community_f1.items():
        out[f"f1_c{cid}"] = float(score)
    return out


def _build_all_model_matrices(graph: CommunityGraph) -> dict[str, np.ndarray]:
    """Compute all 9 ablation matrices for a single graph."""
    d = graph.degrees.astype(float)
    comp_incoh = szegedy_infinite_time_average(
        graph, init="incoherent_ports", normalization="target_degree", return_components=True
    )
    P_wmix = szegedy_infinite_time_average(
        graph, init="weighted_mixed", normalization="target_degree"
    )
    P_wpure = szegedy_infinite_time_average(
        graph, init="weighted_superposition", normalization="target_degree"
    )

    P_bright_comp = (
        comp_incoh.P_raw_perron
        + comp_incoh.P_raw_bright_interior
        + comp_incoh.P_raw_bright_minus_one
    ) / d[np.newaxis, :]
    P_dark_both = (comp_incoh.P_raw_dark_plus + comp_incoh.P_raw_dark_minus) / d[np.newaxis, :]
    P_dark_plus = comp_incoh.P_raw_dark_plus / d[np.newaxis, :]
    P_dark_minus = comp_incoh.P_raw_dark_minus / d[np.newaxis, :]

    _, _, R_eff = compute_effective_resistances(graph.weights)
    K_reff = np.where(R_eff > 1e-12, 1.0 / np.where(R_eff > 1e-12, R_eff, 1.0), 0.0)
    np.fill_diagonal(K_reff, 0.0)

    W_dir = graph.weights.copy()
    np.fill_diagonal(W_dir, 0.0)

    return {
        "Full Bright+Dark (incoherent_ports)": comp_incoh.P_total,
        "Full Bright+Dark (weighted_mixed)": P_wmix,
        "Bright-Only (|w_i> pure)": P_wpure,
        "Bright Component (incoherent_ports)": P_bright_comp,
        "Dark-Only (+1 & -1, incoherent)": P_dark_both,
        "Dark+ Only (+1 ker(B), incoherent)": P_dark_plus,
        "Dark- Only (-1 ker(|B|), incoherent)": P_dark_minus,
        "Dense 1/R_eff Kernel": K_reff,
        "Direct on W": W_dir,
    }


def _evaluate_regime(
    regime_key: str,
    title: str,
    graphs: list[CommunityGraph],
) -> tuple[dict[str, dict[str, dict[str, float]]], list[dict[str, object]]]:
    """Evaluate all 9 models averaged across ``graphs``."""
    per_model: dict[str, list[dict[str, float]]] = {m: [] for m in MODEL_ORDER}
    for g in graphs:
        mats = _build_all_model_matrices(g)
        for m in MODEL_ORDER:
            per_model[m].append(_score_matrix(mats[m], g))

    summary: dict[str, dict[str, dict[str, float]]] = {}
    csv_rows: list[dict[str, object]] = []
    metric_keys = list(per_model[MODEL_ORDER[0]][0].keys())

    print(f"\n### {title} (n_graphs={len(graphs)})")
    is_13f = regime_key == "sec13f_stage1"
    if is_13f:
        print("| Model | ARI | NMI | WorstF1 | MacroF1 | F1(Biotech) | OffContr |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    else:
        print("| Model | ARI | NMI | WorstF1 | MacroF1 | SmallF1 | OffContr | SmallContr |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for m in MODEL_ORDER:
        agg: dict[str, dict[str, float]] = {}
        row: dict[str, object] = {"regime": regime_key, "model": m, "num_graphs": len(graphs)}
        for k in metric_keys:
            vals = [r[k] for r in per_model[m]]
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            agg[k] = {"mean": mu, "std": sd}
            row[f"{k}_mean"] = mu
            row[f"{k}_std"] = sd
        summary[m] = agg
        csv_rows.append(row)

        if is_13f:
            print(
                f"| {m} | {agg['ari']['mean']:.3f} | {agg['nmi']['mean']:.3f} | "
                f"{agg['worst_f1']['mean']:.3f} | {agg['macro_f1']['mean']:.3f} | "
                f"{agg['f1_c1']['mean']:.3f} | {agg['offdiag_contrast']['mean']:.2f} |"
            )
        else:
            print(
                f"| {m} | {agg['ari']['mean']:.3f} | {agg['nmi']['mean']:.3f} | "
                f"{agg['worst_f1']['mean']:.3f} | {agg['macro_f1']['mean']:.3f} | "
                f"{agg['smallest_f1']['mean']:.3f} | {agg['offdiag_contrast']['mean']:.2f} | "
                f"{agg['smallest_contrast']['mean']:.2f} |"
            )

    return summary, csv_rows


def _plot_ablation(all_summary: dict[str, dict[str, dict[str, dict[str, float]]]]) -> Path:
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

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6), constrained_layout=True)

    # Panel (a): Weighted & Unweighted [5, 15, 40] Worst-F1 comparison
    ax = axes[0]
    short_models = [
        ("Full Bright+Dark (incoherent_ports)", "Full\n(incoh)", "#c53030"),
        ("Full Bright+Dark (weighted_mixed)", "Full\n(w-mix)", "#ea580c"),
        ("Bright-Only (|w_i> pure)", "Bright\n(|w_i>)", "#2563eb"),
        ("Dark-Only (+1 & -1, incoherent)", "Dark\nOnly", "#7c3aed"),
        ("Dense 1/R_eff Kernel", "1/R_eff\nKernel", "#0f766e"),
        ("Direct on W", "Direct\non W", "#475569"),
    ]
    x = np.arange(len(short_models))
    w = 0.36
    vals_w = [all_summary["multiscale_weighted"][m]["worst_f1"]["mean"] for m, _, _ in short_models]
    vals_u = [all_summary["multiscale_unweighted"][m]["worst_f1"]["mean"] for m, _, _ in short_models]
    ax.bar(x - w / 2, vals_w, width=w, color=[c for _, _, c in short_models], alpha=0.92, label="Weighted [5,15,40]")
    ax.bar(x + w / 2, vals_u, width=w, color=[c for _, _, c in short_models], alpha=0.42, hatch="//", edgecolor="#1e293b", label="Unweighted [5,15,40]")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in short_models], fontsize=8.0)
    ax.set_ylabel("Worst-Community F1 (15 seeds)")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("(a) Multiscale [5, 15, 40]: Bright vs. Dark vs. $1/R_{\\mathrm{eff}}$", fontweight="bold")
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=8.0, loc="upper right")

    # Panel (b): Upward coupling sweep w_out/w_in in {0.35, 1.0, 2.0, 3.0}
    ax = axes[1]
    ratios = [0.35, 1.0, 2.0, 3.0]
    r_keys = [f"coupling_{r:g}" for r in ratios]
    for m, lbl, col, mk, ls in [
        ("Full Bright+Dark (incoherent_ports)", "Full (incoherent_ports)", "#c53030", "o", "-"),
        ("Full Bright+Dark (weighted_mixed)", "Full (weighted_mixed)", "#ea580c", "D", "--"),
        ("Bright-Only (|w_i> pure)", "Bright-Only ($|w_i\\rangle$)", "#2563eb", "s", "-."),
        ("Dark-Only (+1 & -1, incoherent)", "Dark-Only (+1 & -1)", "#7c3aed", "^", ":"),
        ("Dense 1/R_eff Kernel", "Dense $1/R_{\\mathrm{eff}}$", "#0f766e", "v", "--"),
    ]:
        ys = [all_summary[rk][m]["ari"]["mean"] for rk in r_keys]
        ax.plot(ratios, ys, marker=mk, ls=ls, color=col, lw=2.0, ms=5.8, label=lbl)
    ax.set_xlabel("Inter-cluster coupling ratio $w_{\\mathrm{out}} / w_{\\mathrm{in}}$")
    ax.set_ylabel("Global Spectral ARI (5 seeds)")
    ax.set_ylim(0.35, 1.05)
    ax.set_title("(b) Two-Regime Transition Under Over-Coupling", fontweight="bold")
    ax.grid(True, ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=7.6, loc="lower left")

    # Panel (c): SEC 13F Stage 1 (MacroF1 & Biotech F1)
    ax = axes[2]
    vals_mf1 = [all_summary["sec13f_stage1"][m]["macro_f1"]["mean"] for m, _, _ in short_models]
    vals_bio = [all_summary["sec13f_stage1"][m]["f1_c1"]["mean"] for m, _, _ in short_models]
    ax.bar(x - w / 2, vals_mf1, width=w, color=[c for _, _, c in short_models], alpha=0.92, label="MacroF1 (4 groups)")
    ax.bar(x + w / 2, vals_bio, width=w, color=[c for _, _, c in short_models], alpha=0.45, hatch="..", edgecolor="#1e293b", label="Biotech_Clique F1")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in short_models], fontsize=8.0)
    ax.set_ylabel("F1 Score (SEC 13F Stage 1)")
    ax.set_ylim(0.40, 1.02)
    ax.set_title("(c) SEC 13F Stage 1: Overlapping Style vs. Disjoint Clique", fontweight="bold")
    ax.grid(True, axis="y", ls=":", color="#e2e8f0")
    ax.legend(frameon=True, facecolor="white", fontsize=8.0, loc="lower right")

    fig.suptitle(
        "Bright vs. Dark Subspace Ablation & Effective-Resistance Baseline Across Regimes (Strict $A_{ii}=0$)",
        fontweight="bold",
        y=1.03,
    )
    out_path = OUT_DIR / "bright_dark_ablation.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_summary: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    all_csv_rows: list[dict[str, object]] = []

    print("=" * 102)
    print("Bright-Only vs. Dark-Only vs. Full Bright+Dark & Dense 1/R_eff Ablation Suite")
    print("=" * 102)

    # 1. Weighted [5, 15, 40] (15 seeds)
    g_ms_w = [build_multiscale_network((5, 15, 40), seed=s, weighted=True)[0] for s in range(15)]
    s_mw, r_mw = _evaluate_regime("multiscale_weighted", "Weighted [5, 15, 40] (15 seeds)", g_ms_w)
    all_summary["multiscale_weighted"] = s_mw
    all_csv_rows.extend(r_mw)

    # 2. Unweighted [5, 15, 40] (15 seeds)
    g_ms_u = [build_multiscale_network((5, 15, 40), seed=s, weighted=False)[0] for s in range(15)]
    s_mu, r_mu = _evaluate_regime("multiscale_unweighted", "Unweighted [5, 15, 40] (15 seeds)", g_ms_u)
    all_summary["multiscale_unweighted"] = s_mu
    all_csv_rows.extend(r_mu)

    # 3. Upward coupling sweep w_out/w_in in {0.35, 1.0, 2.0, 3.0} (5 seeds)
    for r in (0.35, 1.0, 2.0, 3.0):
        g_r = [
            build_multiscale_network(
                (5, 15, 40),
                seed=s,
                weighted=True,
                intra_weight_range=(0.8, 1.0),
                inter_weight_range=(0.8 * r, 1.0 * r),
            )[0]
            for s in range(5)
        ]
        key = f"coupling_{r:g}"
        sr, rr = _evaluate_regime(key, f"Upward Coupling [5, 15, 40] w_out/w_in={r:g} (5 seeds)", g_r)
        all_summary[key] = sr
        all_csv_rows.extend(rr)

    # 4. Equity Stage 1 (60 US stocks)
    ret_df, comms, sec_names = load_or_download_sector_returns(cache_path=PROJECT_ROOT / DEFAULT_CACHE_PATH)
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
    s_eq, r_eq = _evaluate_regime("equity_stage1", "Equity Stage 1 (60 US Stocks, 6 GICS Sectors)", [g_s1])
    all_summary["equity_stage1"] = s_eq
    all_csv_rows.extend(r_eq)

    # 5. SEC 13F Stage 1 TF-IDF (82 stocks)
    df_13f = load_or_download_13f_holdings(cache_path=PROJECT_ROOT / DEFAULT_13F_CACHE_PATH)
    _, g_13f_s1, _ = build_13f_stock_graphs(df_13f, top_k=6, gamma=2.0)
    s_13f, r_13f = _evaluate_regime("sec13f_stage1", "SEC 13F Stage 1 TF-IDF (82 Stocks, 4 Crowd Groups)", [g_13f_s1])
    all_summary["sec13f_stage1"] = s_13f
    all_csv_rows.extend(r_13f)

    json_path = OUT_DIR / "bright_dark_ablation.json"
    csv_path = OUT_DIR / "bright_dark_ablation.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(all_summary, fh, indent=2)
    pd.DataFrame(all_csv_rows).to_csv(csv_path, index=False)
    plot_path = _plot_ablation(all_summary)

    print("\nSaved artifacts:")
    for p in (json_path, csv_path, plot_path):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

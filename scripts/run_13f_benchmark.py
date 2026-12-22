#!/usr/bin/env python3
"""Run the SEC EDGAR Form 13F Institutional Co-Ownership Network Benchmark.

Tests our multiscale crowded-trade hypothesis on real Form 13F-HR holdings cached in
``data/sec_13f_holdings.csv``:
  1. Stock-Stock Stage 0 (Raw Co-Ownership) vs. Stage 1 (TF-IDF / Concentration-Weighted)
  2. Manager-Manager Portfolio Overlap (TF-IDF, 5 strategy archetypes)

Compares Weighted Grover (alpha=0), Lazy Weighted Grover (alpha=0.5), Fourier DTQW
(weight_desc), Classical RW across T in {2, 3, 5, 10, 20, 40, 80}, and Direct Spectral/Louvain on W.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dtqw.graph import CommunityGraph, add_lazy_self_loops
from dtqw.metrics import (
    affinity_from_transition,
    block_contrast_metrics,
    cluster_affinity_louvain,
    cluster_affinity_spectral,
    per_community_f1_hungarian,
)
from dtqw.operators import build_evolution_operator
from dtqw.plots import (
    plot_sec13f_manager_benchmark,
    plot_sec13f_multiscale_rw_vs_dtqw,
    plot_sec13f_stock_heatmaps,
)
from dtqw.sec13f import (
    CROWD_GROUP_ORDER,
    DEFAULT_13F_CACHE_PATH,
    build_13f_manager_graph,
    build_13f_stock_graphs,
    load_or_download_13f_holdings,
)
from dtqw.walk import (
    classical_rw_finite_average,
    infinite_time_average,
    spectral_decomposition_unitary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SEC EDGAR Form 13F co-ownership DTQW benchmark."
    )
    parser.add_argument("--cache-path", type=Path, default=PROJECT_ROOT / DEFAULT_13F_CACHE_PATH)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--top-k-stock", type=int, default=6)
    parser.add_argument("--top-k-manager", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def _evaluate_model(
    P: np.ndarray,
    graph: CommunityGraph,
    cluster_seed: int = 42,
) -> tuple[dict[str, float], np.ndarray, dict[int, int | None]]:
    y_true = graph.node_to_community
    num_k = len(graph.communities)
    aff = affinity_from_transition(P)
    y_spec = cluster_affinity_spectral(aff, num_clusters=num_k, seed=cluster_seed)
    y_louv = cluster_affinity_louvain(aff, seed=cluster_seed, resolution=1.0)

    f1_res = per_community_f1_hungarian(y_true, y_spec)
    cm = block_contrast_metrics(P, graph)

    out: dict[str, float] = {
        "ari_spectral": float(adjusted_rand_score(y_true, y_spec)),
        "nmi_spectral": float(normalized_mutual_info_score(y_true, y_spec)),
        "ari_louvain": float(adjusted_rand_score(y_true, y_louv)),
        "nmi_louvain": float(normalized_mutual_info_score(y_true, y_louv)),
        "num_louv": float(len(np.unique(y_louv))),
        "worst_f1": f1_res.worst_f1,
        "macro_f1": f1_res.macro_f1,
        "offdiag_contrast": cm.offdiag_contrast_ratio,
        "self_loc": cm.self_localization_ratio,
    }
    for cid, score in f1_res.per_community_f1.items():
        out[f"f1_{cid}"] = float(score)
    return out, y_spec, f1_res.matched_pred_cluster


def _run_graph_benchmark(
    title: str,
    graph: CommunityGraph,
    T_values: tuple[int, ...],
    print_per_group: bool = True,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, tuple[np.ndarray, dict[int, int | None]]],
]:
    """Run all models on ``graph`` and print formatted Markdown summary tables."""
    num_groups = len(graph.communities)
    group_names = [
        (graph.community_names or {}).get(c, f"G{c}") for c in range(num_groups)
    ]

    baselines: dict[str, dict[str, float]] = {}
    matrices: dict[str, np.ndarray] = {}
    partitions: dict[str, tuple[np.ndarray, dict[int, int | None]]] = {}

    # 1. Weighted Grover (alpha=0)
    U_wg, _, _, sp_wg = build_evolution_operator(graph, coin="weighted_grover")
    spec_wg = spectral_decomposition_unitary(U_wg)
    P_wg = infinite_time_average(U_wg, sp_wg, normalization="target_degree", spectrum=spec_wg, graph=graph)
    m_wg, y_wg, map_wg = _evaluate_model(P_wg, graph)
    baselines["Weighted Grover (a=0)"] = m_wg
    matrices["Weighted Grover (a=0)"] = P_wg
    partitions["Weighted Grover (a=0)"] = (y_wg, map_wg)

    # 2. Lazy Weighted Grover (alpha=0.5)
    g_lazy = add_lazy_self_loops(graph, self_loop_alpha=0.5)
    U_lg, _, _, sp_lg = build_evolution_operator(g_lazy, coin="weighted_grover")
    spec_lg = spectral_decomposition_unitary(U_lg)
    P_lg = infinite_time_average(U_lg, sp_lg, normalization="target_degree", spectrum=spec_lg, graph=g_lazy)
    m_lg, y_lg, map_lg = _evaluate_model(P_lg, g_lazy)
    baselines["Lazy Grover (a=0.5)"] = m_lg
    matrices["Lazy Grover (a=0.5)"] = P_lg
    partitions["Lazy Grover (a=0.5)"] = (y_lg, map_lg)

    # 3. Fourier DTQW (weight_desc)
    U_f, _, _, sp_f = build_evolution_operator(graph, coin="fourier")
    spec_f = spectral_decomposition_unitary(U_f)
    P_f = infinite_time_average(U_f, sp_f, normalization="target_degree", spectrum=spec_f, graph=graph)
    m_f, y_f, map_f = _evaluate_model(P_f, graph)
    baselines["Fourier (weight_desc)"] = m_f
    matrices["Fourier (weight_desc)"] = P_f
    partitions["Fourier (weight_desc)"] = (y_f, map_f)

    # 4. Classical RW sweep across T_values
    series_keys = ["ari_spectral", "nmi_spectral", "ari_louvain", "num_louv", "worst_f1", "macro_f1", "offdiag_contrast", "self_loc"] + [
        f"f1_{c}" for c in range(num_groups)
    ]
    crw_series: dict[str, np.ndarray] = {k: np.zeros(len(T_values), dtype=float) for k in series_keys}
    crw_rows: list[tuple[int, dict[str, float], np.ndarray, np.ndarray, dict[int, int | None]]] = []

    for idx, T in enumerate(T_values):
        P_c = classical_rw_finite_average(
            graph, T=T, normalization="target_degree", include_t0=False, use_edge_weights=True
        )
        m_c, y_c, map_c = _evaluate_model(P_c, graph)
        for k in series_keys:
            crw_series[k][idx] = m_c[k]
        crw_rows.append((T, m_c, P_c, y_c, map_c))
        if T in (3, 10, 40):
            matrices[f"Classical RW (T={T})"] = P_c
            partitions[f"Classical RW (T={T})"] = (y_c, map_c)

    best_crw = max(crw_rows, key=lambda x: (x[1]["worst_f1"], x[1]["macro_f1"], x[1]["ari_spectral"]))
    best_T = best_crw[0]
    baselines[f"Classical RW (best T={best_T})"] = best_crw[1]
    matrices["Classical RW (best)"] = best_crw[2]
    partitions["Classical RW (best)"] = (best_crw[3], best_crw[4])
    # Also record fixed T=3 and T=20 for clear comparison
    for T_fix in (3, 20):
        match = next((r for r in crw_rows if r[0] == T_fix), None)
        if match is not None:
            baselines[f"Classical RW (T={T_fix})"] = match[1]

    # 5. Direct Baseline on W
    W_dir = graph.weights.copy()
    np.fill_diagonal(W_dir, 0.0)
    m_w, y_w, map_w = _evaluate_model(W_dir, graph)
    baselines["Direct on W"] = m_w
    matrices["Direct on W"] = W_dir
    partitions["Direct on W"] = (y_w, map_w)

    # Print formatted Markdown table
    print(f"\n### {title}")
    if print_per_group:
        short_hdr = [g.replace("_Clique", "").replace("_Core", "") for g in group_names]
        hdr_groups = " | ".join(f"F1({h})" for h in short_hdr)
        sep_groups = " | ".join([":---:"] * len(short_hdr))
        print(
            f"| Model | ARI(Spec) | NMI(Spec) | ARI(Louv) | #Louv | {hdr_groups} | WorstF1 | MacroF1 | OffContr | SelfLoc |"
        )
        print(f"| :--- | :---: | :---: | :---: | :---: | {sep_groups} | :---: | :---: | :---: | :---: |")
    else:
        print(
            "| Model | ARI(Spec) | NMI(Spec) | ARI(Louv) | #Louv | WorstF1 | MacroF1 | OffContr | SelfLoc |"
        )
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    ordered_names = [
        "Weighted Grover (a=0)",
        "Lazy Grover (a=0.5)",
        "Fourier (weight_desc)",
        "Classical RW (T=3)",
        "Classical RW (T=20)",
        f"Classical RW (best T={best_T})",
        "Direct on W",
    ]
    seen: set[str] = set()
    for name in ordered_names:
        if name not in baselines or name in seen:
            continue
        seen.add(name)
        m = baselines[name]
        if print_per_group:
            g_vals = " | ".join(f"{m[f'f1_{c}']:.3f}" for c in range(num_groups))
            print(
                f"| {name} | {m['ari_spectral']:.3f} | {m['nmi_spectral']:.3f} | "
                f"{m['ari_louvain']:.3f} | {int(m['num_louv'])} | {g_vals} | "
                f"{m['worst_f1']:.3f} | {m['macro_f1']:.3f} | {m['offdiag_contrast']:.2f} | {m['self_loc']:.2f} |"
            )
        else:
            print(
                f"| {name} | {m['ari_spectral']:.3f} | {m['nmi_spectral']:.3f} | "
                f"{m['ari_louvain']:.3f} | {int(m['num_louv'])} | "
                f"{m['worst_f1']:.3f} | {m['macro_f1']:.3f} | {m['offdiag_contrast']:.2f} | {m['self_loc']:.2f} |"
            )

    return baselines, crw_series, matrices, partitions


def _print_top_clique_stocks(
    label: str,
    P: np.ndarray,
    y_pred: np.ndarray,
    matched_map: dict[int, int | None],
    graph: CommunityGraph,
    top_n: int = 5,
) -> None:
    """Print top-5 stocks by internal affinity strength inside each detected specialist clique."""
    aff = affinity_from_transition(P)
    names = graph.node_names or tuple(str(i + 1) for i in range(graph.num_nodes))
    y_true = graph.node_to_community
    g_names = graph.community_names or {c: f"G{c}" for c in graph.communities}

    print(f"\nTop-{top_n} detected stocks per specialist clique — {label}:")
    for cid in (1, 2, 3):  # Biotech, Tech/Tiger, Value/Activist
        pred_k = matched_map.get(cid)
        target_name = g_names[cid]
        if pred_k is None:
            print(f"  {target_name}: (unmatched)")
            continue
        members = np.flatnonzero(y_pred == pred_k)
        # Rank by total internal affinity to other members of the detected cluster
        sub_aff = aff[np.ix_(members, members)]
        scores = sub_aff.sum(axis=1)
        order = np.argsort(-scores)[:top_n]
        top_items = []
        for idx in order:
            node = int(members[idx])
            true_tag = g_names[int(y_true[node])].split("_")[0]
            top_items.append(f"{names[node]} [{true_tag}]")
        n_correct = int(np.sum(y_true[members] == cid))
        print(
            f"  {target_name:<22} (pred size={len(members):2d}, true-in-cluster={n_correct}/{len(graph.communities[cid])}): "
            + ", ".join(top_items)
        )


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    holdings = load_or_download_13f_holdings(
        cache_path=args.cache_path,
        force_download=args.force_download,
    )

    print("=" * 106)
    print("SEC EDGAR Form 13F Institutional Co-Ownership Network Benchmark")
    print("=" * 106)
    n_mgr = holdings["manager_name"].nunique()
    n_cusips = holdings["cusip"].nunique()
    dates = sorted(holdings["report_date"].dropna().unique())
    print(
        f"Cached panel: {len(holdings):,} common-equity positions, {n_mgr} managers, "
        f"{n_cusips:,} unique CUSIPs, report dates={dates}"
    )

    g0_stock, g1_stock, s_diag = build_13f_stock_graphs(
        holdings,
        group_sizes=(44, 14, 14, 10),
        top_k=args.top_k_stock,
        gamma=args.gamma,
        port_ordering="weight_desc",
    )
    print(
        f"Stock universe (N={s_diag['selected_stocks']}): {s_diag['group_counts']} | "
        f"Stage0 |E|={g0_stock.num_edges} (D={g0_stock.num_directed_edges}), "
        f"Stage1 |E|={g1_stock.num_edges} (D={g1_stock.num_directed_edges})"
    )
    print(
        f"Passive Giants squared-energy share: Raw={s_diag['passive_energy_share_raw']:.3f} -> "
        f"TF-IDF={s_diag['passive_energy_share_tfidf']:.4f}"
    )

    T_values = (2, 3, 5, 10, 20, 40, 80)

    # Stock-Stock Stage 0 (Raw) & Stage 1 (TF-IDF)
    base0, crw0_series, mats0, _ = _run_graph_benchmark(
        "Stock-Stock Stage 0: Raw Co-Ownership (MST + Top-6)", g0_stock, T_values, print_per_group=True
    )
    base1, crw1_series, mats1, parts1 = _run_graph_benchmark(
        "Stock-Stock Stage 1: TF-IDF Co-Ownership (gamma=2, MST + Top-6)", g1_stock, T_values, print_per_group=True
    )

    # Qualitative inspection of top-5 stocks in each detected specialist clique (Stage 1)
    y_wg, map_wg = parts1["Weighted Grover (a=0)"]
    _print_top_clique_stocks("Weighted Grover (Stage 1 TF-IDF)", mats1["Weighted Grover (a=0)"], y_wg, map_wg, g1_stock)
    y_c3, map_c3 = parts1["Classical RW (T=3)"]
    _print_top_clique_stocks("Classical RW T=3 (Stage 1 TF-IDF)", mats1["Classical RW (T=3)"], y_c3, map_c3, g1_stock)
    y_c40, map_c40 = parts1["Classical RW (T=40)"]
    _print_top_clique_stocks("Classical RW T=40 (Stage 1 TF-IDF)", mats1["Classical RW (T=40)"], y_c40, map_c40, g1_stock)

    # Manager-Manager (TF-IDF, 5 archetypes)
    g_mgr, m_diag = build_13f_manager_graph(
        holdings,
        top_k=args.top_k_manager,
        gamma=1.0,
        include_passive=True,
        port_ordering="weight_desc",
    )
    print(
        f"\nManager-Manager graph (N={g_mgr.num_nodes}, |E|={g_mgr.num_edges}, D={g_mgr.num_directed_edges}): "
        f"{m_diag['archetype_counts']}"
    )
    base_mgr, crw_mgr_series, mats_mgr, _ = _run_graph_benchmark(
        "Manager-Manager Portfolio Overlap (TF-IDF, 5 Archetypes, MST + Top-4)",
        g_mgr,
        T_values,
        print_per_group=False,
    )

    # Save structured JSON & CSV logs
    summary_13f = {
        "T_values": list(T_values),
        "crw_include_t0": False,
        "stock_diagnostics": {k: (v if not isinstance(v, np.generic) else float(v)) for k, v in s_diag.items()},
        "manager_diagnostics": {k: (v if not isinstance(v, np.generic) else float(v)) for k, v in m_diag.items()},
        "stock_stage0": {
            "baselines": base0,
            "crw_by_T": {str(T): {k: float(crw0_series[k][i]) for k in crw0_series} for i, T in enumerate(T_values)},
        },
        "stock_stage1": {
            "baselines": base1,
            "crw_by_T": {str(T): {k: float(crw1_series[k][i]) for k in crw1_series} for i, T in enumerate(T_values)},
        },
        "manager_manager": {
            "baselines": base_mgr,
            "crw_by_T": {str(T): {k: float(crw_mgr_series[k][i]) for k in crw_mgr_series} for i, T in enumerate(T_values)},
        },
    }
    json_path = out_dir / "sec13f_benchmark_summary.json"
    csv_path = out_dir / "sec13f_benchmark_summary.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary_13f, fh, indent=2)

    csv_rows: list[dict[str, object]] = []
    for bench_name, bdict, cseries in [
        ("stock_stage0", base0, crw0_series),
        ("stock_stage1", base1, crw1_series),
        ("manager_manager", base_mgr, crw_mgr_series),
    ]:
        for model_name, metrics_dict in bdict.items():
            row: dict[str, object] = {"benchmark": bench_name, "model": model_name}
            row.update({k: float(v) for k, v in metrics_dict.items()})
            csv_rows.append(row)
        for i, T in enumerate(T_values):
            row = {"benchmark": bench_name, "model": f"Classical RW sweep (T={T})"}
            row.update({k: float(cseries[k][i]) for k in cseries})
            csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # Save publication-style figures
    stage0_panels = [
        (f"Weighted Grover\nMacroF1={base0['Weighted Grover (a=0)']['macro_f1']:.2f}", mats0["Weighted Grover (a=0)"]),
        (f"Fourier (weight_desc)\nMacroF1={base0['Fourier (weight_desc)']['macro_f1']:.2f}", mats0["Fourier (weight_desc)"]),
        (f"Classical RW (T=3)\nMacroF1={base0['Classical RW (T=3)']['macro_f1']:.2f}", mats0["Classical RW (T=3)"]),
        (f"Classical RW (T=40)\nMacroF1={_evaluate_model(mats0['Classical RW (T=40)'], g0_stock)[0]['macro_f1']:.2f}", mats0["Classical RW (T=40)"]),
    ]
    stage1_panels = [
        (f"Weighted Grover\nMacroF1={base1['Weighted Grover (a=0)']['macro_f1']:.2f}", mats1["Weighted Grover (a=0)"]),
        (f"Fourier (weight_desc)\nMacroF1={base1['Fourier (weight_desc)']['macro_f1']:.2f}", mats1["Fourier (weight_desc)"]),
        (f"Classical RW (T=3)\nMacroF1={base1['Classical RW (T=3)']['macro_f1']:.2f}", mats1["Classical RW (T=3)"]),
        (f"Classical RW (T=40)\nMacroF1={crw1_series['macro_f1'][T_values.index(40)]:.2f}", mats1["Classical RW (T=40)"]),
    ]
    p1 = plot_sec13f_stock_heatmaps(
        stage0_panels, stage1_panels, g0_stock, g1_stock, out_dir / "sec13f_stock_heatmaps.png"
    )
    p2 = plot_sec13f_multiscale_rw_vs_dtqw(
        T_values, crw1_series, base1, out_dir / "sec13f_multiscale_rw_vs_dtqw.png"
    )

    mgr_rows_for_plot = []
    for k, v in base_mgr.items():
        if k == "Classical RW (T=3)" and "Classical RW (best T=3)" in base_mgr:
            continue
        mgr_rows_for_plot.append((k, v))
    p3 = plot_sec13f_manager_benchmark(
        mats_mgr["Weighted Grover (a=0)"], g_mgr, mgr_rows_for_plot, out_dir / "sec13f_manager_benchmark.png"
    )

    print("\nSaved artifacts:")
    for p in (json_path, csv_path, p1, p2, p3):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

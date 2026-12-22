#!/usr/bin/env python3
"""Run the Hardened SEC EDGAR Form 13F Institutional Co-Ownership Network Benchmark.

Tests institutional co-ownership networks on real Form 13F-HR holdings cached in
``data/sec_13f_holdings.csv`` under strict data-hygiene and non-circularity controls:
  - Single aligned reporting quarter (2026-09-30; stale filers dropped transparently)
  - True common equities only (SH-only, fixed-income/ETF exclusion, dual-class merge)
  - Manager-IDF cosine transform (inert stock-IDF removed; post-norm passive energy share)
  - External MSCI/S&P GICS ground-truth labels (zero holdings-to-label circularity):
      1. Stock-Stock Stage 0 (Raw) & Stage 1 (Manager-IDF): 4-Group External GICS
      2. Stock-Stock Stage 0 (Raw) & Stage 1 (Manager-IDF): Binary External GICS Biotech
      3. Manager-Manager Portfolio Overlap (23 aligned filers, 5 strategy archetypes)
  - 40-permutation label null test + archetype-shuffle graph-invariance verification

Compares Weighted Grover (alpha=0), Lazy Weighted Grover (alpha=0.5), Bright-Only,
Fourier DTQW (weight_desc), Regularized Spectral (tau=mean_s), Squared-Eigenvector
Bright, Classical RW across T in {2, 3, 5, 10, 20, 40, 80}, and Direct on W.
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

from _experiment_utils import json_sanitize, provenance_metadata
from dtqw.baselines import evaluate_regularized_spectral, squared_eigenvector_bright_kernel
from dtqw.graph import CommunityGraph, add_lazy_self_loops
from dtqw.metrics import affinity_from_transition, score_community_kernel
from dtqw.operators import build_evolution_operator
from dtqw.plots import (
    plot_sec13f_manager_benchmark,
    plot_sec13f_multiscale_rw_vs_dtqw,
    plot_sec13f_stock_heatmaps,
)
from dtqw.sec13f import (
    DEFAULT_13F_CACHE_PATH,
    build_13f_manager_graph,
    build_13f_stock_graphs,
    load_or_download_13f_holdings,
    run_13f_label_permutation_null_test,
)
from dtqw.szegedy import szegedy_infinite_time_average
from dtqw.walk import (
    classical_rw_finite_average,
    infinite_time_average,
    spectral_decomposition_unitary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run hardened SEC EDGAR Form 13F co-ownership DTQW benchmark."
    )
    parser.add_argument("--cache-path", type=Path, default=PROJECT_ROOT / DEFAULT_13F_CACHE_PATH)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--top-k-stock", type=int, default=6)
    parser.add_argument("--top-k-manager", type=int, default=4)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--n-permutations", type=int, default=40)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def _pack_score(sc: dict[str, object]) -> dict[str, float | bool | str]:
    out: dict[str, float | bool | str] = {
        "ari_spectral": float(sc["ari_spectral"]),  # type: ignore[arg-type]
        "nmi_spectral": float(sc["nmi_spectral"]),  # type: ignore[arg-type]
        "ari_louvain": float(sc["ari_louvain"]),  # type: ignore[arg-type]
        "nmi_louvain": float(sc["nmi_louvain"]),  # type: ignore[arg-type]
        "num_louv": float(sc["num_louv"]),  # type: ignore[arg-type]
        "worst_f1": float(sc["worst_f1"]),  # type: ignore[arg-type]
        "macro_f1": float(sc["macro_f1"]),  # type: ignore[arg-type]
        "offdiag_contrast": float(sc["offdiag_contrast"]),  # type: ignore[arg-type]
        "self_loc": float(sc.get("self_loc", 0.0)),  # type: ignore[arg-type]
        "weakest_contrast": float(sc["weakest_contrast"]),  # type: ignore[arg-type]
        "column_scale": str(sc["column_scale"]),
        "oracle": bool(sc["oracle"]),
    }
    per_f1 = sc["per_community_f1"]  # type: ignore[assignment]
    for cid, score in per_f1.items():  # type: ignore[union-attr]
        out[f"f1_{cid}"] = float(score)
    return out


def _evaluate_model(
    P: np.ndarray,
    graph: CommunityGraph,
    cluster_seed: int = 42,
    column_scale: str = "degree",
    oracle: bool = False,
) -> tuple[dict[str, float | bool | str], np.ndarray, dict[int, int | None]]:
    sc = score_community_kernel(
        P,
        graph,
        seed=cluster_seed,
        include_louvain=True,
        louvain_resolution=1.0,
        column_scale=column_scale,  # type: ignore[arg-type]
        oracle=oracle,
        return_partitions=True,
    )
    return _pack_score(sc), sc["y_spectral"], sc["matched_pred_cluster"]  # type: ignore[return-value]


def _run_graph_benchmark(
    title: str,
    graph: CommunityGraph,
    T_values: tuple[int, ...],
    print_per_group: bool = True,
) -> tuple[
    dict[str, dict[str, float | bool | str]],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, tuple[np.ndarray, dict[int, int | None]]],
]:
    """Run all quantum & classical models on ``graph`` and print formatted Markdown summary."""
    num_groups = len(graph.communities)
    group_names = [(graph.community_names or {}).get(c, f"G{c}") for c in range(num_groups)]

    baselines: dict[str, dict[str, float | bool | str]] = {}
    matrices: dict[str, np.ndarray] = {}
    partitions: dict[str, tuple[np.ndarray, dict[int, int | None]]] = {}

    # 1. Weighted Grover (alpha=0) via O(N^3) Szegedy solver
    P_wg = szegedy_infinite_time_average(graph, init="incoherent_ports", normalization="target_degree")
    m_wg, y_wg, map_wg = _evaluate_model(P_wg, graph)
    baselines["Weighted Grover (a=0)"] = m_wg
    matrices["Weighted Grover (a=0)"] = P_wg
    partitions["Weighted Grover (a=0)"] = (y_wg, map_wg)

    # 2. Lazy Weighted Grover (alpha=0.5)
    g_lazy = add_lazy_self_loops(graph, self_loop_alpha=0.5)
    P_lg = szegedy_infinite_time_average(g_lazy, init="incoherent_ports", normalization="target_degree")
    m_lg, y_lg, map_lg = _evaluate_model(P_lg, g_lazy)
    baselines["Lazy Grover (a=0.5)"] = m_lg
    matrices["Lazy Grover (a=0.5)"] = P_lg
    partitions["Lazy Grover (a=0.5)"] = (y_lg, map_lg)

    # 3. Bright-Only (|w_i> pure)
    P_br = szegedy_infinite_time_average(graph, init="weighted_superposition", normalization="target_degree")
    m_br, y_br, map_br = _evaluate_model(P_br, graph)
    baselines["Bright-Only (|w_i>)"] = m_br
    matrices["Bright-Only (|w_i>)"] = P_br
    partitions["Bright-Only (|w_i>)"] = (y_br, map_br)

    # 4. Fourier DTQW (weight_desc)
    U_f, _, _, sp_f = build_evolution_operator(graph, coin="fourier")
    spec_f = spectral_decomposition_unitary(U_f)
    P_f = infinite_time_average(U_f, sp_f, normalization="target_degree", spectrum=spec_f, graph=graph)
    m_f, y_f, map_f = _evaluate_model(P_f, graph)
    baselines["Fourier (weight_desc)"] = m_f
    matrices["Fourier (weight_desc)"] = P_f
    partitions["Fourier (weight_desc)"] = (y_f, map_f)

    # 5. Regularized Spectral (tau = mean_s)
    sc_rs = evaluate_regularized_spectral(graph, tau_multiplier=1.0, seed=42, include_louvain=True)
    baselines["Reg. Spectral (tau=mean_s)"] = _pack_score(sc_rs)

    # 6. Squared-Eigenvector Bright Kernel
    K_sq = squared_eigenvector_bright_kernel(graph, block_degenerate=False)
    m_sq, y_sq, map_sq = _evaluate_model(K_sq, graph, column_scale="none")
    baselines["Squared-Evec Bright"] = m_sq
    matrices["Squared-Evec Bright"] = K_sq
    partitions["Squared-Evec Bright"] = (y_sq, map_sq)

    # 7. Classical RW sweep across T_values (include_t0=False)
    series_keys = [
        "ari_spectral",
        "nmi_spectral",
        "ari_louvain",
        "num_louv",
        "worst_f1",
        "macro_f1",
        "offdiag_contrast",
        "self_loc",
    ] + [f"f1_{c}" for c in range(num_groups)]
    crw_series: dict[str, np.ndarray] = {k: np.zeros(len(T_values), dtype=float) for k in series_keys}
    crw_rows: list[tuple[int, dict[str, float | bool | str], np.ndarray, np.ndarray, dict[int, int | None]]] = []

    for idx, T in enumerate(T_values):
        P_c = classical_rw_finite_average(
            graph, T=T, normalization="target_degree", include_t0=False, use_edge_weights=True
        )
        m_c, y_c, map_c = _evaluate_model(P_c, graph, column_scale="strength", oracle=False)
        for k in series_keys:
            crw_series[k][idx] = float(m_c[k])
        crw_rows.append((T, m_c, P_c, y_c, map_c))
        if T in (3, 10, 40):
            matrices[f"Classical RW (T={T})"] = P_c
            partitions[f"Classical RW (T={T})"] = (y_c, map_c)

    best_crw = max(
        crw_rows,
        key=lambda x: (float(x[1]["worst_f1"]), float(x[1]["macro_f1"]), float(x[1]["ari_spectral"])),
    )
    best_T = best_crw[0]
    baselines[f"Classical RW (best T={best_T})"] = {**best_crw[1], "oracle": True}
    matrices["Classical RW (best)"] = best_crw[2]
    partitions["Classical RW (best)"] = (best_crw[3], best_crw[4])
    for T_fix in (3, 20):
        match = next((r for r in crw_rows if r[0] == T_fix), None)
        if match is not None:
            baselines[f"Classical RW (T={T_fix})"] = match[1]

    # 8. Direct Baseline on W
    W_dir = graph.weights.copy()
    np.fill_diagonal(W_dir, 0.0)
    m_w, y_w, map_w = _evaluate_model(W_dir, graph, column_scale="none", oracle=False)
    baselines["Direct on W"] = m_w
    matrices["Direct on W"] = W_dir
    partitions["Direct on W"] = (y_w, map_w)

    # Print formatted Markdown table
    print(f"\n### {title}")
    if print_per_group:
        short_hdr = [g.replace("_Sectors", "").replace("Information_", "") for g in group_names]
        hdr_groups = " | ".join(f"F1({h})" for h in short_hdr)
        sep_groups = " | ".join([":---:"] * len(short_hdr))
        print(
            f"| Model | ARI(Spec) | NMI(Spec) | ARI(Louv) | #Louv | {hdr_groups} | WorstF1 | MacroF1 | OffContr | Oracle |"
        )
        print(f"| :--- | :---: | :---: | :---: | :---: | {sep_groups} | :---: | :---: | :---: | :---: |")
    else:
        print(
            "| Model | ARI(Spec) | NMI(Spec) | ARI(Louv) | #Louv | WorstF1 | MacroF1 | OffContr | Oracle |"
        )
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    ordered_names = [
        "Weighted Grover (a=0)",
        "Lazy Grover (a=0.5)",
        "Bright-Only (|w_i>)",
        "Fourier (weight_desc)",
        "Reg. Spectral (tau=mean_s)",
        "Squared-Evec Bright",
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
            g_vals = " | ".join(f"{float(m[f'f1_{c}']):.3f}" for c in range(num_groups))
            print(
                f"| {name} | {float(m['ari_spectral']):.3f} | {float(m['nmi_spectral']):.3f} | "
                f"{float(m['ari_louvain']):.3f} | {int(float(m['num_louv']))} | {g_vals} | "
                f"{float(m['worst_f1']):.3f} | {float(m['macro_f1']):.3f} | "
                f"{float(m['offdiag_contrast']):.2f} | {bool(m['oracle'])} |"
            )
        else:
            print(
                f"| {name} | {float(m['ari_spectral']):.3f} | {float(m['nmi_spectral']):.3f} | "
                f"{float(m['ari_louvain']):.3f} | {int(float(m['num_louv']))} | "
                f"{float(m['worst_f1']):.3f} | {float(m['macro_f1']):.3f} | "
                f"{float(m['offdiag_contrast']):.2f} | {bool(m['oracle'])} |"
            )

    return baselines, crw_series, matrices, partitions


def _print_top_group_stocks(
    label: str,
    P: np.ndarray,
    y_pred: np.ndarray,
    matched_map: dict[int, int | None],
    graph: CommunityGraph,
    top_n: int = 5,
) -> None:
    """Print top-5 stocks by internal affinity strength inside each detected external GICS group."""
    aff = affinity_from_transition(P)
    names = graph.node_names or tuple(str(i + 1) for i in range(graph.num_nodes))
    y_true = graph.node_to_community
    g_names = graph.community_names or {c: f"G{c}" for c in graph.communities}

    print(f"\nTop-{top_n} detected stocks per GICS group — {label}:")
    for cid in sorted(graph.communities.keys()):
        if cid == 0:
            continue
        pred_k = matched_map.get(cid)
        target_name = g_names[cid]
        if pred_k is None:
            print(f"  {target_name}: (unmatched)")
            continue
        members = np.flatnonzero(y_pred == pred_k)
        sub_aff = aff[np.ix_(members, members)]
        scores = sub_aff.sum(axis=1)
        order = np.argsort(-scores)[:top_n]
        top_items = []
        for idx in order:
            node = int(members[idx])
            true_tag = g_names[int(y_true[node])].split("_")[0]
            top_items.append(f"{names[node].split(' ')[0]} [{true_tag}]")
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
        align_quarter=True,
    )

    print("=" * 108)
    print("Hardened SEC EDGAR Form 13F Co-Ownership Benchmark (Single Quarter + External GICS + Manager-IDF)")
    print("=" * 108)

    # 1. Stock-Stock 4-group external GICS (primary)
    g0_4, g1_4, diag_4 = build_13f_stock_graphs(
        holdings,
        top_k=args.top_k_stock,
        gamma=args.gamma,
        port_ordering="weight_desc",
        label_source="external_gics_4group",
    )
    # 2. Stock-Stock binary external GICS Biotech (secondary)
    g0_bio, g1_bio, diag_bio = build_13f_stock_graphs(
        holdings,
        top_k=args.top_k_stock,
        gamma=args.gamma,
        port_ordering="weight_desc",
        label_source="external_gics_biotech",
    )

    qa = diag_4["quarter_alignment"]  # type: ignore[index]
    ec = diag_4["equity_cleaning"]  # type: ignore[index]
    print(
        f"Aligned quarter: {qa['aligned_report_date']} | Filers: {qa['num_aligned_filers']} "
        f"(dropped stale: {qa['dropped_stale_filers']})"
    )
    print(
        f"Equity cleaning: {ec['rows_in']:,} -> {ec['rows_out']:,} rows "
        f"(debt={ec['debt_cusip_rows_dropped']}, ETF={ec['etf_rows_dropped']}, "
        f"dual-class merged={ec['dual_class_groups_merged']}, unique equities={ec['unique_equities_out']:,})"
    )
    print(
        f"Stock universe (N={diag_4['selected_stocks']}, label_source={diag_4['label_source']}): "
        f"{diag_4['group_counts']}"
    )
    print(
        f"Post-norm Passive Giants energy share: Raw={diag_4['passive_energy_share_raw']:.4f} -> "
        f"Manager-IDF={diag_4['passive_energy_share_manager_idf']:.4f}"
    )

    T_values = (2, 3, 5, 10, 20, 40, 80)

    base0_4, crw0_4, mats0_4, _ = _run_graph_benchmark(
        "Stock-Stock Stage 0 (Raw Cosine, 4 External GICS Groups)", g0_4, T_values, print_per_group=True
    )
    base1_4, crw1_4, mats1_4, parts1_4 = _run_graph_benchmark(
        "Stock-Stock Stage 1 (Manager-IDF Cosine, gamma=2, 4 External GICS Groups)",
        g1_4,
        T_values,
        print_per_group=True,
    )
    base0_bio, crw0_bio, _, _ = _run_graph_benchmark(
        "Stock-Stock Stage 0 (Raw Cosine, Binary External GICS Biotech)",
        g0_bio,
        T_values,
        print_per_group=True,
    )
    base1_bio, crw1_bio, _, _ = _run_graph_benchmark(
        "Stock-Stock Stage 1 (Manager-IDF Cosine, gamma=2, Binary External GICS Biotech)",
        g1_bio,
        T_values,
        print_per_group=True,
    )

    y_wg, map_wg = parts1_4["Weighted Grover (a=0)"]
    _print_top_group_stocks("Weighted Grover (Stage 1 Manager-IDF)", mats1_4["Weighted Grover (a=0)"], y_wg, map_wg, g1_4)

    # 3. Manager-Manager (aligned 23 filers, cleaned equities)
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
    base_mgr, crw_mgr, mats_mgr, _ = _run_graph_benchmark(
        "Manager-Manager Portfolio Overlap (Aligned 23 Filers, 5 Archetypes, MST + Top-4)",
        g_mgr,
        T_values,
        print_per_group=False,
    )

    # 4. 40-permutation null test & zero-circularity verification
    print(f"\n### Label-Permutation Null Test ({args.n_permutations} Random Permutations, Seed=42)")
    null_res = run_13f_label_permutation_null_test(
        holdings,
        n_permutations=args.n_permutations,
        seed=42,
        top_k_stock=args.top_k_stock,
        top_k_manager=args.top_k_manager,
        gamma=args.gamma,
    )
    print(
        f"  Archetype-shuffle max weight diff : {null_res['external_stock_graph_max_diff_under_archetype_shuffle']:.2e} "
        f"(labels identical={null_res['external_stock_labels_invariant_under_archetype_shuffle']})"
    )
    for k_null, lbl in (
        ("stock_biotech_gics_null_test", "Stock Binary GICS Biotech"),
        ("stock_4group_gics_null_test", "Stock 4-Group GICS"),
        ("manager_archetype_null_test", "Manager 5 Archetypes"),
    ):
        nr = null_res[k_null]  # type: ignore[index]
        print(
            f"  {lbl:<26}: obs ARI={nr['observed_ari']:.3f}, "
            f"null={nr['null_ari_mean']:.3f} +/- {nr['null_ari_std']:.3f}, p={nr['p_value']:.4f}"
        )

    # Save structured JSON & CSV logs
    summary_13f = {
        "provenance": provenance_metadata(
            "run_13f_benchmark.py",
            seeds={
                "cluster_seed": 42,
                "permutation_null_seed": 42,
                "n_permutations": args.n_permutations,
            },
            extra={
                "top_k_stock": args.top_k_stock,
                "top_k_manager": args.top_k_manager,
                "gamma": args.gamma,
                "T_values": list(T_values),
                "crw_include_t0": False,
                "transform": "manager_idf_cosine",
            },
        ),
        "T_values": list(T_values),
        "crw_include_t0": False,
        "stock_diagnostics_gics4": diag_4,
        "stock_diagnostics_biotech": diag_bio,
        "manager_diagnostics": m_diag,
        "permutation_null_test": null_res,
        "stock_stage0_gics4": {
            "baselines": base0_4,
            "crw_by_T": {str(T): {k: float(crw0_4[k][i]) for k in crw0_4} for i, T in enumerate(T_values)},
        },
        "stock_stage1_gics4": {
            "baselines": base1_4,
            "crw_by_T": {str(T): {k: float(crw1_4[k][i]) for k in crw1_4} for i, T in enumerate(T_values)},
        },
        "stock_stage0_biotech": {
            "baselines": base0_bio,
            "crw_by_T": {str(T): {k: float(crw0_bio[k][i]) for k in crw0_bio} for i, T in enumerate(T_values)},
        },
        "stock_stage1_biotech": {
            "baselines": base1_bio,
            "crw_by_T": {str(T): {k: float(crw1_bio[k][i]) for k in crw1_bio} for i, T in enumerate(T_values)},
        },
        "manager_manager": {
            "baselines": base_mgr,
            "crw_by_T": {str(T): {k: float(crw_mgr[k][i]) for k in crw_mgr} for i, T in enumerate(T_values)},
        },
    }
    json_path = out_dir / "sec13f_benchmark_summary.json"
    csv_path = out_dir / "sec13f_benchmark_summary.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(summary_13f), fh, indent=2)

    csv_rows: list[dict[str, object]] = []
    for bench_name, bdict, cseries in (
        ("stock_stage0_gics4", base0_4, crw0_4),
        ("stock_stage1_gics4", base1_4, crw1_4),
        ("stock_stage0_biotech", base0_bio, crw0_bio),
        ("stock_stage1_biotech", base1_bio, crw1_bio),
        ("manager_manager", base_mgr, crw_mgr),
    ):
        for model_name, metrics_dict in bdict.items():
            row: dict[str, object] = {"benchmark": bench_name, "model": model_name}
            row.update({k: (v if isinstance(v, (bool, str)) else float(v)) for k, v in metrics_dict.items()})
            csv_rows.append(row)
        for i, T in enumerate(T_values):
            row = {
                "benchmark": bench_name,
                "model": f"Classical RW sweep (T={T})",
                "column_scale": "strength",
                "oracle": False,
            }
            row.update({k: float(cseries[k][i]) for k in cseries})
            csv_rows.append(row)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    # Save publication-style figures (4-group external GICS + Manager-Manager)
    stage0_panels = [
        (f"Weighted Grover\nMacroF1={float(base0_4['Weighted Grover (a=0)']['macro_f1']):.2f}", mats0_4["Weighted Grover (a=0)"]),
        (f"Fourier (weight_desc)\nMacroF1={float(base0_4['Fourier (weight_desc)']['macro_f1']):.2f}", mats0_4["Fourier (weight_desc)"]),
        (f"Classical RW (T=3)\nMacroF1={float(base0_4['Classical RW (T=3)']['macro_f1']):.2f}", mats0_4["Classical RW (T=3)"]),
        (f"Classical RW (T=40)\nMacroF1={float(crw0_4['macro_f1'][T_values.index(40)]):.2f}", mats0_4["Classical RW (T=40)"]),
    ]
    stage1_panels = [
        (f"Weighted Grover\nMacroF1={float(base1_4['Weighted Grover (a=0)']['macro_f1']):.2f}", mats1_4["Weighted Grover (a=0)"]),
        (f"Fourier (weight_desc)\nMacroF1={float(base1_4['Fourier (weight_desc)']['macro_f1']):.2f}", mats1_4["Fourier (weight_desc)"]),
        (f"Classical RW (T=3)\nMacroF1={float(base1_4['Classical RW (T=3)']['macro_f1']):.2f}", mats1_4["Classical RW (T=3)"]),
        (f"Classical RW (T=40)\nMacroF1={float(crw1_4['macro_f1'][T_values.index(40)]):.2f}", mats1_4["Classical RW (T=40)"]),
    ]
    p1 = plot_sec13f_stock_heatmaps(
        stage0_panels, stage1_panels, g0_4, g1_4, out_dir / "sec13f_stock_heatmaps.png"
    )
    p2 = plot_sec13f_multiscale_rw_vs_dtqw(
        T_values,
        crw1_4,
        base1_4,  # type: ignore[arg-type]
        out_dir / "sec13f_multiscale_rw_vs_dtqw.png",
        group_names=g1_4.community_names,
    )

    mgr_rows_for_plot = []
    for k, v in base_mgr.items():
        if k == "Classical RW (T=3)" and "Classical RW (best T=3)" in base_mgr:
            continue
        mgr_rows_for_plot.append((k, v))
    p3 = plot_sec13f_manager_benchmark(
        mats_mgr["Weighted Grover (a=0)"],
        g_mgr,
        mgr_rows_for_plot,  # type: ignore[arg-type]
        out_dir / "sec13f_manager_benchmark.png",
    )

    print("\nSaved artifacts:")
    for p in (json_path, csv_path, p1, p2, p3):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the lazy self-loop (w_ii = alpha * s_i) alpha-sweep on the 60-stock US equity dataset.

Tests whether lazy self-loops damp Weighted Grover self-localization and lift
unsupervised Louvain recovery from 5/6 to 6/6 GICS sectors on Stage 1 (denoised)
and Stage 0 (raw), comparing Weighted Grover (theta=pi) and Fourier DTQW (weight_desc).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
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

from _experiment_utils import json_sanitize, provenance_metadata
from dtqw.finance import (
    DEFAULT_CACHE_PATH,
    build_stage0_raw_graph,
    build_stage1_denoised_graph,
    load_or_download_sector_returns,
)
from dtqw.graph import CommunityGraph, add_lazy_self_loops
from dtqw.metrics import (
    affinity_from_transition,
    block_contrast_metrics,
    cluster_affinity_louvain,
    cluster_affinity_spectral,
)
from dtqw.operators import build_evolution_operator
from dtqw.plots import plot_self_loop_alpha_sweep
from dtqw.walk import infinite_time_average, spectral_decomposition_unitary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lazy self-loop alpha-sweep on the cached 60-stock US equity network."
    )
    parser.add_argument("--cache-path", type=Path, default=PROJECT_ROOT / DEFAULT_CACHE_PATH)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "self_loop_alpha_sweep.png",
    )
    return parser.parse_args()


def _describe_louvain_clusters(
    y_louv: np.ndarray,
    graph: CommunityGraph,
) -> list[str]:
    """Summarize each Louvain cluster by its ground-truth GICS sector composition."""
    y_true = graph.node_to_community
    names = graph.community_names or {c: f"C{c}" for c in graph.communities}
    lines: list[str] = []
    for k in sorted(np.unique(y_louv)):
        members = np.flatnonzero(y_louv == k)
        counts = Counter(names[int(y_true[m])] for m in members)
        parts = ", ".join(f"{sec}: {cnt}" for sec, cnt in counts.most_common())
        lines.append(f"  Cluster {int(k)} (size={len(members):2d}): {parts}")
    return lines


def _verify_self_loop_operators(graph: CommunityGraph, alpha: float = 0.5) -> None:
    """Explicit runtime check that S|i->i> = |i->i>, S^2 = I, U^H U = I, and sum_l p = 1."""
    g_lazy = add_lazy_self_loops(graph, self_loop_alpha=alpha)
    U, S, C, sp = build_evolution_operator(g_lazy, coin="weighted_grover")
    eye = np.eye(sp.dim, dtype=np.complex128)

    # Check every self-loop basis state |i -> i> is fixed by S
    max_loop_err = 0.0
    for i in range(g_lazy.num_nodes):
        idx = sp.arc_to_index[(i, i)]
        e_vec = np.zeros(sp.dim, dtype=np.complex128)
        e_vec[idx] = 1.0
        max_loop_err = max(max_loop_err, float(np.linalg.norm(S @ e_vec - e_vec)))

    s2_err = float(np.linalg.norm(S @ S - eye, ord="fro"))
    u_err = float(np.linalg.norm(U.conj().T @ U - eye, ord="fro"))
    P_raw = infinite_time_average(U, sp, normalization="none", graph=g_lazy)
    prob_err = float(np.max(np.abs(P_raw.sum(axis=1) - 1.0)))

    print(
        f"Self-loop operator check (alpha={alpha}, D={sp.dim}): "
        f"max||S|i->i>-|i->i>||={max_loop_err:.2e}, "
        f"||S^2-I||_F={s2_err:.2e}, ||U^H U-I||_F={u_err:.2e}, "
        f"max|sum_l p-1|={prob_err:.2e}"
    )
    assert max_loop_err < 1e-14 and s2_err < 1e-12 and u_err < 1e-11 and prob_err < 1e-11


def _run_stage_sweep(
    stage_name: str,
    base_graph: CommunityGraph,
    alphas: tuple[float, ...],
    cluster_seed: int = 42,
) -> dict[str, dict[str, np.ndarray]]:
    """Run alpha sweep for Weighted Grover and Fourier (weight_desc) on a given graph stage."""
    y_true = base_graph.node_to_community
    num_sectors = len(base_graph.communities)

    models = [
        ("Weighted Grover", "weighted_grover"),
        ("Fourier (weight_desc)", "fourier"),
    ]
    records: dict[str, dict[str, np.ndarray]] = {}

    for model_label, coin in models:
        n_a = len(alphas)
        rec = {
            "ari_spectral": np.zeros(n_a),
            "nmi_spectral": np.zeros(n_a),
            "ari_louvain": np.zeros(n_a),
            "nmi_louvain": np.zeros(n_a),
            "num_louv": np.zeros(n_a),
            "offdiag_contrast": np.zeros(n_a),
            "self_loc": np.zeros(n_a),
            "mean_diag": np.zeros(n_a),
            "mean_diag_raw": np.zeros(n_a),
        }

        print(f"\n### {stage_name} — {model_label}")
        print(
            "| alpha | ARI(Spec) | NMI(Spec) | ARI(Louv) | NMI(Louv) | #Louv | OffContr | SelfLoc | MeanDiag(P) | MeanDiag(raw) |"
        )
        print("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        louv_at_zero: np.ndarray | None = None
        separated_alphas: list[float] = []

        for idx, alpha in enumerate(alphas):
            g_a = add_lazy_self_loops(base_graph, self_loop_alpha=float(alpha))
            U, _, _, sp = build_evolution_operator(g_a, coin=coin)  # type: ignore[arg-type]
            spec = spectral_decomposition_unitary(U)
            P_norm = infinite_time_average(U, sp, normalization="target_degree", spectrum=spec, graph=g_a)
            P_raw = infinite_time_average(U, sp, normalization="none", spectrum=spec, graph=g_a)

            aff = affinity_from_transition(P_norm)
            y_spec = cluster_affinity_spectral(aff, num_clusters=num_sectors, seed=cluster_seed)
            y_louv = cluster_affinity_louvain(aff, seed=cluster_seed, resolution=1.0)
            cm = block_contrast_metrics(P_norm, g_a)

            ari_s = float(adjusted_rand_score(y_true, y_spec))
            nmi_s = float(normalized_mutual_info_score(y_true, y_spec))
            ari_l = float(adjusted_rand_score(y_true, y_louv))
            nmi_l = float(normalized_mutual_info_score(y_true, y_louv))
            n_louv = int(len(np.unique(y_louv)))
            mean_diag = float(np.mean(np.diag(P_norm)))
            mean_diag_raw = float(np.mean(np.diag(P_raw)))

            rec["ari_spectral"][idx] = ari_s
            rec["nmi_spectral"][idx] = nmi_s
            rec["ari_louvain"][idx] = ari_l
            rec["nmi_louvain"][idx] = nmi_l
            rec["num_louv"][idx] = n_louv
            rec["offdiag_contrast"][idx] = cm.offdiag_contrast_ratio
            rec["self_loc"][idx] = cm.self_localization_ratio
            rec["mean_diag"][idx] = mean_diag
            rec["mean_diag_raw"][idx] = mean_diag_raw

            if alpha == 0.0:
                louv_at_zero = y_louv
            if n_louv == num_sectors and ari_l > 0.90:
                separated_alphas.append(float(alpha))

            print(
                f"| {alpha:g} | {ari_s:.3f} | {nmi_s:.3f} | {ari_l:.3f} | {nmi_l:.3f} | "
                f"{n_louv} | {cm.offdiag_contrast_ratio:.2f} | {cm.self_localization_ratio:.2f} | "
                f"{mean_diag:.5f} | {mean_diag_raw:.4f} |"
            )

        records[model_label] = rec

        if model_label == "Weighted Grover" and louv_at_zero is not None:
            print(f"\nLouvain cluster breakdown for {stage_name} Weighted Grover at alpha = 0:")
            for line in _describe_louvain_clusters(louv_at_zero, base_graph):
                print(line)
            if separated_alphas:
                print(f"Clean 6-sector Louvain separation (ARI > 0.90) achieved at alpha = {separated_alphas}")
            else:
                print("Clean 6-sector Louvain separation (ARI > 0.90) was NOT achieved at any tested alpha.")

    return records


def main() -> None:
    args = parse_args()
    alphas = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)

    returns_df, communities, sector_names = load_or_download_sector_returns(cache_path=args.cache_path)
    tickers = list(returns_df.columns)

    g1, _ = build_stage1_denoised_graph(
        returns_df,
        communities=communities,
        top_k=args.top_k,
        gamma=args.gamma,
        market_removal="residualize",
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )
    g0, _ = build_stage0_raw_graph(
        returns_df,
        communities=communities,
        top_k=args.top_k,
        port_ordering="weight_desc",
        node_names=tickers,
        community_names=sector_names,
    )

    print("=" * 102)
    print("Lazy Self-Loop Alpha-Sweep on 60 US Equities (w_ii = alpha * s_i)")
    print("=" * 102)
    _verify_self_loop_operators(g1, alpha=0.5)

    stage1_rec = _run_stage_sweep("Stage 1 (Market-Removed + RMT, gamma=2)", g1, alphas)
    stage0_rec = _run_stage_sweep("Stage 0 (Raw Positive Correlation)", g0, alphas)

    # Diagnostic: check Louvain resolution parameter on Stage 1 Weighted Grover at alpha=0
    print("\n### Diagnostic: Louvain Resolution Sweep on Stage 1 Weighted Grover (alpha=0)")
    U0, _, _, sp0 = build_evolution_operator(g1, coin="weighted_grover")
    P0 = infinite_time_average(U0, sp0, normalization="target_degree", graph=g1)
    aff0 = affinity_from_transition(P0)
    print("| resolution | ARI(Louv) | NMI(Louv) | #Louv | oracle |")
    print("| :---: | :---: | :---: | :---: | :---: |")
    resolution_rows: list[dict[str, object]] = []
    for res in (0.8, 1.0, 1.15, 1.3, 1.5):
        yl = cluster_affinity_louvain(aff0, seed=42, resolution=res)
        is_oracle = not np.isclose(res, 1.0)
        ari_l = float(adjusted_rand_score(g1.node_to_community, yl))
        nmi_l = float(normalized_mutual_info_score(g1.node_to_community, yl))
        n_l = int(len(np.unique(yl)))
        resolution_rows.append(
            {
                "resolution": float(res),
                "ari_louvain": ari_l,
                "nmi_louvain": nmi_l,
                "num_louv": n_l,
                "oracle": bool(is_oracle),
            }
        )
        print(f"| {res:.2f} | {ari_l:.3f} | {nmi_l:.3f} | {n_l} | {is_oracle} |")

    # Save structured JSON & CSV provenance
    out_dir = args.output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_rows: list[dict[str, object]] = []
    stages_json: dict[str, object] = {}
    for stage_key, rec_by_model in (("stage1", stage1_rec), ("stage0", stage0_rec)):
        stages_json[stage_key] = {}
        for model_label, rec in rec_by_model.items():
            model_list: list[dict[str, object]] = []
            for idx, alpha in enumerate(alphas):
                row_d = {
                    "stage": stage_key,
                    "model": model_label,
                    "alpha": float(alpha),
                    "p_lazy": float(alpha / (1.0 + alpha)),
                    "ari_spectral": float(rec["ari_spectral"][idx]),
                    "nmi_spectral": float(rec["nmi_spectral"][idx]),
                    "ari_louvain": float(rec["ari_louvain"][idx]),
                    "nmi_louvain": float(rec["nmi_louvain"][idx]),
                    "num_louv": int(rec["num_louv"][idx]),
                    "offdiag_contrast": float(rec["offdiag_contrast"][idx]),
                    "self_loc": float(rec["self_loc"][idx]),
                    "mean_diag": float(rec["mean_diag"][idx]),
                    "mean_diag_raw": float(rec["mean_diag_raw"][idx]),
                    "oracle": False,
                }
                model_list.append(row_d)
                csv_rows.append(row_d)
            stages_json[stage_key][model_label] = model_list  # type: ignore[index]

    payload = {
        "provenance": provenance_metadata(
            "run_self_loop_sweep.py",
            seeds={"cluster_seed": 42},
            extra={
                "alphas": list(alphas),
                "top_k": args.top_k,
                "gamma": args.gamma,
                "cache_path": str(args.cache_path.relative_to(PROJECT_ROOT)),
            },
        ),
        "stages": stages_json,
        "stage1_louvain_resolution_diagnostic": resolution_rows,
    }
    json_path = out_dir / "self_loop_alpha_sweep.json"
    csv_path = out_dir / "self_loop_alpha_sweep.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(payload), fh, indent=2)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    saved = plot_self_loop_alpha_sweep(alphas, stage1_rec, stage0_rec, args.output)
    print("\nSaved artifacts:")
    for p in (json_path, csv_path, saved):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the Multiscale [5, 15, 40] Heterogeneous-Community Benchmark.

Compares time-scale-invariant DTQW P_bar(inf) (Weighted Grover, Lazy Weighted Grover,
Fourier) and Direct Baselines on W against Classical Random Walk swept over
T in {1, 2, 3, 5, 8, 12, 20, 35, 60, 100}, averaged over 15 random graph seeds.

Evaluates both weighted=True (primary benchmark) and weighted=False (unweighted check),
tracking global Spectral/Louvain ARI and per-community Hungarian-matched F1 & contrast.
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
    cluster_affinity_louvain,
    cluster_affinity_spectral,
    per_community_block_contrast,
    per_community_f1_hungarian,
)
from dtqw.multiscale import build_multiscale_network
from dtqw.operators import build_evolution_operator
from dtqw.plots import plot_multiscale_heatmaps, plot_multiscale_rw_vs_dtqw
from dtqw.walk import (
    classical_rw_finite_average,
    infinite_time_average,
    spectral_decomposition_unitary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multiscale [5, 15, 40] heterogeneous-community DTQW vs. Classical RW benchmark."
    )
    parser.add_argument("--num-seeds", type=int, default=15)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    return parser.parse_args()


def _score_matrix(
    P: np.ndarray,
    graph: CommunityGraph,
    cluster_seed: int = 42,
) -> dict[str, float]:
    """Compute global Spectral/Louvain metrics plus per-community F1 & contrast."""
    y_true = graph.node_to_community
    aff = affinity_from_transition(P)
    y_spec = cluster_affinity_spectral(aff, num_clusters=3, seed=cluster_seed)
    y_louv = cluster_affinity_louvain(aff, seed=cluster_seed, resolution=1.0)

    f1_spec = per_community_f1_hungarian(y_true, y_spec)
    f1_louv = per_community_f1_hungarian(y_true, y_louv)
    contr = per_community_block_contrast(P, graph)

    return {
        "ari_spectral": float(adjusted_rand_score(y_true, y_spec)),
        "nmi_spectral": float(normalized_mutual_info_score(y_true, y_spec)),
        "ari_louvain": float(adjusted_rand_score(y_true, y_louv)),
        "num_louv": float(len(np.unique(y_louv))),
        "f1_small": f1_spec.per_community_f1[0],
        "f1_medium": f1_spec.per_community_f1[1],
        "f1_large": f1_spec.per_community_f1[2],
        "worst_f1": f1_spec.worst_f1,
        "macro_f1": f1_spec.macro_f1,
        "louv_worst_f1": f1_louv.worst_f1,
        "louv_macro_f1": f1_louv.macro_f1,
        "contrast_small": contr[0],
        "contrast_medium": contr[1],
        "contrast_large": contr[2],
    }


def _run_suite(
    weighted: bool,
    num_seeds: int,
    base_seed: int,
    T_values: tuple[int, ...],
) -> tuple[
    dict[str, tuple[np.ndarray, np.ndarray]],
    dict[str, dict[str, tuple[float, float]]],
    tuple[CommunityGraph, list[tuple[str, np.ndarray]]],
]:
    metric_keys = (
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
    )

    crw_raw = {k: np.zeros((len(T_values), num_seeds), dtype=float) for k in metric_keys}
    baseline_names = (
        "Weighted Grover (a=0)",
        "Lazy Grover (a=0.5)",
        "Lazy Grover (a=1.0)",
        "Fourier (weight_desc)",
        "Direct on W",
    )
    base_raw = {
        name: {k: np.zeros(num_seeds, dtype=float) for k in metric_keys}
        for name in baseline_names
    }

    aspls = {"small": [], "medium": [], "large": []}
    rep_graph: CommunityGraph | None = None
    rep_matrices: list[tuple[str, np.ndarray]] = []

    for s_idx in range(num_seeds):
        seed = base_seed + s_idx
        g, diag = build_multiscale_network(sizes=(5, 15, 40), seed=seed, weighted=weighted)
        aspls["small"].append(diag["aspl_small"])
        aspls["medium"].append(diag["aspl_medium"])
        aspls["large"].append(diag["aspl_large"])

        # Classical RW sweep over T (include_t0=False so T=1 is genuine P_RW^1, not identity I)
        P_crw_3 = None
        P_crw_40 = None
        for t_idx, T in enumerate(T_values):
            P_crw = classical_rw_finite_average(
                g, T=T, normalization="target_degree", include_t0=False, use_edge_weights=weighted
            )
            sc = _score_matrix(P_crw, g)
            for k in metric_keys:
                crw_raw[k][t_idx, s_idx] = sc[k]
            if s_idx == 0 and T == 3:
                P_crw_3 = P_crw
            if s_idx == 0 and T == 35:
                P_crw_40 = classical_rw_finite_average(
                    g, T=40, normalization="target_degree", include_t0=False, use_edge_weights=weighted
                )

        # Weighted Grover (alpha=0)
        U_wg, _, _, sp_wg = build_evolution_operator(g, coin="weighted_grover")
        spec_wg = spectral_decomposition_unitary(U_wg)
        P_wg = infinite_time_average(U_wg, sp_wg, normalization="target_degree", spectrum=spec_wg, graph=g)
        sc_wg = _score_matrix(P_wg, g)
        for k in metric_keys:
            base_raw["Weighted Grover (a=0)"][k][s_idx] = sc_wg[k]

        # Lazy Weighted Grover (alpha=0.5 & alpha=1.0)
        for alpha, label in [(0.5, "Lazy Grover (a=0.5)"), (1.0, "Lazy Grover (a=1.0)")]:
            g_lazy = add_lazy_self_loops(g, self_loop_alpha=alpha)
            U_lg, _, _, sp_lg = build_evolution_operator(g_lazy, coin="weighted_grover")
            spec_lg = spectral_decomposition_unitary(U_lg)
            P_lg = infinite_time_average(
                U_lg, sp_lg, normalization="target_degree", spectrum=spec_lg, graph=g_lazy
            )
            sc_lg = _score_matrix(P_lg, g_lazy)
            for k in metric_keys:
                base_raw[label][k][s_idx] = sc_lg[k]

        # Fourier DTQW (weight_desc)
        U_f, _, _, sp_f = build_evolution_operator(g, coin="fourier")
        spec_f = spectral_decomposition_unitary(U_f)
        P_f = infinite_time_average(U_f, sp_f, normalization="target_degree", spectrum=spec_f, graph=g)
        sc_f = _score_matrix(P_f, g)
        for k in metric_keys:
            base_raw["Fourier (weight_desc)"][k][s_idx] = sc_f[k]

        # Direct Baseline on W
        W_dir = g.weights.copy()
        np.fill_diagonal(W_dir, 0.0)
        sc_w = _score_matrix(W_dir, g)
        for k in metric_keys:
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
        k: (np.mean(crw_raw[k], axis=1), np.std(crw_raw[k], axis=1)) for k in metric_keys
    }
    baselines = {
        name: {k: (float(np.mean(base_raw[name][k])), float(np.std(base_raw[name][k]))) for k in metric_keys}
        for name in baseline_names
    }

    mode_lbl = "WEIGHTED (primary)" if weighted else "UNWEIGHTED (pure topology)"
    print(f"\n{'=' * 112}")
    print(f"Multiscale [5, 15, 40] Benchmark — {mode_lbl} ({num_seeds} Seeds)")
    print(f"{'=' * 112}")
    print(
        f"Mean internal ASPL: Small(n=5)={np.mean(aspls['small']):.2f}, "
        f"Medium(n=15)={np.mean(aspls['medium']):.2f}, Large(n=40)={np.mean(aspls['large']):.2f}"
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

    print("\n### Time-Scale-Invariant DTQWs & Direct Baselines (vs. Best Fixed-T CRW)")
    print(
        "| Model | ARI(Spec) | NMI(Spec) | ARI(Louv) | #Louv | F1(5) | F1(15) | F1(40) | WorstF1 | MacroF1 | LouvMacroF1 | Contr(5) | Contr(40) |"
    )
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    # Best fixed-T CRW by WorstF1 and by Louvain ARI
    best_t_worst_idx = int(np.argmax(crw_curves["worst_f1"][0]))
    best_t_louv_idx = int(np.argmax(crw_curves["ari_louvain"][0]))
    for label, tidx in [
        (f"CRW (best WorstF1, T={T_values[best_t_worst_idx]})", best_t_worst_idx),
        (f"CRW (best LouvARI, T={T_values[best_t_louv_idx]})", best_t_louv_idx),
    ]:
        print(
            f"| {label} | {crw_curves['ari_spectral'][0][tidx]:.3f} | {crw_curves['nmi_spectral'][0][tidx]:.3f} | "
            f"{crw_curves['ari_louvain'][0][tidx]:.3f} | {crw_curves['num_louv'][0][tidx]:.1f} | "
            f"{crw_curves['f1_small'][0][tidx]:.3f} | {crw_curves['f1_medium'][0][tidx]:.3f} | "
            f"{crw_curves['f1_large'][0][tidx]:.3f} | {crw_curves['worst_f1'][0][tidx]:.3f} | "
            f"{crw_curves['macro_f1'][0][tidx]:.3f} | {crw_curves['louv_macro_f1'][0][tidx]:.3f} | "
            f"{crw_curves['contrast_small'][0][tidx]:.1f} | {crw_curves['contrast_large'][0][tidx]:.1f} |"
        )

    for name in baseline_names:
        b = baselines[name]
        print(
            f"| {name} | {b['ari_spectral'][0]:.3f} | {b['nmi_spectral'][0]:.3f} | "
            f"{b['ari_louvain'][0]:.3f} | {b['num_louv'][0]:.1f} | "
            f"{b['f1_small'][0]:.3f} | {b['f1_medium'][0]:.3f} | {b['f1_large'][0]:.3f} | "
            f"{b['worst_f1'][0]:.3f} | {b['macro_f1'][0]:.3f} | {b['louv_macro_f1'][0]:.3f} | "
            f"{b['contrast_small'][0]:.1f} | {b['contrast_large'][0]:.1f} |"
        )

    assert rep_graph is not None
    return crw_curves, baselines, (rep_graph, rep_matrices)


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    T_values = (1, 2, 3, 5, 8, 12, 20, 35, 60, 100)

    # Primary benchmark: weighted=True
    crw_w, base_w, (rep_g, rep_mats) = _run_suite(
        weighted=True, num_seeds=args.num_seeds, base_seed=args.base_seed, T_values=T_values
    )

    # Secondary check: weighted=False (purely topological)
    crw_u, base_u, _ = _run_suite(
        weighted=False, num_seeds=args.num_seeds, base_seed=args.base_seed, T_values=T_values
    )

    # Save structured JSON & CSV logs (no stdout-only tables)
    summary_json: dict[str, object] = {
        "num_seeds": args.num_seeds,
        "base_seed": args.base_seed,
        "T_values": list(T_values),
        "crw_include_t0": False,
    }
    csv_rows: list[dict[str, object]] = []
    for regime, crw_c, base_c in [("weighted", crw_w, base_w), ("unweighted", crw_u, base_u)]:
        summary_json[regime] = {
            "crw_by_T": {
                str(T): {k: {"mean": float(crw_c[k][0][idx]), "std": float(crw_c[k][1][idx])} for k in crw_c}
                for idx, T in enumerate(T_values)
            },
            "baselines": {
                name: {k: {"mean": float(v[0]), "std": float(v[1])} for k, v in metrics_dict.items()}
                for name, metrics_dict in base_c.items()
            },
        }
        for idx, T in enumerate(T_values):
            row: dict[str, object] = {"regime": regime, "model": f"Classical RW (T={T})", "T": int(T)}
            for k in crw_c:
                row[f"{k}_mean"] = float(crw_c[k][0][idx])
                row[f"{k}_std"] = float(crw_c[k][1][idx])
            csv_rows.append(row)
        for name, metrics_dict in base_c.items():
            row = {"regime": regime, "model": name, "T": None}
            for k, (mu, sd) in metrics_dict.items():
                row[f"{k}_mean"] = float(mu)
                row[f"{k}_std"] = float(sd)
            csv_rows.append(row)

    json_path = out_dir / "multiscale_benchmark_summary.json"
    csv_path = out_dir / "multiscale_benchmark_summary.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(summary_json, fh, indent=2)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    p1 = plot_multiscale_rw_vs_dtqw(
        T_values=T_values,
        crw_curves=crw_w,
        baselines=base_w,
        output_path=out_dir / "multiscale_rw_vs_dtqw.png",
        weighted=True,
    )
    p2 = plot_multiscale_heatmaps(
        matrices=rep_mats,
        graph=rep_g,
        output_path=out_dir / "multiscale_heatmaps.png",
    )
    print("\nSaved artifacts:")
    print(f"  - {json_path.relative_to(PROJECT_ROOT)}")
    print(f"  - {csv_path.relative_to(PROJECT_ROOT)}")
    print(f"  - {p1.relative_to(PROJECT_ROOT)}")
    print(f"  - {p2.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

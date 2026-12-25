#!/usr/bin/env python3
"""Run the Mukai & Hatano (2020) 21-node, 3-community DTQW reproduction experiment.

Generates publication-style figures in ``outputs/`` and prints a concise summary table
comparing Fourier DTQW, Grover DTQW, Classical Random Walk, and a degree-preserving
rewired null model.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure src/ and scripts/ are importable even without editable pip install
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _experiment_utils import json_sanitize, provenance_metadata
from dtqw.graph import build_mukai_three_community_graph
from dtqw.metrics import (
    BlockContrastMetrics,
    DegeneracySummary,
    compare_walks,
    convergence_curve_classical,
    convergence_curve_quantum,
    null_model_rewiring_benchmark,
)
from dtqw.plots import (
    plot_convergence,
    plot_eigenvalue_spectrum,
    plot_fourier_raw_vs_normalized,
    plot_network_graph,
    plot_transition_heatmaps,
)
from dtqw.walk import infinite_time_average


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce Mukai & Hatano (2020) 21-node DTQW community detection experiment."
    )
    parser.add_argument(
        "--port-ordering",
        choices=("ascending", "geometric", "random"),
        default="ascending",
        help="Neighbor port ordering per node (default: ascending).",
    )
    parser.add_argument(
        "--coin-init",
        choices=("incoherent_ports", "uniform_superposition"),
        default="incoherent_ports",
        help="Initial local coin state convention (default: incoherent_ports, Mukai Eq. 13).",
    )
    parser.add_argument(
        "--normalization",
        choices=("target_degree", "none", "symmetric_degree", "row_stochastic"),
        default="target_degree",
        help="Transition probability normalization (default: target_degree, Mukai Eq. 17).",
    )
    parser.add_argument(
        "--crw-finite-T",
        type=int,
        default=15,
        help="Finite-time window T for classical RW comparison heatmap (default: 15).",
    )
    parser.add_argument(
        "--rewire-trials",
        type=int,
        default=15,
        help="Number of degree-preserving rewired null graphs (default: 15).",
    )
    parser.add_argument(
        "--deg-tol",
        type=float,
        default=1e-9,
        help="Eigenvalue clustering tolerance on the unit circle (default: 1e-9).",
    )
    parser.add_argument(
        "--vmax",
        type=float,
        default=0.06,
        help="Upper colorbar limit for normalized transition heatmaps (default: 0.06).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory to save output figures (default: outputs/).",
    )
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for random port ordering.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    graph = build_mukai_three_community_graph(
        port_ordering=args.port_ordering,
        seed=args.seed,
    )

    print("=" * 88)
    print("Mukai & Hatano (2020) — 21-Node, 3-Community DTQW Reproduction")
    print("=" * 88)
    print(
        f"Graph: N={graph.num_nodes}, |E|={graph.num_edges}, D=2|E|={graph.num_directed_edges}, "
        f"connected={graph.is_connected()}"
    )
    print(
        f"Config: port_ordering={args.port_ordering}, coin_init={args.coin_init}, "
        f"normalization={args.normalization}, deg_tol={args.deg_tol:.1e}"
    )
    print(f"Flat CRW threshold q = 1/D = {1.0 / graph.num_directed_edges:.5f}")
    print()

    results = compare_walks(
        graph=graph,
        init=args.coin_init,
        normalization=args.normalization,
        crw_finite_T=args.crw_finite_T,
        deg_tol=args.deg_tol,
    )

    # Print summary comparison table
    header = (
        f"{'Model':<22} | {'Intra':>7} | {'IntraOff':>8} | {'Inter':>7} | "
        f"{'Diag':>7} | {'OffRatio':>8} | {'SelfLoc':>7} | {'ModLike':>7} | {'Acc(q)':>6}"
    )
    print(header)
    print("-" * len(header))
    for name, entry in results.items():
        m: BlockContrastMetrics = entry["metrics"]  # type: ignore[assignment]
        print(
            f"{name:<22} | {m.intra_mean:7.4f} | {m.intra_offdiag_mean:8.4f} | {m.inter_mean:7.4f} | "
            f"{m.diagonal_mean:7.4f} | {m.offdiag_contrast_ratio:8.2f} | "
            f"{m.self_localization_ratio:7.2f} | {m.modularity_like_score:7.4f} | "
            f"{m.threshold_accuracy:6.3f}"
        )
    print()

    # Eigenvalue degeneracy diagnostics
    print("Eigenvalue Degeneracy Diagnostics:")
    for label in ("Fourier DTQW", "Grover DTQW"):
        d: DegeneracySummary = results[label]["degeneracy"]  # type: ignore[assignment]
        print(
            f"  {label:<14}: distinct={d.num_distinct}/{d.dim}, "
            f"deg_clusters={d.num_degenerate_clusters}, max_mult={d.max_multiplicity}, "
            f"mult(+1)={d.multiplicity_plus_one}, mult(-1)={d.multiplicity_minus_one}"
        )

    # Show impact of naive Eq. (15) vs exact degenerate eigenspace projection on Grover
    grover_entry = results["Grover DTQW"]
    P_grover_exact = grover_entry["P_inf"]
    P_grover_naive = infinite_time_average(
        U=grover_entry["U"],  # type: ignore[arg-type]
        space=grover_entry["space"],  # type: ignore[arg-type]
        init=args.coin_init,
        normalization=args.normalization,
        deg_tol=args.deg_tol,
        naive_nondegenerate=True,
        spectrum=grover_entry["spectrum"],  # type: ignore[arg-type]
        graph=graph,
    )
    grover_proj_diff = float(np.linalg.norm(P_grover_exact - P_grover_naive, ord="fro"))
    print(
        f"  Grover ||P_exact(projector) - P_naive(Eq.15)||_F = {grover_proj_diff:.5f} "
        "(non-zero because of degenerate +/-1 eigenspaces)"
    )
    print()

    # Degree-preserving rewiring null-model check
    rewire_base_seed = 100
    null_stats = null_model_rewiring_benchmark(
        graph=graph,
        coin="fourier",
        num_trials=args.rewire_trials,
        init=args.coin_init,
        normalization=args.normalization,
        deg_tol=args.deg_tol,
        base_seed=rewire_base_seed,
    )
    print(f"Null-Model Check (Fourier DTQW, {args.rewire_trials} degree-preserving rewirings):")
    print(
        f"  Original off-diag contrast ratio : {null_stats['orig_offdiag_contrast_ratio']:.2f} "
        f"(modularity-like: {null_stats['orig_modularity_like']:.4f})"
    )
    print(
        f"  Rewired  off-diag contrast ratio : {null_stats['null_offdiag_contrast_ratio_mean']:.2f} "
        f"+/- {null_stats['null_offdiag_contrast_ratio_std']:.2f} "
        f"(modularity-like: {null_stats['null_modularity_like_mean']:.4f} "
        f"+/- {null_stats['null_modularity_like_std']:.4f})"
    )
    print()

    # Convergence curves ||P_bar(T) - P_bar(inf)||_F vs T
    T_values = [5, 10, 20, 40, 80, 150, 300, 600, 1200, 2500, 5000, 10000]
    frob_fourier, _ = convergence_curve_quantum(
        U=results["Fourier DTQW"]["U"],  # type: ignore[arg-type]
        space=results["Fourier DTQW"]["space"],  # type: ignore[arg-type]
        P_inf=results["Fourier DTQW"]["P_inf"],  # type: ignore[arg-type]
        T_values=T_values,
        init=args.coin_init,
        normalization=args.normalization,
        deg_tol=args.deg_tol,
        spectrum=results["Fourier DTQW"]["spectrum"],  # type: ignore[arg-type]
        graph=graph,
    )
    frob_grover, _ = convergence_curve_quantum(
        U=results["Grover DTQW"]["U"],  # type: ignore[arg-type]
        space=results["Grover DTQW"]["space"],  # type: ignore[arg-type]
        P_inf=results["Grover DTQW"]["P_inf"],  # type: ignore[arg-type]
        T_values=T_values,
        init=args.coin_init,
        normalization=args.normalization,
        deg_tol=args.deg_tol,
        spectrum=results["Grover DTQW"]["spectrum"],  # type: ignore[arg-type]
        graph=graph,
    )
    frob_crw, _ = convergence_curve_classical(
        graph=graph,
        P_inf=results["Classical RW (inf)"]["P_inf"],  # type: ignore[arg-type]
        T_values=T_values,
        normalization=args.normalization,
    )

    # Save publication-style figures
    saved_paths = [
        plot_network_graph(graph, out_dir / "network_graph.png"),
        plot_transition_heatmaps(
            P_fourier=results["Fourier DTQW"]["P_inf"],  # type: ignore[arg-type]
            P_grover=results["Grover DTQW"]["P_inf"],  # type: ignore[arg-type]
            P_crw_inf=results["Classical RW (inf)"]["P_inf"],  # type: ignore[arg-type]
            P_crw_finite=results[f"Classical RW (T={args.crw_finite_T})"]["P_inf"],  # type: ignore[arg-type]
            graph=graph,
            output_path=out_dir / "transition_heatmaps.png",
            vmax=args.vmax,
            crw_finite_T=args.crw_finite_T,
        ),
        plot_fourier_raw_vs_normalized(
            P_raw=results["Fourier DTQW"]["P_raw"],  # type: ignore[arg-type]
            P_norm=results["Fourier DTQW"]["P_inf"],  # type: ignore[arg-type]
            graph=graph,
            output_path=out_dir / "fourier_raw_vs_normalized.png",
            vmax_norm=args.vmax,
        ),
        plot_eigenvalue_spectrum(
            U_fourier=results["Fourier DTQW"]["U"],  # type: ignore[arg-type]
            U_grover=results["Grover DTQW"]["U"],  # type: ignore[arg-type]
            output_path=out_dir / "eigenvalue_spectrum.png",
            deg_tol=args.deg_tol,
            spec_fourier=results["Fourier DTQW"]["spectrum"],  # type: ignore[arg-type]
            spec_grover=results["Grover DTQW"]["spectrum"],  # type: ignore[arg-type]
        ),
        plot_convergence(
            T_values=T_values,
            errors_by_model={
                "Fourier DTQW": frob_fourier,
                "Grover DTQW": frob_grover,
                "Classical RW": frob_crw,
            },
            output_path=out_dir / "convergence.png",
        ),
    ]

    # Save structured JSON & CSV provenance logs
    model_metrics_json: dict[str, object] = {}
    csv_rows: list[dict[str, object]] = []
    for name, entry in results.items():
        m = entry["metrics"]
        m_dict = asdict(m)
        model_metrics_json[name] = m_dict
        csv_rows.append({"model": name, **m_dict})

    degeneracy_json: dict[str, object] = {}
    for label in ("Fourier DTQW", "Grover DTQW"):
        degeneracy_json[label] = asdict(results[label]["degeneracy"])  # type: ignore[arg-type]

    summary_payload = {
        "provenance": provenance_metadata(
            "run_repro.py",
            seeds={"port_ordering_seed": args.seed, "rewire_base_seed": rewire_base_seed},
            extra={
                "port_ordering": args.port_ordering,
                "coin_init": args.coin_init,
                "normalization": args.normalization,
                "crw_finite_T": args.crw_finite_T,
                "crw_include_t0": False,
                "rewire_trials": args.rewire_trials,
                "deg_tol": args.deg_tol,
            },
        ),
        "graph": {
            "num_nodes": graph.num_nodes,
            "num_edges": graph.num_edges,
            "num_directed_edges": graph.num_directed_edges,
            "is_connected": graph.is_connected(),
            "q_threshold": 1.0 / graph.num_directed_edges,
        },
        "models": model_metrics_json,
        "degeneracy": degeneracy_json,
        "grover_proj_vs_naive_frob_diff": grover_proj_diff,
        "null_model_rewiring": null_stats,
        "convergence": {
            "T_values": list(T_values),
            "Fourier DTQW": [float(x) for x in frob_fourier],
            "Grover DTQW": [float(x) for x in frob_grover],
            "Classical RW": [float(x) for x in frob_crw],
        },
    }
    json_path = out_dir / "repro_mukai21_summary.json"
    csv_path = out_dir / "repro_mukai21_summary.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(summary_payload), fh, indent=2)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    print("Saved artifacts:")
    for p in (json_path, csv_path, *saved_paths):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

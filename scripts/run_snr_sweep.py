#!/usr/bin/env python3
"""Run the Synthetic Multi-Factor SNR Phase-Transition Benchmark.

Sweeps observation ratio T_obs / N in {1.5, 2.5, 4.0, 6.0, 10.0, 20.0} (5 seeds/point)
for N=48 assets across 4 sectors (beta_m=0.6, beta_s=0.5, sigma_eps=1.0) using the
Stage 1 (market-removed + Marchenko-Pastur RMT + gamma=2) pipeline.

Compares:
  - Fourier DTQW (weight_desc)
  - Weighted Grover (Szegedy, theta=pi)
  - Weighted Phase-Grover (theta=pi/2)
  - Classical RW (T=15)
  - Direct Spectral Clustering on W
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

from _experiment_utils import json_sanitize, provenance_metadata, summarize_samples
from dtqw.finance import build_stage1_denoised_graph, generate_factor_returns
from dtqw.metrics import evaluate_community_kernel
from dtqw.operators import build_evolution_operator
from dtqw.plots import plot_snr_phase_transition
from dtqw.szegedy import szegedy_infinite_time_average
from dtqw.walk import (
    classical_rw_finite_average,
    infinite_time_average,
    spectral_decomposition_unitary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthetic multi-factor SNR phase-transition benchmark for DTQWs."
    )
    parser.add_argument("--num-assets", type=int, default=48)
    parser.add_argument("--num-sectors", type=int, default=4)
    parser.add_argument("--beta-m", type=float, default=0.6)
    parser.add_argument("--beta-s", type=float, default=0.5)
    parser.add_argument("--sigma-eps", type=float, default=1.0)
    parser.add_argument("--num-seeds", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--phase-theta", type=float, default=0.5 * np.pi)
    parser.add_argument("--crw-T", type=int, default=15)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "snr_phase_transition.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    obs_ratios = [1.5, 2.5, 4.0, 6.0, 10.0, 20.0]

    phase_lbl = f"Phase-Grover (theta={args.phase_theta / np.pi:.2f}pi)"
    model_names = [
        "Fourier DTQW (weight_desc)",
        "Weighted Grover (theta=pi)",
        phase_lbl,
        f"Classical RW (T={args.crw_T})",
        "Direct Spectral on W",
    ]

    ari_records: dict[str, np.ndarray] = {
        m: np.zeros((len(obs_ratios), args.num_seeds), dtype=float) for m in model_names
    }
    contr_records: dict[str, np.ndarray] = {
        m: np.zeros((len(obs_ratios), args.num_seeds), dtype=float) for m in model_names
    }

    print("=" * 94)
    print(
        f"Synthetic SNR Phase-Transition Sweep (N={args.num_assets}, C={args.num_sectors}, "
        f"beta_m={args.beta_m}, beta_s={args.beta_s}, seeds={args.num_seeds})"
    )
    print("=" * 94)

    for r_idx, obs_ratio in enumerate(obs_ratios):
        for s_idx in range(args.num_seeds):
            seed = 100 * r_idx + s_idx
            returns, communities, sector_names, asset_names = generate_factor_returns(
                num_assets=args.num_assets,
                num_sectors=args.num_sectors,
                obs_ratio=obs_ratio,
                beta_m=args.beta_m,
                beta_s=args.beta_s,
                sigma_eps=args.sigma_eps,
                seed=seed,
            )
            graph, _ = build_stage1_denoised_graph(
                returns=returns,
                communities=communities,
                top_k=args.top_k,
                gamma=args.gamma,
                market_removal="residualize",
                port_ordering="weight_desc",
                node_names=asset_names,
                community_names=sector_names,
            )

            # 1. Fourier DTQW (weight_desc)
            U_f, _, _, sp_f = build_evolution_operator(graph, coin="fourier")
            spec_f = spectral_decomposition_unitary(U_f)
            P_f = infinite_time_average(U_f, sp_f, spectrum=spec_f, graph=graph)
            row_f = evaluate_community_kernel("Fourier", P_f, graph, runtime_sec=0.0, seed=42)
            ari_records[model_names[0]][r_idx, s_idx] = row_f.ari_spectral
            contr_records[model_names[0]][r_idx, s_idx] = row_f.offdiag_contrast_ratio

            # 2. Weighted Grover (theta=pi) via exact O(N^3) Szegedy solver
            P_g = szegedy_infinite_time_average(
                graph, init="incoherent_ports", normalization="target_degree"
            )
            row_g = evaluate_community_kernel("Grover", P_g, graph, runtime_sec=0.0, seed=42)
            ari_records[model_names[1]][r_idx, s_idx] = row_g.ari_spectral
            contr_records[model_names[1]][r_idx, s_idx] = row_g.offdiag_contrast_ratio

            # 3. Weighted Phase-Grover
            U_p, _, _, sp_p = build_evolution_operator(
                graph, coin="weighted_phase_grover", phase_theta=args.phase_theta
            )
            spec_p = spectral_decomposition_unitary(U_p)
            P_p = infinite_time_average(U_p, sp_p, spectrum=spec_p, graph=graph)
            row_p = evaluate_community_kernel("PhaseGrover", P_p, graph, runtime_sec=0.0, seed=42)
            ari_records[model_names[2]][r_idx, s_idx] = row_p.ari_spectral
            contr_records[model_names[2]][r_idx, s_idx] = row_p.offdiag_contrast_ratio

            # 4. Classical RW (T=15, include_t0=False)
            P_c = classical_rw_finite_average(
                graph, T=args.crw_T, include_t0=False, use_edge_weights=True
            )
            row_c = evaluate_community_kernel(
                "CRW", P_c, graph, runtime_sec=0.0, seed=42, column_scale="strength"
            )
            ari_records[model_names[3]][r_idx, s_idx] = row_c.ari_spectral
            contr_records[model_names[3]][r_idx, s_idx] = row_c.offdiag_contrast_ratio

            # 5. Direct Spectral on W
            W = graph.weights.copy()
            np.fill_diagonal(W, 0.0)
            row_w = evaluate_community_kernel(
                "DirectW", W, graph, runtime_sec=0.0, seed=42, normalization="none", column_scale="none"
            )
            ari_records[model_names[4]][r_idx, s_idx] = row_w.ari_spectral
            contr_records[model_names[4]][r_idx, s_idx] = row_w.offdiag_contrast_ratio

    # Print concise Markdown table of mean ARI (+/- std)
    header = "| T_obs/N | " + " | ".join(model_names) + " |"
    sep = "| :---: | " + " | ".join([":---:"] * len(model_names)) + " |"
    print(f"\n### Mean Spectral ARI (+/- std) across {args.num_seeds} seeds")
    print(header)
    print(sep)
    for r_idx, obs_ratio in enumerate(obs_ratios):
        cells = [
            f"{np.mean(ari_records[m][r_idx]):.3f} +/- {np.std(ari_records[m][r_idx]):.3f}"
            for m in model_names
        ]
        print(f"| {obs_ratio:g} | " + " | ".join(cells) + " |")

    print(f"\n### Mean Off-Diagonal Block Contrast (+/- std) across {args.num_seeds} seeds")
    print(header)
    print(sep)
    for r_idx, obs_ratio in enumerate(obs_ratios):
        cells = [
            f"{np.mean(contr_records[m][r_idx]):.2f} +/- {np.std(contr_records[m][r_idx]):.2f}"
            for m in model_names
        ]
        print(f"| {obs_ratio:g} | " + " | ".join(cells) + " |")

    ari_stats = {
        m: (np.mean(ari_records[m], axis=1), np.std(ari_records[m], axis=1)) for m in model_names
    }
    contr_stats = {
        m: (np.mean(contr_records[m], axis=1), np.std(contr_records[m], axis=1)) for m in model_names
    }

    # Save structured JSON & CSV provenance
    out_dir = args.output.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_rows: list[dict[str, object]] = []
    models_json: dict[str, list[dict[str, object]]] = {}
    for m in model_names:
        m_list: list[dict[str, object]] = []
        for r_idx, obs_ratio in enumerate(obs_ratios):
            ari_s = summarize_samples(ari_records[m][r_idx])
            contr_s = summarize_samples(contr_records[m][r_idx])
            entry = {
                "model": m,
                "obs_ratio": float(obs_ratio),
                "ari_mean": ari_s["mean"],
                "ari_std": ari_s["std"],
                "ari_ci95_low": ari_s["ci95_low"],
                "ari_ci95_high": ari_s["ci95_high"],
                "contrast_mean": contr_s["mean"],
                "contrast_std": contr_s["std"],
                "contrast_ci95_low": contr_s["ci95_low"],
                "contrast_ci95_high": contr_s["ci95_high"],
            }
            m_list.append(entry)
            csv_rows.append(entry)
        models_json[m] = m_list

    payload = {
        "provenance": provenance_metadata(
            "run_snr_sweep.py",
            seeds={
                "seed_formula": "100 * r_idx + s_idx",
                "num_seeds_per_ratio": args.num_seeds,
                "cluster_seed": 42,
            },
            extra={
                "num_assets": args.num_assets,
                "num_sectors": args.num_sectors,
                "beta_m": args.beta_m,
                "beta_s": args.beta_s,
                "sigma_eps": args.sigma_eps,
                "top_k": args.top_k,
                "gamma": args.gamma,
                "phase_theta": float(args.phase_theta),
                "crw_T": args.crw_T,
                "crw_include_t0": False,
                "obs_ratios": obs_ratios,
            },
        ),
        "obs_ratios": obs_ratios,
        "models": models_json,
    }
    json_path = out_dir / "snr_phase_transition.json"
    csv_path = out_dir / "snr_phase_transition.csv"
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_sanitize(payload), fh, indent=2)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)

    saved = plot_snr_phase_transition(
        obs_ratios=obs_ratios,
        ari_stats=ari_stats,
        contrast_stats=contr_stats,
        output_path=args.output,
    )
    print("\nSaved artifacts:")
    for p in (json_path, csv_path, saved):
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Automated cross-check of all headline numbers cited in project documents
against the saved JSON artifacts in ``outputs/``.

Verifies EVERY occurrence (``re.finditer``) of each pattern across all 6
maintained documents (``thesis_expose.tex``, ``Nofil_Habib_CV_Research.tex``,
``README.md``, ``NOTES.md``, ``VERIFICATION_REPORT.md``, ``outreach_email.md``)
against 9 saved JSON artifacts, and scans for stale/debunked claims.

Exits with code 0 iff every verified number matches the saved JSON within its
stated rounding precision and no debunked/stale claims appear in any document.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class NumberCheck:
    doc: str
    label: str
    pattern: str
    expected: float
    tol: float
    group: int = 1
    transform: Callable[[str], float] | None = None
    min_matches: int = 1


def _parse_float(s: str) -> float:
    return float(s.replace("{,}", "").replace(",", "").strip())


def _parse_sci(m_str: str) -> float:
    cleaned = m_str.replace(r"\times", "e").replace("×", "e")
    cleaned = re.sub(r"e\s*10\^\{?(-?\d+)\}?", r"e\1", cleaned)
    return float(cleaned.replace(" ", ""))


def load_jsons() -> dict[str, dict]:
    paths = {
        "mukai": ROOT / "outputs" / "repro_mukai21_summary.json",
        "ports": ROOT / "outputs" / "port_ordering_sensitivity.json",
        "finance": ROOT / "outputs" / "finance_stress_test_summary.json",
        "selfloop": ROOT / "outputs" / "self_loop_alpha_sweep.json",
        "snr": ROOT / "outputs" / "snr_phase_transition.json",
        "multiscale": ROOT / "outputs" / "multiscale_benchmark_summary.json",
        "ablation": ROOT / "outputs" / "bright_dark_ablation.json",
        "sec13f": ROOT / "outputs" / "sec13f_benchmark_summary.json",
        "verify": ROOT / "outputs" / "pre_expose_verification" / "verification_summary.json",
    }
    data: dict[str, dict] = {}
    for key, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Required JSON artifact missing: {p}")
        with p.open("r", encoding="utf-8") as fh:
            data[key] = json.load(fh)
    return data


def _find_stage_row(rows: list[dict], model_substr: str) -> dict:
    for r in rows:
        if model_substr in r["model"]:
            return r
    raise KeyError(f"Model {model_substr!r} not found in stage rows")


def build_checks(J: dict[str, dict]) -> list[NumberCheck]:
    # --- Extract ground-truth values strictly from saved JSONs ---
    # 1. Scaling & Schur cross-check (isolated subprocesses)
    sc_rows = {r["N"]: r for r in J["verify"]["scaling_benchmark"]}
    n1000_M = sc_rows[1000]["M"]
    n1000_D = sc_rows[1000]["D"]
    n1000_time = sc_rows[1000]["nxn_time_median_sec"]
    n1000_iqr = sc_rows[1000]["nxn_time_iqr_sec"]
    n1000_traced_mb = sc_rows[1000]["nxn_peak_mb"]
    n1000_rss_mb = sc_rows[1000]["process_rss_peak_mb"]
    n1000_rss_gb = n1000_rss_mb / 1024.0
    n1000_dense_gb = sc_rows[1000]["schur_dense_est_gb"]
    n60_frob_err = sc_rows[60]["frob_err_vs_schur"]

    # 2. Mukai-21 & Non-Planar Port Ordering
    m21 = J["ports"]["mukai_21_planar"]
    m21_ccw_contr = m21["deterministic"]["geometric"]["offdiag_contrast_ratio"]
    m21_rand_contr = m21["random_summary"]["offdiag_contrast_ratio"]["mean"]
    m21_rand_std = m21["random_summary"]["offdiag_contrast_ratio"]["std"]
    m21_disp_pct = m21["random_summary"]["mean_relative_matrix_dispersion"] * 100.0
    m21_grover_contr = m21["grover_invariant"]["offdiag_contrast_ratio"]
    m21_grover_acc = m21["grover_invariant"]["threshold_accuracy"]
    m21_rand_acc = m21["random_summary"]["threshold_accuracy"]["mean"]
    m21_rewire_orig = J["mukai"]["null_model_rewiring"]["orig_offdiag_contrast_ratio"]
    m21_rewire_null = J["mukai"]["null_model_rewiring"]["null_offdiag_contrast_ratio_mean"]

    np_ms = J["ports"]["multiscale_5_15_40_nonplanar"]
    np_ms_f_ari = np_ms["random_summary"]["ari"]["mean"]
    np_ms_f_std = np_ms["random_summary"]["ari"]["std"]
    np_ms_g_ari = np_ms["grover_invariant"]["ari"]
    np_ms_g_diff = np_ms["grover_invariant"]["max_diff_across_all_seeds"]

    np_eq = J["ports"]["equity_stage1_nonplanar"]
    np_eq_f_ari = np_eq["random_summary"]["ari"]["mean"]
    np_eq_f_std = np_eq["random_summary"]["ari"]["std"]
    np_eq_g_ari = np_eq["weighted_grover_invariant"]["ari"]
    np_eq_g_diff = np_eq["weighted_grover_invariant"]["grover_max_diff_across_seeds"]

    # 3. Multiscale [5, 15, 40] (100 seeds) & Over-Coupling (100 seeds)
    mw_regime = J["ablation"]["regimes"]["multiscale_weighted"]
    mw = mw_regime["models"]
    mw_full_ari = mw["Full Bright+Dark (incoherent_ports)"]["ari"]["mean"]
    mw_full_wf1 = mw["Full Bright+Dark (incoherent_ports)"]["worst_f1"]["mean"]
    mw_wmix_ari = mw["Full Bright+Dark (weighted_mixed)"]["ari"]["mean"]
    mw_wmix_wf1 = mw["Full Bright+Dark (weighted_mixed)"]["worst_f1"]["mean"]
    mw_bo_ari = mw["Bright-Only (|w_i> pure)"]["ari"]["mean"]
    mw_bo_wf1 = mw["Bright-Only (|w_i> pure)"]["worst_f1"]["mean"]
    mw_bc_ari = mw["Bright Component (incoherent_ports)"]["ari"]["mean"]
    mw_bc_wf1 = mw["Bright Component (incoherent_ports)"]["worst_f1"]["mean"]
    mw_sq_ari = mw["Squared-Eigenvector Bright (sum u^2 u^2)"]["ari"]["mean"]
    mw_sq_wf1 = mw["Squared-Eigenvector Bright (sum u^2 u^2)"]["worst_f1"]["mean"]
    mw_rs_ari = mw["Reg. Spectral (tau=mean_s)"]["ari"]["mean"]
    mw_rs_wf1 = mw["Reg. Spectral (tau=mean_s)"]["worst_f1"]["mean"]
    mw_reff_ari = mw["Dense 1/R_eff Kernel"]["ari"]["mean"]
    mw_reff_wf1 = mw["Dense 1/R_eff Kernel"]["worst_f1"]["mean"]
    mw_dw_ari = mw["Direct on W"]["ari"]["mean"]
    mw_dw_wf1 = mw["Direct on W"]["worst_f1"]["mean"]

    lazy100 = mw_regime["lazy_rw_73_configs"]
    lazy100_distinct = lazy100["grid_meta"]["num_distinct"]
    lazy100_ari = lazy100["best_by_worst_f1"]["ari"]["mean"]
    lazy100_wf1 = lazy100["best_by_worst_f1"]["worst_f1"]["mean"]

    ms_w = J["multiscale"]["weighted"]
    ms_crw_t1_ari = ms_w["oracle_crw"]["best_worst_f1"]["ari_spectral"]["mean"]
    ms_crw_t1_wf1 = ms_w["oracle_crw"]["best_worst_f1"]["worst_f1"]["mean"]
    ms_crw_t100_ari = ms_w["crw_by_T"]["100"]["ari_spectral"]["mean"]
    ms_fourier_ari = ms_w["baselines"]["Fourier (weight_desc)"]["ari_spectral"]["mean"]
    ms_fourier_wf1 = ms_w["baselines"]["Fourier (weight_desc)"]["worst_f1"]["mean"]

    lazy_ms = J["verify"]["lazy_rw_baseline_summary"]["multiscale_5_15_40"]
    lazy_distinct = J["verify"]["lazy_rw_baseline_summary"]["grid_deduplication"]["num_distinct"]
    lazy_crw_ari = lazy_ms["best_crw_any_gamma_T_by_worst_f1"]["ari"]
    lazy_crw_wf1 = lazy_ms["best_crw_any_gamma_T_by_worst_f1"]["worst_f1"]
    lazy_g_ari = lazy_ms["weighted_grover"]["ari"]
    lazy_g_wf1 = lazy_ms["weighted_grover"]["worst_f1"]

    c2 = J["ablation"]["regimes"]["coupling_2"]
    c3 = J["ablation"]["regimes"]["coupling_3"]
    c2_cut = c2["coupling_diagnostics"]["total_cut_weight_ratio"]["mean"]
    c3_cut = c3["coupling_diagnostics"]["total_cut_weight_ratio"]["mean"]
    c2_full_ari = c2["models"]["Full Bright+Dark (incoherent_ports)"]["ari"]["mean"]
    c3_full_ari = c3["models"]["Full Bright+Dark (incoherent_ports)"]["ari"]["mean"]
    c2_full_wf1 = c2["models"]["Full Bright+Dark (incoherent_ports)"]["worst_f1"]["mean"]
    c3_full_wf1 = c3["models"]["Full Bright+Dark (incoherent_ports)"]["worst_f1"]["mean"]
    c2_bo_ari = c2["models"]["Bright-Only (|w_i> pure)"]["ari"]["mean"]
    c3_bo_ari = c3["models"]["Bright-Only (|w_i> pure)"]["ari"]["mean"]
    c2_bo_wf1 = c2["models"]["Bright-Only (|w_i> pure)"]["worst_f1"]["mean"]
    c3_bo_wf1 = c3["models"]["Bright-Only (|w_i> pure)"]["worst_f1"]["mean"]
    c2_bc_ari = c2["models"]["Bright Component (incoherent_ports)"]["ari"]["mean"]
    c3_bc_ari = c3["models"]["Bright Component (incoherent_ports)"]["ari"]["mean"]
    c2_bc_wf1 = c2["models"]["Bright Component (incoherent_ports)"]["worst_f1"]["mean"]
    c3_bc_wf1 = c3["models"]["Bright Component (incoherent_ports)"]["worst_f1"]["mean"]
    c2_rs_ari = c2["models"]["Reg. Spectral (tau=mean_s)"]["ari"]["mean"]
    c3_rs_ari = c3["models"]["Reg. Spectral (tau=mean_s)"]["ari"]["mean"]
    c2_rs_wf1 = c2["models"]["Reg. Spectral (tau=mean_s)"]["worst_f1"]["mean"]
    c3_rs_wf1 = c3["models"]["Reg. Spectral (tau=mean_s)"]["worst_f1"]["mean"]
    c2_rs2_wf1 = c2["models"]["Reg. Spectral (tau=2*mean_s)"]["worst_f1"]["mean"]
    c3_rs2_wf1 = c3["models"]["Reg. Spectral (tau=2*mean_s)"]["worst_f1"]["mean"]
    c2_reff_ari = c2["models"]["Dense 1/R_eff Kernel"]["ari"]["mean"]
    c3_reff_ari = c3["models"]["Dense 1/R_eff Kernel"]["ari"]["mean"]
    c2_reff_wf1 = c2["models"]["Dense 1/R_eff Kernel"]["worst_f1"]["mean"]
    c3_reff_wf1 = c3["models"]["Dense 1/R_eff Kernel"]["worst_f1"]["mean"]
    c2_dw_wf1 = c2["models"]["Direct on W"]["worst_f1"]["mean"]
    c3_dw_wf1 = c3["models"]["Direct on W"]["worst_f1"]["mean"]
    c2_p_bo = c2["paired_wilcoxon"]["Full_incoh_vs_Bright_Only"]["ari"]["p_value"]
    c3_p_bo = c3["paired_wilcoxon"]["Full_incoh_vs_Bright_Only"]["ari"]["p_value"]
    c2_diff_bc = c2["paired_wilcoxon"]["Full_incoh_vs_Bright_Component"]["ari"]["mean_diff"]
    c3_diff_bc = c3["paired_wilcoxon"]["Full_incoh_vs_Bright_Component"]["ari"]["mean_diff"]

    # 4. US Equities Stage 0, Stage 1 & Stage 2 + Block Bootstrap (500 iters) + Self-Loop + SNR
    st0 = J["finance"]["stages"]["stage0_raw"]
    eq_s0_rs_ari = _find_stage_row(st0, "Reg. Spectral (tau=mean_s)")["ari_spectral"]
    eq_s0_rs_nmi = _find_stage_row(st0, "Reg. Spectral (tau=mean_s)")["nmi_spectral"]
    eq_s0_sq_ari = _find_stage_row(st0, "Squared-Evec")["ari_spectral"]
    eq_s0_sq_nmi = _find_stage_row(st0, "Squared-Evec")["nmi_spectral"]

    st1 = J["finance"]["stages"]["stage1_denoised"]
    eq_g_ari = _find_stage_row(st1, "Weighted Grover")["ari_spectral"]
    eq_g_contr = _find_stage_row(st1, "Weighted Grover")["offdiag_contrast_ratio"]
    eq_f_contr = _find_stage_row(st1, "Fourier DTQW (weight_desc)")["offdiag_contrast_ratio"]
    eq_dw_ari = _find_stage_row(st1, "Direct Baseline")["ari_spectral"]
    eq_sq_ari = _find_stage_row(st1, "Squared-Evec")["ari_spectral"]

    boot_blk = J["finance"]["stage1_block_bootstrap"]
    boot_iters = boot_blk["n_iters"]
    boot = boot_blk["models"]
    boot_diff = boot_blk["paired_bootstrap_diff"]
    boot_g_ari = boot["Weighted Grover"]["ari"]["mean"]
    boot_g_lo = boot["Weighted Grover"]["ari"]["ci95_low"]
    boot_g_hi = boot["Weighted Grover"]["ari"]["ci95_high"]
    boot_g_wf1 = boot["Weighted Grover"]["worst_f1"]["mean"]
    boot_bo_ari = boot["Bright-Only (|w_i>)"]["ari"]["mean"]
    boot_bo_lo = boot["Bright-Only (|w_i>)"]["ari"]["ci95_low"]
    boot_bo_hi = boot["Bright-Only (|w_i>)"]["ari"]["ci95_high"]
    boot_bo_wf1 = boot["Bright-Only (|w_i>)"]["worst_f1"]["mean"]
    boot_rs_ari = boot["Reg. Spectral (tau=mean_s)"]["ari"]["mean"]
    boot_rs_lo = boot["Reg. Spectral (tau=mean_s)"]["ari"]["ci95_low"]
    boot_rs_hi = boot["Reg. Spectral (tau=mean_s)"]["ari"]["ci95_high"]
    boot_rs_wf1 = boot["Reg. Spectral (tau=mean_s)"]["worst_f1"]["mean"]
    boot_crw_ari = boot["Classical RW (T=15)"]["ari"]["mean"]
    boot_crw_wf1 = boot["Classical RW (T=15)"]["worst_f1"]["mean"]
    boot_dw_ari = boot["Direct on W"]["ari"]["mean"]
    boot_dw_wf1 = boot["Direct on W"]["worst_f1"]["mean"]
    boot_diff_bo = boot_diff["Weighted_Grover_vs_Bright-Only (|w_i>)"]["ari"]["mean_diff"]
    boot_diff_bo_lo = boot_diff["Weighted_Grover_vs_Bright-Only (|w_i>)"]["ari"]["ci95_low"]
    boot_diff_bo_hi = boot_diff["Weighted_Grover_vs_Bright-Only (|w_i>)"]["ari"]["ci95_high"]
    boot_diff_rs = boot_diff["Weighted_Grover_vs_Reg. Spectral (tau=mean_s)"]["ari"]["mean_diff"]
    boot_diff_rs_lo = boot_diff["Weighted_Grover_vs_Reg. Spectral (tau=mean_s)"]["ari"]["ci95_low"]
    boot_diff_rs_hi = boot_diff["Weighted_Grover_vs_Reg. Spectral (tau=mean_s)"]["ari"]["ci95_high"]

    topk = J["finance"]["stage1_topk_sensitivity"]
    topk8_bo_ari = topk["8"]["Bright-Only (|w_i>)"]["ari"]

    st2 = J["finance"]["stages"]["stage2_partial_clip_zero"]
    eq_s2_g_ari = _find_stage_row(st2, "Weighted Grover")["ari_spectral"]
    eq_s2_dw_ari = _find_stage_row(st2, "Direct Baseline")["ari_spectral"]

    # Self-loop & Louvain resolution diagnostic (from self_loop_alpha_sweep.json)
    sl_s1_wg = J["selfloop"]["stages"]["stage1"]["Weighted Grover"]
    sl_louv_base = sl_s1_wg[0]["ari_louvain"]
    sl_res115 = next(
        r for r in J["selfloop"]["stage1_louvain_resolution_diagnostic"]
        if abs(r["resolution"] - 1.15) < 1e-9
    )
    sl_res115_ari = sl_res115["ari_louvain"]

    # SNR phase transition (from snr_phase_transition.json)
    snr_wg = {r["obs_ratio"]: r["ari_mean"] for r in J["snr"]["models"]["Weighted Grover (theta=pi)"]}
    snr_r15 = snr_wg[1.5]
    snr_r25 = snr_wg[2.5]
    snr_r40 = snr_wg[4.0]

    # 5. Cleaned SEC 13F
    s13_diag = J["sec13f"]["stock_diagnostics_biotech"]
    s13_filers = s13_diag["num_managers"]
    s13_stocks = s13_diag["selected_stocks"]
    s13_rows_in = s13_diag["equity_cleaning"]["rows_in"]
    s13_rows_out = s13_diag["equity_cleaning"]["rows_out"]
    s13_debt_rows = s13_diag["equity_cleaning"]["debt_cusip_rows_dropped"]
    s13_etf_rows = s13_diag["equity_cleaning"]["etf_rows_dropped"]
    s13_dual_merged = s13_diag["equity_cleaning"]["dual_class_groups_merged"]
    s13_uniq_eq = s13_diag["equity_cleaning"]["unique_equities_out"]
    s13_pass_raw = s13_diag["passive_energy_share_raw"]
    s13_pass_idf = s13_diag["passive_energy_share_manager_idf"]
    s13_null = J["sec13f"]["permutation_null_test"]
    s13_perm_p = s13_null["stock_biotech_gics_null_test"]["p_value"]
    s13_null_bio_mean = s13_null["stock_biotech_gics_null_test"]["null_ari_mean"]

    s13_bio = J["sec13f"]["stock_stage1_biotech"]["baselines"]
    s13_bio_g_ari = s13_bio["Weighted Grover (a=0)"]["ari_spectral"]
    s13_bio_g_f1 = s13_bio["Weighted Grover (a=0)"]["f1_1"]
    s13_bio_dark_ari = J["ablation"]["regimes"]["sec13f_stage1_biotech"]["models"][
        "Dark-Only (+1 & -1, incoherent)"
    ]["ari"]["mean"]

    s13_g4 = J["sec13f"]["stock_stage1_gics4"]["baselines"]
    s13_g4_g_ari = s13_g4["Weighted Grover (a=0)"]["ari_spectral"]
    s13_g4_rs_ari = s13_g4["Reg. Spectral (tau=mean_s)"]["ari_spectral"]

    s13_mgr = J["sec13f"]["manager_manager"]["baselines"]
    s13_mgr_g_ari = s13_mgr["Weighted Grover (a=0)"]["ari_spectral"]
    s13_mgr_rs_ari = s13_mgr["Reg. Spectral (tau=mean_s)"]["ari_spectral"]

    T3 = 0.00051  # 3-decimal rounding
    T2 = 0.0051   # 2-decimal rounding
    T1 = 0.051    # 1-decimal rounding

    checks: list[NumberCheck] = []

    # ================== A. docs/thesis_expose.tex ==================
    # Patterns with min_matches > 1 enforce that EVERY repeated occurrence
    # across Abstract, Body, Captions, Table 1, and Scope matches the JSON!
    ex = "docs/thesis_expose.tex"
    checks.extend([
        # Solver & scaling (verified at EVERY occurrence across Abstract, Body, Scope)
        NumberCheck(ex, "Test count (101)", r"\$(101)\$\s+(?:offline\s+)?unit tests", 101.0, 0.0, min_matches=3),
        NumberCheck(ex, "N=1000 D=121,008", r"N=1000\$?(?:,\s*|\s*\(\$M=60\{,\}504,\s*)D=([0-9{,}]+)", float(n1000_D), 0.0, min_matches=3),
        NumberCheck(ex, "N=1000 median time (s)", r"median(?:\s+runtime\s+\(\$5\$\s+isolated\s+trials\)\s+is)?\s+\$([0-9.]+)\\,\\text\{s\}\$", n1000_time, T2, min_matches=3),
        NumberCheck(ex, "N=1000 IQR (s)", r"IQR\s+\$([0-9.]+)\\,\\text\{s\}\$", n1000_iqr, T3),
        NumberCheck(ex, "N=1000 traced RAM (MB)", r"\$([0-9.]+)\\,\\text\{MB\}\$\s+traced", n1000_traced_mb, 0.51, min_matches=3),
        NumberCheck(ex, "N=1000 RSS (MB)", r"/\s*\$([0-9.]+)\\,\\text\{MB\}\$\s*\(", n1000_rss_mb, 0.51),
        NumberCheck(ex, "N=1000 RSS (GB)", r"\$([0-9.]+)\\,\\text\{GB\}\$\)?\s+isolated RSS", n1000_rss_gb, T2, min_matches=3),
        NumberCheck(ex, "N=1000 dense est (GB)", r"vs\.\\\s*\$([0-9.]+)\\,\\text\{GB\}\$\s+dense", n1000_dense_gb, T1, min_matches=2),
        NumberCheck(ex, "N=60 Schur Frob err", r"Frobenius err\s+\$([0-9.]+\\times 10\^\{-?\d+\})\$", n60_frob_err, 5e-18, transform=_parse_sci),
        # Mukai-21 & Port Ordering (Abstract/Caption/Body/Table 1)
        NumberCheck(ex, "Mukai21 CCW contrast", r"(?:canonical CCW(?:\s+contrast\s+is)?|Fourier CCW)\s+\$?([0-9.]+)\$?", m21_ccw_contr, T2, min_matches=3),
        NumberCheck(ex, "Mukai21 random contrast mean", r"(?:random|rand)\s+\$([0-9.]+)\\pm", m21_rand_contr, T2, min_matches=2),
        NumberCheck(ex, "Mukai21 random contrast std", r"(?:random|rand)\s+\$[0-9.]+\\pm\s*([0-9.]+)\$", m21_rand_std, T2, min_matches=2),
        NumberCheck(ex, "Mukai21 dispersion (%)", r"\$([0-9.]+)\\%\$\s+dispersion", m21_disp_pct, T1),
        NumberCheck(ex, "Mukai21 Grover contrast", r"(?:permutation-invariant \(|Grover |inv\.\\ contr\.\\ )\$(3\.89)\$", m21_grover_contr, T2, min_matches=3),
        NumberCheck(ex, "Mukai21 Grover Acc", r"Acc\s+\$([0-9.]+)\$\)", m21_grover_acc, T3),
        NumberCheck(ex, "Mukai21 random Acc", r"q=1/D\$\s+Acc\s+\$([0-9.]+)\\pm", m21_rand_acc, T3, min_matches=1),
        NumberCheck(ex, "Mukai21 rewired orig contrast", r"Fourier contrast\s+\$([0-9.]+)\\to", m21_rewire_orig, T2),
        NumberCheck(ex, "Mukai21 rewired null contrast", r"Fourier contrast\s+\$[0-9.]+\\to\s*([0-9.]+)\$", m21_rewire_null, T2),
        NumberCheck(ex, "Non-planar [5,15,40] Fourier ARI", r"ARI\s+\$([0-9.]+)\\pm\s*0\.110\$", np_ms_f_ari, T3),
        NumberCheck(ex, "Non-planar [5,15,40] Fourier std", r"0\.334\\pm\s*([0-9.]+)\$", np_ms_f_std, T3, min_matches=2),
        NumberCheck(ex, "Non-planar [5,15,40] Grover ARI", r"0\.334\\pm\s*0\.110\$\s+vs\.\\\s*Grover\s+\$([0-9.]+)\$", np_ms_g_ari, T3, min_matches=2),
        NumberCheck(ex, "Non-planar Equities Fourier ARI", r"US Equities\s+\(\$25\$ port perms\)\s+(?:gives\s+)?\$([0-9.]+)\\pm", np_eq_f_ari, T3, min_matches=2),
        NumberCheck(ex, "Non-planar Equities Fourier std", r"US Equities\s+\(\$25\$ port perms\)\s+(?:gives\s+)?\$[0-9.]+\\pm\s*([0-9.]+)\$", np_eq_f_std, T3, min_matches=2),
        NumberCheck(ex, "Non-planar Equities Grover ARI", r"0\.913\\pm\s*0\.043\$\s+vs\.\\\s*\$([0-9.]+)\$", np_eq_g_ari, T3, min_matches=2),
        NumberCheck(ex, "Non-planar Equities Grover max diff", r"Grover (?:invariance \$\\le\s*|max diff \$)([0-9.]+\\times 10\^\{-?\d+\})\$", np_eq_g_diff, 5e-15, transform=_parse_sci, min_matches=2),
        # Moderate [5,15,40] (100 seeds) — verified across Abstract, Body, Fig 2, Table 1
        NumberCheck(ex, "MS100 Full ARI", r"(?:match Full \(|Mod\.:\s+Full\s+)\$([0-9.]+)/[0-9.]+\$", mw_full_ari, T3, min_matches=2),
        NumberCheck(ex, "MS100 Full WF1", r"(?:match Full \(|Mod\.:\s+Full\s+)\$[0-9.]+/([0-9.]+)\$", mw_full_wf1, T3, min_matches=2),
        NumberCheck(ex, "MS100 w_mixed ARI", r"\\rho_i\^\{\(w\)\}\$\s+\$([0-9.]+)/[0-9.]+\$", mw_wmix_ari, T3, min_matches=2),
        NumberCheck(ex, "MS100 w_mixed WF1", r"\\rho_i\^\{\(w\)\}\$\s+\$[0-9.]+/([0-9.]+)\$", mw_wmix_wf1, T3, min_matches=2),
        NumberCheck(ex, "MS100 Bright-Only ARI", r"Bright(?:-only)?\s+\(?(\$0\.989/[0-9.]+\$)", mw_bo_ari, T3, transform=lambda s: _parse_float(s.strip("$").split("/")[0]), min_matches=3),
        NumberCheck(ex, "MS100 Bright-Only WF1", r"Bright(?:-only)?\s+\(?(\$0\.989/([0-9.]+)\$)", mw_bo_wf1, T3, group=2, min_matches=3),
        NumberCheck(ex, "MS100 Bright-Comp ARI", r"Bright(?:\s+Component|-Comp)\s+\(?\$?(0\.990)/[0-9.]+\$", mw_bc_ari, T3, min_matches=2),
        NumberCheck(ex, "MS100 Bright-Comp WF1", r"Bright(?:\s+Component|-Comp)\s+\(?\$?0\.990/([0-9.]+)\$", mw_bc_wf1, T3, min_matches=2),
        NumberCheck(ex, "MS100 Squared-Evec ARI", r"Squared-Evec(?:\s+\$\\sum_k u_\{ki\}\^2 u_\{kj\}\^2\$)?\s+\(?\$?([0-9.]+)/0\.980\$", mw_sq_ari, T3, min_matches=3),
        NumberCheck(ex, "MS100 Squared-Evec WF1", r"(?:Squared-Evec(?:\s+\$\\sum_k u_\{ki\}\^2 u_\{kj\}\^2\$)?\s+\(?\$?|WF1\}=)0\.990/([0-9.]+)\$", mw_sq_wf1, T3, min_matches=4),
        NumberCheck(ex, "MS100 RegSpec tau=mean_s ARI", r"Reg\.\\\s*Spec(?:tral)?(?:\s+\$\\tau=\\bar\{s\}\$)?\s+\(?\$?([0-9.]+)/0\.566\$", mw_rs_ari, T3, min_matches=4),
        NumberCheck(ex, "MS100 RegSpec tau=mean_s WF1", r"0\.704/([0-9.]+)\$", mw_rs_wf1, T3, min_matches=4),
        NumberCheck(ex, "MS100 1/R_eff ARI", r"1/R_\{\\text\{eff\}\}\$\s+\(?\$?([0-9.]+)/0\.703\$", mw_reff_ari, T3, min_matches=4),
        NumberCheck(ex, "MS100 1/R_eff WF1", r"0\.788/([0-9.]+)\$", mw_reff_wf1, T3, min_matches=4),
        NumberCheck(ex, "MS100 oracle CRW ARI", r"oracle CRW\s+\(?\$?([0-9.]+)/0\.430", ms_crw_t1_ari, T3, min_matches=2),
        NumberCheck(ex, "MS100 oracle CRW WF1", r"oracle CRW\s+\(?\$?0\.622/([0-9.]+)", ms_crw_t1_wf1, T3, min_matches=2),
        NumberCheck(ex, "MS100 73-cfg Lazy-RW 100s oracle ARI", r"73\$?-(?:config|cfg)(?:\s+100s)?\s+(?:oracle CRW/)?Lazy-RW(?:\s+oracle)?\s+\(?\$?([0-9.]+)/[0-9.]+\$", lazy100_ari, T3, min_matches=4),
        NumberCheck(ex, "MS100 73-cfg Lazy-RW 100s oracle WF1", r"73\$?-(?:config|cfg)(?:\s+100s)?\s+(?:oracle CRW/)?Lazy-RW(?:\s+oracle)?\s+\(?\$?[0-9.]+/([0-9.]+)\$", lazy100_wf1, T3, min_matches=4),
        NumberCheck(ex, "MS100 CRW T=100 ARI", r"0\.622\\to\s*([0-9.]+)\$", ms_crw_t100_ari, T3, min_matches=2),
        NumberCheck(ex, "MS100 Direct W ARI", r"Direct \$W\$\s+\(?\$?([0-9.]+)/0\.417\$", mw_dw_ari, T3, min_matches=4),
        NumberCheck(ex, "MS100 Direct W WF1", r"0\.616/([0-9.]+)\$", mw_dw_wf1, T3, min_matches=4),
        NumberCheck(ex, "MS100 Fourier ARI", r"Fourier \(\$([0-9.]+)/[0-9.]+\$\)", ms_fourier_ari, T3),
        NumberCheck(ex, "MS100 Fourier WF1", r"Fourier \(\$[0-9.]+/([0-9.]+)\$\)", ms_fourier_wf1, T3),
        # Over-coupling (100 seeds) — Body & Table 1
        NumberCheck(ex, "OC2 total cut ratio", r"cut(?:\s+ratio)?\s+\$([0-9.]+)[/,][0-9.]+\$", c2_cut, T3, min_matches=2),
        NumberCheck(ex, "OC3 total cut ratio", r"cut(?:\s+ratio)?\s+\$[0-9.]+[/,]([0-9.]+)\$", c3_cut, T3, min_matches=2),
        NumberCheck(ex, "OC2 Full ARI", r"Full (?:holds \$\\text\{ARI\}=|ARI \$)([0-9.]+)/[0-9.]+\$", c2_full_ari, T3, min_matches=2),
        NumberCheck(ex, "OC3 Full ARI", r"Full (?:holds \$\\text\{ARI\}=|ARI \$)[0-9.]+/([0-9.]+)\$", c3_full_ari, T3, min_matches=2),
        NumberCheck(ex, "OC2 Bright-Only ARI", r"vs\.\\\s*Bright(?:-only)?\s+\$([0-9.]+)/[0-9.]+\$", c2_bo_ari, T3, min_matches=2),
        NumberCheck(ex, "OC3 Bright-Only ARI", r"vs\.\\\s*Bright(?:-only)?\s+\$[0-9.]+/([0-9.]+)\$", c3_bo_ari, T3, min_matches=2),
        NumberCheck(ex, "OC2 Wilcoxon p (Full vs BO)", r"Bright-only\s+\$[0-9.]+/[0-9.]+\$\s+\(\$p=([0-9.]+\\times 10\^\{-?\d+\}),", c2_p_bo, 1e-9, transform=_parse_sci),
        NumberCheck(ex, "OC3 Wilcoxon p (Full vs BO)", r"Bright-only\s+\$[0-9.]+/[0-9.]+\$\s+\(\$p=[0-9.]+\\times 10\^\{-?\d+\},\s*([0-9.]+\\times 10\^\{-?\d+\})\$\)", c3_p_bo, 1e-10, transform=_parse_sci),
        NumberCheck(ex, "OC2 Bright-Comp ARI", r"same-init Bright Component \(\$([0-9.]+)/[0-9.]+\$;", c2_bc_ari, T3),
        NumberCheck(ex, "OC3 Bright-Comp ARI", r"same-init Bright Component \(\$[0-9.]+/([0-9.]+)\$;", c3_bc_ari, T3),
        NumberCheck(ex, "OC2 Bright-Comp diff", r"diff\s+\$\+([0-9.]+)/\+[0-9.]+\$", c2_diff_bc, T3),
        NumberCheck(ex, "OC3 Bright-Comp diff", r"diff\s+\$\+[0-9.]+/\+([0-9.]+)\$", c3_diff_bc, T3),
        NumberCheck(ex, "OC2 RegSpec ARI", r"Reg\.\\\s*Spec(?:\s+ARI)?\s+\$([0-9.]+)/0\.310\$", c2_rs_ari, T3, min_matches=2),
        NumberCheck(ex, "OC3 RegSpec ARI", r"0\.368/([0-9.]+)\$", c3_rs_ari, T3, min_matches=2),
        NumberCheck(ex, "OC2 Full WF1", r"(?:tied across Full \(|WF1 )\$([0-9.]+)/0\.376\$", c2_full_wf1, T3, min_matches=2),
        NumberCheck(ex, "OC3 Full WF1", r"0\.349/([0-9.]+)\$", c3_full_wf1, T3, min_matches=2),
        NumberCheck(ex, "OC2 Bright-Only WF1", r"(?:Bright \(|vs\.\\\s*)\$([0-9.]+)/0\.350\$", c2_bo_wf1, T3, min_matches=2),
        NumberCheck(ex, "OC3 Bright-Only WF1", r"0\.318/([0-9.]+)\$", c3_bo_wf1, T3, min_matches=2),
        NumberCheck(ex, "OC2 Bright-Comp WF1", r"Bright Comp \(\$([0-9.]+)/[0-9.]+\$\)", c2_bc_wf1, T3),
        NumberCheck(ex, "OC3 Bright-Comp WF1", r"Bright Comp \(\$[0-9.]+/([0-9.]+)\$\)", c3_bc_wf1, T3),
        NumberCheck(ex, "OC2 RegSpec tau=1 WF1", r"Reg\.\\\s*Spec \(\$([0-9.]+)/[0-9.]+\$;", c2_rs_wf1, T3),
        NumberCheck(ex, "OC3 RegSpec tau=1 WF1", r"Reg\.\\\s*Spec \(\$[0-9.]+/([0-9.]+)\$;", c3_rs_wf1, T3),
        NumberCheck(ex, "OC2 RegSpec tau=2 WF1", r"\$2\\bar\{s\}\$:\s+\$([0-9.]+)/[0-9.]+\$\)", c2_rs2_wf1, T3),
        NumberCheck(ex, "OC3 RegSpec tau=2 WF1", r"\$2\\bar\{s\}\$:\s+\$[0-9.]+/([0-9.]+)\$\)", c3_rs2_wf1, T3),
        NumberCheck(ex, "OC2 1/R_eff WF1", r"well above \$1/R_\{\\text\{eff\}\}\$\s+\(\$([0-9.]+)/[0-9.]+\$\)", c2_reff_wf1, T3),
        NumberCheck(ex, "OC3 1/R_eff WF1", r"well above \$1/R_\{\\text\{eff\}\}\$\s+\(\$[0-9.]+/([0-9.]+)\$\)", c3_reff_wf1, T3),
        NumberCheck(ex, "OC2 Direct W WF1", r"and Direct \$W\$\s+\(\$([0-9.]+)/0\.060\$\)\.", c2_dw_wf1, T3),
        NumberCheck(ex, "OC3 Direct W WF1", r"and Direct \$W\$\s+\(\$0\.051/([0-9.]+)\$\)\.", c3_dw_wf1, T3),
        # US Equities Stage 1 & 2 (500-iter block bootstrap + Louvain resolution)
        NumberCheck(ex, "Equity Stage1 Louvain oracle res=1.15 ARI", r"ARI\}=([0-9.]+)\$ at oracle \$\\text\{res\}=1\.15\$", sl_res115_ari, T3),
        NumberCheck(ex, "Equity Stage1 Fourier contrast", r"contrast on \$A\$:\s+\$([0-9.]+)\$\s+vs\.", eq_f_contr, T2),
        NumberCheck(ex, "Equity Stage1 Grover contrast", r"contrast on \$A\$:\s+\$[0-9.]+\$\s+vs\.\\\s*\$([0-9.]+)\$", eq_g_contr, T2),
        NumberCheck(ex, "Equity Stage1 Squared-Evec ARI", r"Squared-Evec collapses \(\$([0-9.]+)\$\)", eq_sq_ari, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 Bright-Only boot ARI", r"(?:drops on boot \(|drops to )\$([0-9.]+)\$", boot_bo_ari, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 Bright-Only boot CI low", r"0\.740\$\s+\$\[([0-9.]+),[0-9.]+\]\$", boot_bo_lo, T3),
        NumberCheck(ex, "Equity Stage1 Bright-Only boot CI high", r"0\.740\$\s+\$\[[0-9.]+,([0-9.]+)\]\$", boot_bo_hi, T3),
        NumberCheck(ex, "Equity Stage1 Bright-Only k=8 ARI", r"(?:and \$k=8\$\s+\(|/\s*)\$([0-9.]+)\$\s*(?:\)|\(\$k=8\$\))", topk8_bo_ari, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 Full boot ARI", r"(?:Full holds|boot)\s+\$([0-9.]+)\$\s+\$\[0\.771,0\.959\]\$", boot_g_ari, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 Full boot CI low", r"0\.879\$\s+\$\[([0-9.]+),0\.959\]\$", boot_g_lo, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 Full boot CI high", r"0\.879\$\s+\$\[0\.771,([0-9.]+)\]\$", boot_g_hi, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 Full vs Bright diff", r"paired diff vs\.\\\s*Bright\s+\$\+([0-9.]+)\$", boot_diff_bo, T3),
        NumberCheck(ex, "Equity Stage1 Full vs Bright diff CI high", r"\[\+0\.000,\+([0-9.]+)\]", boot_diff_bo_hi, T3),
        NumberCheck(ex, "Equity Stage1 RegSpec boot ARI", r"(?:boundaries:|Boundaries:\})\s+Reg\.\\\s*Spec(?:\s+boot)?\s+\$([0-9.]+)\$", boot_rs_ari, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 RegSpec boot CI low", r"0\.905\$\s+\$\[([0-9.]+),0\.959\]\$", boot_rs_lo, T3),
        NumberCheck(ex, "Equity Stage1 Full vs RegSpec diff", r"overlapping diff\s+\$(-[0-9.]+)\$", boot_diff_rs, T3),
        NumberCheck(ex, "Equity Stage1 Full vs RegSpec diff CI low", r"\[(-[0-9.]+),\+0\.039\]", boot_diff_rs_lo, T3),
        NumberCheck(ex, "Equity Stage1 Full vs RegSpec diff CI high", r"\[-0\.119,\+([0-9.]+)\]", boot_diff_rs_hi, T3),
        NumberCheck(ex, "Equity Stage1 CRW boot ARI", r"CRW\s+\$([0-9.]+)\$", boot_crw_ari, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 Direct W boot ARI", r"(?:CRW \$0\.876\$; Direct \$W\$|Direct \$W\$ \$0\.831\$ \(\$k=6\$\), boot)\s+\$([0-9.]+)\$", boot_dw_ari, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage1 Direct W k=6 ARI", r"Direct \$W\$\s+\$([0-9.]+)\$\s+\(\$k=6\$\)", eq_dw_ari, T3),
        NumberCheck(ex, "Equity Stage2 clip_zero Grover ARI", r"Grover\s+\$([0-9.]+)\$\s+vs\.\\\s*(?:Direct/Reg\.\\\s*Spec\s+)?\$0\.842\$", eq_s2_g_ari, T3, min_matches=2),
        NumberCheck(ex, "Equity Stage2 clip_zero Direct ARI", r"0\.839\$\s+vs\.\\\s*(?:Direct/Reg\.\\\s*Spec\s+)?\$([0-9.]+)\$", eq_s2_dw_ari, T3, min_matches=2),
        # SEC 13F (live-refreshed SH-only + honest C1 framing)
        NumberCheck(ex, "SEC13F aligned filers", r"2026-09-30\},\s+\$([0-9]+)\$\s+filers", float(s13_filers), 0.0, min_matches=2),
        NumberCheck(ex, "SEC13F aligned rows_in", r"\$([0-9{,}]+)\\to\s*25\{,\}010\$\s+rows", float(s13_rows_in), 0.0),
        NumberCheck(ex, "SEC13F aligned rows_out", r"29\{,\}362\\to\s*([0-9{,}]+)\$\s+rows", float(s13_rows_out), 0.0),
        NumberCheck(ex, "SEC13F debt rows dropped", r"\$([0-9]+)\$\s+debt /", float(s13_debt_rows), 0.0),
        NumberCheck(ex, "SEC13F ETF rows dropped", r"debt /\s+\$([0-9{,}]+)\$\s+ETF-fund-warrant", float(s13_etf_rows), 0.0),
        NumberCheck(ex, "SEC13F dual-class merged", r"\$([0-9]+)\$\s+dual-class merges", float(s13_dual_merged), 0.0),
        NumberCheck(ex, "SEC13F unique equities", r"(?:\\to\s+|\(\$?)([0-9{,}]+)\$\s+(?:equities|clean)", float(s13_uniq_eq), 0.0, min_matches=2),
        NumberCheck(ex, "SEC13F passive raw", r"[Pp]assive energy\s+\$([0-9.]+)\\to", s13_pass_raw, 0.000051, min_matches=2),
        NumberCheck(ex, "SEC13F passive idf", r"[Pp]assive energy\s+\$0\.1390\\to\s+([0-9.]+)\$", s13_pass_idf, 0.000051, min_matches=2),
        NumberCheck(ex, "SEC13F 40-perm p", r"40\$-perm(?: GICS)? null\s+\$p=([0-9.]+)\$", s13_perm_p, 0.000051, min_matches=2),
        NumberCheck(ex, "SEC13F Biotech Full ARI", r"Binary Biotech(?:: Full ARI \$| \$\\text\{ARI\}=)([0-9.]+)", s13_bio_g_ari, T3, min_matches=2),
        NumberCheck(ex, "SEC13F Biotech Full F1", r"(?:\\text\{F1\}=|F1 \$)([0-9.]+)\$", s13_bio_g_f1, T3, min_matches=2),
        NumberCheck(ex, "SEC13F Biotech Dark-Only ARI", r"Dark-only\s+\$([0-9.]+)\$", s13_bio_dark_ari, T3, min_matches=2),
        NumberCheck(ex, "SEC13F 4-group GICS Grover ARI", r"4\$-group GICS \(\$([0-9.]+)\$\s+vs\.", s13_g4_g_ari, T3, min_matches=2),
        NumberCheck(ex, "SEC13F 4-group GICS RegSpec ARI", r"0\.188\$\s+vs\.\\\s*(?:Reg\.\\\s*Spec\s+)?\$([0-9.]+)\$\)", s13_g4_rs_ari, T3, min_matches=2),
        NumberCheck(ex, "SEC13F Manager Grover ARI", r"(?:Manager--Manager|Mgr--Mgr) \(\$([0-9.]+)\$\s+vs\.", s13_mgr_g_ari, T3, min_matches=2),
        NumberCheck(ex, "SEC13F Manager RegSpec ARI", r"0\.409\$\s+vs\.\\\s*\$([0-9.]+)\$\)", s13_mgr_rs_ari, T3, min_matches=2),
    ])

    # ================== B. docs/Nofil_Habib_CV_Research.tex ==================
    cv = "docs/Nofil_Habib_CV_Research.tex"
    if (ROOT / cv).exists():
        checks.extend([
            NumberCheck(cv, "CV test count", r"\\textbf\{(101) unit tests\}", 101.0, 0.0),
            NumberCheck(cv, "CV N=60 Schur err", r"err\s+\$([0-9.]+\\times 10\^\{-?\d+\})\$", n60_frob_err, 5e-18, transform=_parse_sci),
            NumberCheck(cv, "CV N=1000 D", r"D=([0-9{,}]+)\$", float(n1000_D), 0.0),
            NumberCheck(cv, "CV N=1000 median time", r"median \\textbf\{([0-9.]+)\\,s\}", n1000_time, T2),
            NumberCheck(cv, "CV N=1000 traced MB", r"\\textbf\{([0-9.]+)\\,MB\} traced", n1000_traced_mb, 0.51),
            NumberCheck(cv, "CV N=1000 RSS GB", r"\\textbf\{([0-9.]+)\\,GB\} isolated RSS", n1000_rss_gb, T2),
            NumberCheck(cv, "CV N=1000 dense GB", r"vs\.\\\s*([0-9.]+)\\,GB dense", n1000_dense_gb, T1),
            NumberCheck(cv, "CV MS100 Full ARI", r"\\textbf\{ARI/WF1 ([0-9.]+)/[0-9.]+\} Full", mw_full_ari, T3),
            NumberCheck(cv, "CV MS100 Full WF1", r"\\textbf\{ARI/WF1 [0-9.]+/([0-9.]+)\} Full", mw_full_wf1, T3),
            NumberCheck(cv, "CV MS100 Bright ARI", r"\\textbf\{([0-9.]+)/[0-9.]+\} Bright", mw_bo_ari, T3),
            NumberCheck(cv, "CV MS100 Bright WF1", r"\\textbf\{[0-9.]+/([0-9.]+)\} Bright", mw_bo_wf1, T3),
            NumberCheck(cv, "CV MS100 RegSpec ARI", r"\\textbf\{([0-9.]+)/[0-9.]+\} Reg\.\\", mw_rs_ari, T3),
            NumberCheck(cv, "CV MS100 RegSpec WF1", r"\\textbf\{[0-9.]+/([0-9.]+)\} Reg\.\\", mw_rs_wf1, T3),
            NumberCheck(cv, "CV MS100 73-cfg Lazy-RW ARI", r"\\textbf\{([0-9.]+)/[0-9.]+\} 73-cfg oracle CRW/Lazy-RW", lazy100_ari, T3),
            NumberCheck(cv, "CV MS100 73-cfg Lazy-RW WF1", r"\\textbf\{[0-9.]+/([0-9.]+)\} 73-cfg oracle CRW/Lazy-RW", lazy100_wf1, T3),
            NumberCheck(cv, "CV OC2 Full ARI", r"\\textbf\{ARI ([0-9.]+)/[0-9.]+ vs\.\\", c2_full_ari, T3),
            NumberCheck(cv, "CV OC3 Full ARI", r"\\textbf\{ARI [0-9.]+/([0-9.]+) vs\.\\", c3_full_ari, T3),
            NumberCheck(cv, "CV OC2 Bright ARI", r"vs\.\\\s*([0-9.]+)/[0-9.]+\} Bright at over-coupling", c2_bo_ari, T3),
            NumberCheck(cv, "CV OC3 Bright ARI", r"vs\.\\\s*[0-9.]+/([0-9.]+)\} Bright at over-coupling", c3_bo_ari, T3),
            NumberCheck(cv, "CV Equity 500-iter boot ARI", r"\\textbf\{([0-9.]+)\} 500-iter equity bootstrap", boot_g_ari, T3),
            NumberCheck(cv, "CV Equity all-k ARI", r"\(\\textbf\{([0-9.]+)\} across", eq_g_ari, T3),
            NumberCheck(cv, "CV Biotech ARI", r"\\textbf\{ARI ([0-9.]+) / F1 [0-9.]+\}", s13_bio_g_ari, T3),
            NumberCheck(cv, "CV Biotech F1", r"\\textbf\{ARI [0-9.]+ / F1 ([0-9.]+)\}", s13_bio_g_f1, T3),
        ])

    # ================== C. README.md ==================
    rd = "README.md"
    checks.extend([
        NumberCheck(rd, "README test count", r"(?:\*\*|# )([0-9]+)(?:\*\*|) offline-safe `?pytest`? unit tests", 101.0, 0.0, min_matches=2),
        NumberCheck(rd, "README N=1000 median time", r"median \*\*`([0-9.]+) s`\*\*", n1000_time, T2),
        NumberCheck(rd, "README N=1000 IQR", r"IQR `([0-9.]+) s`", n1000_iqr, T3),
        NumberCheck(rd, "README N=1000 traced MB", r"\*\*`([0-9.]+) MB`\*\* traced", n1000_traced_mb, 0.51),
        NumberCheck(rd, "README N=1000 RSS MB", r"traced / \*\*`([0-9.]+) MB`\*\*", n1000_rss_mb, 0.51),
        NumberCheck(rd, "README N=1000 RSS GB", r"\(\*\*`([0-9.]+) GB`\*\*\) isolated RSS", n1000_rss_gb, T2),
        NumberCheck(rd, "README N=1000 dense GB", r"\*\*`([0-9.]+) GB`\*\* for a single dense", n1000_dense_gb, T1),
        NumberCheck(rd, "README N=60 Schur Frob err", r"Frobenius err = ([0-9.eE+-]+)", n60_frob_err, 5e-18),
        NumberCheck(rd, "README Mukai21 CCW contrast", r"canonical CCW ordering gives Fourier off-diagonal contrast `([0-9.]+)`", m21_ccw_contr, T2),
        NumberCheck(rd, "README Non-planar [5,15,40] Fourier ARI", r"seed-0 `\[5, 15, 40\]` graph, Fourier gets `ARI = ([0-9.]+)", np_ms_f_ari, T3),
        NumberCheck(rd, "README Non-planar Equities Fourier ARI", r"US Equities Stage 1 \(25 port permutations\), Fourier gets `([0-9.]+)", np_eq_f_ari, T3),
        NumberCheck(rd, "README Non-planar Equities Grover diff", r"max diff across seeds = ([0-9.eE+-]+)", np_eq_g_diff, 5e-15),
        NumberCheck(rd, "README MS100 Full ARI", r"match `Full` Weighted Grover \(`([0-9.]+) / [0-9.]+`", mw_full_ari, T3),
        NumberCheck(rd, "README MS100 Full WF1", r"match `Full` Weighted Grover \(`[0-9.]+ / ([0-9.]+)`", mw_full_wf1, T3),
        NumberCheck(rd, "README MS100 Squared-Evec ARI", r"Squared-Eigenvector kernel\*\* \([^)]+, `([0-9.]+) / [0-9.]+`\)", mw_sq_ari, T3),
        NumberCheck(rd, "README MS100 RegSpec ARI", r"`Reg\. Spectral \(tau=mean_s\)` \(`([0-9.]+) / [0-9.]+`\)", mw_rs_ari, T3),
        NumberCheck(rd, "README MS100 73-cfg Lazy-RW 100s ARI", r"100-seed oracle `([0-9.]+) / [0-9.]+`", lazy100_ari, T3),
        NumberCheck(rd, "README MS100 73-cfg Lazy-RW 100s WF1", r"100-seed oracle `[0-9.]+ / ([0-9.]+)`", lazy100_wf1, T3),
        NumberCheck(rd, "README OC2 Full ARI", r"`Full \(incoh\)` maintains `ARI = ([0-9.]+) / [0-9.]+`", c2_full_ari, T3),
        NumberCheck(rd, "README OC3 Full ARI", r"`Full \(incoh\)` maintains `ARI = [0-9.]+ / ([0-9.]+)`", c3_full_ari, T3),
        NumberCheck(rd, "README Equity boot Full ARI", r"(?:holds \*\*`|bootstrap `)([0-9.]+)(?:`\*\*|`) `\[0\.771, 0\.959\]`", boot_g_ari, T3, min_matches=2),
        NumberCheck(rd, "README Equity boot RegSpec ARI", r"`Reg\. Spec(?:tral)?` (?:reaches|boot) `([0-9.]+)` `\[0\.796, 0\.959\]`", boot_rs_ari, T3, min_matches=2),
        NumberCheck(rd, "README SEC13F Biotech ARI", r"(?:Binary Biotech(?: reaches \*\*`|:\*\* Full `))ARI = ([0-9.]+)`", s13_bio_g_ari, T3, min_matches=2),
        NumberCheck(rd, "README SEC13F Biotech F1", r"`F1 = ([0-9.]+)`", s13_bio_g_f1, T3, min_matches=2),
        NumberCheck(rd, "README SEC13F passive raw", r"[Pp]assive energy(?: drops)? `([0-9.]+) → [0-9.]+`", s13_pass_raw, 0.000051, min_matches=2),
        NumberCheck(rd, "README SEC13F passive idf", r"[Pp]assive energy(?: drops)? `0\.1390 → ([0-9.]+)`", s13_pass_idf, 0.000051, min_matches=2),
        NumberCheck(rd, "README SEC13F unique equities", r"→ `([0-9,]+)` (?:unique equities|clean)", float(s13_uniq_eq), 0.0, min_matches=2),
    ])

    # ================== D. NOTES.md ==================
    nt = "NOTES.md"
    checks.extend([
        NumberCheck(nt, "NOTES test count", r"`(101)/101` unit tests", 101.0, 0.0),
        NumberCheck(nt, "NOTES N=60 Schur Frob err", r"Frobenius err = ([0-9.eE+-]+)", n60_frob_err, 5e-18),
        NumberCheck(nt, "NOTES N=1000 median time", r"median runtime \*\*`([0-9.]+) s`\*\*", n1000_time, T2),
        NumberCheck(nt, "NOTES N=1000 IQR", r"IQR \*\*`([0-9.]+) s`\*\*", n1000_iqr, T3),
        NumberCheck(nt, "NOTES N=1000 traced MB", r"\*\*`([0-9.]+) MB`\*\* traced", n1000_traced_mb, 0.51),
        NumberCheck(nt, "NOTES N=1000 RSS MB", r"traced / \*\*`([0-9.]+) MB`\*\*", n1000_rss_mb, 0.51),
        NumberCheck(nt, "NOTES N=1000 RSS GB", r"\(\*\*`([0-9.]+) GB`\*\*\) clean isolated", n1000_rss_gb, T2),
        NumberCheck(nt, "NOTES N=1000 dense GB", r"\*\*`([0-9.]+) GB`\*\* for a single dense", n1000_dense_gb, T1),
        NumberCheck(nt, "NOTES Non-planar [5,15,40] Grover diff", r"max diff across seeds = (2\.00e-15)", np_ms_g_diff, 5e-17),
        NumberCheck(nt, "NOTES Non-planar Equities Grover diff", r"max diff across seeds = (8\.13e-13)", np_eq_g_diff, 5e-15),
        # Stage 0 H7 exact verification
        NumberCheck(nt, "NOTES Stage0 RegSpec ARI", r"`Reg\. Spectral \(tau=mean_s / 2\*mean_s\)` scores \*\*`ARI = ([0-9.]+)`", eq_s0_rs_ari, T3),
        NumberCheck(nt, "NOTES Stage0 RegSpec NMI", r"ARI = 0\.880` \(`NMI = ([0-9.]+)`\)", eq_s0_rs_nmi, T3),
        NumberCheck(nt, "NOTES Stage0 Squared-Evec ARI", r"`Squared-Evec Bright` drops to \*\*`ARI = ([0-9.]+)`", eq_s0_sq_ari, T3),
        NumberCheck(nt, "NOTES Stage0 Squared-Evec NMI", r"ARI = 0\.231` \(`NMI = ([0-9.]+)`\)", eq_s0_sq_nmi, T3),
        # Stage 1 500-iter bootstrap CIs & paired diffs
        NumberCheck(nt, "NOTES Stage1 boot iters", r"([0-9]+)-Iteration Moving-Block Bootstrap", float(boot_iters), 0.0),
        NumberCheck(nt, "NOTES Stage1 boot RegSpec ARI", r"`Reg\. Spectral \(tau=mean_s\)`:\*\* `ARI = ([0-9.]+)`", boot_rs_ari, T3),
        NumberCheck(nt, "NOTES Stage1 boot RegSpec WF1", r"0\.905` `\[0\.796, 0\.959\]`, `WF1 = ([0-9.]+)`", boot_rs_wf1, T3),
        NumberCheck(nt, "NOTES Stage1 boot Grover ARI", r"`Full Weighted Grover`:\*\* \*\*`ARI = ([0-9.]+)`\*\*", boot_g_ari, T3),
        NumberCheck(nt, "NOTES Stage1 boot Grover WF1", r"0\.879`\*\* `\[0\.771, 0\.959\]`, `WF1 = ([0-9.]+)`", boot_g_wf1, T3),
        NumberCheck(nt, "NOTES Stage1 boot CRW ARI", r"`Classical RW \(T=15\)`:\*\* `ARI = ([0-9.]+)`", boot_crw_ari, T3),
        NumberCheck(nt, "NOTES Stage1 boot CRW WF1", r"0\.876` `\[0\.774, 0\.959\]`, `WF1 = ([0-9.]+)`", boot_crw_wf1, T3),
        NumberCheck(nt, "NOTES Stage1 boot Direct W ARI", r"`Direct on W`:\*\* `ARI = ([0-9.]+)`", boot_dw_ari, T3),
        NumberCheck(nt, "NOTES Stage1 boot Direct W WF1", r"0\.869` `\[0\.788, 0\.959\]`, `WF1 = ([0-9.]+)`", boot_dw_wf1, T3),
        NumberCheck(nt, "NOTES Stage1 boot Bright-Only ARI", r"degrades sharply:\*\* \*\*`ARI = ([0-9.]+)`\*\*", boot_bo_ari, T3),
        NumberCheck(nt, "NOTES Stage1 boot Bright-Only WF1", r"0\.740`\*\* `\[0\.490, 0\.919\]`, `WF1 = ([0-9.]+)`", boot_bo_wf1, T3),
        # Self-loop & SNR JSONs verified against NOTES.md
        NumberCheck(nt, "NOTES self-loop base Louvain ARI", r"unchanged at `#Louv = 5`, `ARI = ([0-9.]+)`", sl_louv_base, T3),
        NumberCheck(nt, "NOTES self-loop oracle res=1.15 ARI", r"oracle-selected `res = 1\.15`\*\* splits them \(`ARI = ([0-9.]+)`", sl_res115_ari, T3),
        NumberCheck(nt, "NOTES SNR T/N=1.5 ARI", r"ARI jumps `~([0-9.]+) →", snr_r15, 0.015),
        NumberCheck(nt, "NOTES SNR T/N=2.5 ARI", r"ARI jumps `~0\.72 → ([0-9.]+)`", snr_r25, T3),
        NumberCheck(nt, "NOTES SNR T/N=4.0 ARI", r"reaching `([0-9.]+)` for \$\\ge 4\.0\$", snr_r40, T3),
        # Multiscale 100-seed 73-config Lazy RW oracle
        NumberCheck(nt, "NOTES 100s 73-cfg Lazy RW ARI", r"oracle Lazy/Std RW caps at \*\*`ARI = ([0-9.]+) / WorstF1 = [0-9.]+`\*\*", lazy100_ari, T3),
        NumberCheck(nt, "NOTES 100s 73-cfg Lazy RW WF1", r"oracle Lazy/Std RW caps at \*\*`ARI = [0-9.]+ / WorstF1 = ([0-9.]+)`\*\*", lazy100_wf1, T3),
        # SEC 13F refreshed counts
        NumberCheck(nt, "NOTES SEC13F aligned rows_in", r"aligned filers\*\* \(`([0-9,]+)` holdings rows", float(s13_rows_in), 0.0),
        NumberCheck(nt, "NOTES SEC13F debt rows", r"Drops \*\*`([0-9,]+)` remaining debt-CUSIP rows", float(s13_debt_rows), 0.0),
        NumberCheck(nt, "NOTES SEC13F ETF rows", r"and \*\*`([0-9,]+)` ETF/fund/warrant rows", float(s13_etf_rows), 0.0),
        NumberCheck(nt, "NOTES SEC13F dual-class merged", r"merges \*\*`([0-9,]+)` dual-class issuer groups", float(s13_dual_merged), 0.0),
        NumberCheck(nt, "NOTES SEC13F rows_out", r"\$\\to\$ \*\*`([0-9,]+)` equity rows", float(s13_rows_out), 0.0),
        NumberCheck(nt, "NOTES SEC13F unique equities", r"across \*\*`([0-9,]+)` unique true equities", float(s13_uniq_eq), 0.0),
        NumberCheck(nt, "NOTES SEC13F null biotech mean", r"obs ARI 0\.838 vs\. null ([0-9.]+)", s13_null_bio_mean, T3),
        NumberCheck(nt, "NOTES SEC13F passive raw", r"drops from \*\*`([0-9.]+)` \(raw\)", s13_pass_raw, 0.000051),
        NumberCheck(nt, "NOTES SEC13F passive idf", r"to `([0-9.]+)` \(manager-IDF\)\*\*", s13_pass_idf, 0.000051),
    ])

    # ================== E. VERIFICATION_REPORT.md ==================
    vr = "outputs/pre_expose_verification/VERIFICATION_REPORT.md"
    checks.extend([
        NumberCheck(vr, "VR test count", r"`(101) / 101` offline unit tests", 101.0, 0.0),
        NumberCheck(vr, "VR N=1000 M", r"\| 1,000 \| ([0-9,]+) \|", float(n1000_M), 0.0),
        NumberCheck(vr, "VR N=1000 D", r"\| 1,000 \| [0-9,]+ \| ([0-9,]+) \|", float(n1000_D), 0.0),
        NumberCheck(vr, "VR N=1000 median time", r"\*\*([0-9.]+) s\*\* \(`[0-9.]+ s`, IQR", n1000_time, T2),
        NumberCheck(vr, "VR N=1000 IQR", r"IQR \*\*`([0-9.]+) s`\*\*", n1000_iqr, T3),
        NumberCheck(vr, "VR N=1000 traced MB", r"\*\*`([0-9.]+) MB`\*\* traced", n1000_traced_mb, 0.51),
        NumberCheck(vr, "VR N=1000 RSS MB", r"traced / \*\*`([0-9.]+) MB`\*\*", n1000_rss_mb, 0.51),
        NumberCheck(vr, "VR N=1000 RSS GB", r"\(\*\*`([0-9.]+) GB`\*\*\) RSS", n1000_rss_gb, T2),
        NumberCheck(vr, "VR N=1000 dense GB", r"\*\*`([0-9.]+) GB`\*\* \(`[0-9.]+ GB`\) single matrix", n1000_dense_gb, T1),
        NumberCheck(vr, "VR N=60 Schur Frob err", r"`frob_err = ([0-9.eE+-]+)`", n60_frob_err, 5e-18, min_matches=2),
        NumberCheck(vr, "VR 73 distinct configs", r"leaving \*\*([0-9]+) distinct\*\*", float(lazy_distinct), 0.0),
        NumberCheck(vr, "VR 15s Lazy RW oracle ARI", r"\*\*ARI = `([0-9.]+)`, WorstF1 = `[0-9.]+`\*\* \(oracle \$\\gamma=0", lazy_crw_ari, T3),
        NumberCheck(vr, "VR 15s Lazy RW oracle WF1", r"\*\*ARI = `[0-9.]+`, WorstF1 = `([0-9.]+)`\*\* \(oracle \$\\gamma=0", lazy_crw_wf1, T3),
        NumberCheck(vr, "VR 15s Grover ARI", r"15-seed verification\)\*\* \| \*\*ARI = `([0-9.]+)`, WorstF1 = `[0-9.]+`\*\*", lazy_g_ari, T3),
        NumberCheck(vr, "VR 15s Grover WF1", r"15-seed verification\)\*\* \| \*\*ARI = `[0-9.]+`, WorstF1 = `([0-9.]+)`\*\*", lazy_g_wf1, T3),
        NumberCheck(vr, "VR 100s Grover ARI", r"100-seed main benchmark\)\*\* \| \*\*ARI = `([0-9.]+)`, WorstF1 = `[0-9.]+`\*\*", mw_full_ari, T3),
        NumberCheck(vr, "VR 100s Grover WF1", r"100-seed main benchmark\)\*\* \| \*\*ARI = `[0-9.]+`, WorstF1 = `([0-9.]+)`\*\*", mw_full_wf1, T3),
        NumberCheck(vr, "VR 100s 73-cfg Lazy RW ARI", r"Oracle 73-cfg Lazy/Std RW: ARI = `([0-9.]+)`, WorstF1 = `[0-9.]+`", lazy100_ari, T3),
        NumberCheck(vr, "VR 100s 73-cfg Lazy RW WF1", r"Oracle 73-cfg Lazy/Std RW: ARI = `[0-9.]+`, WorstF1 = `([0-9.]+)`", lazy100_wf1, T3),
        NumberCheck(vr, "VR Equity 500-iter boot ARI", r"500-iter bootstrap `([0-9.]+)` `\[0\.771, 0\.959\]`", boot_g_ari, T3),
        NumberCheck(vr, "VR OC2 Full ARI", r"`Full \(incoh\)` holds \*\*`ARI = ([0-9.]+) / [0-9.]+`\*\*", c2_full_ari, T3),
        NumberCheck(vr, "VR OC3 Full ARI", r"`Full \(incoh\)` holds \*\*`ARI = [0-9.]+ / ([0-9.]+)`\*\*", c3_full_ari, T3),
        NumberCheck(vr, "VR OC2 Full WF1", r"across `Full` \(`([0-9.]+) / [0-9.]+`\)", c2_full_wf1, T3),
        NumberCheck(vr, "VR OC3 Full WF1", r"across `Full` \(`[0-9.]+ / ([0-9.]+)`\)", c3_full_wf1, T3),
        NumberCheck(vr, "VR Stage1 weighted_mixed weakest contrast", r"`weighted_mixed` \| \*\*`0\.751`\*\* \| `0\.328` \| `0\.016` \| 0\.959 \| 0\.947 \| \*\*([0-9.]+)\*\*", J["verify"]["stage1_four_initializations"]["weighted_mixed"]["weakest_contrast"], T2),
        NumberCheck(vr, "VR self-loop base Louvain ARI", r"across \$\\alpha \\in \[0, 4\.0\]\$ \(`ARI = ([0-9.]+)`\)", sl_louv_base, T3),
        NumberCheck(vr, "VR self-loop oracle res=1.15 ARI", r"resolves to `ARI = ([0-9.]+)` \(`#Louv = 6`\) at \*\*oracle-selected `res = 1\.15`\*\*", sl_res115_ari, T3),
    ])

    # ================== F. docs/outreach_email.md ==================
    em = "docs/outreach_email.md"
    if (ROOT / em).exists():
        checks.extend([
            NumberCheck(em, "Email test count", r"\b(101)\s+unit tests", 101.0, 0.0, min_matches=2),
            NumberCheck(em, "Email N=1000 D", r"D=([0-9{,}]+)\$?", float(n1000_D), 0.0, min_matches=2),
            NumberCheck(em, "Email N=1000 median time", r"median \$?([0-9.]+)(?:\\,\\text\{s\}\$| s)", n1000_time, T2, min_matches=2),
            NumberCheck(em, "Email MS100 Full ARI", r"ARI/Worst-F1 \$?([0-9.]+)/0\.958\$?", mw_full_ari, T3, min_matches=2),
            NumberCheck(em, "Email MS100 Full WF1", r"0\.971/([0-9.]+)\$?", mw_full_wf1, T3, min_matches=2),
            NumberCheck(em, "Email MS100 RegSpec ARI", r"\$?([0-9.]+)/0\.566\$? Reg\. Spectral", mw_rs_ari, T3, min_matches=2),
            NumberCheck(em, "Email MS100 73-cfg Lazy-RW ARI", r"\$?([0-9.]+)/0\.433\$? 73-config oracle CRW/Lazy-RW", lazy100_ari, T3, min_matches=2),
            NumberCheck(em, "Email MS100 73-cfg Lazy-RW WF1", r"0\.622/([0-9.]+)\$? 73-config oracle CRW/Lazy-RW", lazy100_wf1, T3, min_matches=2),
            NumberCheck(em, "Email OC2 Full ARI", r"over-coupling ARI \$?([0-9.]+)/0\.562\$?", c2_full_ari, T3, min_matches=2),
            NumberCheck(em, "Email OC3 Full ARI", r"over-coupling ARI \$?0\.583/([0-9.]+)\$?", c3_full_ari, T3, min_matches=2),
            NumberCheck(em, "Email Biotech ARI", r"biotech ARI \$?([0-9.]+)\$?, F1", s13_bio_g_ari, T3, min_matches=2),
            NumberCheck(em, "Email Biotech F1", r"biotech ARI \$?0\.838\$?, F1 \$?([0-9.]+)\$?", s13_bio_g_f1, T3, min_matches=2),
            NumberCheck(em, "Email Non-planar [5,15,40] Fourier ARI", r"seed-0 \$\[5,15,40\]\$: ARI \$([0-9.]+)\\pm", np_ms_f_ari, T3),
            NumberCheck(em, "Email Non-planar Equities Fourier ARI", r"25 port permutations: \$([0-9.]+)\\pm", np_eq_f_ari, T3),
        ])

    return checks


FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    ("debunked_ccw_3.19", r"3\.19"),
    ("debunked_98th_percentile", r"98th"),
    ("stale_56_unit_tests", r"\b56\b[^\n]{0,20}test"),
    ("stale_42_unit_tests", r"\b42\b[^\n]{0,20}test"),
    ("stale_90_unit_tests", r"\b90\b[^\n]{0,25}test"),
    ("stale_1.20s_runtime", r"1\.20\\?,?\s*s\b"),
    ("stale_1.47s_runtime", r"1\.47(?:\\,|\\,\\text\{|\s)*s\b"),
    ("stale_238.7_MB", r"238\.7"),
    ("stale_1.01_GB_rss", r"1\.01(?:\\,|\\,\\text\{|\s)*GB"),
    ("stale_1038_MB_rss", r"1,?038\s*MB"),
    ("stale_218.7_GB_dense", r"218\.7"),
    ("stale_3.92e-16_frob", r"3\.92(?:e-16|\\times 10\^\{-16\})"),
    ("stale_bootstrap_ci_0.869_0.892", r"\[0\.869,\s*0\.892\]"),
    ("stale_bootstrap_0.881", r"\b0\.881\b"),
    ("stale_wilcoxon_on_bootstrap", r"Wilcoxon vs\. Weighted Grover"),
    ("stale_13f_0.923", r"0\.923"),
    ("stale_13f_12_12", r"12/12"),
    ("stale_13f_zero_circularity", r"zero[- ]circularity"),
    ("stale_13f_archetype_free", r"archetype[- ]free"),
    ("stale_13f_shuffle_7.77e-16", r"7\.77(?:e-16|\\times 10\^\{-16\})"),
    ("stale_13f_passive_0.0954", r"0\.0954"),
    ("stale_13f_5542_equities", r"5\{?,\}?542"),
    ("stale_13f_30190_rows", r"30\{?,\}?190"),
    ("unqualified_D_minus_2N", r"\(D\s*-\s*2N\)"),
    ("overclaim_proving_resolution_limit", r"proving[^\n]{0,40}resolution-limit"),
]


def main() -> int:
    J = load_jsons()
    checks = build_checks(J)

    doc_cache: dict[str, str] = {}
    failures: list[str] = []
    passed_checks = 0
    total_occurrences = 0

    for chk in checks:
        if chk.doc not in doc_cache:
            doc_cache[chk.doc] = (ROOT / chk.doc).read_text(encoding="utf-8")
        text = doc_cache[chk.doc]
        matches = list(re.finditer(chk.pattern, text))
        if len(matches) < chk.min_matches:
            failures.append(
                f"MISSING  [{chk.doc}] {chk.label}: found {len(matches)} matches "
                f"(expected >= {chk.min_matches}) for pattern {chk.pattern!r}"
            )
            continue
        all_ok = True
        for idx, m in enumerate(matches, start=1):
            raw = m.group(chk.group)
            try:
                doc_val = chk.transform(raw) if chk.transform else _parse_float(raw)
            except Exception as exc:
                failures.append(
                    f"PARSEERR [{chk.doc}] {chk.label} (match #{idx}): could not parse {raw!r} ({exc})"
                )
                all_ok = False
                continue
            diff = abs(doc_val - chk.expected)
            if not math.isfinite(diff) or diff > chk.tol:
                failures.append(
                    f"MISMATCH [{chk.doc}] {chk.label} (match #{idx}): doc={doc_val} vs json={chk.expected:.6g} "
                    f"(|diff|={diff:.3g} > tol={chk.tol:.3g})"
                )
                all_ok = False
            else:
                total_occurrences += 1
        if all_ok:
            passed_checks += 1

    # Forbidden stale/debunked claim scan across all maintained docs
    scan_docs = [
        "docs/thesis_expose.tex",
        "docs/Nofil_Habib_CV_Research.tex",
        "README.md",
        "NOTES.md",
        "outputs/pre_expose_verification/VERIFICATION_REPORT.md",
        "docs/outreach_email.md",
    ]
    stale_hits = 0
    for rel in scan_docs:
        p = ROOT / rel
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        for label, pat in FORBIDDEN_PATTERNS:
            for m in re.finditer(pat, txt, re.IGNORECASE):
                stale_hits += 1
                failures.append(f"STALE    [{rel}] {label}: matched {m.group(0)!r}")

    print(
        f"Verified {passed_checks}/{len(checks)} numerical assertions "
        f"({total_occurrences} total occurrences) across {len(doc_cache)} documents."
    )
    print(
        f"Forbidden stale/debunked pattern scan: {stale_hits} hits across "
        f"{sum((ROOT / d).exists() for d in scan_docs)} documents "
        f"({len(FORBIDDEN_PATTERNS)} patterns)."
    )

    if failures:
        print("\nFAILURES:")
        for line in failures:
            print("  -", line)
        return 1

    print("ALL DOCUMENT NUMBERS AND CLAIM CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Automated cross-check of all headline numbers cited in project documents
against the saved JSON artifacts in ``outputs/``.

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
    # 1. Scaling & Schur cross-check
    sc_rows = {r["N"]: r for r in J["verify"]["scaling_benchmark"]}
    n1000_time = sc_rows[1000]["nxn_time_median_sec"]
    n1000_iqr = sc_rows[1000]["nxn_time_iqr_sec"]
    n1000_traced_mb = sc_rows[1000]["nxn_peak_mb"]
    n1000_rss_gb = sc_rows[1000]["process_rss_peak_mb"] / 1024.0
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

    np_eq = J["ports"]["equity_stage1_nonplanar"]
    np_eq_f_ari = np_eq["random_summary"]["ari"]["mean"]
    np_eq_f_std = np_eq["random_summary"]["ari"]["std"]
    np_eq_g_ari = np_eq["weighted_grover_invariant"]["ari"]

    # 3. Multiscale [5, 15, 40] (100 seeds) & Over-Coupling (100 seeds)
    mw = J["ablation"]["regimes"]["multiscale_weighted"]["models"]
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

    # 4. US Equities Stage 1 & Stage 2
    st1 = J["finance"]["stages"]["stage1_denoised"]
    eq_g_ari = _find_stage_row(st1, "Weighted Grover")["ari_spectral"]
    eq_g_contr = _find_stage_row(st1, "Weighted Grover")["offdiag_contrast_ratio"]
    eq_f_contr = _find_stage_row(st1, "Fourier DTQW (weight_desc)")["offdiag_contrast_ratio"]
    eq_dw_ari = _find_stage_row(st1, "Direct Baseline")["ari_spectral"]
    eq_sq_ari = _find_stage_row(st1, "Squared-Evec")["ari_spectral"]

    boot = J["finance"]["stage1_block_bootstrap"]["models"]
    boot_g_ari = boot["Weighted Grover"]["ari"]["mean"]
    boot_g_lo = boot["Weighted Grover"]["ari"]["ci95_low"]
    boot_g_hi = boot["Weighted Grover"]["ari"]["ci95_high"]
    boot_bo_ari = boot["Bright-Only (|w_i>)"]["ari"]["mean"]
    boot_rs_ari = boot["Reg. Spectral (tau=mean_s)"]["ari"]["mean"]
    boot_crw_ari = boot["Classical RW (T=15)"]["ari"]["mean"]

    topk = J["finance"]["stage1_topk_sensitivity"]
    topk8_bo_ari = topk["8"]["Bright-Only (|w_i>)"]["ari"]

    st2 = J["finance"]["stages"]["stage2_partial_clip_zero"]
    eq_s2_g_ari = _find_stage_row(st2, "Weighted Grover")["ari_spectral"]
    eq_s2_dw_ari = _find_stage_row(st2, "Direct Baseline")["ari_spectral"]

    # 5. Cleaned SEC 13F
    s13_diag = J["sec13f"]["stock_diagnostics_biotech"]
    s13_filers = s13_diag["num_managers"]
    s13_stocks = s13_diag["selected_stocks"]
    s13_rows_in = s13_diag["equity_cleaning"]["rows_in"]
    s13_debt_rows = s13_diag["equity_cleaning"]["debt_cusip_rows_dropped"]
    s13_etf_rows = s13_diag["equity_cleaning"]["etf_rows_dropped"]
    s13_uniq_eq = s13_diag["equity_cleaning"]["unique_equities_out"]
    s13_pass_raw = s13_diag["passive_energy_share_raw"]
    s13_pass_idf = s13_diag["passive_energy_share_manager_idf"]
    s13_null = J["sec13f"]["permutation_null_test"]
    s13_shuf_diff = s13_null["external_stock_graph_max_diff_under_archetype_shuffle"]
    s13_perm_p = s13_null["stock_biotech_gics_null_test"]["p_value"]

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
    ex = "docs/thesis_expose.tex"
    checks.extend([
        # Solver & scaling
        NumberCheck(ex, "N=1000 median time (s)", r"median\s+\$([0-9.]+)\\,\\text\{s\}\$", n1000_time, T2),
        NumberCheck(ex, "N=1000 IQR (s)", r"IQR\s+\$([0-9.]+)\\,\\text\{s\}\$", n1000_iqr, T3),
        NumberCheck(ex, "N=1000 traced RAM (MB)", r"\$([0-9.]+)\\,\\text\{MB\}\$\s+traced", n1000_traced_mb, 0.51),
        NumberCheck(ex, "N=1000 RSS (GB)", r"\$([0-9.]+)\\,\\text\{GB\}\$\s+RSS", n1000_rss_gb, T2),
        NumberCheck(ex, "N=1000 dense est (GB)", r"vs\.\\\s*\$([0-9.]+)\\,\\text\{GB\}\$\s+dense", n1000_dense_gb, T1),
        NumberCheck(ex, "N=60 Schur Frob err", r"Frobenius err\s+\$([0-9.]+\\times 10\^\{-?\d+\})\$", n60_frob_err, 5e-18, transform=_parse_sci),
        # Mukai-21 & Port Ordering
        NumberCheck(ex, "Mukai21 CCW contrast", r"canonical CCW(?:\s+contrast\s+is)?\s+\$?([0-9.]+)\$?", m21_ccw_contr, T2),
        NumberCheck(ex, "Mukai21 random contrast mean", r"random\s+\$([0-9.]+)\\pm", m21_rand_contr, T2),
        NumberCheck(ex, "Mukai21 random contrast std", r"random\s+\$[0-9.]+\\pm\s*([0-9.]+)\$", m21_rand_std, T2),
        NumberCheck(ex, "Mukai21 dispersion (%)", r"\$([0-9.]+)\\%\$\s+dispersion", m21_disp_pct, T1),
        NumberCheck(ex, "Mukai21 Grover contrast", r"Grover\s+\$([0-9.]+)\$; Fig", m21_grover_contr, T2),
        NumberCheck(ex, "Mukai21 Grover Acc", r"Acc\s+\$([0-9.]+)\$\)", m21_grover_acc, T3),
        NumberCheck(ex, "Mukai21 random Acc", r"q=1/D\$\s+Acc\s+\$([0-9.]+)\\pm", m21_rand_acc, T3),
        NumberCheck(ex, "Mukai21 rewired orig contrast", r"Fourier contrast\s+\$([0-9.]+)\\to", m21_rewire_orig, T2),
        NumberCheck(ex, "Mukai21 rewired null contrast", r"Fourier contrast\s+\$[0-9.]+\\to\s*([0-9.]+)\$", m21_rewire_null, T2),
        NumberCheck(ex, "Non-planar [5,15,40] Fourier ARI", r"\[5,15,40\]\$\s+ARI\s+\$([0-9.]+)\\pm", np_ms_f_ari, T3),
        NumberCheck(ex, "Non-planar [5,15,40] Fourier std", r"\[5,15,40\]\$\s+ARI\s+\$[0-9.]+\\pm\s*([0-9.]+)\$", np_ms_f_std, T3),
        NumberCheck(ex, "Non-planar [5,15,40] Grover ARI", r"\[5,15,40\]\$\s+ARI\s+\$[0-9.]+\\pm\s*[0-9.]+\$\s+vs\.\\\s*Grover\s+\$([0-9.]+)\$", np_ms_g_ari, T3),
        NumberCheck(ex, "Non-planar Equities Fourier ARI", r"US Equities\s+\$([0-9.]+)\\pm", np_eq_f_ari, T3),
        NumberCheck(ex, "Non-planar Equities Fourier std", r"US Equities\s+\$[0-9.]+\\pm\s*([0-9.]+)\$", np_eq_f_std, T3),
        NumberCheck(ex, "Non-planar Equities Grover ARI", r"US Equities\s+\$[0-9.]+\\pm\s*[0-9.]+\$\s+vs\.\\\s*\$([0-9.]+)\$", np_eq_g_ari, T3),
        # Moderate [5,15,40] (100 seeds)
        NumberCheck(ex, "MS100 Full ARI", r"match Full \(\$([0-9.]+)/[0-9.]+\$", mw_full_ari, T3),
        NumberCheck(ex, "MS100 Full WF1", r"match Full \(\$[0-9.]+/([0-9.]+)\$", mw_full_wf1, T3),
        NumberCheck(ex, "MS100 w_mixed ARI", r"\\rho_i\^\{\(w\)\}\$\s+\$([0-9.]+)/[0-9.]+\$", mw_wmix_ari, T3),
        NumberCheck(ex, "MS100 w_mixed WF1", r"\\rho_i\^\{\(w\)\}\$\s+\$[0-9.]+/([0-9.]+)\$", mw_wmix_wf1, T3),
        NumberCheck(ex, "MS100 Bright-Only ARI", r"Bright-only \(\$([0-9.]+)/[0-9.]+\$\)", mw_bo_ari, T3),
        NumberCheck(ex, "MS100 Bright-Only WF1", r"Bright-only \(\$[0-9.]+/([0-9.]+)\$\)", mw_bo_wf1, T3),
        NumberCheck(ex, "MS100 Bright-Comp ARI", r"Bright Component \(\$([0-9.]+)/[0-9.]+\$\)", mw_bc_ari, T3),
        NumberCheck(ex, "MS100 Bright-Comp WF1", r"Bright Component \(\$[0-9.]+/([0-9.]+)\$\)", mw_bc_wf1, T3),
        NumberCheck(ex, "MS100 Squared-Evec ARI", r"Squared-Evec\s+\$\\sum_k u_\{ki\}\^2 u_\{kj\}\^2\$\s+\(\$([0-9.]+)/[0-9.]+\$\)", mw_sq_ari, T3),
        NumberCheck(ex, "MS100 Squared-Evec WF1", r"Squared-Evec\s+\$\\sum_k u_\{ki\}\^2 u_\{kj\}\^2\$\s+\(\$[0-9.]+/([0-9.]+)\$\)", mw_sq_wf1, T3),
        NumberCheck(ex, "MS100 RegSpec tau=mean_s ARI", r"Reg\.\\\s*Spectral\s+\$\\tau=\\bar\{s\}\$\s+\(\$([0-9.]+)/[0-9.]+\$\)", mw_rs_ari, T3),
        NumberCheck(ex, "MS100 RegSpec tau=mean_s WF1", r"Reg\.\\\s*Spectral\s+\$\\tau=\\bar\{s\}\$\s+\(\$[0-9.]+/([0-9.]+)\$\)", mw_rs_wf1, T3),
        NumberCheck(ex, "MS100 1/R_eff ARI", r"1/R_\{\\text\{eff\}\}\$\s+\(\$([0-9.]+)/[0-9.]+\$\)", mw_reff_ari, T3),
        NumberCheck(ex, "MS100 1/R_eff WF1", r"1/R_\{\\text\{eff\}\}\$\s+\(\$[0-9.]+/([0-9.]+)\$\)", mw_reff_wf1, T3),
        NumberCheck(ex, "MS100 oracle CRW ARI", r"oracle CRW \(\$([0-9.]+)/[0-9.]+\$;", ms_crw_t1_ari, T3),
        NumberCheck(ex, "MS100 oracle CRW WF1", r"oracle CRW \(\$[0-9.]+/([0-9.]+)\$;", ms_crw_t1_wf1, T3),
        NumberCheck(ex, "MS100 CRW T=100 ARI", r"flat \(\$(?:0\.622)\\to\s*([0-9.]+)\$\)", ms_crw_t100_ari, T3),
        NumberCheck(ex, "MS100 Direct W ARI", r"Direct \$W\$\s+\(\$([0-9.]+)/[0-9.]+\$\)", mw_dw_ari, T3),
        NumberCheck(ex, "MS100 Direct W WF1", r"Direct \$W\$\s+\(\$[0-9.]+/([0-9.]+)\$\)", mw_dw_wf1, T3),
        NumberCheck(ex, "MS100 Fourier ARI", r"Fourier \(\$([0-9.]+)/[0-9.]+\$\)", ms_fourier_ari, T3),
        NumberCheck(ex, "MS100 Fourier WF1", r"Fourier \(\$[0-9.]+/([0-9.]+)\$\)", ms_fourier_wf1, T3),
        NumberCheck(ex, "73-cfg Lazy RW distinct count", r"\$([0-9]+)\$-cfg\s+\$15\$s\s+oracle", float(lazy_distinct), 0.0),
        NumberCheck(ex, "73-cfg Lazy RW 15s oracle ARI", r"73\$-cfg\s+\$15\$s\s+oracle\s+\$([0-9.]+)/[0-9.]+\$", lazy_crw_ari, T3),
        NumberCheck(ex, "73-cfg Lazy RW 15s oracle WF1", r"73\$-cfg\s+\$15\$s\s+oracle\s+\$[0-9.]+/([0-9.]+)\$", lazy_crw_wf1, T3),
        # Over-coupling (100 seeds)
        NumberCheck(ex, "OC2 total cut ratio", r"cut ratio\s+\$([0-9.]+)/[0-9.]+\$", c2_cut, T3),
        NumberCheck(ex, "OC3 total cut ratio", r"cut ratio\s+\$[0-9.]+/([0-9.]+)\$", c3_cut, T3),
        NumberCheck(ex, "OC2 Full ARI", r"Full holds \$\\text\{ARI\}=([0-9.]+)/[0-9.]+\$", c2_full_ari, T3),
        NumberCheck(ex, "OC3 Full ARI", r"Full holds \$\\text\{ARI\}=[0-9.]+/([0-9.]+)\$", c3_full_ari, T3),
        NumberCheck(ex, "OC2 Bright-Only ARI", r"vs\.\\\s*Bright-only\s+\$([0-9.]+)/[0-9.]+\$", c2_bo_ari, T3),
        NumberCheck(ex, "OC3 Bright-Only ARI", r"vs\.\\\s*Bright-only\s+\$[0-9.]+/([0-9.]+)\$", c3_bo_ari, T3),
        NumberCheck(ex, "OC2 Wilcoxon p (Full vs BO)", r"Bright-only\s+\$[0-9.]+/[0-9.]+\$\s+\(\$p=([0-9.]+\\times 10\^\{-?\d+\}),", c2_p_bo, 1e-9, transform=_parse_sci),
        NumberCheck(ex, "OC3 Wilcoxon p (Full vs BO)", r"Bright-only\s+\$[0-9.]+/[0-9.]+\$\s+\(\$p=[0-9.]+\\times 10\^\{-?\d+\},\s*([0-9.]+\\times 10\^\{-?\d+\})\$\)", c3_p_bo, 1e-10, transform=_parse_sci),
        NumberCheck(ex, "OC2 Bright-Comp ARI", r"same-init Bright Component\s+\$([0-9.]+)/[0-9.]+\$", c2_bc_ari, T3),
        NumberCheck(ex, "OC3 Bright-Comp ARI", r"same-init Bright Component\s+\$[0-9.]+/([0-9.]+)\$", c3_bc_ari, T3),
        NumberCheck(ex, "OC2 Bright-Comp diff", r"same-init Bright Component\s+\$[0-9.]+/[0-9.]+\$\s+\(\$\+([0-9.]+)/\+[0-9.]+\$", c2_diff_bc, T3),
        NumberCheck(ex, "OC3 Bright-Comp diff", r"same-init Bright Component\s+\$[0-9.]+/[0-9.]+\$\s+\(\$\+[0-9.]+/\+([0-9.]+)\$", c3_diff_bc, T3),
        NumberCheck(ex, "OC2 RegSpec ARI", r"Reg\.\\\s*Spec\s+\$([0-9.]+)/[0-9.]+\$;", c2_rs_ari, T3),
        NumberCheck(ex, "OC3 RegSpec ARI", r"Reg\.\\\s*Spec\s+\$[0-9.]+/([0-9.]+)\$;", c3_rs_ari, T3),
        NumberCheck(ex, "OC2 Full WF1", r"tied across Full \(\$([0-9.]+)/[0-9.]+\$\)", c2_full_wf1, T3),
        NumberCheck(ex, "OC3 Full WF1", r"tied across Full \(\$[0-9.]+/([0-9.]+)\$\)", c3_full_wf1, T3),
        NumberCheck(ex, "OC2 Bright-Only WF1", r"Full \(\$[0-9.]+/[0-9.]+\$\), Bright \(\$([0-9.]+)/[0-9.]+\$\)", c2_bo_wf1, T3),
        NumberCheck(ex, "OC3 Bright-Only WF1", r"Full \(\$[0-9.]+/[0-9.]+\$\), Bright \(\$[0-9.]+/([0-9.]+)\$\)", c3_bo_wf1, T3),
        NumberCheck(ex, "OC2 Bright-Comp WF1", r"Bright Comp \(\$([0-9.]+)/[0-9.]+\$\)", c2_bc_wf1, T3),
        NumberCheck(ex, "OC3 Bright-Comp WF1", r"Bright Comp \(\$[0-9.]+/([0-9.]+)\$\)", c3_bc_wf1, T3),
        NumberCheck(ex, "OC2 RegSpec tau=1 WF1", r"Reg\.\\\s*Spec \(\$([0-9.]+)/[0-9.]+\$;", c2_rs_wf1, T3),
        NumberCheck(ex, "OC3 RegSpec tau=1 WF1", r"Reg\.\\\s*Spec \(\$[0-9.]+/([0-9.]+)\$;", c3_rs_wf1, T3),
        NumberCheck(ex, "OC2 RegSpec tau=2 WF1", r"\$2\\bar\{s\}\$:\s+\$([0-9.]+)/[0-9.]+\$\)", c2_rs2_wf1, T3),
        NumberCheck(ex, "OC3 RegSpec tau=2 WF1", r"\$2\\bar\{s\}\$:\s+\$[0-9.]+/([0-9.]+)\$\)", c3_rs2_wf1, T3),
        NumberCheck(ex, "OC2 1/R_eff WF1", r"well above \$1/R_\{\\text\{eff\}\}\$\s+\(\$([0-9.]+)/[0-9.]+\$\)", c2_reff_wf1, T3),
        NumberCheck(ex, "OC3 1/R_eff WF1", r"well above \$1/R_\{\\text\{eff\}\}\$\s+\(\$[0-9.]+/([0-9.]+)\$\)", c3_reff_wf1, T3),
        NumberCheck(ex, "OC2 Direct W WF1", r"1/R_\{\\text\{eff\}\}\$\s+\(\$[0-9.]+/[0-9.]+\$\)\s+and Direct \$W\$\s+\(\$([0-9.]+)/[0-9.]+\$\)\.", c2_dw_wf1, T3),
        NumberCheck(ex, "OC3 Direct W WF1", r"1/R_\{\\text\{eff\}\}\$\s+\(\$[0-9.]+/[0-9.]+\$\)\s+and Direct \$W\$\s+\(\$[0-9.]+/([0-9.]+)\$\)\.", c3_dw_wf1, T3),
        # US Equities Stage 1 & 2
        NumberCheck(ex, "Equity Stage1 Fourier contrast", r"contrast on \$A\$:\s+\$([0-9.]+)\$\s+vs\.", eq_f_contr, T2),
        NumberCheck(ex, "Equity Stage1 Grover contrast", r"contrast on \$A\$:\s+\$[0-9.]+\$\s+vs\.\\\s*\$([0-9.]+)\$", eq_g_contr, T2),
        NumberCheck(ex, "Equity Stage1 Squared-Evec ARI", r"Squared-Evec collapses \(\$([0-9.]+)\$\)", eq_sq_ari, T3),
        NumberCheck(ex, "Equity Stage1 Bright-Only boot ARI", r"block bootstrap \(\$([0-9.]+)\$\)", boot_bo_ari, T3),
        NumberCheck(ex, "Equity Stage1 Bright-Only k=8 ARI", r"and \$k=8\$\s+\(\$([0-9.]+)\$\)", topk8_bo_ari, T3),
        NumberCheck(ex, "Equity Stage1 Full boot ARI", r"while Full holds\s+\$([0-9.]+)\$", boot_g_ari, T3),
        NumberCheck(ex, "Equity Stage1 Full boot CI low", r"while Full holds\s+\$[0-9.]+\$\s+\$\[([0-9.]+),[0-9.]+\]\$", boot_g_lo, T3),
        NumberCheck(ex, "Equity Stage1 Full boot CI high", r"while Full holds\s+\$[0-9.]+\$\s+\$\[[0-9.]+,([0-9.]+)\]\$", boot_g_hi, T3),
        NumberCheck(ex, "Equity Stage1 Full all-k ARI", r"and\s+\$([0-9.]+)\$\s+across\s+\$k\\in\\\{3\.\.8\\\}\$", eq_g_ari, T3),
        NumberCheck(ex, "Equity Stage1 RegSpec boot ARI", r"Reg\.\\\s*Spec leads boot\s+\$([0-9.]+)\$", boot_rs_ari, T3),
        NumberCheck(ex, "Equity Stage1 CRW boot ARI", r"CRW ties\s+\$([0-9.]+)\$", boot_crw_ari, T3),
        NumberCheck(ex, "Equity Stage1 Direct W ARI", r"Direct \$W\$\s+\$([0-9.]+)\$\s+\(\$k=6\$\)", eq_dw_ari, T3),
        NumberCheck(ex, "Equity Stage2 clip_zero Grover ARI", r"Stage 2 positive-part clipping, \$\\rho_\{ij\}\^\+=\\max\(\\rho_\{ij\},0\)\$, Grover\s+\$([0-9.]+)\$", eq_s2_g_ari, T3),
        NumberCheck(ex, "Equity Stage2 clip_zero Direct ARI", r"Stage 2 positive-part clipping, \$\\rho_\{ij\}\^\+=\\max\(\\rho_\{ij\},0\)\$, Grover\s+\$[0-9.]+\$\s+vs\.\\\s*\$([0-9.]+)\$", eq_s2_dw_ari, T3),
        # SEC 13F
        NumberCheck(ex, "SEC13F aligned filers", r"2026-09-30\},\s+\$([0-9]+)\$\s+filers", float(s13_filers), 0.0),
        NumberCheck(ex, "SEC13F selected stocks", r"filers,\s+\$([0-9]+)\$\s+true equities", float(s13_stocks), 0.0),
        NumberCheck(ex, "SEC13F aligned rows_in", r"from\s+\$([0-9{,}]+)\$\s+aligned rows", float(s13_rows_in), 0.0),
        NumberCheck(ex, "SEC13F debt rows dropped", r"minus\s+\$([0-9{,}]+)\$\s+debt", float(s13_debt_rows), 0.0),
        NumberCheck(ex, "SEC13F ETF rows dropped", r"debt /\s+\$([0-9{,}]+)\$\s+ETF rows", float(s13_etf_rows), 0.0),
        NumberCheck(ex, "SEC13F unique equities", r"\\to\s+([0-9{,}]+)\$\s+unique equities", float(s13_uniq_eq), 0.0),
        NumberCheck(ex, "SEC13F passive raw", r"passive energy\s+\$([0-9.]+)\\to", s13_pass_raw, 0.000051),
        NumberCheck(ex, "SEC13F passive idf", r"passive energy\s+\$[0-9.]+\\to\s+([0-9.]+)\$", s13_pass_idf, 0.000051),
        NumberCheck(ex, "SEC13F shuffle diff", r"shuffle diff\s+\$([0-9.]+\\times 10\^\{-?\d+\})\$", s13_shuf_diff, 1e-17, transform=_parse_sci),
        NumberCheck(ex, "SEC13F 40-perm p", r"40\$-perm\s+\$p=([0-9.]+)\$", s13_perm_p, 0.000051),
        NumberCheck(ex, "SEC13F Biotech Full ARI", r"Binary Biotech reaches \$\\text\{ARI\}=([0-9.]+),", s13_bio_g_ari, T3),
        NumberCheck(ex, "SEC13F Biotech Full F1", r"\\text\{F1\}=([0-9.]+)\$", s13_bio_g_f1, T3),
        NumberCheck(ex, "SEC13F Biotech Dark-Only ARI", r"Dark-only\s+\$([0-9.]+)\$\)", s13_bio_dark_ari, T3),
        NumberCheck(ex, "SEC13F 4-group GICS Grover ARI", r"4\$-group GICS \(\$([0-9.]+)\$\s+vs\.", s13_g4_g_ari, T3),
        NumberCheck(ex, "SEC13F 4-group GICS RegSpec ARI", r"4\$-group GICS \(\$[0-9.]+\$\s+vs\.\\\s*\$([0-9.]+)\$\)", s13_g4_rs_ari, T3),
        NumberCheck(ex, "SEC13F Manager Grover ARI", r"Manager--Manager \(\$([0-9.]+)\$\s+vs\.", s13_mgr_g_ari, T3),
        NumberCheck(ex, "SEC13F Manager RegSpec ARI", r"Manager--Manager \(\$[0-9.]+\$\s+vs\.\\\s*\$([0-9.]+)\$\)", s13_mgr_rs_ari, T3),
    ])

    # ================== B. docs/Nofil_Habib_CV_Research.tex ==================
    cv = "docs/Nofil_Habib_CV_Research.tex"
    if (ROOT / cv).exists():
        checks.extend([
            NumberCheck(cv, "CV N=60 Schur err", r"err\s+\$([0-9.]+\\times 10\^\{-?\d+\})\$", n60_frob_err, 5e-18, transform=_parse_sci),
            NumberCheck(cv, "CV N=1000 median time", r"median \\textbf\{([0-9.]+)\\,s\}", n1000_time, T2),
            NumberCheck(cv, "CV N=1000 traced MB", r"\\textbf\{([0-9.]+)\\,MB\} traced", n1000_traced_mb, 0.51),
            NumberCheck(cv, "CV N=1000 RSS GB", r"\\textbf\{([0-9.]+)\\,GB\} RSS", n1000_rss_gb, T2),
            NumberCheck(cv, "CV N=1000 dense GB", r"vs\.\\\s*([0-9.]+)\\,GB dense", n1000_dense_gb, T1),
            NumberCheck(cv, "CV MS100 Full ARI", r"\\textbf\{ARI/WF1 ([0-9.]+)/[0-9.]+\} Full", mw_full_ari, T3),
            NumberCheck(cv, "CV MS100 Full WF1", r"\\textbf\{ARI/WF1 [0-9.]+/([0-9.]+)\} Full", mw_full_wf1, T3),
            NumberCheck(cv, "CV MS100 Bright ARI", r"\\textbf\{([0-9.]+)/[0-9.]+\} Bright", mw_bo_ari, T3),
            NumberCheck(cv, "CV MS100 Bright WF1", r"\\textbf\{[0-9.]+/([0-9.]+)\} Bright", mw_bo_wf1, T3),
            NumberCheck(cv, "CV MS100 RegSpec ARI", r"\\textbf\{([0-9.]+)/[0-9.]+\} Reg\.\\", mw_rs_ari, T3),
            NumberCheck(cv, "CV MS100 RegSpec WF1", r"\\textbf\{[0-9.]+/([0-9.]+)\} Reg\.\\", mw_rs_wf1, T3),
            NumberCheck(cv, "CV MS100 CRW ARI", r"\\textbf\{([0-9.]+)/[0-9.]+\} oracle CRW", ms_crw_t1_ari, T3),
            NumberCheck(cv, "CV MS100 CRW WF1", r"\\textbf\{[0-9.]+/([0-9.]+)\} oracle CRW", ms_crw_t1_wf1, T3),
            NumberCheck(cv, "CV OC2 Full ARI", r"\\textbf\{ARI ([0-9.]+)/[0-9.]+ vs\.\\", c2_full_ari, T3),
            NumberCheck(cv, "CV OC3 Full ARI", r"\\textbf\{ARI [0-9.]+/([0-9.]+) vs\.\\", c3_full_ari, T3),
            NumberCheck(cv, "CV OC2 Bright ARI", r"vs\.\\\s*([0-9.]+)/[0-9.]+\} Bright at over-coupling", c2_bo_ari, T3),
            NumberCheck(cv, "CV OC3 Bright ARI", r"vs\.\\\s*[0-9.]+/([0-9.]+)\} Bright at over-coupling", c3_bo_ari, T3),
            NumberCheck(cv, "CV Equity boot ARI", r"\\textbf\{([0-9.]+)\} equity bootstrap", boot_g_ari, T3),
            NumberCheck(cv, "CV Equity all-k ARI", r"\(\\textbf\{([0-9.]+)\} across", eq_g_ari, T3),
            NumberCheck(cv, "CV Biotech ARI", r"\\textbf\{ARI ([0-9.]+) / F1 [0-9.]+\}", s13_bio_g_ari, T3),
            NumberCheck(cv, "CV Biotech F1", r"\\textbf\{ARI [0-9.]+ / F1 ([0-9.]+)\}", s13_bio_g_f1, T3),
        ])

    # ================== C. README.md ==================
    rd = "README.md"
    checks.extend([
        NumberCheck(rd, "README N=1000 median time", r"median \*\*`([0-9.]+) s`\*\*", n1000_time, T2),
        NumberCheck(rd, "README N=1000 traced MB", r"\*\*`([0-9.]+) MB`\*\* traced", n1000_traced_mb, 0.51),
        NumberCheck(rd, "README N=1000 RSS GB", r"\*\*`([0-9.]+) GB`\*\* RSS", n1000_rss_gb, T2),
        NumberCheck(rd, "README N=1000 dense GB", r"\*\*`([0-9.]+) GB`\*\* for a single dense", n1000_dense_gb, T1),
        NumberCheck(rd, "README Mukai21 CCW contrast", r"canonical CCW ordering gives Fourier off-diagonal contrast `([0-9.]+)`", m21_ccw_contr, T2),
        NumberCheck(rd, "README Non-planar [5,15,40] Fourier ARI", r"`\[5, 15, 40\]` \(50 random port seeds\), Fourier gets `ARI = ([0-9.]+)", np_ms_f_ari, T3),
        NumberCheck(rd, "README Non-planar Equities Fourier ARI", r"US Equities Stage 1 \(25 seeds\), Fourier gets `([0-9.]+)", np_eq_f_ari, T3),
        NumberCheck(rd, "README MS100 Full ARI", r"match `Full` Weighted Grover \(`([0-9.]+) / [0-9.]+`", mw_full_ari, T3),
        NumberCheck(rd, "README MS100 Full WF1", r"match `Full` Weighted Grover \(`[0-9.]+ / ([0-9.]+)`", mw_full_wf1, T3),
        NumberCheck(rd, "README MS100 Squared-Evec ARI", r"Squared-Eigenvector kernel\*\* \([^)]+, `([0-9.]+) / [0-9.]+`\)", mw_sq_ari, T3),
        NumberCheck(rd, "README MS100 RegSpec ARI", r"`Reg\. Spectral \(tau=mean_s\)` \(`([0-9.]+) / [0-9.]+`\)", mw_rs_ari, T3),
        NumberCheck(rd, "README OC2 Full ARI", r"`Full \(incoh\)` maintains `ARI = ([0-9.]+) / [0-9.]+`", c2_full_ari, T3),
        NumberCheck(rd, "README OC3 Full ARI", r"`Full \(incoh\)` maintains `ARI = [0-9.]+ / ([0-9.]+)`", c3_full_ari, T3),
        NumberCheck(rd, "README Equity boot Full ARI", r"holds \*\*`([0-9.]+)`\*\* `\[[0-9.]+, [0-9.]+\]` \(bootstrap\)", boot_g_ari, T3),
        NumberCheck(rd, "README Equity boot RegSpec ARI", r"`Reg\. Spectral` leads bootstrap \(`([0-9.]+)`\)", boot_rs_ari, T3),
        NumberCheck(rd, "README SEC13F Biotech ARI", r"achieves \*\*`ARI = ([0-9.]+)`, `F1 = [0-9.]+`\*\*", s13_bio_g_ari, T3),
        NumberCheck(rd, "README SEC13F Biotech F1", r"achieves \*\*`ARI = [0-9.]+`, `F1 = ([0-9.]+)`\*\*", s13_bio_g_f1, T3),
        NumberCheck(rd, "README SEC13F passive raw", r"passive energy drops `([0-9.]+) → [0-9.]+`", s13_pass_raw, 0.000051),
        NumberCheck(rd, "README SEC13F passive idf", r"passive energy drops `[0-9.]+ → ([0-9.]+)`", s13_pass_idf, 0.000051),
    ])

    # ================== D. VERIFICATION_REPORT.md ==================
    vr = "outputs/pre_expose_verification/VERIFICATION_REPORT.md"
    checks.extend([
        NumberCheck(vr, "VR N=1000 median time", r"\*\*([0-9.]+) s\*\* \(`[0-9.]+ s`, IQR", n1000_time, T2),
        NumberCheck(vr, "VR N=1000 traced MB", r"\*\*`([0-9.]+) MB`\*\* traced", n1000_traced_mb, 0.51),
        NumberCheck(vr, "VR N=1000 RSS GB", r"\*\*`([0-9.]+) GB`\*\* RSS", n1000_rss_gb, T2),
        NumberCheck(vr, "VR N=1000 dense GB", r"\*\*`([0-9.]+) GB`\*\* \(`[0-9.]+ GB`\) single matrix", n1000_dense_gb, T1),
        NumberCheck(vr, "VR N=60 Schur Frob err", r"`frob_err = ([0-9.eE+-]+)`", n60_frob_err, 5e-18),
        NumberCheck(vr, "VR 73 distinct configs", r"leaving \*\*([0-9]+) distinct\*\*", float(lazy_distinct), 0.0),
        NumberCheck(vr, "VR 15s Lazy RW oracle ARI", r"\*\*ARI = `([0-9.]+)`, WorstF1 = `[0-9.]+`\*\* \(oracle", lazy_crw_ari, T3),
        NumberCheck(vr, "VR 15s Lazy RW oracle WF1", r"\*\*ARI = `[0-9.]+`, WorstF1 = `([0-9.]+)`\*\* \(oracle", lazy_crw_wf1, T3),
        NumberCheck(vr, "VR 15s Grover ARI", r"15-seed verification\)\*\* \| \*\*ARI = `([0-9.]+)`, WorstF1 = `[0-9.]+`\*\*", lazy_g_ari, T3),
        NumberCheck(vr, "VR 15s Grover WF1", r"15-seed verification\)\*\* \| \*\*ARI = `[0-9.]+`, WorstF1 = `([0-9.]+)`\*\*", lazy_g_wf1, T3),
        NumberCheck(vr, "VR 100s Grover ARI", r"100-seed main benchmark\)\*\* \| \*\*ARI = `([0-9.]+)`, WorstF1 = `[0-9.]+`\*\*", mw_full_ari, T3),
        NumberCheck(vr, "VR 100s Grover WF1", r"100-seed main benchmark\)\*\* \| \*\*ARI = `[0-9.]+`, WorstF1 = `([0-9.]+)`\*\*", mw_full_wf1, T3),
        NumberCheck(vr, "VR OC2 Full ARI", r"`Full \(incoh\)` holds \*\*`ARI = ([0-9.]+) / [0-9.]+`\*\*", c2_full_ari, T3),
        NumberCheck(vr, "VR OC3 Full ARI", r"`Full \(incoh\)` holds \*\*`ARI = [0-9.]+ / ([0-9.]+)`\*\*", c3_full_ari, T3),
        NumberCheck(vr, "VR OC2 Full WF1", r"across `Full` \(`([0-9.]+) / [0-9.]+`\)", c2_full_wf1, T3),
        NumberCheck(vr, "VR OC3 Full WF1", r"across `Full` \(`[0-9.]+ / ([0-9.]+)`\)", c3_full_wf1, T3),
        NumberCheck(vr, "VR Stage1 weighted_mixed weakest contrast", r"`weighted_mixed` \| \*\*`0\.751`\*\* \| `0\.328` \| `0\.016` \| 0\.959 \| 0\.947 \| \*\*([0-9.]+)\*\*", J["verify"]["stage1_four_initializations"]["weighted_mixed"]["weakest_contrast"], T2),
    ])

    return checks


FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    ("debunked_ccw_3.19", r"3\.19"),
    ("debunked_98th_percentile", r"98th"),
    ("stale_56_unit_tests", r"\b56\b[^\n]{0,20}test"),
    ("stale_42_unit_tests", r"\b42\b[^\n]{0,20}test"),
    ("stale_1.20s_runtime", r"1\.20\\?,?\s*s\b"),
    ("stale_238.7_MB", r"238\.7"),
    ("stale_13f_0.923", r"0\.923"),
    ("stale_13f_12_12", r"12/12"),
    ("unqualified_D_minus_2N", r"\(D\s*-\s*2N\)"),
    ("overclaim_proving_resolution_limit", r"proving[^\n]{0,40}resolution-limit"),
]


def main() -> int:
    J = load_jsons()
    checks = build_checks(J)

    doc_cache: dict[str, str] = {}
    failures: list[str] = []
    passed = 0

    for chk in checks:
        if chk.doc not in doc_cache:
            doc_cache[chk.doc] = (ROOT / chk.doc).read_text(encoding="utf-8")
        text = doc_cache[chk.doc]
        m = re.search(chk.pattern, text)
        if not m:
            failures.append(f"MISSING  [{chk.doc}] {chk.label}: pattern {chk.pattern!r} not found")
            continue
        raw = m.group(chk.group)
        try:
            doc_val = chk.transform(raw) if chk.transform else _parse_float(raw)
        except Exception as exc:
            failures.append(f"PARSEERR [{chk.doc}] {chk.label}: could not parse {raw!r} ({exc})")
            continue
        diff = abs(doc_val - chk.expected)
        if not math.isfinite(diff) or diff > chk.tol:
            failures.append(
                f"MISMATCH [{chk.doc}] {chk.label}: doc={doc_val} vs json={chk.expected:.6g} "
                f"(|diff|={diff:.3g} > tol={chk.tol:.3g})"
            )
        else:
            passed += 1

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

    print(f"Verified {passed}/{len(checks)} numerical assertions across {len(doc_cache)} documents.")
    print(f"Forbidden stale/debunked pattern scan: {stale_hits} hits across {sum((ROOT / d).exists() for d in scan_docs)} documents.")

    if failures:
        print("\nFAILURES:")
        for line in failures:
            print("  -", line)
        return 1

    print("ALL DOCUMENT NUMBERS AND CLAIM CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

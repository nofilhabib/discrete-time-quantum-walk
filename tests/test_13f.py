"""Strictly offline unit tests for SEC 13F XML parsing and bipartite co-ownership graphs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dtqw.metrics import (
    affinity_from_transition,
    cluster_affinity_spectral,
    per_community_f1_hungarian,
)
from dtqw.operators import build_evolution_operator
from dtqw.sec13f import (
    build_13f_manager_graph,
    build_13f_stock_graphs,
    parse_13f_infotable_xml,
)
from dtqw.walk import infinite_time_average


def _make_synthetic_13f_holdings(seed: int = 42) -> pd.DataFrame:
    """Create a clean synthetic 13F panel: 2 passive giants + 3 specialist archetypes + 40 CUSIPs."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    # 40 stocks: 22 Index Core, 6 Biotech, 6 Tech/Tiger, 6 Value/Activist
    # Plus 60 extra background stocks held only by Passive Giants so passive breadth >> specialist breadth.
    cusips_core = [f"CORE{i:05d}" for i in range(22)]
    cusips_bio = [f"BIOT{i:05d}" for i in range(6)]
    cusips_tech = [f"TECH{i:05d}" for i in range(6)]
    cusips_val = [f"VALU{i:05d}" for i in range(6)]
    cusips_bg = [f"BGND{i:05d}" for i in range(60)]
    all_cusips = cusips_core + cusips_bio + cusips_tech + cusips_val + cusips_bg

    def _add_manager(cik: str, name: str, archetype: str, weights_map: dict[str, float]) -> None:
        total = sum(weights_map.values())
        for cusip, val in weights_map.items():
            if val <= 0.0:
                continue
            rows.append(
                {
                    "cik": cik,
                    "manager_name": name,
                    "archetype": archetype,
                    "report_date": "2026-09-30",
                    "cusip": cusip,
                    "issuer_name": f"ISSUER_{cusip}",
                    "value_usd_k": val * 1_000_000.0,
                    "portfolio_weight": val / total,
                }
            )

    # 2 Passive Giants: hold ALL 100 stocks with heavy mega-cap core tilt
    for idx in range(2):
        w = {}
        for c in cusips_core:
            w[c] = float(rng.uniform(2.5, 4.0))
        for c in cusips_bio + cusips_tech + cusips_val:
            w[c] = float(rng.uniform(0.15, 0.30))
        for c in cusips_bg:
            w[c] = float(rng.uniform(0.05, 0.25))
        _add_manager(f"000000010{idx}", f"Passive_{idx}", "Passive_Giants", w)

    # 3 Biotech Specialists: concentrated in Biotech clique (+ small core noise)
    for idx in range(3):
        w = {c: float(rng.uniform(0.12, 0.20)) for c in cusips_bio}
        w[cusips_core[idx]] = 0.015
        _add_manager(f"000000020{idx}", f"BioFund_{idx}", "Biotech_Specialists", w)

    # 3 Tech / Tiger Cubs: concentrated in Tech clique (+ tiny core overlap)
    for idx in range(3):
        w = {c: float(rng.uniform(0.12, 0.20)) for c in cusips_tech}
        w[cusips_core[5 + idx]] = 0.02
        _add_manager(f"000000030{idx}", f"TigerFund_{idx}", "Tech_Tiger_Cubs", w)

    # 3 Value / Activist funds: concentrated in Value clique (+ tiny core overlap)
    for idx in range(3):
        w = {c: float(rng.uniform(0.12, 0.20)) for c in cusips_val}
        w[cusips_core[10 + idx]] = 0.02
        _add_manager(f"000000040{idx}", f"ValueFund_{idx}", "Value_Activist", w)

    # 2 Multi-Strat / Quant funds: broad holdings across core + small specialist slices
    for idx in range(2):
        w = {c: float(rng.uniform(0.03, 0.05)) for c in cusips_core}
        for c in cusips_bio[:2] + cusips_tech[:2] + cusips_val[:2]:
            w[c] = 0.005
        _add_manager(f"000000050{idx}", f"QuantFund_{idx}", "Multi_Strat_Quant", w)

    return pd.DataFrame(rows)


def test_parse_13f_infotable_xml_filters_options_and_aggregates_cusips() -> None:
    """Verify XML parser strips options (putCall) and sums duplicate CUSIP rows."""
    xml_sample = b"""<?xml version="1.0" encoding="UTF-8"?>
    <informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
      <infoTable>
        <nameOfIssuer>APPLE INC</nameOfIssuer>
        <titleOfClass>COM</titleOfClass>
        <cusip>037833100</cusip>
        <value>5000</value>
        <shrsOrPrnAmt><sshPrnamt>25000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
      <infoTable>
        <nameOfIssuer>APPLE INC</nameOfIssuer>
        <titleOfClass>COM</titleOfClass>
        <cusip>037833100</cusip>
        <value>3000</value>
        <shrsOrPrnAmt><sshPrnamt>15000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
      <infoTable>
        <nameOfIssuer>APPLE INC</nameOfIssuer>
        <titleOfClass>COM</titleOfClass>
        <cusip>037833100</cusip>
        <value>99999</value>
        <shrsOrPrnAmt><sshPrnamt>50000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
        <putCall>Put</putCall>
      </infoTable>
      <infoTable>
        <nameOfIssuer>BIOTECH CO</nameOfIssuer>
        <titleOfClass>COM</titleOfClass>
        <cusip>999888777</cusip>
        <value>2000</value>
        <shrsOrPrnAmt><sshPrnamt>10000</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt>
      </infoTable>
    </informationTable>
    """
    df = parse_13f_infotable_xml(xml_sample)
    assert len(df) == 2
    aapl = df[df["cusip"] == "037833100"].iloc[0]
    assert np.isclose(aapl["value_usd_k"], 8000.0)
    assert np.isclose(aapl["shares"], 40000.0)


def test_tfidf_reduces_passive_giant_share_and_builds_valid_graphs() -> None:
    """Verify TF-IDF strictly reduces passive-giant energy share and graphs are connected/symmetric."""
    holdings = _make_synthetic_13f_holdings(seed=42)
    g0, g1, s_diag = build_13f_stock_graphs(
        holdings, group_sizes=(22, 6, 6, 6), top_k=5, gamma=2.0
    )
    g_mgr, m_diag = build_13f_manager_graph(holdings, top_k=3, include_passive=True)

    assert s_diag["passive_energy_share_tfidf"] < s_diag["passive_energy_share_raw"]
    assert m_diag["num_managers"] == 13

    for g in (g0, g1, g_mgr):
        assert g.is_connected()
        assert np.allclose(g.weights, g.weights.T, atol=1e-12)
        assert np.all(g.weights >= 0.0)
        assert np.allclose(np.diag(g.weights), 0.0)


def test_synthetic_13f_specialist_clique_recovery() -> None:
    """Verify MacroF1 > 0.85 recovering small specialist cliques next to large index core."""
    holdings = _make_synthetic_13f_holdings(seed=7)
    _, g1, _ = build_13f_stock_graphs(
        holdings, group_sizes=(22, 6, 6, 6), top_k=5, gamma=2.0
    )

    U, _, _, sp = build_evolution_operator(g1, coin="weighted_grover")
    P = infinite_time_average(U, sp, normalization="target_degree", graph=g1)
    aff = affinity_from_transition(P)
    y_pred = cluster_affinity_spectral(aff, num_clusters=4, seed=42)
    f1 = per_community_f1_hungarian(g1.node_to_community, y_pred)
    assert f1.macro_f1 > 0.85, f"Expected MacroF1 > 0.85, got {f1.macro_f1:.3f}"
    assert f1.worst_f1 > 0.80, f"Expected WorstF1 > 0.80, got {f1.worst_f1:.3f}"

    # Manager-manager archetype recovery check
    g_mgr, _ = build_13f_manager_graph(holdings, top_k=3, include_passive=True)
    U_m, _, _, sp_m = build_evolution_operator(g_mgr, coin="weighted_grover")
    P_m = infinite_time_average(U_m, sp_m, normalization="target_degree", graph=g_mgr)
    y_m = cluster_affinity_spectral(affinity_from_transition(P_m), num_clusters=5, seed=42)
    f1_m = per_community_f1_hungarian(g_mgr.node_to_community, y_m)
    assert f1_m.macro_f1 > 0.85

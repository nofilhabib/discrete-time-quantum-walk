"""SEC EDGAR Form 13F-HR fetcher, local CSV cache, and bipartite co-ownership graph builders.

Constructs real-world structural institutional co-ownership networks from SEC Form 13F-HR
long common-equity filings across 25 curated institutional managers in 5 strategy archetypes:
  1. Passive_Giants       (3): Vanguard, BlackRock, State Street
  2. Biotech_Specialists  (5): Baker Bros, RA Capital, Perceptive, OrbiMed, RTW
  3. Tech_Tiger_Cubs      (6): Tiger Global, Coatue, Viking Global, Lone Pine, Altimeter, Whale Rock
  4. Value_Activist       (6): Berkshire Hathaway, Pershing Square, Baupost, Third Point, ValueAct, Akre
  5. Multi_Strat_Quant    (5): Citadel, Millennium, Point72, D.E. Shaw, Renaissance Technologies

Provides two bipartite projections:
  * Stock-Stock co-ownership (Stage 0 Raw vs. Stage 1 TF-IDF / concentration-weighted)
    forming a genuine multiscale network (large Index Core alongside small concentrated
    Biotech, Tech/Tiger-Cub, and Value/Activist crowded-trade cliques).
  * Manager-Manager portfolio overlap (TF-IDF-weighted cosine similarity across all CUSIPs).
"""

from __future__ import annotations

import json
import logging
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from dtqw.finance import sparsify_mst_topk
from dtqw.graph import CommunityGraph, PortOrdering, from_adjacency_matrix

logger = logging.getLogger(__name__)

DEFAULT_SEC_USER_AGENT = "TUM-Physics-DTQW-Research research@tum-dtqw.edu"
DEFAULT_13F_CACHE_PATH = Path("data") / "sec_13f_holdings.csv"


@dataclass(frozen=True)
class FilerSpec:
    """Curated SEC 13F institutional filer specification."""

    cik: int
    short_name: str
    archetype: str


ARCHETYPE_ORDER: tuple[str, ...] = (
    "Passive_Giants",
    "Biotech_Specialists",
    "Tech_Tiger_Cubs",
    "Value_Activist",
    "Multi_Strat_Quant",
)

CROWD_GROUP_ORDER: tuple[str, ...] = (
    "Index_Core",
    "Biotech_Clique",
    "Tech_Growth_Clique",
    "Value_Activist_Clique",
)

# Verified live SEC EDGAR CIKs (all confirmed with recent Form 13F-HR XML infotables).
CURATED_13F_FILERS: tuple[FilerSpec, ...] = (
    # Passive Giants (3)
    FilerSpec(102909, "Vanguard", "Passive_Giants"),
    FilerSpec(2012383, "BlackRock", "Passive_Giants"),
    FilerSpec(93751, "State Street", "Passive_Giants"),
    # Biotech Specialists (5)
    FilerSpec(1263508, "Baker Bros", "Biotech_Specialists"),
    FilerSpec(1346824, "RA Capital", "Biotech_Specialists"),
    FilerSpec(1224962, "Perceptive", "Biotech_Specialists"),
    FilerSpec(1055951, "OrbiMed", "Biotech_Specialists"),
    FilerSpec(1493215, "RTW Investments", "Biotech_Specialists"),
    # Tech / Tiger Cubs (6)
    FilerSpec(1167483, "Tiger Global", "Tech_Tiger_Cubs"),
    FilerSpec(1135730, "Coatue", "Tech_Tiger_Cubs"),
    FilerSpec(1103804, "Viking Global", "Tech_Tiger_Cubs"),
    FilerSpec(1061165, "Lone Pine", "Tech_Tiger_Cubs"),
    FilerSpec(1541617, "Altimeter", "Tech_Tiger_Cubs"),
    FilerSpec(1387322, "Whale Rock", "Tech_Tiger_Cubs"),
    # Concentrated Value / Activist (6)
    FilerSpec(1067983, "Berkshire Hathaway", "Value_Activist"),
    FilerSpec(1336528, "Pershing Square", "Value_Activist"),
    FilerSpec(1061768, "Baupost Group", "Value_Activist"),
    FilerSpec(1040273, "Third Point", "Value_Activist"),
    FilerSpec(1418814, "ValueAct", "Value_Activist"),
    FilerSpec(1112520, "Akre Capital", "Value_Activist"),
    # Multi-Strat / Quant (5)
    FilerSpec(1423053, "Citadel", "Multi_Strat_Quant"),
    FilerSpec(1273087, "Millennium", "Multi_Strat_Quant"),
    FilerSpec(1603466, "Point72", "Multi_Strat_Quant"),
    FilerSpec(1009207, "D.E. Shaw", "Multi_Strat_Quant"),
    FilerSpec(1037389, "Renaissance", "Multi_Strat_Quant"),
)


def _sec_get_bytes(url: str, user_agent: str = DEFAULT_SEC_USER_AGENT, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept-Encoding": "identity",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def parse_13f_infotable_xml(xml_bytes: bytes) -> pd.DataFrame:
    """Parse a Form 13F-HR XML information table keeping long common-equity positions only.

    Skips any row with a non-empty ``putCall`` element (options) and aggregates
    duplicate CUSIP entries by summing ``value`` and ``sshPrnamt``.
    """
    root = ET.fromstring(xml_bytes)
    rows: list[dict[str, object]] = []

    for elem in root.iter():
        if _local_tag(elem.tag) != "infotable":
            continue

        cusip = ""
        issuer = ""
        value = 0.0
        shares = 0.0
        put_call = ""

        for child in elem:
            ctag = _local_tag(child.tag)
            text = (child.text or "").strip()
            if ctag == "cusip":
                cusip = text.upper()
            elif ctag == "nameofissuer":
                issuer = " ".join(text.split())
            elif ctag == "value":
                try:
                    value = float(text.replace(",", ""))
                except ValueError:
                    value = 0.0
            elif ctag == "putcall":
                put_call = text
            elif ctag == "shrsorprnamt":
                for sub in child:
                    if _local_tag(sub.tag) == "sshprnamt":
                        try:
                            shares = float((sub.text or "").strip().replace(",", ""))
                        except ValueError:
                            shares = 0.0

        # Skip options (puts/calls) and malformed/zero-value rows
        if put_call:
            continue
        if not cusip or value <= 0.0:
            continue

        rows.append(
            {
                "cusip": cusip,
                "issuer_name": issuer,
                "raw_value": value,
                "shares": shares,
            }
        )

    if not rows:
        return pd.DataFrame(columns=["cusip", "issuer_name", "value_usd_k", "shares"])

    df = pd.DataFrame(rows)
    agg = (
        df.groupby("cusip", as_index=False)
        .agg(
            issuer_name=("issuer_name", "first"),
            raw_value=("raw_value", "sum"),
            shares=("shares", "sum"),
        )
    )
    # Post-2023 SEC 13F XML filings report `value` in whole USD dollars (older filings in $1,000s).
    # Normalize to USD thousands heuristically if median value > 1e5, while noting portfolio weights
    # p_{mi} = v_{mi} / sum_j v_{mj} are strictly scale-invariant.
    median_val = float(agg["raw_value"].median())
    scale = 1000.0 if median_val > 1e5 else 1.0
    agg["value_usd_k"] = agg["raw_value"] / scale
    return agg[["cusip", "issuer_name", "value_usd_k", "shares"]]


def _find_infotable_xml_url(
    cik: int,
    accession_number: str,
    user_agent: str = DEFAULT_SEC_USER_AGENT,
) -> str | None:
    acc_nodash = accession_number.replace("-", "")
    idx_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/index.json"
    data = json.loads(_sec_get_bytes(idx_url, user_agent=user_agent))
    items = data.get("directory", {}).get("item", [])

    xml_candidates: list[tuple[str, int]] = []
    for item in items:
        name = str(item.get("name", ""))
        low = name.lower()
        if not low.endswith(".xml") or low == "primary_doc.xml":
            continue
        size_raw = item.get("size", 0)
        try:
            size_int = int(size_raw)
        except (TypeError, ValueError):
            size_int = 0
        xml_candidates.append((name, size_int))

    if not xml_candidates:
        return None

    # Prefer filenames containing 'info' or 'table'; fall back to the largest non-primary XML.
    preferred = [c for c in xml_candidates if ("info" in c[0].lower() or "table" in c[0].lower())]
    chosen = max(preferred, key=lambda x: x[1]) if preferred else max(xml_candidates, key=lambda x: x[1])
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{chosen[0]}"


def fetch_latest_13f_for_filer(
    filer: FilerSpec,
    user_agent: str = DEFAULT_SEC_USER_AGENT,
    sleep_sec: float = 0.15,
) -> pd.DataFrame | None:
    """Fetch and parse the most recent Form 13F-HR filing for a single curated filer."""
    sub_url = f"https://data.sec.gov/submissions/CIK{filer.cik:010d}.json"
    try:
        sub_data = json.loads(_sec_get_bytes(sub_url, user_agent=user_agent))
        time.sleep(sleep_sec)
    except Exception as exc:
        logger.warning("Failed submissions lookup for %s (CIK %010d): %s", filer.short_name, filer.cik, exc)
        return None

    recent = sub_data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    accs = recent.get("accessionNumber", [])
    report_dates = recent.get("reportDate", [])

    idx = next((i for i, f in enumerate(forms) if f == "13F-HR"), None)
    if idx is None:
        logger.warning("No recent 13F-HR found for %s (CIK %010d).", filer.short_name, filer.cik)
        return None

    acc = str(accs[idx])
    report_date = str(report_dates[idx])
    try:
        xml_url = _find_infotable_xml_url(filer.cik, acc, user_agent=user_agent)
        time.sleep(sleep_sec)
        if xml_url is None:
            logger.warning("No XML infotable found for %s (%s).", filer.short_name, acc)
            return None
        xml_bytes = _sec_get_bytes(xml_url, user_agent=user_agent)
        time.sleep(sleep_sec)
        parsed = parse_13f_infotable_xml(xml_bytes)
    except Exception as exc:
        logger.warning("Failed XML fetch/parse for %s (%s): %s", filer.short_name, acc, exc)
        return None

    if parsed.empty:
        logger.warning("Parsed 0 common-equity rows for %s (%s).", filer.short_name, acc)
        return None

    total_val = float(parsed["value_usd_k"].sum())
    parsed["cik"] = f"{filer.cik:010d}"
    parsed["manager_name"] = filer.short_name
    parsed["archetype"] = filer.archetype
    parsed["report_date"] = report_date
    parsed["portfolio_weight"] = parsed["value_usd_k"] / max(total_val, 1e-12)

    return parsed[
        [
            "cik",
            "manager_name",
            "archetype",
            "report_date",
            "cusip",
            "issuer_name",
            "value_usd_k",
            "portfolio_weight",
        ]
    ]


def load_or_download_13f_holdings(
    cache_path: str | Path = DEFAULT_13F_CACHE_PATH,
    filers: Sequence[FilerSpec] = CURATED_13F_FILERS,
    user_agent: str = DEFAULT_SEC_USER_AGENT,
    sleep_sec: float = 0.15,
    force_download: bool = False,
) -> pd.DataFrame:
    """Load cached SEC Form 13F holdings CSV, or politely download from SEC EDGAR and cache."""
    path = Path(cache_path)
    if path.exists() and not force_download:
        df = pd.read_csv(path, dtype={"cik": str, "cusip": str})
        if not df.empty:
            return df

    frames: list[pd.DataFrame] = []
    for filer in filers:
        df_f = fetch_latest_13f_for_filer(filer, user_agent=user_agent, sleep_sec=sleep_sec)
        if df_f is not None and not df_f.empty:
            frames.append(df_f)

    if not frames:
        raise RuntimeError("Failed to fetch any valid 13F-HR filings from SEC EDGAR.")

    full = pd.concat(frames, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(path, index=False)
    return full


def _cosine_similarity_columns(X: np.ndarray) -> np.ndarray:
    """Compute N x N column-wise cosine similarity for non-negative matrix X (M, N)."""
    norms = np.linalg.norm(X, axis=0, keepdims=True)
    safe = np.where(norms > 1e-15, norms, 1.0)
    Xn = X / safe
    sim = Xn.T @ Xn
    sim = 0.5 * (sim + sim.T)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim


def _holdings_matrix(
    holdings: pd.DataFrame,
) -> tuple[np.ndarray, list[str], list[str], list[str], dict[str, str]]:
    """Build dense manager-by-CUSIP portfolio weight matrix P (M, S) and metadata."""
    # Ensure one row per (manager_name, cusip)
    grouped = (
        holdings.groupby(["manager_name", "archetype", "cusip"], as_index=False)
        .agg(portfolio_weight=("portfolio_weight", "sum"), issuer_name=("issuer_name", "first"))
    )

    # Order managers cleanly by archetype order then manager name
    mgr_meta = (
        grouped[["manager_name", "archetype"]]
        .drop_duplicates()
        .copy()
    )
    arch_rank = {a: idx for idx, a in enumerate(ARCHETYPE_ORDER)}
    mgr_meta["rank"] = mgr_meta["archetype"].map(lambda a: arch_rank.get(a, 99))
    mgr_meta = mgr_meta.sort_values(["rank", "manager_name"]).reset_index(drop=True)

    managers = list(mgr_meta["manager_name"])
    archetypes = list(mgr_meta["archetype"])

    pivot = grouped.pivot(index="manager_name", columns="cusip", values="portfolio_weight").fillna(0.0)
    pivot = pivot.reindex(managers)
    cusips = list(pivot.columns)
    P = pivot.to_numpy(dtype=float)

    # Canonical issuer name per CUSIP (most frequent non-empty label)
    issuer_map = (
        holdings.groupby("cusip")["issuer_name"]
        .agg(lambda s: s.value_counts().index[0] if len(s) > 0 else "")
        .to_dict()
    )
    return P, managers, archetypes, cusips, issuer_map


def select_curated_crowded_stock_universe(
    holdings: pd.DataFrame,
    group_sizes: tuple[int, int, int, int] = (44, 14, 14, 10),
) -> tuple[list[str], dict[int, list[int]], dict[int, str], list[str]]:
    """Select a multiscale curated stock universe with interpretable crowd_group labels.

    Groups (in order):
      0: ``Index_Core``           — Top stocks by Passive Giants portfolio weight (mega-cap core)
      1: ``Biotech_Clique``       — Highest specialist concentration among Biotech_Specialists
      2: ``Tech_Growth_Clique``   — Highest specialist concentration among Tech_Tiger_Cubs
      3: ``Value_Activist_Clique``— Highest conviction concentration among Value_Activist funds

    Specialist cliques exclude already-selected Index Core names and prioritize stocks held
    by >= 2 specialists in the target archetype (with fallback to highest-conviction single-fund
    holdings if fewer than ``n_group`` multi-holder names exist).
    """
    P, managers, archetypes, cusips, issuer_map = _holdings_matrix(holdings)
    M, S = P.shape
    arch_arr = np.array(archetypes)

    def _arch_stats(arch_name: str) -> tuple[np.ndarray, np.ndarray]:
        mask = arch_arr == arch_name
        if not np.any(mask):
            return np.zeros(S), np.zeros(S, dtype=int)
        sub = P[mask, :]
        return sub.sum(axis=0), (sub > 0.0).sum(axis=0)

    w_pass, h_pass = _arch_stats("Passive_Giants")
    w_bio, h_bio = _arch_stats("Biotech_Specialists")
    w_tech, h_tech = _arch_stats("Tech_Tiger_Cubs")
    w_val, h_val = _arch_stats("Value_Activist")
    w_quant, _ = _arch_stats("Multi_Strat_Quant")

    n_idx, n_bio, n_tech, n_val = group_sizes
    selected_cols: list[int] = []
    used: set[int] = set()
    communities: dict[int, list[int]] = {}
    community_names = {cid: name for cid, name in enumerate(CROWD_GROUP_ORDER)}

    # 0. Index_Core: top mega-caps held by Passive Giants (+ broad market/multi-strat ownership)
    idx_score = w_pass + 0.15 * w_quant
    idx_order = np.argsort(-idx_score)
    idx_chosen: list[int] = []
    for col in idx_order:
        if len(idx_chosen) >= n_idx:
            break
        if idx_score[col] <= 0.0:
            break
        idx_chosen.append(int(col))
        used.add(int(col))

    communities[0] = list(range(len(selected_cols), len(selected_cols) + len(idx_chosen)))
    selected_cols.extend(idx_chosen)

    # Helper for specialist cliques: require high dominance in target archetype vs. other specialists
    def _pick_specialist(
        w_target: np.ndarray,
        h_target: np.ndarray,
        w_other: np.ndarray,
        n_want: int,
    ) -> list[int]:
        dominance = w_target / (w_target + w_other + 1e-6)
        # Prefer stocks held by >= 2 specialists in the archetype, ranked by weight * dominance^2
        score = w_target * (dominance ** 2)
        chosen: list[int] = []
        for min_holders in (2, 1):
            order = np.argsort(-score)
            for col in order:
                if len(chosen) >= n_want:
                    break
                c_int = int(col)
                if c_int in used:
                    continue
                if h_target[c_int] < min_holders or w_target[c_int] <= 0.0:
                    continue
                if dominance[c_int] < 0.55 and min_holders == 2:
                    continue
                chosen.append(c_int)
                used.add(c_int)
        return chosen

    bio_chosen = _pick_specialist(w_bio, h_bio, w_tech + w_val, n_bio)
    communities[1] = list(range(len(selected_cols), len(selected_cols) + len(bio_chosen)))
    selected_cols.extend(bio_chosen)

    tech_chosen = _pick_specialist(w_tech, h_tech, w_bio + w_val, n_tech)
    communities[2] = list(range(len(selected_cols), len(selected_cols) + len(tech_chosen)))
    selected_cols.extend(tech_chosen)

    val_chosen = _pick_specialist(w_val, h_val, w_bio + w_tech, n_val)
    communities[3] = list(range(len(selected_cols), len(selected_cols) + len(val_chosen)))
    selected_cols.extend(val_chosen)

    selected_cusips = [cusips[c] for c in selected_cols]
    display_names = [issuer_map.get(c, c) or c for c in selected_cusips]
    return selected_cusips, communities, community_names, display_names


def build_13f_stock_graphs(
    holdings: pd.DataFrame,
    group_sizes: tuple[int, int, int, int] = (44, 14, 14, 10),
    top_k: int = 6,
    gamma: float = 2.0,
    port_ordering: PortOrdering = "weight_desc",
    self_loop_alpha: float = 0.0,
) -> tuple[CommunityGraph, CommunityGraph, dict[str, object]]:
    """Build Stage 0 (Raw) and Stage 1 (TF-IDF) Stock-Stock co-ownership graphs.

    Uses full-panel manager breadth ``breadth_m`` over all S downloaded CUSIPs to compute
    manager IDF ``idf_m = log(1 + S_total / breadth_m)``, ensuring universal passive index
    holders (thousands of stocks) are strongly down-weighted relative to concentrated
    specialist funds.

    Returns:
        ``(graph_stage0_raw, graph_stage1_tfidf, diagnostics)``
    """
    P_full, managers, archetypes, cusips_full, _ = _holdings_matrix(holdings)
    M, S_total = P_full.shape
    cusip_to_col = {c: idx for idx, c in enumerate(cusips_full)}

    sel_cusips, communities, community_names, display_names = select_curated_crowded_stock_universe(
        holdings, group_sizes=group_sizes
    )
    sel_idx = [cusip_to_col[c] for c in sel_cusips]
    P_sub = P_full[:, sel_idx]  # (M, N)
    N = len(sel_cusips)

    # Full-panel manager breadth & per-stock manager count
    breadth_m = np.maximum((P_full > 0.0).sum(axis=1).astype(float), 1.0)  # (M,)
    idf_m = np.log1p(float(S_total) / breadth_m)  # (M,)
    holders_i = np.maximum((P_sub > 0.0).sum(axis=0).astype(float), 1.0)  # (N,)
    idf_i = np.log1p(float(M) / holders_i)  # (N,)

    # Stage 0 (Raw): cosine similarity on raw manager portfolio weights
    sim_raw = _cosine_similarity_columns(P_sub)
    W_raw = sparsify_mst_topk(sim_raw, top_k=top_k)

    # Stage 1 (TF-IDF): down-weight ubiquitous managers and ubiquitous stocks, sharpen by gamma
    X_tfidf = (idf_m[:, np.newaxis] * P_sub) * idf_i[np.newaxis, :]
    sim_tfidf = _cosine_similarity_columns(X_tfidf)
    W_tfidf_sharp = np.maximum(sim_tfidf, 0.0) ** float(gamma)
    np.fill_diagonal(W_tfidf_sharp, 0.0)
    W_tfidf = sparsify_mst_topk(W_tfidf_sharp, top_k=top_k)

    # Measure Passive Giants share of total squared matrix energy (before vs. after TF-IDF)
    passive_mask = np.array([a == "Passive_Giants" for a in archetypes], dtype=bool)
    raw_total_sq = float(np.sum(P_sub ** 2))
    raw_passive_share = float(np.sum(P_sub[passive_mask] ** 2)) / max(raw_total_sq, 1e-15)
    tfidf_total_sq = float(np.sum(X_tfidf ** 2))
    tfidf_passive_share = float(np.sum(X_tfidf[passive_mask] ** 2)) / max(tfidf_total_sq, 1e-15)

    g0 = from_adjacency_matrix(
        weight_matrix=W_raw,
        communities=communities,
        port_ordering=port_ordering,
        self_loop_alpha=self_loop_alpha,
        node_names=display_names,
        community_names=community_names,
    )
    g1 = from_adjacency_matrix(
        weight_matrix=W_tfidf,
        communities=communities,
        port_ordering=port_ordering,
        self_loop_alpha=self_loop_alpha,
        node_names=display_names,
        community_names=community_names,
    )

    diag: dict[str, object] = {
        "num_managers": M,
        "total_cusips": S_total,
        "selected_stocks": N,
        "group_counts": {community_names[c]: len(nodes) for c, nodes in communities.items()},
        "selected_cusips": sel_cusips,
        "display_names": display_names,
        "passive_energy_share_raw": raw_passive_share,
        "passive_energy_share_tfidf": tfidf_passive_share,
        "stage0_edges": g0.num_edges,
        "stage1_edges": g1.num_edges,
    }
    return g0, g1, diag


def build_13f_manager_graph(
    holdings: pd.DataFrame,
    top_k: int = 4,
    gamma: float = 1.0,
    include_passive: bool = True,
    port_ordering: PortOrdering = "weight_desc",
    self_loop_alpha: float = 0.0,
) -> tuple[CommunityGraph, dict[str, object]]:
    """Build the Manager-Manager TF-IDF portfolio overlap graph across all CUSIPs."""
    P_full, managers, archetypes, _, _ = _holdings_matrix(holdings)
    if not include_passive:
        keep = [i for i, a in enumerate(archetypes) if a != "Passive_Giants"]
        P_full = P_full[keep, :]
        managers = [managers[i] for i in keep]
        archetypes = [archetypes[i] for i in keep]

    M, S_total = P_full.shape
    holders_j = np.maximum((P_full > 0.0).sum(axis=0).astype(float), 1.0)
    idf_j = np.log1p(float(M) / holders_j)

    Y = P_full * idf_j[np.newaxis, :]  # (M, S_total)
    # Row-wise cosine similarity across managers == column-wise cosine on Y.T
    sim_mgr = _cosine_similarity_columns(Y.T)
    W_sharp = np.maximum(sim_mgr, 0.0) ** float(gamma)
    np.fill_diagonal(W_sharp, 0.0)
    W_sparse = sparsify_mst_topk(W_sharp, top_k=top_k)

    # Map archetypes present to contiguous 0-based community IDs
    present_archs = [a for a in ARCHETYPE_ORDER if a in set(archetypes)]
    arch_to_id = {a: cid for cid, a in enumerate(present_archs)}
    communities: dict[int, list[int]] = {cid: [] for cid in range(len(present_archs))}
    for m_idx, a in enumerate(archetypes):
        communities[arch_to_id[a]].append(m_idx)
    community_names = {cid: a for cid, a in enumerate(present_archs)}

    graph = from_adjacency_matrix(
        weight_matrix=W_sparse,
        communities=communities,
        port_ordering=port_ordering,
        self_loop_alpha=self_loop_alpha,
        node_names=managers,
        community_names=community_names,
    )
    diag: dict[str, object] = {
        "num_managers": M,
        "total_cusips": S_total,
        "archetype_counts": {community_names[c]: len(nodes) for c, nodes in communities.items()},
        "num_edges": graph.num_edges,
    }
    return graph, diag

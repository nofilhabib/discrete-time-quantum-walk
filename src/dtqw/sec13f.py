"""SEC EDGAR Form 13F-HR fetcher, equity universe cleaner, and non-circular co-ownership graphs.

Constructs real-world structural institutional co-ownership networks from SEC Form 13F-HR
long common-equity filings across curated institutional managers in 5 strategy archetypes:
  1. Passive_Giants       (3): Vanguard, BlackRock, State Street
  2. Biotech_Specialists  (5): Baker Bros, RA Capital, Perceptive, OrbiMed, RTW
  3. Tech_Tiger_Cubs      (6): Tiger Global, Coatue, Viking Global, Lone Pine, Altimeter, Whale Rock
  4. Value_Activist       (6): Berkshire Hathaway, Pershing Square, Baupost, Third Point, ValueAct, Akre
  5. Multi_Strat_Quant    (5): Citadel, Millennium, Point72, D.E. Shaw, Renaissance Technologies

Hardening guarantees:
  * Enforces a single aligned ``report_date`` quarter across all filers (dropping stale filers
    transparently) and fails loudly if any required live filer fetch fails.
  * Requires a real SEC-compliant User-Agent via ``SEC_EDGAR_USER_AGENT`` during live fetches.
  * Filters strictly to true common equities (``sshPrnamtType == "SH"``, excludes convertible
    debt/principal rows and ETFs/index trusts, merges dual share classes by canonical issuer).
  * Uses explicit ``manager_idf_cosine`` (removing the mathematically inert stock-side IDF)
    and computes passive energy share *after* column L2-normalization.
  * Uses external MSCI/S&P GICS ground-truth labels (zero derivation from 13F holdings) and
    provides a 40-permutation label-permutation null test to rule out circularity.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from dtqw.finance import sparsify_mst_topk
from dtqw.graph import CommunityGraph, PortOrdering, from_adjacency_matrix

logger = logging.getLogger(__name__)

SEC_USER_AGENT_ENV_VAR = "SEC_EDGAR_USER_AGENT"
DEFAULT_13F_CACHE_PATH = Path("data") / "sec_13f_holdings.csv"
SEC_WHOLE_DOLLAR_CUTOFF_DATE = "2022-12-31"

StockLabelSource = Literal[
    "external_gics_4group",
    "external_gics_biotech",
    "external_gics_sector",
    "holdings_archetype",
]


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

EXTERNAL_GICS_4GROUP_ORDER: tuple[str, ...] = (
    "Other_Sectors",
    "Biotechnology",
    "Information_Technology",
    "Financials",
)

EXTERNAL_GICS_PROVENANCE = (
    "MSCI / S&P Global Industry Classification Standard (GICS, March 2023 revision: "
    "payment networks V/MA classified under Financials; GICS Sub-Industry 35201010 "
    "Biotechnology tracked separately from Large-Cap Pharma/Health Care). Mapped offline "
    "strictly from canonical corporate issuer CUSIP with zero derivation from 13F holdings."
)

# Verified offline external GICS ground-truth table keyed by canonical 9-char equity CUSIP.
# Format: cusip -> (ticker, gics_sector, gics_subindustry)
EXTERNAL_GICS_BY_CUSIP: dict[str, tuple[str, str, str]] = {
    # Information Technology (23)
    "67066G104": ("NVDA", "Information_Technology", "Semiconductors"),
    "037833100": ("AAPL", "Information_Technology", "Technology_Hardware"),
    "594918104": ("MSFT", "Information_Technology", "Systems_Software"),
    "11135F101": ("AVGO", "Information_Technology", "Semiconductors"),
    "595112103": ("MU", "Information_Technology", "Semiconductors"),
    "007903107": ("AMD", "Information_Technology", "Semiconductors"),
    "458140100": ("INTC", "Information_Technology", "Semiconductors"),
    "69608A108": ("PLTR", "Information_Technology", "Application_Software"),
    "17275R102": ("CSCO", "Information_Technology", "Communications_Equipment"),
    "038222105": ("AMAT", "Information_Technology", "Semiconductor_Equipment"),
    "512807306": ("LRCX", "Information_Technology", "Semiconductor_Equipment"),
    "882508104": ("TXN", "Information_Technology", "Semiconductors"),
    "697435105": ("PANW", "Information_Technology", "Systems_Software"),
    "80004C200": ("SNDK", "Information_Technology", "Technology_Hardware"),
    "G7997R103": ("STX", "Information_Technology", "Technology_Hardware"),
    "573874104": ("MRVL", "Information_Technology", "Semiconductors"),
    "874039100": ("TSM", "Information_Technology", "Semiconductors"),
    "15675D103": ("CBRS", "Information_Technology", "Semiconductors"),
    "833445109": ("SNOW", "Information_Technology", "Application_Software"),
    "N07059210": ("ASML", "Information_Technology", "Semiconductor_Equipment"),
    "78392B206": ("SKHYNIX", "Information_Technology", "Semiconductors"),
    "90138F102": ("TWLO", "Information_Technology", "Application_Software"),
    "79466L302": ("CRM", "Information_Technology", "Application_Software"),
    # Health Care — Biotechnology (GICS Sub-Industry 35201010) (15)
    "K08588103": ("ASND", "Health_Care", "Biotechnology"),
    "28036F105": ("EWTX", "Health_Care", "Biotechnology"),
    "74006W207": ("PRAX", "Health_Care", "Biotechnology"),
    "76243J105": ("RYTM", "Health_Care", "Biotechnology"),
    "76155X100": ("RVMD", "Health_Care", "Biotechnology"),
    "50015M109": ("KOD", "Health_Care", "Biotechnology"),
    "15102K100": ("CELC", "Health_Care", "Biotechnology"),
    "698955101": ("PRBL", "Health_Care", "Biotechnology"),
    "74366E102": ("PTGX", "Health_Care", "Biotechnology"),
    "00654F105": ("ADRX", "Health_Care", "Biotechnology"),
    "00773J202": ("SYRE", "Health_Care", "Biotechnology"),
    "457669307": ("INSM", "Health_Care", "Biotechnology"),
    "04016X101": ("ARGX", "Health_Care", "Biotechnology"),
    "03237H101": ("AMLX", "Health_Care", "Biotechnology"),
    "00287Y109": ("ABBV", "Health_Care", "Biotechnology"),
    # Health Care — Non-Biotech (Pharma, Tools, Managed Care) (7)
    "532457108": ("LLY", "Health_Care", "Pharmaceuticals"),
    "478160104": ("JNJ", "Health_Care", "Pharmaceuticals"),
    "91324P102": ("UNH", "Health_Care", "Managed_Health_Care"),
    "58933Y105": ("MRK", "Health_Care", "Pharmaceuticals"),
    "235851102": ("DHR", "Health_Care", "Life_Sciences_Tools"),
    "883556102": ("TMO", "Health_Care", "Life_Sciences_Tools"),
    "036752103": ("ELV", "Health_Care", "Managed_Health_Care"),
    # Financials (14)
    "46625H100": ("JPM", "Financials", "Diversified_Banks"),
    "084670702": ("BRK.B", "Financials", "Multi_Sector_Holdings"),
    "92826C839": ("V", "Financials", "Transaction_Processing"),
    "57636Q104": ("MA", "Financials", "Transaction_Processing"),
    "060505104": ("BAC", "Financials", "Diversified_Banks"),
    "617446448": ("MS", "Financials", "Investment_Banking"),
    "38141G104": ("GS", "Financials", "Investment_Banking"),
    "172967424": ("C", "Financials", "Diversified_Banks"),
    "G6683N103": ("NU", "Financials", "Diversified_Banks"),
    "615369105": ("MCO", "Financials", "Financial_Exchanges_Data"),
    "48251W104": ("KKR", "Financials", "Asset_Management"),
    "14040H105": ("COF", "Financials", "Consumer_Finance"),
    "025816109": ("AXP", "Financials", "Consumer_Finance"),
    "91529Y106": ("UNM", "Financials", "Life_Health_Insurance"),
    # Communication Services (6)
    "02079K305": ("GOOGL", "Communication_Services", "Interactive_Media"),
    "30303M102": ("META", "Communication_Services", "Interactive_Media"),
    "64110L106": ("NFLX", "Communication_Services", "Movies_Entertainment"),
    "81141R100": ("SE", "Communication_Services", "Interactive_Home_Entertainment"),
    "538034109": ("LYV", "Communication_Services", "Movies_Entertainment"),
    "530909308": ("LLYVA", "Communication_Services", "Movies_Entertainment"),
    # Consumer Discretionary (6)
    "023135106": ("AMZN", "Consumer_Discretionary", "Broadline_Retail"),
    "88160R101": ("TSLA", "Consumer_Discretionary", "Automobile_Manufacturers"),
    "437076102": ("HD", "Consumer_Discretionary", "Home_Improvement_Retail"),
    "146869102": ("CVNA", "Consumer_Discretionary", "Automotive_Retail"),
    "58733R102": ("MELI", "Consumer_Discretionary", "Broadline_Retail"),
    "76131D103": ("QSR", "Consumer_Discretionary", "Restaurants"),
    # Industrials (5)
    "149123101": ("CAT", "Industrials", "Construction_Machinery"),
    "75513E101": ("RTX", "Industrials", "Aerospace_Defense"),
    "369604301": ("GE", "Industrials", "Aerospace_Defense"),
    "36828A101": ("GEV", "Industrials", "Heavy_Electrical_Equipment"),
    "90353T100": ("UBER", "Industrials", "Passenger_Ground_Transportation"),
    # Consumer Staples (4)
    "931142103": ("WMT", "Consumer_Staples", "Consumer_Staples_Merchandise_Retail"),
    "742718109": ("PG", "Consumer_Staples", "Household_Products"),
    "22160K105": ("COST", "Consumer_Staples", "Consumer_Staples_Merchandise_Retail"),
    "191216100": ("KO", "Consumer_Staples", "Soft_Drinks"),
    # Energy (2)
    "30233Q108": ("XOM", "Energy", "Integrated_Oil_Gas"),
    "166764100": ("CVX", "Energy", "Integrated_Oil_Gas"),
}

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

_ETF_NAME_RE = re.compile(
    r"(?:\bETF\b|\bISHARES\b|\bSPDR\b|\bVANGUARD\b|\bPROSHARES\b|\bVANECK\b|"
    r"\bWISDOMTREE\b|\bDIREXION\b|\bSELECT SECTOR\b|\bINVESCO QQQ\b|\bINVESCO EXCH|"
    r"\bSCHWAB STRATEGIC\b|\bFIRST TRUST\b|\bGLOBAL X\b|\bARK ETF\b|\bROUNDHILL\b|"
    r"\bINDEX FDS\b|\bINDEX TR\b|\bEXCHANGE TRADED\b|\bMUN BD FDS\b|\bGOLD TR\b|"
    r"\bBITCOIN TRUST\b|\bETHEREUM TR\b|\bALGER ETF\b)",
    re.IGNORECASE,
)
_REIT_EXEMPT_RE = re.compile(
    r"(?:REALTY TRUST|PROPERTY TRUST|MORTGAGE TRUST)",
    re.IGNORECASE,
)


def _resolve_sec_user_agent(user_agent: str | None = None) -> str:
    """Resolve a SEC-compliant User-Agent from argument or ``SEC_EDGAR_USER_AGENT`` env var."""
    ua = (user_agent if user_agent is not None else os.environ.get(SEC_USER_AGENT_ENV_VAR, "")).strip()
    if not ua:
        raise ValueError(
            f"Live SEC EDGAR fetches require a descriptive User-Agent header "
            f"(e.g., 'YourName YourInstitution contact@domain.edu'). "
            f"Set the {SEC_USER_AGENT_ENV_VAR} environment variable or pass `user_agent=...`."
        )
    return ua


def _sec_get_bytes(url: str, user_agent: str | None = None, timeout: float = 30.0) -> bytes:
    resolved_ua = _resolve_sec_user_agent(user_agent)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": resolved_ua,
            "Accept-Encoding": "identity",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def parse_13f_infotable_xml(
    xml_bytes: bytes,
    report_date: str | None = None,
) -> pd.DataFrame:
    """Parse a Form 13F-HR XML information table keeping long common-equity ``SH`` positions only.

    Filtering & unit rules:
      * Skips any row with a non-empty ``putCall`` element (puts/calls).
      * Strictly requires ``sshPrnamtType == "SH"`` (excludes ``"PRN"`` debt/convertible notes).
      * Aggregates duplicate CUSIP entries by summing ``value`` and ``sshPrnamt``.
      * Normalizes ``value`` to USD thousands using SEC schema rules (post-2023 Form 13F XML
        for ``report_date >= "2022-12-31"`` reports whole USD; pre-2023 reports $1,000s),
        cross-checked against median implied share price ``raw_value / shares`` so filers
        who submit legacy $1,000s (e.g., Baupost) are never erroneously divided by 1,000 twice.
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
        share_type = ""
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
                    stag = _local_tag(sub.tag)
                    stext = (sub.text or "").strip()
                    if stag == "sshprnamt":
                        try:
                            shares = float(stext.replace(",", ""))
                        except ValueError:
                            shares = 0.0
                    elif stag == "sshprnamttype":
                        share_type = stext.upper()

        # Skip options (puts/calls), non-SH debt/principal rows, and malformed/zero-value rows
        if put_call:
            continue
        if share_type != "SH":
            continue
        if not cusip or value <= 0.0:
            continue

        rows.append(
            {
                "cusip": cusip,
                "issuer_name": issuer,
                "raw_value": value,
                "shares": shares,
                "share_type": share_type,
            }
        )

    if not rows:
        return pd.DataFrame(columns=["cusip", "issuer_name", "value_usd_k", "shares", "share_type"])

    df = pd.DataFrame(rows)
    agg = (
        df.groupby("cusip", as_index=False)
        .agg(
            issuer_name=("issuer_name", "first"),
            raw_value=("raw_value", "sum"),
            shares=("shares", "sum"),
            share_type=("share_type", "first"),
        )
    )

    # Determine whether raw <value> is in whole USD (scale=1000.0) or $1,000s (scale=1.0).
    # SEC Form 13F schema rule: filings for report_date >= 2022-12-31 report whole USD.
    # Cross-check with implied share price (raw_value / shares): whole USD gives ~$10-$500/sh,
    # whereas $1,000s gives ~$0.01-$0.50/sh. This catches non-compliant filers like Baupost
    # without relying on portfolio-size magnitude guesses.
    schema_whole_usd = (
        report_date is not None and str(report_date) >= SEC_WHOLE_DOLLAR_CUTOFF_DATE
    )
    pos_shares = agg["shares"] > 0.0
    if bool(pos_shares.any()):
        implied_px = float((agg.loc[pos_shares, "raw_value"] / agg.loc[pos_shares, "shares"]).median())
        if implied_px < 1.0:
            scale = 1.0
            if schema_whole_usd:
                logger.warning(
                    "Post-2023 filing (report_date=%s) has median raw_value/shares=%.4f < 1.0; "
                    "treating <value> as legacy USD thousands (scale=1.0) rather than whole USD.",
                    report_date,
                    implied_px,
                )
        else:
            scale = 1000.0
    else:
        scale = 1000.0 if schema_whole_usd else 1.0

    agg["value_usd_k"] = agg["raw_value"] / scale
    return agg[["cusip", "issuer_name", "value_usd_k", "shares", "share_type"]]


def _find_infotable_xml_url(
    cik: int,
    accession_number: str,
    user_agent: str | None = None,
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
    user_agent: str | None = None,
    sleep_sec: float = 0.15,
    target_report_date: str | None = None,
    strict: bool = True,
) -> pd.DataFrame | None:
    """Fetch and parse a Form 13F-HR filing for a single curated filer.

    Args:
        target_report_date: Optional ``YYYY-MM-DD`` quarter-end date to enforce quarter
            alignment across filers. If ``None``, fetches the latest ``13F-HR`` filing.
        strict: If True (default), raises ``RuntimeError`` on any network/parse/missing-filing
            error instead of silently returning ``None``.
    """
    resolved_ua = _resolve_sec_user_agent(user_agent)
    sub_url = f"https://data.sec.gov/submissions/CIK{filer.cik:010d}.json"
    try:
        sub_data = json.loads(_sec_get_bytes(sub_url, user_agent=resolved_ua))
        time.sleep(sleep_sec)
    except Exception as exc:
        msg = f"Failed submissions lookup for {filer.short_name} (CIK {filer.cik:010d}): {exc}"
        if strict:
            raise RuntimeError(msg) from exc
        logger.warning(msg)
        return None

    recent = sub_data.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    accs = recent.get("accessionNumber", [])
    report_dates = recent.get("reportDate", [])

    idx: int | None = None
    for i, f in enumerate(forms):
        if f != "13F-HR":
            continue
        if target_report_date is None or str(report_dates[i]) == str(target_report_date):
            idx = i
            break

    if idx is None:
        msg = (
            f"No 13F-HR found for {filer.short_name} (CIK {filer.cik:010d})"
            + (f" matching report_date={target_report_date}" if target_report_date else "")
        )
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)
        return None

    acc = str(accs[idx])
    report_date = str(report_dates[idx])
    try:
        xml_url = _find_infotable_xml_url(filer.cik, acc, user_agent=resolved_ua)
        time.sleep(sleep_sec)
        if xml_url is None:
            raise RuntimeError(f"No XML infotable found for {filer.short_name} ({acc}).")
        xml_bytes = _sec_get_bytes(xml_url, user_agent=resolved_ua)
        time.sleep(sleep_sec)
        parsed = parse_13f_infotable_xml(xml_bytes, report_date=report_date)
    except Exception as exc:
        msg = f"Failed XML fetch/parse for {filer.short_name} ({acc}): {exc}"
        if strict:
            raise RuntimeError(msg) from exc
        logger.warning(msg)
        return None

    if parsed.empty:
        msg = f"Parsed 0 common-equity SH rows for {filer.short_name} ({acc})."
        if strict:
            raise RuntimeError(msg)
        logger.warning(msg)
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
            "share_type",
        ]
    ]


def align_13f_reporting_quarter(
    holdings: pd.DataFrame,
    target_report_date: str | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Enforce a single common ``report_date`` quarter across all filers in ``holdings``.

    When ``target_report_date`` is ``None``, selects the modal reporting quarter across
    distinct managers (tie-breaking by most recent date). Any stale/mismatched filers are
    dropped transparently with an explicit warning and returned in ``info["dropped_stale_filers"]``.
    """
    if holdings.empty:
        raise ValueError("holdings DataFrame is empty.")
    if "report_date" not in holdings.columns:
        raise ValueError("holdings DataFrame must contain a 'report_date' column.")

    mgr_dates = (
        holdings[["manager_name", "report_date"]]
        .drop_duplicates()
        .copy()
    )
    # If any manager appears with multiple dates, check per-manager latest or target
    counts = mgr_dates.groupby("report_date")["manager_name"].nunique()
    if target_report_date is None:
        max_cnt = int(counts.max())
        candidates = sorted(str(d) for d, c in counts.items() if int(c) == max_cnt)
        aligned_date = candidates[-1]
    else:
        aligned_date = str(target_report_date)

    aligned = holdings[holdings["report_date"].astype(str) == aligned_date].copy()
    if aligned.empty:
        raise ValueError(
            f"No holdings match target_report_date={aligned_date!r} "
            f"(available: {sorted(str(d) for d in counts.index)})."
        )

    aligned_mgrs = set(aligned["manager_name"].unique())
    dropped_stale: dict[str, str] = {}
    for _, row in mgr_dates.iterrows():
        m = str(row["manager_name"])
        d = str(row["report_date"])
        if m not in aligned_mgrs:
            dropped_stale[m] = d

    if dropped_stale:
        logger.warning(
            "Aligned 13F panel to single quarter %s (%d filers); dropped %d stale filer(s): %s",
            aligned_date,
            len(aligned_mgrs),
            len(dropped_stale),
            dropped_stale,
        )

    info: dict[str, object] = {
        "aligned_report_date": aligned_date,
        "num_aligned_filers": len(aligned_mgrs),
        "num_dropped_stale_filers": len(dropped_stale),
        "dropped_stale_filers": dropped_stale,
        "quarter_filer_counts_raw": {str(k): int(v) for k, v in counts.items()},
    }
    return aligned.reset_index(drop=True), info


def _normalize_issuer_base_name(name: str) -> str:
    """Normalize corporate issuer name to group dual share classes of the same issuer."""
    u = re.sub(r"[^A-Z0-9 ]+", " ", str(name).upper()).strip()
    u = re.sub(r"\s+", " ", u)
    for suf in (
        " CL A",
        " CL B",
        " CL C",
        " SER A",
        " SER B",
        " SER C",
        " COM",
        " NEW",
        " DEL",
        " FORMERLY",
    ):
        if u.endswith(suf):
            u = u[: -len(suf)].strip()
    return u


def _is_etf_or_fund_issuer(issuer_name: str) -> bool:
    """Return True iff ``issuer_name`` identifies an ETF, index trust, or fund (excluding REITs)."""
    s = str(issuer_name or "")
    return bool(_ETF_NAME_RE.search(s)) and not bool(_REIT_EXEMPT_RE.search(s))


def _is_debt_cusip(cusip: str) -> bool:
    """Return True iff 9-char CUSIP uses alphabetic fixed-income/convertible issue codes (pos 6:8)."""
    c = str(cusip).strip().upper()
    return len(c) == 9 and (not c[6:8].isdigit())


def clean_13f_equity_universe(
    holdings: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Filter a 13F holdings panel to true common equities and merge dual share classes.

    Steps:
      1. If ``share_type`` column exists, keep strictly ``share_type == "SH"``.
      2. Exclude debt/convertible-note CUSIPs (alphabetic ANSI X9.6 issue codes in pos 6:8).
      3. Exclude ETFs and index/commodity trusts (e.g., iShares, SPDR S&P 500) while
         preserving corporate REITs.
      4. Merge dual share classes of the same corporate issuer (identical 6-char CUSIP
         issuer prefix and normalized issuer base name, e.g., Alphabet GOOG/GOOGL,
         Liberty Live, Berkshire A/B) onto the primary highest-weight canonical CUSIP.
      5. Re-normalize each manager's ``portfolio_weight`` to sum to 1.0 over true equities.
    """
    df = holdings.copy()
    n_rows_in = len(df)

    # 1. Share-type filter (when present)
    n_non_sh = 0
    if "share_type" in df.columns:
        is_sh = df["share_type"].astype(str).str.upper() == "SH"
        n_non_sh = int((~is_sh).sum())
        df = df[is_sh].copy()

    # 2. Fixed-income / convertible-note CUSIP filter
    is_debt = df["cusip"].astype(str).map(_is_debt_cusip)
    n_debt_rows = int(is_debt.sum())
    df = df[~is_debt].copy()

    # 3. ETF / index trust filter
    is_etf = df["issuer_name"].fillna("").map(_is_etf_or_fund_issuer)
    n_etf_rows = int(is_etf.sum())
    df = df[~is_etf].copy()

    if df.empty:
        raise ValueError("No true common-equity rows remain after filtering debt and ETFs.")

    # 4. Merge dual share classes by (cusip[:6], normalized issuer base name)
    c_name = (
        df.groupby("cusip")["issuer_name"]
        .agg(lambda s: s.value_counts().index[0] if len(s) > 0 else "")
        .to_dict()
    )
    c_weight = df.groupby("cusip")["portfolio_weight"].sum().to_dict()

    groups: dict[tuple[str, str], list[str]] = {}
    for cusip, iname in c_name.items():
        c_str = str(cusip).strip().upper()
        key = (c_str[:6], _normalize_issuer_base_name(iname))
        groups.setdefault(key, []).append(c_str)

    cusip_remap: dict[str, str] = {}
    merged_examples: list[tuple[str, list[str]]] = []
    for clist in groups.values():
        canon = max(clist, key=lambda c: float(c_weight.get(c, 0.0)))
        for c in clist:
            cusip_remap[c] = canon
        if len(clist) > 1:
            merged_examples.append((canon, sorted(clist)))

    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper().map(cusip_remap)

    group_cols = [c for c in ("cik", "manager_name", "archetype", "report_date", "cusip") if c in df.columns]
    agg_spec: dict[str, tuple[str, str]] = {
        "issuer_name": ("issuer_name", "first"),
        "value_usd_k": ("value_usd_k", "sum"),
        "portfolio_weight": ("portfolio_weight", "sum"),
    }
    if "share_type" in df.columns:
        agg_spec["share_type"] = ("share_type", "first")

    df = df.groupby(group_cols, as_index=False).agg(**agg_spec)

    # 5. Renormalize portfolio weights per manager over cleaned equities
    tot_w = df.groupby("manager_name")["portfolio_weight"].transform("sum")
    df["portfolio_weight"] = np.where(tot_w > 0.0, df["portfolio_weight"] / tot_w, 0.0)

    info: dict[str, object] = {
        "rows_in": n_rows_in,
        "rows_out": len(df),
        "non_sh_rows_dropped": n_non_sh,
        "debt_cusip_rows_dropped": n_debt_rows,
        "etf_rows_dropped": n_etf_rows,
        "dual_class_groups_merged": len(merged_examples),
        "unique_equities_out": int(df["cusip"].nunique()),
    }
    return df, info


def load_or_download_13f_holdings(
    cache_path: str | Path = DEFAULT_13F_CACHE_PATH,
    filers: Sequence[FilerSpec] = CURATED_13F_FILERS,
    user_agent: str | None = None,
    sleep_sec: float = 0.15,
    force_download: bool = False,
    target_report_date: str | None = None,
    strict: bool = True,
    align_quarter: bool = True,
) -> pd.DataFrame:
    """Load cached SEC Form 13F holdings CSV, or download strictly from SEC EDGAR and cache.

    During live downloads, requires ``SEC_EDGAR_USER_AGENT`` (or explicit ``user_agent``)
    and fails loudly if any required filer fetch fails when ``strict=True`` (never silently
    caching a partial panel). Enforces a single aligned reporting quarter when
    ``align_quarter=True``.
    """
    path = Path(cache_path)
    if path.exists() and not force_download:
        df = pd.read_csv(path, dtype={"cik": str, "cusip": str})
        if not df.empty:
            if align_quarter and "report_date" in df.columns:
                df, _ = align_13f_reporting_quarter(df, target_report_date=target_report_date)
            return df

    resolved_ua = _resolve_sec_user_agent(user_agent)
    frames: list[pd.DataFrame] = []
    failed: list[str] = []

    for filer in filers:
        try:
            df_f = fetch_latest_13f_for_filer(
                filer,
                user_agent=resolved_ua,
                sleep_sec=sleep_sec,
                target_report_date=target_report_date,
                strict=strict,
            )
        except Exception as exc:
            if strict:
                failed.append(f"{filer.short_name} ({exc})")
                continue
            df_f = None
        if df_f is not None and not df_f.empty:
            frames.append(df_f)
        else:
            failed.append(filer.short_name)

    if strict and failed:
        raise RuntimeError(
            f"Failed to fetch {len(failed)}/{len(filers)} required 13F-HR filings: {failed}. "
            "Refusing to cache a partial panel."
        )
    if not frames:
        raise RuntimeError("Failed to fetch any valid 13F-HR filings from SEC EDGAR.")

    full = pd.concat(frames, ignore_index=True)
    if align_quarter:
        full, align_info = align_13f_reporting_quarter(full, target_report_date=target_report_date)
        if strict and int(align_info["num_dropped_stale_filers"]) > 0:  # type: ignore[arg-type]
            raise RuntimeError(
                f"Downloaded 13F filings do not share a single quarter "
                f"(aligned={align_info['aligned_report_date']}, "
                f"stale={align_info['dropped_stale_filers']})."
            )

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


def manager_idf_cosine(
    P_sub: np.ndarray,
    idf_m: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Manager-IDF-weighted stock-stock cosine similarity and column-normalized matrix.

    Explicitly omits the mathematically inert stock-side ``idf_i`` (which cancels identically
    under column L2-normalization). Applies ``X_{mi} = idf_m * P_{mi}``, normalizes each
    column to unit L2 norm ``X_norm[:, i] = X[:, i] / ||X[:, i]||_2``, and returns
    ``(sim = X_norm^T X_norm, X_norm)`` with zero diagonal.
    """
    X = idf_m[:, np.newaxis] * np.asarray(P_sub, dtype=float)
    norms = np.linalg.norm(X, axis=0, keepdims=True)
    safe = np.where(norms > 1e-15, norms, 1.0)
    X_norm = X / safe
    sim = X_norm.T @ X_norm
    sim = 0.5 * (sim + sim.T)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim, X_norm


def _holdings_matrix(
    holdings: pd.DataFrame,
) -> tuple[np.ndarray, list[str], list[str], list[str], dict[str, str]]:
    """Build dense manager-by-CUSIP portfolio weight matrix P (M, S) and metadata."""
    grouped = (
        holdings.groupby(["manager_name", "archetype", "cusip"], as_index=False)
        .agg(portfolio_weight=("portfolio_weight", "sum"), issuer_name=("issuer_name", "first"))
    )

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

    issuer_map = (
        holdings.groupby("cusip")["issuer_name"]
        .agg(lambda s: s.value_counts().index[0] if len(s) > 0 else "")
        .to_dict()
    )
    return P, managers, archetypes, cusips, issuer_map


def _build_external_gics_partition(
    cusips: Sequence[str],
    label_source: Literal["external_gics_4group", "external_gics_biotech", "external_gics_sector"],
) -> tuple[dict[int, list[int]], dict[int, str]]:
    """Assign non-circular external MSCI/S&P GICS community labels to canonical CUSIPs."""
    raw_labels: list[str] = []
    for c in cusips:
        if c not in EXTERNAL_GICS_BY_CUSIP:
            raise KeyError(f"CUSIP {c!r} missing from EXTERNAL_GICS_BY_CUSIP.")
        _, sector, subind = EXTERNAL_GICS_BY_CUSIP[c]
        if label_source == "external_gics_biotech":
            raw_labels.append("Biotechnology" if subind == "Biotechnology" else "Non_Biotech")
        elif label_source == "external_gics_4group":
            if subind == "Biotechnology":
                raw_labels.append("Biotechnology")
            elif sector in ("Information_Technology", "Financials"):
                raw_labels.append(sector)
            else:
                raw_labels.append("Other_Sectors")
        elif label_source == "external_gics_sector":
            raw_labels.append(sector)
        else:
            raise ValueError(f"Unsupported external GICS label_source: {label_source!r}")

    if label_source == "external_gics_4group":
        ordered_groups = [g for g in EXTERNAL_GICS_4GROUP_ORDER if g in set(raw_labels)]
    elif label_source == "external_gics_biotech":
        ordered_groups = [g for g in ("Non_Biotech", "Biotechnology") if g in set(raw_labels)]
    else:
        ordered_groups = sorted(set(raw_labels))

    communities: dict[int, list[int]] = {}
    community_names: dict[int, str] = {}
    for cid, gname in enumerate(ordered_groups):
        communities[cid] = [i for i, lbl in enumerate(raw_labels) if lbl == gname]
        community_names[cid] = gname
    return communities, community_names


def select_curated_crowded_stock_universe(
    holdings: pd.DataFrame,
    group_sizes: tuple[int, int, int, int] = (44, 14, 14, 10),
    dominance_threshold: float = 0.55,
) -> tuple[list[str], dict[int, list[int]], dict[int, str], list[str]]:
    """Select a multiscale curated stock universe (legacy holdings-derived rule for synthetic panels).

    Enforces ``dominance >= dominance_threshold`` uniformly for both multi-holder (``>= 2``)
    and single-holder (``>= 1``) specialist fallbacks. On real SEC 13F panels, prefer
    external GICS labels in ``build_13f_stock_graphs(..., label_source='external_gics_4group')``
    to eliminate holdings-to-label circularity.
    """
    P, managers, archetypes, cusips, issuer_map = _holdings_matrix(holdings)
    _, S = P.shape
    arch_arr = np.array(archetypes)

    def _arch_stats(arch_name: str) -> tuple[np.ndarray, np.ndarray]:
        mask = arch_arr == arch_name
        if not np.any(mask):
            return np.zeros(S), np.zeros(S, dtype=int)
        sub = P[mask, :]
        return sub.sum(axis=0), (sub > 0.0).sum(axis=0)

    w_pass, _ = _arch_stats("Passive_Giants")
    w_bio, h_bio = _arch_stats("Biotech_Specialists")
    w_tech, h_tech = _arch_stats("Tech_Tiger_Cubs")
    w_val, h_val = _arch_stats("Value_Activist")
    w_quant, _ = _arch_stats("Multi_Strat_Quant")

    n_idx, n_bio, n_tech, n_val = group_sizes
    selected_cols: list[int] = []
    used: set[int] = set()
    communities: dict[int, list[int]] = {}
    community_names = {cid: name for cid, name in enumerate(CROWD_GROUP_ORDER)}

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

    def _pick_specialist(
        w_target: np.ndarray,
        h_target: np.ndarray,
        w_other: np.ndarray,
        n_want: int,
    ) -> list[int]:
        dominance = w_target / (w_target + w_other + 1e-6)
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
                # Enforce dominance uniformly for both multi-holder and single-holder fallbacks
                if dominance[c_int] < dominance_threshold:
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
    target_report_date: str | None = None,
    label_source: StockLabelSource = "external_gics_4group",
) -> tuple[CommunityGraph, CommunityGraph, dict[str, object]]:
    """Build Stage 0 (Raw) and Stage 1 (``manager_idf_cosine``) Stock-Stock co-ownership graphs.

    Hardened pipeline:
      1. Aligns ``holdings`` to a single common ``report_date`` quarter.
      2. Cleans to true common equities (removes non-``SH``/debt CUSIPs and ETFs; merges
         dual share classes onto canonical issuer CUSIPs).
      3. Computes ``manager_idf_cosine`` using full-panel manager breadth
         ``idf_m = log(1 + S_total / breadth_m)`` (removing mathematically inert ``idf_i``).
      4. Measures Passive Giants energy share *after* column L2-normalization.
      5. Assigns non-circular external MSCI/S&P GICS labels from ``EXTERNAL_GICS_BY_CUSIP``
         (zero dependence on 13F holdings or manager archetypes; synthetic test panels with
         0 external CUSIP overlap fall back to synthetic labels with a warning).

    Returns:
        ``(graph_stage0_raw, graph_stage1_manager_idf, diagnostics)``
    """
    aligned_df, align_info = align_13f_reporting_quarter(
        holdings, target_report_date=target_report_date
    )
    cleaned_df, clean_info = clean_13f_equity_universe(aligned_df)

    P_full, managers, archetypes, cusips_full, issuer_map = _holdings_matrix(cleaned_df)
    M, S_total = P_full.shape
    cusip_to_col = {c: idx for idx, c in enumerate(cusips_full)}

    # Check overlap with external GICS universe (completely independent of manager archetypes!)
    external_present = [c for c in EXTERNAL_GICS_BY_CUSIP if c in cusip_to_col]
    effective_label_source: str = label_source

    if label_source != "holdings_archetype" and len(external_present) > 0:
        # Archetype-free selection & non-circular external GICS ground truth
        sel_cusips = external_present
        communities, community_names = _build_external_gics_partition(sel_cusips, label_source)
        # Reorder stocks cleanly by community block for interpretable heatmap layout
        reordered_idx = [i for cid in sorted(communities.keys()) for i in communities[cid]]
        sel_cusips = [sel_cusips[i] for i in reordered_idx]
        communities, community_names = _build_external_gics_partition(sel_cusips, label_source)
        display_names = [
            f"{EXTERNAL_GICS_BY_CUSIP[c][0]} ({issuer_map.get(c, c)})" for c in sel_cusips
        ]
        external_coverage = 1.0
        label_provenance = EXTERNAL_GICS_PROVENANCE
    else:
        if label_source != "holdings_archetype":
            warnings.warn(
                "No CUSIPs matched EXTERNAL_GICS_BY_CUSIP (synthetic/unmapped panel detected); "
                "falling back to holdings_archetype selection/labels.",
                UserWarning,
                stacklevel=2,
            )
            effective_label_source = "holdings_archetype_synthetic_fallback"
        sel_cusips, communities, community_names, display_names = select_curated_crowded_stock_universe(
            cleaned_df, group_sizes=group_sizes
        )
        external_coverage = 0.0
        label_provenance = "holdings_archetype (synthetic or legacy fallback)"

    sel_idx = [cusip_to_col[c] for c in sel_cusips]
    P_sub = P_full[:, sel_idx]  # (M, N)
    N = len(sel_cusips)

    # Full-panel manager breadth -> manager-IDF only (no inert stock-side idf_i!)
    breadth_m = np.maximum((P_full > 0.0).sum(axis=1).astype(float), 1.0)  # (M,)
    idf_m = np.log1p(float(S_total) / breadth_m)  # (M,)

    # Stage 0 (Raw): cosine similarity on raw manager portfolio weights (post-norm columns)
    raw_norms = np.linalg.norm(P_sub, axis=0, keepdims=True)
    P_raw_norm = P_sub / np.where(raw_norms > 1e-15, raw_norms, 1.0)
    sim_raw = P_raw_norm.T @ P_raw_norm
    sim_raw = np.clip(0.5 * (sim_raw + sim_raw.T), 0.0, 1.0)
    np.fill_diagonal(sim_raw, 0.0)
    W_raw = sparsify_mst_topk(sim_raw, top_k=top_k)

    # Stage 1 (Manager-IDF Cosine): explicit manager_idf_cosine sharpened by gamma
    sim_midf, X_midf_norm = manager_idf_cosine(P_sub, idf_m)
    W_midf_sharp = np.maximum(sim_midf, 0.0) ** float(gamma)
    np.fill_diagonal(W_midf_sharp, 0.0)
    W_midf = sparsify_mst_topk(W_midf_sharp, top_k=top_k)

    # Measure Passive Giants squared energy share *after* column L2-normalization
    passive_mask = np.array([a == "Passive_Giants" for a in archetypes], dtype=bool)
    raw_passive_share = float(np.sum(P_raw_norm[passive_mask] ** 2)) / max(
        float(np.sum(P_raw_norm ** 2)), 1e-15
    )
    midf_passive_share = float(np.sum(X_midf_norm[passive_mask] ** 2)) / max(
        float(np.sum(X_midf_norm ** 2)), 1e-15
    )

    g0 = from_adjacency_matrix(
        weight_matrix=W_raw,
        communities=communities,
        port_ordering=port_ordering,
        self_loop_alpha=self_loop_alpha,
        node_names=display_names,
        community_names=community_names,
    )
    g1 = from_adjacency_matrix(
        weight_matrix=W_midf,
        communities=communities,
        port_ordering=port_ordering,
        self_loop_alpha=self_loop_alpha,
        node_names=display_names,
        community_names=community_names,
    )

    diag: dict[str, object] = {
        "transform_name": "manager_idf_cosine",
        "num_managers": M,
        "total_cusips": S_total,
        "selected_stocks": N,
        "group_counts": {community_names[c]: len(nodes) for c, nodes in communities.items()},
        "selected_cusips": sel_cusips,
        "display_names": display_names,
        "label_source": effective_label_source,
        "label_provenance": label_provenance,
        "external_label_coverage": external_coverage,
        "passive_energy_share_raw": raw_passive_share,
        "passive_energy_share_manager_idf": midf_passive_share,
        # Backward-compatible key now pointing to honest post-normalization manager-IDF share
        "passive_energy_share_tfidf": midf_passive_share,
        "stage0_edges": g0.num_edges,
        "stage1_edges": g1.num_edges,
        "quarter_alignment": align_info,
        "equity_cleaning": clean_info,
    }
    if external_coverage == 1.0:
        bio_comms, bio_names = _build_external_gics_partition(sel_cusips, "external_gics_biotech")
        sec_comms, sec_names = _build_external_gics_partition(sel_cusips, "external_gics_sector")
        diag["external_biotech_group_counts"] = {
            bio_names[c]: len(nodes) for c, nodes in bio_comms.items()
        }
        diag["external_full_gics_sector_counts"] = {
            sec_names[c]: len(nodes) for c, nodes in sec_comms.items()
        }
    return g0, g1, diag


def build_13f_manager_graph(
    holdings: pd.DataFrame,
    top_k: int = 4,
    gamma: float = 1.0,
    include_passive: bool = True,
    port_ordering: PortOrdering = "weight_desc",
    self_loop_alpha: float = 0.0,
    target_report_date: str | None = None,
) -> tuple[CommunityGraph, dict[str, object]]:
    """Build the Manager-Manager IDF-weighted portfolio overlap graph on aligned true equities."""
    aligned_df, align_info = align_13f_reporting_quarter(
        holdings, target_report_date=target_report_date
    )
    cleaned_df, clean_info = clean_13f_equity_universe(aligned_df)

    P_full, managers, archetypes, _, _ = _holdings_matrix(cleaned_df)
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
        "quarter_alignment": align_info,
        "equity_cleaning": clean_info,
    }
    return graph, diag


def run_13f_label_permutation_null_test(
    holdings: pd.DataFrame,
    n_permutations: int = 40,
    seed: int = 42,
    top_k_stock: int = 6,
    top_k_manager: int = 4,
    gamma: float = 2.0,
    target_report_date: str | None = None,
) -> dict[str, object]:
    """Run a label-permutation null test (default 40 random assignments) to rule out circularity.

    Performs three complementary checks on the aligned, cleaned true-equity 13F panel:
      1. **Archetype-shuffle invariance check on Stock-Stock external GICS graph:**
         Randomly permutes the 23 managers' archetype labels and verifies that both the
         constructed ``manager_idf_cosine`` stock graph ``W`` and the external GICS stock
         labels remain **identically invariant** (max weight diff == 0.0), proving zero
         circularity from manager archetypes.
      2. **Manager-Manager archetype permutation null test (``n_permutations``):**
         Evaluates Weighted Grover Spectral ARI against ``n_permutations`` random shuffles
         of the manager archetype labels and computes an exact permutation p-value.
      3. **Stock-Stock external GICS permutation null tests (``n_permutations``):**
         Evaluates Weighted Grover Spectral ARI against ``n_permutations`` random shuffles
         of both binary ``external_gics_biotech`` and 4-group ``external_gics_4group``
         labels, reporting observed ARI, null mean/std, and empirical p-value.
    """
    from sklearn.metrics import adjusted_rand_score

    from dtqw.metrics import affinity_from_transition, cluster_affinity_spectral
    from dtqw.szegedy import szegedy_infinite_time_average

    if n_permutations <= 0:
        raise ValueError(f"n_permutations must be >= 1, got {n_permutations}.")

    aligned_df, align_info = align_13f_reporting_quarter(
        holdings, target_report_date=target_report_date
    )
    rng = np.random.default_rng(int(seed))

    # 1. Observed Stock-Stock graphs under external GICS (4-group and binary Biotech)
    _, g_s4, _ = build_13f_stock_graphs(
        aligned_df, top_k=top_k_stock, gamma=gamma, label_source="external_gics_4group"
    )
    _, g_sb, _ = build_13f_stock_graphs(
        aligned_df, top_k=top_k_stock, gamma=gamma, label_source="external_gics_biotech"
    )

    # Check exact invariance of Stock-Stock external-GICS graph under random manager archetype shuffle
    mgr_df = aligned_df[["manager_name", "archetype"]].drop_duplicates().sort_values("manager_name")
    mgr_names = mgr_df["manager_name"].tolist()
    mgr_archs = mgr_df["archetype"].tolist()
    perm_arch_map = dict(zip(mgr_names, rng.permutation(mgr_archs)))
    df_shuffled_arch = aligned_df.copy()
    df_shuffled_arch["archetype"] = df_shuffled_arch["manager_name"].map(perm_arch_map)
    _, g_s4_shuf, _ = build_13f_stock_graphs(
        df_shuffled_arch, top_k=top_k_stock, gamma=gamma, label_source="external_gics_4group"
    )
    stock_graph_max_diff_under_arch_shuffle = float(np.max(np.abs(g_s4.weights - g_s4_shuf.weights)))
    stock_labels_identical_under_arch_shuffle = bool(
        np.array_equal(g_s4.node_to_community, g_s4_shuf.node_to_community)
    )

    # 2. Stock-Stock permutation null distributions (Weighted Grover)
    P_s4 = szegedy_infinite_time_average(g_s4, init="incoherent_ports", normalization="target_degree")
    aff_s4 = affinity_from_transition(P_s4)
    y_pred_s4 = cluster_affinity_spectral(aff_s4, num_clusters=len(g_s4.communities), seed=42)
    obs_ari_s4 = float(adjusted_rand_score(g_s4.node_to_community, y_pred_s4))

    P_sb = szegedy_infinite_time_average(g_sb, init="incoherent_ports", normalization="target_degree")
    aff_sb = affinity_from_transition(P_sb)
    y_pred_sb = cluster_affinity_spectral(aff_sb, num_clusters=len(g_sb.communities), seed=42)
    obs_ari_sb = float(adjusted_rand_score(g_sb.node_to_community, y_pred_sb))

    null_aris_s4 = np.empty(n_permutations, dtype=float)
    null_aris_sb = np.empty(n_permutations, dtype=float)
    for k in range(n_permutations):
        null_aris_s4[k] = float(
            adjusted_rand_score(rng.permutation(g_s4.node_to_community), y_pred_s4)
        )
        null_aris_sb[k] = float(
            adjusted_rand_score(rng.permutation(g_sb.node_to_community), y_pred_sb)
        )

    # 3. Manager-Manager permutation null distribution (Weighted Grover)
    g_mgr, _ = build_13f_manager_graph(aligned_df, top_k=top_k_manager, gamma=1.0)
    P_mgr = szegedy_infinite_time_average(g_mgr, init="incoherent_ports", normalization="target_degree")
    aff_mgr = affinity_from_transition(P_mgr)
    y_pred_mgr = cluster_affinity_spectral(aff_mgr, num_clusters=len(g_mgr.communities), seed=42)
    obs_ari_mgr = float(adjusted_rand_score(g_mgr.node_to_community, y_pred_mgr))

    null_aris_mgr = np.empty(n_permutations, dtype=float)
    for k in range(n_permutations):
        null_aris_mgr[k] = float(
            adjusted_rand_score(rng.permutation(g_mgr.node_to_community), y_pred_mgr)
        )

    def _pval(obs: float, nulls: np.ndarray) -> float:
        return float((1 + int(np.sum(nulls >= obs))) / (len(nulls) + 1))

    return {
        "n_permutations": int(n_permutations),
        "seed": int(seed),
        "aligned_report_date": align_info["aligned_report_date"],
        "num_aligned_filers": align_info["num_aligned_filers"],
        "external_stock_graph_max_diff_under_archetype_shuffle": stock_graph_max_diff_under_arch_shuffle,
        "external_stock_labels_invariant_under_archetype_shuffle": stock_labels_identical_under_arch_shuffle,
        "manager_archetype_null_test": {
            "observed_ari": obs_ari_mgr,
            "null_ari_mean": float(np.mean(null_aris_mgr)),
            "null_ari_std": float(np.std(null_aris_mgr)),
            "p_value": _pval(obs_ari_mgr, null_aris_mgr),
        },
        "stock_biotech_gics_null_test": {
            "observed_ari": obs_ari_sb,
            "null_ari_mean": float(np.mean(null_aris_sb)),
            "null_ari_std": float(np.std(null_aris_sb)),
            "p_value": _pval(obs_ari_sb, null_aris_sb),
        },
        "stock_4group_gics_null_test": {
            "observed_ari": obs_ari_s4,
            "null_ari_mean": float(np.mean(null_aris_s4)),
            "null_ari_std": float(np.std(null_aris_s4)),
            "p_value": _pval(obs_ari_s4, null_aris_s4),
        },
    }

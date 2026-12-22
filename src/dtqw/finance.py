"""Financial correlation network pipelines, cached US equity data, and synthetic factor models.

Provides:
  * Fixed 60-ticker, 6-sector US equity universe with local CSV caching via ``yfinance``.
  * Synthetic multi-factor return generator for controlled SNR phase-transition sweeps.
  * Three graph-construction stages:
      - Stage 0 (Untuned / Raw): positive sample Pearson correlation + MST U Top-k.
      - Stage 1 (Denoised): market-mode removal + Marchenko-Pastur RMT clipping +
        power sharpening (gamma) + MST U Top-k.
      - Stage 2 (Shrinkage Precision / Partial Correlation): Ledoit-Wolf inverse
        covariance partial correlations (default positive-clipped ``clip_zero``, with
        explicit ``abs`` sensitivity mode) + MST U Top-k.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Sequence
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from dtqw.graph import CommunityGraph, PortOrdering, from_adjacency_matrix

logger = logging.getLogger(__name__)

MarketRemovalMode = Literal["residualize", "top_eigenmode", "none"]
MPNoiseVarianceMode = Literal["unit", "laloux"]
PartialCorrNegativeMode = Literal["clip_zero", "abs"]

# Fixed universe: 60 liquid US S&P 500 equities across 6 clear GICS sectors (10 each).
US_SECTOR_UNIVERSE: dict[str, tuple[str, ...]] = {
    "Technology": ("AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "ADBE", "CSCO", "TXN", "QCOM", "AMD"),
    "Energy": ("XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "HAL"),
    "Financials": ("JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW", "AXP", "USB"),
    "Healthcare": ("UNH", "JNJ", "LLY", "ABBV", "MRK", "TMO", "ABT", "PFE", "DHR", "BMY"),
    "Utilities": ("NEE", "DUK", "SO", "D", "AEP", "EXC", "SRE", "XEL", "ED", "WEC"),
    "Consumer Staples": ("PG", "KO", "PEP", "COST", "WMT", "PM", "MDLZ", "CL", "GIS", "KMB"),
}

DEFAULT_CACHE_PATH = Path("data") / "us_sector_returns.csv"


def get_us_sector_metadata() -> tuple[list[str], dict[int, list[int]], dict[int, str]]:
    """Return ordered ticker list, 0-based community map, and community-id -> sector name map."""
    tickers: list[str] = []
    communities: dict[int, list[int]] = {}
    sector_names: dict[int, str] = {}
    offset = 0
    for cid, (sector, symbols) in enumerate(US_SECTOR_UNIVERSE.items()):
        sector_names[cid] = sector
        communities[cid] = list(range(offset, offset + len(symbols)))
        tickers.extend(symbols)
        offset += len(symbols)
    return tickers, communities, sector_names


def load_or_download_sector_returns(
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    start: str = "2022-01-01",
    end: str = "2025-01-01",
    force_download: bool = False,
) -> tuple[pd.DataFrame, dict[int, list[int]], dict[int, str]]:
    """Load cached daily log-returns for the 60-ticker US sector universe, or fetch via yfinance.

    Returns:
        ``(returns_df, communities, sector_names)`` where ``returns_df`` has shape
        ``(T_obs, 60)`` ordered by sector blocks matching ``US_SECTOR_UNIVERSE``.
    """
    tickers, communities, sector_names = get_us_sector_metadata()
    path = Path(cache_path)

    if path.exists() and not force_download:
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        missing = [t for t in tickers if t not in df.columns]
        if not missing:
            return df[tickers].dropna(how="any"), communities, sector_names

    import yfinance as yf

    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw

    missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
    if missing:
        raise RuntimeError(f"Failed to download price series for tickers: {missing}")

    prices = prices[tickers].dropna(how="any")
    log_returns = np.log(prices / prices.shift(1)).dropna(how="any")

    path.parent.mkdir(parents=True, exist_ok=True)
    log_returns.to_csv(path)
    return log_returns, communities, sector_names


def generate_factor_returns(
    num_assets: int = 48,
    num_sectors: int = 4,
    obs_ratio: float = 5.0,
    beta_m: float = 0.6,
    beta_s: float = 0.5,
    sigma_eps: float = 1.0,
    seed: int = 42,
) -> tuple[np.ndarray, dict[int, list[int]], dict[int, str], list[str]]:
    """Generate synthetic daily returns from a market + sector + idiosyncratic factor model.

    Model:
        r_{t, i} = beta_m * f_m(t) + beta_s * f_{sector(i)}(t) + sigma_eps * eps_{t, i},

    where all factors and noise terms are i.i.d. N(0, 1) over ``T_obs = round(obs_ratio * N)``
    time steps.

    Returns:
        ``(returns, communities, sector_names, asset_names)`` with ``returns.shape == (T_obs, N)``.
    """
    if num_assets % num_sectors != 0:
        raise ValueError(f"num_assets ({num_assets}) must be divisible by num_sectors ({num_sectors}).")
    if obs_ratio <= 0.0:
        raise ValueError(f"obs_ratio must be positive, got {obs_ratio}.")

    rng = np.random.default_rng(seed)
    T_obs = max(2, int(round(obs_ratio * num_assets)))
    per_sector = num_assets // num_sectors

    market_factor = rng.standard_normal((T_obs, 1))
    sector_factors = rng.standard_normal((T_obs, num_sectors))
    idiosyncratic = rng.standard_normal((T_obs, num_assets))

    returns = np.empty((T_obs, num_assets), dtype=float)
    communities: dict[int, list[int]] = {}
    sector_names: dict[int, str] = {}
    asset_names: list[str] = []

    for cid in range(num_sectors):
        start = cid * per_sector
        stop = start + per_sector
        communities[cid] = list(range(start, stop))
        sector_names[cid] = f"Sector {cid + 1}"
        returns[:, start:stop] = (
            beta_m * market_factor
            + beta_s * sector_factors[:, cid : cid + 1]
            + sigma_eps * idiosyncratic[:, start:stop]
        )
        for j in range(per_sector):
            asset_names.append(f"S{cid + 1}_{j + 1:02d}")

    return returns, communities, sector_names, asset_names


def _to_return_array(returns: pd.DataFrame | np.ndarray) -> np.ndarray:
    arr = returns.to_numpy(dtype=float) if isinstance(returns, pd.DataFrame) else np.asarray(returns, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"returns must be 2D (T_obs, N), got shape {arr.shape}.")
    return arr


def _sample_correlation(X: np.ndarray) -> np.ndarray:
    """Compute symmetric sample Pearson correlation matrix with unit diagonal."""
    C = np.corrcoef(X, rowvar=False)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    return np.clip(C, -1.0, 1.0)


def remove_market_mode(
    returns: np.ndarray,
    mode: MarketRemovalMode = "residualize",
) -> np.ndarray:
    """Remove the dominant market mode and return a clean correlation matrix.

    Modes:
      * ``"residualize"``: OLS regression of each asset's return on the equal-weight
        cross-sectional market average ``r_m(t) = mean_i r_{t, i}``, returning the
        correlation matrix of the residuals.
      * ``"top_eigenmode"``: remove the largest eigenvalue/eigenvector ``lambda_1 v_1 v_1^T``
        from the sample correlation matrix and rescale diagonal entries back to 1.
      * ``"none"``: return the raw sample correlation matrix unchanged.
    """
    X = _to_return_array(returns)
    if mode == "none":
        return _sample_correlation(X)

    if mode == "residualize":
        X_centered = X - X.mean(axis=0, keepdims=True)
        market = X_centered.mean(axis=1, keepdims=True)  # (T, 1)
        denom = float(np.sum(market ** 2))
        if denom > 1e-15:
            betas = (X_centered.T @ market) / denom  # (N, 1)
            residuals = X_centered - market @ betas.T
        else:
            residuals = X_centered
        return _sample_correlation(residuals)

    if mode == "top_eigenmode":
        C = _sample_correlation(X)
        evals, evecs = np.linalg.eigh(C)
        # Drop the largest eigenmode (last index from eigh)
        evals_no_mkt = evals.copy()
        evals_no_mkt[-1] = 0.0
        C_res = (evecs * evals_no_mkt[np.newaxis, :]) @ evecs.T
        C_res = 0.5 * (C_res + C_res.T)
        diag = np.sqrt(np.maximum(np.diag(C_res), 1e-12))
        C_res = C_res / np.outer(diag, diag)
        C_res = 0.5 * (C_res + C_res.T)
        np.fill_diagonal(C_res, 1.0)
        return np.clip(C_res, -1.0, 1.0)

    raise ValueError(f"Unknown market removal mode: {mode!r}")


def marchenko_pastur_clip(
    corr: np.ndarray,
    num_obs: int,
    fit_sigma2: MPNoiseVarianceMode = "unit",
) -> tuple[np.ndarray, dict[str, float]]:
    """Apply Marchenko-Pastur RMT eigenvalue clipping to a correlation matrix.

    Replaces bulk eigenvalues ``lambda <= lambda_+ = sigma^2 (1 + sqrt(q_eff))^2`` with
    their arithmetic mean. Note that this preserves ``Tr(C) = N`` *before* diagonal
    rescaling; subsequently rescaling ``C_clean`` back to unit diagonal correlations
    slightly perturbs the final spectrum (so exact trace/eigenvalue invariance holds only
    pre-rescaling, while the final matrix is a valid unit-diagonal correlation matrix).

    Args:
        corr: Symmetric (N, N) correlation matrix.
        num_obs: Number of return observations ``T_obs``.
        fit_sigma2: Noise-variance convention for the MP upper edge:
            * ``"unit"`` (default): fixed ``sigma^2 = 1.0``, ``q_eff = N / T_obs``.
            * ``"laloux"``: Laloux signal-adjusted bulk noise variance
              ``sigma^2 = mean(lambda_bulk)`` estimated after excluding modes above the
              unit-variance edge, with ``q_eff = N_bulk / T_obs``.
    """
    if num_obs <= 0:
        raise ValueError(f"num_obs must be positive, got {num_obs}.")
    if fit_sigma2 not in ("unit", "laloux"):
        raise ValueError(f"Unknown fit_sigma2 mode: {fit_sigma2!r}")

    C = 0.5 * (corr + corr.T)
    N = C.shape[0]
    q = float(N) / float(num_obs)
    evals, evecs = np.linalg.eigh(C)

    if fit_sigma2 == "unit":
        sigma2 = 1.0
        q_eff = q
    else:
        # Laloux signal-adjusted bulk variance: exclude spikes above unit MP edge first
        unit_edge = (1.0 + np.sqrt(q)) ** 2
        init_bulk = evals <= unit_edge
        if np.any(init_bulk):
            sigma2 = float(np.mean(evals[init_bulk]))
            q_eff = float(np.sum(init_bulk)) / float(num_obs)
        else:
            sigma2 = 1.0
            q_eff = q
        sigma2 = max(sigma2, 1e-10)

    lambda_plus = sigma2 * (1.0 + np.sqrt(q_eff)) ** 2
    lambda_minus = sigma2 * ((1.0 - np.sqrt(q_eff)) ** 2) if q_eff <= 1.0 else 0.0

    bulk_mask = evals <= lambda_plus
    clipped = evals.copy()
    if np.any(bulk_mask):
        bulk_mean = float(np.mean(evals[bulk_mask]))
        clipped[bulk_mask] = max(bulk_mean, 1e-10)
    clipped = np.maximum(clipped, 1e-10)

    C_clean = (evecs * clipped[np.newaxis, :]) @ evecs.T
    C_clean = 0.5 * (C_clean + C_clean.T)
    diag = np.sqrt(np.maximum(np.diag(C_clean), 1e-12))
    C_clean = C_clean / np.outer(diag, diag)
    C_clean = 0.5 * (C_clean + C_clean.T)
    np.fill_diagonal(C_clean, 1.0)
    C_clean = np.clip(C_clean, -1.0, 1.0)

    num_signal = int(np.sum(~bulk_mask))
    logger.info(
        "Marchenko-Pastur clip (mode=%s): sigma2=%.4f, q_eff=%.4f, lambda+=%.4f, signal_modes=%d/%d.",
        fit_sigma2,
        sigma2,
        q_eff,
        lambda_plus,
        num_signal,
        N,
    )

    info = {
        "q_ratio": q,
        "q_eff": q_eff,
        "sigma2": float(sigma2),
        "lambda_minus": float(lambda_minus),
        "lambda_plus": float(lambda_plus),
        "num_signal_modes": float(num_signal),
        "max_eigenvalue": float(np.max(evals)),
    }
    return C_clean, info


def sparsify_mst_topk(
    W: np.ndarray,
    top_k: int = 6,
    fallback_eps: float | None = None,
    fallback_scale: float = 0.05,
) -> np.ndarray:
    """Sparsify a symmetric non-negative affinity matrix via MST union symmetric Top-k.

    Guarantees a connected, symmetric, non-negative graph with zero diagonal.
    If the positive support of ``W`` is disconnected, minimal bridging edges are inserted
    with a dynamic weight ``fallback_scale * min(W[W > 0])`` (unless explicit
    ``fallback_eps`` is provided), staying strictly below all genuine positive edges while
    avoiding artificial ultra-small ``1e-6`` bridges that degrade spectral conditioning,
    and emitting a ``UserWarning``.
    """
    W_sym = np.asarray(W, dtype=float).copy()
    W_sym = 0.5 * (W_sym + W_sym.T)
    np.fill_diagonal(W_sym, 0.0)
    W_sym = np.maximum(W_sym, 0.0)
    N = W_sym.shape[0]

    pos_vals = W_sym[W_sym > 0.0]
    if fallback_eps is not None:
        if fallback_eps <= 0.0 or not np.isfinite(fallback_eps):
            raise ValueError(f"fallback_eps must be finite and > 0, got {fallback_eps!r}.")
        eps_val = float(fallback_eps)
    elif len(pos_vals) > 0:
        if not (0.0 < fallback_scale < 1.0):
            raise ValueError(f"fallback_scale must lie in (0, 1), got {fallback_scale!r}.")
        eps_val = float(fallback_scale) * float(np.min(pos_vals))
    else:
        eps_val = 1.0

    # Build full weighted graph for Maximum Spanning Tree (genuine positive edges strictly
    # preferred over eps_val whenever fallback_eps is None).
    g_full = nx.Graph()
    g_full.add_nodes_from(range(N))
    for i in range(N):
        for j in range(i + 1, N):
            w = float(W_sym[i, j])
            g_full.add_edge(i, j, weight=w if w > 0.0 else eps_val)

    mst = nx.maximum_spanning_tree(g_full, weight="weight")
    W_sparse = np.zeros((N, N), dtype=float)
    num_fallback_edges = 0

    for u, v, data in mst.edges(data=True):
        if W_sym[u, v] > 0.0:
            w_val = float(W_sym[u, v])
        else:
            w_val = float(data["weight"])
            num_fallback_edges += 1
        W_sparse[u, v] = W_sparse[v, u] = w_val

    if num_fallback_edges > 0:
        warnings.warn(
            f"Positive support of W is disconnected; inserted {num_fallback_edges} fallback "
            f"MST bridge edge(s) with dynamic weight {eps_val:.3e}.",
            UserWarning,
            stacklevel=2,
        )

    # Symmetric union of Top-k strongest positive neighbors per node
    k_eff = min(max(0, int(top_k)), N - 1)
    if k_eff > 0:
        for i in range(N):
            row = W_sym[i]
            pos_idx = np.flatnonzero(row > 0.0)
            if len(pos_idx) == 0:
                continue
            if len(pos_idx) <= k_eff:
                chosen = pos_idx
            else:
                top_local = np.argpartition(row[pos_idx], -k_eff)[-k_eff:]
                chosen = pos_idx[top_local]
            for j in chosen:
                W_sparse[i, j] = W_sparse[j, i] = float(W_sym[i, j])

    np.fill_diagonal(W_sparse, 0.0)
    return W_sparse


def build_stage0_raw_graph(
    returns: pd.DataFrame | np.ndarray,
    communities: dict[int, Sequence[int]],
    top_k: int = 6,
    port_ordering: PortOrdering = "weight_desc",
    self_loop_alpha: float = 0.0,
    node_names: Sequence[str] | None = None,
    community_names: dict[int, str] | None = None,
) -> tuple[CommunityGraph, dict[str, float]]:
    """Stage 0 (Untuned / Raw): positive sample Pearson correlation + MST U Top-k."""
    X = _to_return_array(returns)
    corr = _sample_correlation(X)
    W_pos = np.maximum(corr, 0.0)
    np.fill_diagonal(W_pos, 0.0)
    W_sparse = sparsify_mst_topk(W_pos, top_k=top_k)

    graph = from_adjacency_matrix(
        weight_matrix=W_sparse,
        communities=communities,
        port_ordering=port_ordering,
        self_loop_alpha=self_loop_alpha,
        node_names=node_names,
        community_names=community_names,
    )
    evals = np.linalg.eigvalsh(corr)
    diag = {
        "T_obs": float(X.shape[0]),
        "N": float(X.shape[1]),
        "mean_offdiag_corr": float(np.mean(corr[~np.eye(X.shape[1], dtype=bool)])),
        "max_eigenvalue": float(np.max(evals)),
        "num_edges": float(graph.num_edges),
    }
    return graph, diag


def build_stage1_denoised_graph(
    returns: pd.DataFrame | np.ndarray,
    communities: dict[int, Sequence[int]],
    top_k: int = 6,
    gamma: float = 2.0,
    market_removal: MarketRemovalMode = "residualize",
    fit_sigma2: MPNoiseVarianceMode = "unit",
    port_ordering: PortOrdering = "weight_desc",
    self_loop_alpha: float = 0.0,
    node_names: Sequence[str] | None = None,
    community_names: dict[int, str] | None = None,
) -> tuple[CommunityGraph, dict[str, float]]:
    """Stage 1 (Denoised): market-mode removal + Marchenko-Pastur clipping + power sharpening + MST U Top-k."""
    X = _to_return_array(returns)
    corr_res = remove_market_mode(X, mode=market_removal)
    corr_clean, mp_info = marchenko_pastur_clip(
        corr_res, num_obs=X.shape[0], fit_sigma2=fit_sigma2
    )

    W_sharp = np.maximum(corr_clean, 0.0) ** float(gamma)
    np.fill_diagonal(W_sharp, 0.0)
    W_sparse = sparsify_mst_topk(W_sharp, top_k=top_k)

    graph = from_adjacency_matrix(
        weight_matrix=W_sparse,
        communities=communities,
        port_ordering=port_ordering,
        self_loop_alpha=self_loop_alpha,
        node_names=node_names,
        community_names=community_names,
    )
    diag = {
        "T_obs": float(X.shape[0]),
        "N": float(X.shape[1]),
        "gamma": float(gamma),
        "num_edges": float(graph.num_edges),
        **mp_info,
    }
    return graph, diag


def build_partial_corr_graph(
    returns: pd.DataFrame | np.ndarray,
    communities: dict[int, Sequence[int]],
    top_k: int = 6,
    negative_handling: PartialCorrNegativeMode = "clip_zero",
    port_ordering: PortOrdering = "weight_desc",
    self_loop_alpha: float = 0.0,
    node_names: Sequence[str] | None = None,
    community_names: dict[int, str] | None = None,
) -> tuple[CommunityGraph, dict[str, float | str]]:
    """Stage 2 (Shrinkage Precision): Ledoit-Wolf partial correlations ``rho_{ij|rest} = -Theta_ij/sqrt(Theta_ii Theta_jj)``.

    Args:
        negative_handling: How negative partial correlations are handled when building
            the non-negative affinity graph:
            * ``"clip_zero"`` (primary default): keep strictly positive conditional
              co-movement ``max(rho_{ij|rest}, 0)`` so negative hedging links are not
              converted into positive affinities.
            * ``"abs"``: explicit sensitivity option using ``|rho_{ij|rest}|``.
    """
    if negative_handling not in ("clip_zero", "abs"):
        raise ValueError(
            f"negative_handling must be 'clip_zero' or 'abs', got {negative_handling!r}."
        )

    X = _to_return_array(returns)
    N = X.shape[1]
    X_std = (X - X.mean(axis=0, keepdims=True)) / np.maximum(X.std(axis=0, keepdims=True), 1e-12)

    lw = LedoitWolf(assume_centered=True).fit(X_std)
    precision = lw.precision_
    precision = 0.5 * (precision + precision.T)
    diag_prec = np.sqrt(np.maximum(np.diag(precision), 1e-12))
    # Signed partial correlation: rho_{ij|rest} = -Theta_ij / sqrt(Theta_ii Theta_jj)
    pcorr = -precision / np.outer(diag_prec, diag_prec)
    pcorr = 0.5 * (pcorr + pcorr.T)
    np.fill_diagonal(pcorr, 0.0)

    if negative_handling == "clip_zero":
        W_pcorr = np.maximum(pcorr, 0.0)
    else:
        W_pcorr = np.abs(pcorr)
    np.fill_diagonal(W_pcorr, 0.0)

    W_sparse = sparsify_mst_topk(W_pcorr, top_k=top_k)
    graph = from_adjacency_matrix(
        weight_matrix=W_sparse,
        communities=communities,
        port_ordering=port_ordering,
        self_loop_alpha=self_loop_alpha,
        node_names=node_names,
        community_names=community_names,
    )

    # Audit negative partial correlations (full matrix and selected graph edges, intra vs cross)
    ntc = graph.node_to_community
    triu = np.triu(np.ones((N, N), dtype=bool), k=1)
    same_mask = (ntc[:, np.newaxis] == ntc[np.newaxis, :]) & triu
    cross_mask = (ntc[:, np.newaxis] != ntc[np.newaxis, :]) & triu
    edge_mask = (W_sparse > 0.0) & triu

    neg_intra_all = int(np.sum((pcorr < 0.0) & same_mask))
    neg_cross_all = int(np.sum((pcorr < 0.0) & cross_mask))
    pos_intra_all = int(np.sum((pcorr > 0.0) & same_mask))
    pos_cross_all = int(np.sum((pcorr > 0.0) & cross_mask))
    neg_intra_sel = int(np.sum((pcorr < 0.0) & edge_mask & same_mask))
    neg_cross_sel = int(np.sum((pcorr < 0.0) & edge_mask & cross_mask))

    logger.info(
        "Stage 2 partial correlation (%s): full negative pairs intra=%d, cross=%d; "
        "selected negative-converted edges intra=%d, cross=%d.",
        negative_handling,
        neg_intra_all,
        neg_cross_all,
        neg_intra_sel,
        neg_cross_sel,
    )

    diag: dict[str, float | str] = {
        "T_obs": float(X.shape[0]),
        "N": float(N),
        "lw_shrinkage": float(lw.shrinkage_),
        "num_edges": float(graph.num_edges),
        "negative_handling": negative_handling,
        "num_pos_pcorr_intra": float(pos_intra_all),
        "num_pos_pcorr_cross": float(pos_cross_all),
        "num_neg_pcorr_intra": float(neg_intra_all),
        "num_neg_pcorr_cross": float(neg_cross_all),
        "num_neg_selected_edges_intra": float(neg_intra_sel),
        "num_neg_selected_edges_cross": float(neg_cross_sel),
    }
    return graph, diag

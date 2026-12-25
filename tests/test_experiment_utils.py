"""Unit tests for statistical and provenance helpers in ``scripts/_experiment_utils.py``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wilcoxon

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _experiment_utils import (  # noqa: E402
    bootstrap_ci_mean,
    json_sanitize,
    paired_wilcoxon_test,
    summarize_samples,
)


def test_paired_wilcoxon_exact_pvalue_zero_diffs_ties_and_symmetry() -> None:
    """Verify exact two-sided Wilcoxon p-value, zero-diff handling, ties, and swap symmetry."""
    # 1. Strongly positive differences (n=10, no ties): exact two-sided p == 2 / 2^10 = 1/512
    x = np.arange(1, 11, dtype=float)
    y = np.zeros(10, dtype=float)
    res = paired_wilcoxon_test(x, y)
    assert res["n_pairs"] == 10.0
    assert res["n_nonzero"] == 10.0
    assert np.isclose(res["mean_diff"], 5.5, atol=1e-14)
    assert np.isclose(res["median_diff"], 5.5, atol=1e-14)
    assert np.isclose(res["statistic"], 0.0, atol=1e-14)
    assert np.isclose(res["p_value"], 2.0 / 1024.0, atol=1e-12)

    # Swap symmetry: two-sided p-value identical, mean_diff negated
    res_swap = paired_wilcoxon_test(y, x)
    assert np.isclose(res_swap["p_value"], res["p_value"], atol=1e-12)
    assert np.isclose(res_swap["mean_diff"], -res["mean_diff"], atol=1e-14)

    # 2. All-zero differences return p = 1.0 cleanly without raising
    res_zero = paired_wilcoxon_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert res_zero["n_pairs"] == 3.0
    assert res_zero["n_nonzero"] == 0.0
    assert res_zero["p_value"] == 1.0
    assert res_zero["statistic"] == 0.0

    # 3. Mixed zero diffs, ties, and NaN pairs
    x_mix = np.array([1.0, 2.0, 3.0, 5.0, 6.0, 8.0, 10.0, np.nan, 4.0])
    y_mix = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 1.0, 4.0])
    res_mix = paired_wilcoxon_test(x_mix, y_mix)
    nonzero_expected = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    ref = wilcoxon(nonzero_expected, alternative="two-sided", zero_method="wilcox")
    assert res_mix["n_pairs"] == 8.0
    assert res_mix["n_nonzero"] == 6.0
    assert np.isclose(res_mix["statistic"], float(ref.statistic), atol=1e-14)
    assert np.isclose(res_mix["p_value"], float(ref.pvalue), atol=1e-14)
    assert res_mix["p_value"] < 0.05


def test_bootstrap_ci_mean_and_summarize_samples() -> None:
    """Verify percentile bootstrap CI bounds, non-zero width, determinism, and edge cases."""
    vals = np.array([0.40, 0.55, 0.62, 0.71, 0.78, 0.85, 0.90, 0.96], dtype=float)
    mean_v = float(np.mean(vals))

    lo95, hi95 = bootstrap_ci_mean(vals, n_boot=2000, alpha=0.05, seed=42)
    lo95_rep, hi95_rep = bootstrap_ci_mean(vals, n_boot=2000, alpha=0.05, seed=42)
    assert lo95 == lo95_rep and hi95 == hi95_rep
    assert np.min(vals) <= lo95 < mean_v < hi95 <= np.max(vals)
    assert (hi95 - lo95) > 0.10

    # Narrower alpha=0.20 (80% CI) must lie strictly inside 95% CI
    lo80, hi80 = bootstrap_ci_mean(vals, n_boot=2000, alpha=0.20, seed=42)
    assert lo95 < lo80 < mean_v < hi80 < hi95

    # Single-element and empty/NaN edge cases
    assert bootstrap_ci_mean([0.75]) == (0.75, 0.75)
    lo_nan, hi_nan = bootstrap_ci_mean([np.nan, np.inf])
    assert np.isnan(lo_nan) and np.isnan(hi_nan)

    # summarize_samples filters NaNs and returns exact descriptive statistics
    stats = summarize_samples(np.append(vals, np.nan), n_boot=2000, seed=42)
    assert stats["n"] == float(len(vals))
    assert np.isclose(stats["mean"], mean_v, atol=1e-14)
    assert np.isclose(stats["std"], float(np.std(vals)), atol=1e-14)
    assert np.isclose(stats["median"], float(np.median(vals)), atol=1e-14)
    q25, q75 = np.quantile(vals, [0.25, 0.75])
    assert np.isclose(stats["iqr"], float(q75 - q25), atol=1e-14)
    assert stats["ci95_low"] == lo95 and stats["ci95_high"] == hi95

    empty_stats = summarize_samples([])
    assert empty_stats["n"] == 0.0 and np.isnan(empty_stats["mean"])


def test_json_sanitize_strict_serialization() -> None:
    """Verify NumPy scalars, arrays, complex numbers, and NaN/Inf sanitize cleanly to strict JSON."""
    payload = {
        "int_val": np.int64(7),
        "float_val": np.float64(3.25),
        "bool_val": np.bool_(True),
        "nan_val": np.float64(np.nan),
        "inf_val": float("inf"),
        "complex_val": np.complex128(1.5 - 2.5j),
        "arr": np.array([1.0, np.nan, -np.inf]),
        "tuple_nested": (np.int32(2), {"k": np.bool_(False)}),
    }
    clean = json_sanitize(payload)
    dumped = json.dumps(clean, allow_nan=False)
    loaded = json.loads(dumped)
    assert loaded["int_val"] == 7
    assert loaded["float_val"] == 3.25
    assert loaded["bool_val"] is True
    assert loaded["nan_val"] is None
    assert loaded["inf_val"] is None
    assert loaded["complex_val"] == {"real": 1.5, "imag": -2.5}
    assert loaded["arr"] == [1.0, None, None]
    assert loaded["tuple_nested"] == [2, {"k": False}]

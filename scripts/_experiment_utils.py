"""Shared provenance, bootstrap CI, and paired Wilcoxon statistics helpers for benchmark scripts."""

from __future__ import annotations

from datetime import datetime, timezone
import platform
import sys
from typing import Mapping, Sequence

import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon
import sklearn


def provenance_metadata(
    script_name: str,
    seeds: Mapping[str, object] | None = None,
    extra: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return structured reproducibility metadata for JSON outputs."""
    meta: dict[str, object] = {
        "script": script_name,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "networkx": nx.__version__,
            "sklearn": sklearn.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "seeds": dict(seeds) if seeds is not None else {},
    }
    if extra is not None:
        meta["config"] = dict(extra)
    return meta


def bootstrap_ci_mean(
    values: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap (1 - alpha) confidence interval for the sample mean."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(arr), size=(int(n_boot), len(arr)))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return lo, hi


def summarize_samples(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Return mean, std, median, IQR, and 95% bootstrap CI for a 1D metric sample."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {
            "n": 0.0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "iqr": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }
    q25, q75 = np.quantile(arr, [0.25, 0.75])
    lo, hi = bootstrap_ci_mean(arr, n_boot=n_boot, seed=seed)
    return {
        "n": float(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(np.median(arr)),
        "iqr": float(q75 - q25),
        "ci95_low": lo,
        "ci95_high": hi,
    }


def paired_wilcoxon_test(
    x: Sequence[float],
    y: Sequence[float],
) -> dict[str, float]:
    """Two-sided paired Wilcoxon signed-rank test on ``diff = x - y`` (safe on zero diffs)."""
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(ya)
    diff = xa[mask] - ya[mask]
    n_pairs = int(len(diff))
    nonzero = diff[np.abs(diff) > 1e-15]
    n_nonzero = int(len(nonzero))
    if n_nonzero == 0:
        return {
            "n_pairs": float(n_pairs),
            "n_nonzero": 0.0,
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "statistic": 0.0,
            "p_value": 1.0,
        }
    res = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
    return {
        "n_pairs": float(n_pairs),
        "n_nonzero": float(n_nonzero),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def json_sanitize(obj: object) -> object:
    """Recursively convert NumPy/Path/complex/NaN/Inf scalars into strict JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_sanitize(obj.tolist())
    if isinstance(obj, (np.complexfloating, complex)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj

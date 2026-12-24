"""Pure-NumPy probabilistic and deterministic snowfall verification metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

INCHES_TO_MM = 25.4
DEFAULT_SNOW_THRESHOLDS_MM: tuple[float, ...] = (
    6.0 * INCHES_TO_MM,   # 152.4 mm (6")
    12.0 * INCHES_TO_MM,  # 304.8 mm (12")
    24.0 * INCHES_TO_MM,  # 609.6 mm (24")
)


def fair_crps(
    ensemble: np.ndarray,
    truth: np.ndarray,
    member_axis: int = -1,
) -> np.ndarray:
    """Compute unbiased (fair) CRPS for an M-member ensemble in O(M log M).

    Formula (Gneiting & Raftery 2007; Ferro 2014):
        fCRPS(x, y) = (1 / M) * sum_i |x_i - y|
                      - (1 / (2 * M * (M - 1))) * sum_{i,j} |x_i - x_j|

    For sorted members x_(0) <= ... <= x_(M-1):
        sum_{i,j} |x_i - x_j| = 2 * sum_{k=0}^{M-1} (2*k - M + 1) * x_(k)

    For M == 1 (deterministic point forecast), reduces to |x_0 - y| (MAE).
    """
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    ens = np.moveaxis(ens, member_axis, -1)
    if ens.shape[:-1] != y.shape:
        raise ValueError(
            f"Ensemble batch shape {ens.shape[:-1]} does not match truth shape {y.shape}"
        )

    m = ens.shape[-1]
    if m < 1:
        raise ValueError("Ensemble must have at least 1 member")

    invalid = np.isnan(y) | np.any(np.isnan(ens), axis=-1)
    mae_term = np.mean(np.abs(ens - y[..., None]), axis=-1)
    if m == 1:
        return np.where(invalid, np.nan, mae_term)

    sorted_ens = np.sort(ens, axis=-1)
    weights = (2.0 * np.arange(m, dtype=np.float64) - (m - 1.0)) / (m * (m - 1.0))
    spread_term = np.sum(sorted_ens * weights, axis=-1)
    out = mae_term - spread_term
    return np.where(invalid, np.nan, out)


def deterministic_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, bias (pred - truth), and valid sample count."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(truth, dtype=np.float64).ravel()
    if p.shape != t.shape:
        raise ValueError(f"Shape mismatch: pred {p.shape} vs truth {t.shape}")
    mask = np.isfinite(p) & np.isfinite(t)
    n = int(np.sum(mask))
    if n == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "n": 0}
    diff = p[mask] - t[mask]
    return {
        "mae": float(np.mean(np.abs(diff))),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "bias": float(np.mean(diff)),
        "n": n,
    }


def brier_score(prob: np.ndarray, obs_binary: np.ndarray) -> float:
    """Mean squared error between forecast exceedance probabilities and binary events."""
    p = np.asarray(prob, dtype=np.float64).ravel()
    o = np.asarray(obs_binary, dtype=np.float64).ravel()
    if p.shape != o.shape:
        raise ValueError(f"Shape mismatch: prob {p.shape} vs obs {o.shape}")
    mask = np.isfinite(p) & np.isfinite(o)
    if not np.any(mask):
        return float("nan")
    return float(np.mean((p[mask] - o[mask]) ** 2))


def brier_skill_score(
    prob: np.ndarray,
    obs_binary: np.ndarray,
    climatology: float | np.ndarray | None = None,
) -> float:
    """Brier Skill Score: 1 - BS / BS_ref (returns NaN if BS_ref == 0)."""
    p = np.asarray(prob, dtype=np.float64).ravel()
    o = np.asarray(obs_binary, dtype=np.float64).ravel()
    if p.shape != o.shape:
        raise ValueError(f"Shape mismatch: prob {p.shape} vs obs {o.shape}")
    mask = np.isfinite(p) & np.isfinite(o)
    if not np.any(mask):
        return float("nan")
    p_valid = p[mask]
    o_valid = o[mask]
    bs = float(np.mean((p_valid - o_valid) ** 2))
    if climatology is None:
        clim = float(np.mean(o_valid))
        bs_ref = float(np.mean((clim - o_valid) ** 2))
    else:
        c_arr = np.broadcast_to(np.asarray(climatology, dtype=np.float64), o.shape)[mask]
        bs_ref = float(np.mean((c_arr - o_valid) ** 2))
    if bs_ref <= 0.0:
        return float("nan")
    return float(1.0 - bs / bs_ref)


def exceedance_brier_scores(
    forecast: np.ndarray,
    truth: np.ndarray,
    thresholds_mm: Sequence[float] = DEFAULT_SNOW_THRESHOLDS_MM,
    *,
    member_axis: int | None = None,
) -> dict[float, dict[str, float]]:
    """Compute BS, BSS, base rate, and sample count across snowfall exceedance thresholds."""
    fc = np.asarray(forecast, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)

    if member_axis is not None:
        fc_m = np.moveaxis(fc, member_axis, -1)
        if fc_m.shape[:-1] != y.shape:
            raise ValueError(
                f"Ensemble shape {fc_m.shape[:-1]} does not match truth shape {y.shape}"
            )
        valid = np.isfinite(y) & np.all(np.isfinite(fc_m), axis=-1)
        fc_valid = fc_m[valid]
        y_valid = y[valid]
    else:
        if fc.shape != y.shape:
            raise ValueError(f"Shape mismatch: forecast {fc.shape} vs truth {y.shape}")
        valid = np.isfinite(y) & np.isfinite(fc)
        fc_valid = fc[valid]
        y_valid = y[valid]

    n = int(y_valid.size)
    out: dict[float, dict[str, float]] = {}
    for thr in thresholds_mm:
        thr_f = float(thr)
        if n == 0:
            out[thr_f] = {
                "bs": float("nan"),
                "bss": float("nan"),
                "base_rate": float("nan"),
                "n": 0,
            }
            continue
        obs_bin = (y_valid >= thr_f).astype(np.float64)
        if member_axis is not None:
            prob = np.mean(fc_valid >= thr_f, axis=-1)
        else:
            prob = (fc_valid >= thr_f).astype(np.float64)
        out[thr_f] = {
            "bs": brier_score(prob, obs_bin),
            "bss": brier_skill_score(prob, obs_bin),
            "base_rate": float(np.mean(obs_bin)),
            "n": n,
        }
    return out


def interval_coverage(ensemble: np.ndarray, truth: np.ndarray) -> float:
    """Empirical coverage of the central 80% interval on complete cases."""
    lo, hi = np.quantile(ensemble, [0.1, 0.9], axis=-1)
    valid = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(truth)
    return float(((lo <= truth) & (truth <= hi))[valid].mean()) if valid.any() else float("nan")


def storm_block_bootstrap_ci(
    values: np.ndarray, storm_ids: np.ndarray, *, n_boot: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile CI for the case mean, resampling entire storms together."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    _, blocks = np.unique(np.asarray(storm_ids)[valid], return_inverse=True)
    counts = np.bincount(blocks)
    if len(counts) < 2:
        return float("nan"), float("nan")
    sums = np.bincount(blocks, weights=values[valid])
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.integers(len(counts), size=len(counts))
        means[i] = sums[sample].sum() / counts[sample].sum()
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def rank_histogram(
    ensemble: np.ndarray,
    truth: np.ndarray,
    *,
    member_axis: int = -1,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Compute (M + 1)-bin verification rank histogram with randomized tie-breaking.

    Randomized tie-breaking prevents zero-snow days (where truth == 0 and many
    members == 0) from artificially piling into bin 0.
    """
    ens = np.moveaxis(np.asarray(ensemble, dtype=np.float64), member_axis, -1)
    y = np.asarray(truth, dtype=np.float64)
    if ens.shape[:-1] != y.shape:
        raise ValueError(
            f"Ensemble batch shape {ens.shape[:-1]} does not match truth shape {y.shape}"
        )

    m = ens.shape[-1]
    if m < 1:
        raise ValueError("Ensemble must have at least 1 member")

    valid = np.isfinite(y) & np.all(np.isfinite(ens), axis=-1)
    ens_v = ens[valid]
    y_v = y[valid]
    n = int(y_v.size)
    n_bins = m + 1
    if n == 0:
        return {
            "counts": np.zeros(n_bins, dtype=np.int64),
            "frequencies": np.full(n_bins, np.nan, dtype=np.float64),
            "pit_mean": float("nan"),
            "pit_std": float("nan"),
            "underdispersion_ratio": float("nan"),
            "n": 0,
        }

    gen = rng if rng is not None else np.random.default_rng(0)
    below = np.sum(ens_v < y_v[:, None], axis=-1)
    ties = np.sum(ens_v == y_v[:, None], axis=-1)
    tie_offset = np.where(
        ties > 0,
        np.floor(gen.random(n) * (ties + 1)).astype(np.int64),
        0,
    )
    ranks = (below + tie_offset).astype(np.int64)
    counts = np.bincount(ranks, minlength=n_bins).astype(np.int64)
    freqs = counts / float(n)

    # Randomized continuous PIT in [0, 1] consistent with rank bins
    pit = (ranks + gen.random(n)) / float(n_bins)
    expected_end_mass = 2.0 / float(n_bins)
    end_mass = float(freqs[0] + freqs[-1])

    return {
        "counts": counts,
        "frequencies": freqs,
        "pit_mean": float(np.mean(pit)),
        "pit_std": float(np.std(pit)),
        "underdispersion_ratio": float(end_mass / expected_end_mass),
        "n": n,
    }

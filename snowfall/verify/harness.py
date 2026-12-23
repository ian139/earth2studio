"""End-to-end verification harness aligning forecasts against clean ground truth."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from snowfall.verify.metrics import (
    DEFAULT_SNOW_THRESHOLDS_MM,
    INCHES_TO_MM,
    deterministic_metrics,
    exceedance_brier_scores,
    fair_crps,
    rank_histogram,
)
from snowfall.verify.splits import HoldoutSplit


def _threshold_label(thr_mm: float) -> str:
    inches = thr_mm / INCHES_TO_MM
    if abs(inches - round(inches)) < 1e-6:
        return f"{int(round(inches))}in"
    return f"{thr_mm:g}mm"


def _pivot_members(
    df: pd.DataFrame,
    value_col: str,
    key_cols: list[str],
    member_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(ensemble_2d[N, M], truth_1d[N])` aligned on `key_cols`."""
    piv = df.pivot_table(
        index=key_cols,
        columns="member_id",
        values=value_col,
        aggfunc="mean",
    )
    piv = piv.reindex(columns=member_ids)
    truth_series = df.groupby(key_cols, sort=True)[f"obs_{value_col}"].first()
    truth_series = truth_series.reindex(piv.index)
    return piv.to_numpy(dtype=np.float64), truth_series.to_numpy(dtype=np.float64)


class VerificationHarness:
    """Aligns deterministic or ensemble forecasts with observations and builds scorecards."""

    def __init__(
        self,
        thresholds_mm: Sequence[float] = DEFAULT_SNOW_THRESHOLDS_MM,
        rng_seed: int = 0,
    ) -> None:
        self.thresholds_mm = tuple(float(t) for t in thresholds_mm)
        self.rng_seed = rng_seed

    def align(
        self,
        forecasts_df: pd.DataFrame,
        obs_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Join forecasts to observations on `(resort_slug, valid_end_utc == obs_time_utc)`."""
        if forecasts_df.empty or obs_df.empty:
            return pd.DataFrame()

        fc = forecasts_df.copy()
        ob = obs_df.copy()
        fc["valid_end_utc"] = pd.to_datetime(fc["valid_end_utc"], utc=True)
        ob["obs_time_utc"] = pd.to_datetime(ob["obs_time_utc"], utc=True)

        if "member_id" not in fc.columns:
            fc["member_id"] = -1
        fc["member_id"] = fc["member_id"].fillna(-1).astype("int32")

        obs_rename = {
            "qpf_mm": "obs_qpf_mm",
            "qsf_mm": "obs_snowfall_mm",
            "slr": "obs_slr",
        }
        keep_obs = ["resort_slug", "obs_time_utc"]
        keep_obs.extend(
            extra for extra in ("water_year", "region", "slr_qc_passed") if extra in ob.columns
        )
        for src_col, dst_col in obs_rename.items():
            if src_col in ob.columns:
                ob[dst_col] = pd.to_numeric(ob[src_col], errors="coerce")
                keep_obs.append(dst_col)
            else:
                ob[dst_col] = np.nan
                keep_obs.append(dst_col)

        ob_dedup = ob[keep_obs].drop_duplicates(subset=["resort_slug", "obs_time_utc"], keep="last")
        merged = fc.merge(
            ob_dedup,
            left_on=["resort_slug", "valid_end_utc"],
            right_on=["resort_slug", "obs_time_utc"],
            how="inner",
            suffixes=("", "_obs"),
        )
        if "region_obs" in merged.columns:
            merged["region"] = merged["region"].fillna(merged["region_obs"])
            merged = merged.drop(columns=["region_obs"])
        return merged

    def _score_group(self, grp: pd.DataFrame) -> dict[str, float]:
        member_ids = sorted(int(m) for m in grp["member_id"].unique())
        is_ensemble = len(member_ids) > 1 or (len(member_ids) == 1 and member_ids[0] >= 0)
        key_cols = ["init_time_utc", "valid_end_utc", "resort_slug"]
        if "lead_hours" in grp.columns:
            key_cols.append("lead_hours")

        row: dict[str, float] = {}

        if is_ensemble and len(member_ids) >= 2:
            ens_qsf, obs_qsf = _pivot_members(grp, "snowfall_mm", key_cols, member_ids)
            ens_qpf, obs_qpf = _pivot_members(grp, "qpf_mm", key_cols, member_ids)
            mean_qsf = np.nanmean(ens_qsf, axis=-1)
            mean_qpf = np.nanmean(ens_qpf, axis=-1)

            qsf_det = deterministic_metrics(mean_qsf, obs_qsf)
            qpf_det = deterministic_metrics(mean_qpf, obs_qpf)
            crps_vals = fair_crps(ens_qsf, obs_qsf, member_axis=-1)
            qsf_crps = float(np.nanmean(crps_vals)) if np.any(np.isfinite(crps_vals)) else float("nan")
            bss_map = exceedance_brier_scores(
                ens_qsf, obs_qsf, self.thresholds_mm, member_axis=-1
            )
            rh = rank_histogram(
                ens_qsf, obs_qsf, member_axis=-1, rng=np.random.default_rng(self.rng_seed)
            )
            pit_under = float(rh["underdispersion_ratio"])

            # SLR evaluated on ensemble mean where observed SLR passes QC
            slr_grp = grp
            if "slr_qc_passed" in slr_grp.columns:
                slr_grp = slr_grp[slr_grp["slr_qc_passed"].fillna(False)]
            if not slr_grp.empty and "slr" in slr_grp.columns:
                ens_slr, obs_slr = _pivot_members(slr_grp, "slr", key_cols, member_ids)
                slr_det = deterministic_metrics(np.nanmean(ens_slr, axis=-1), obs_slr)
            else:
                slr_det = {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "n": 0}
        else:
            qsf_arr = grp["snowfall_mm"].to_numpy(dtype=np.float64)
            obs_qsf = grp["obs_snowfall_mm"].to_numpy(dtype=np.float64)
            qpf_arr = grp["qpf_mm"].to_numpy(dtype=np.float64)
            obs_qpf = grp["obs_qpf_mm"].to_numpy(dtype=np.float64)

            qsf_det = deterministic_metrics(qsf_arr, obs_qsf)
            qpf_det = deterministic_metrics(qpf_arr, obs_qpf)
            # For deterministic forecasts (M=1), fair CRPS == MAE.
            qsf_crps = qsf_det["mae"]
            bss_map = exceedance_brier_scores(
                qsf_arr, obs_qsf, self.thresholds_mm, member_axis=None
            )
            pit_under = float("nan")

            slr_grp = grp
            if "slr_qc_passed" in slr_grp.columns:
                slr_grp = slr_grp[slr_grp["slr_qc_passed"].fillna(False)]
            if not slr_grp.empty and "slr" in slr_grp.columns:
                slr_det = deterministic_metrics(
                    slr_grp["slr"].to_numpy(dtype=np.float64),
                    slr_grp["obs_slr"].to_numpy(dtype=np.float64),
                )
            else:
                slr_det = {"mae": float("nan"), "rmse": float("nan"), "bias": float("nan"), "n": 0}

        row["n"] = int(qsf_det["n"])
        row["qpf_mae"] = qpf_det["mae"]
        row["qpf_rmse"] = qpf_det["rmse"]
        row["qpf_bias"] = qpf_det["bias"]
        row["qsf_mae"] = qsf_det["mae"]
        row["qsf_rmse"] = qsf_det["rmse"]
        row["qsf_bias"] = qsf_det["bias"]
        row["qsf_crps"] = qsf_crps
        row["slr_mae"] = slr_det["mae"]
        row["slr_rmse"] = slr_det["rmse"]
        row["slr_bias"] = slr_det["bias"]
        row["slr_n"] = int(slr_det["n"])
        row["pit_underdispersion"] = pit_under

        for thr in self.thresholds_mm:
            lbl = _threshold_label(thr)
            stats = bss_map[thr]
            row[f"bs_{lbl}"] = stats["bs"]
            row[f"bss_{lbl}"] = stats["bss"]

        return row

    def score(
        self,
        forecasts_df: pd.DataFrame,
        obs_df: pd.DataFrame,
        *,
        group_by: Sequence[str] = ("source", "region"),
    ) -> pd.DataFrame:
        """Compute stratified verification scorecard."""
        aligned = self.align(forecasts_df, obs_df)
        if aligned.empty:
            return pd.DataFrame()

        group_cols = [c for c in group_by if c in aligned.columns]
        rows: list[dict[str, object]] = []
        if not group_cols:
            rows.append(self._score_group(aligned))
        else:
            for keys, grp in aligned.groupby(group_cols, sort=True, dropna=False):
                if not isinstance(keys, tuple):
                    keys = (keys,)
                rec: dict[str, object] = dict(zip(group_cols, keys))
                rec.update(self._score_group(grp))
                rows.append(rec)
        return pd.DataFrame(rows)

    def score_by_holdout(
        self,
        forecasts_df: pd.DataFrame,
        obs_df: pd.DataFrame,
        splits: Sequence[HoldoutSplit],
        *,
        group_by: Sequence[str] = ("source", "region"),
    ) -> pd.DataFrame:
        """Score strictly on each holdout split's `test_mask` (applied to `obs_df`)."""
        frames: list[pd.DataFrame] = []
        for split in splits:
            if len(split.test_mask) != len(obs_df):
                raise ValueError(
                    f"Split {split.scheme}:{split.holdout_key} mask length "
                    f"{len(split.test_mask)} != len(obs_df) {len(obs_df)}"
                )
            obs_test = obs_df.loc[split.test_mask]
            sc = self.score(forecasts_df, obs_test, group_by=group_by)
            if sc.empty:
                continue
            sc.insert(0, "holdout_key", split.holdout_key)
            sc.insert(0, "holdout_scheme", split.scheme)
            frames.append(sc)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

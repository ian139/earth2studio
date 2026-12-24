"""Stage 2: Freeze the new Rule-2 sealed test set for all 15 regions.

Strict isolation:
  - Previously scored stations (43 pilot + batch1 stations) are ALWAYS dev-only.
  - WY2024-WY2026 are used winters (dev only for non-sealed stations).
  - WY2023 is the unused sealed winter (never used in v1 or v2).
  - ~25% of newly discovered unused stations per region (stratified by elevation,
    including at least 1 high-elevation station where available) are sealed across
    ALL winters to test spatial/elevation transfer.
  - Rows where (water_year == 2023 AND previously_used) are excluded from BOTH
    dev and sealed_test so zero WY2023 weather leaks into dev and zero used
    stations enter sealed_test.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from snowfall.v3.paths import V3_DATA_DIR, ensure_dirs

SPLITS_V3_JSON = V3_DATA_DIR / "splits_v3.json"
SEALED_WINTER_WY = 2023
DEV_WINTERS = (2022, 2024, 2025, 2026)  # WY2022 included only if NBM version check passes


def build_splits_v3(*, include_wy2022_in_dev: bool = True, seed: int = 20261224) -> dict:
    ensure_dirs()
    if SPLITS_V3_JSON.exists():
        print(f"[splits-v3] Sealed split already exists (immutable): {SPLITS_V3_JSON}", flush=True)
        return json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))

    st_df = pd.read_parquet(V3_DATA_DIR / "stations_15r.parquet")
    rng = np.random.default_rng(seed)

    sealed_stations: list[str] = []
    used_dev_only: list[str] = []
    new_dev_stations: list[str] = []
    per_region_summary: dict[str, dict] = {}

    for reg, grp in st_df.groupby("region", sort=True):
        used = grp[grp["previously_used"]]["station_id"].astype(str).tolist()
        fresh = grp[~grp["previously_used"]].sort_values("elevation_ft", ascending=False).copy()
        used_dev_only.extend(used)

        n_fresh = len(fresh)
        # Hold out ~25% of unused stations (at least 1 if n_fresh >= 4, cap so >= 4 dev stations remain)
        n_hold = max(1, round(0.25 * n_fresh)) if n_fresh >= 4 else 0
        # Always keep at least 3 dev stations in the region
        n_hold = min(n_hold, max(0, len(used) + n_fresh - 3))

        if n_hold > 0:
            # Stratified pick across elevation quantiles (deterministic seed)
            idxs = np.linspace(0, n_fresh - 1, n_hold, dtype=int)
            # Small jitter avoiding duplicates
            chosen_pos = sorted(set(int(i) for i in idxs))
            # Prefer testing high-elevation transfer: ensure rank-1 (2nd highest) or highest unused included if n_hold>=2
            if n_hold >= 2 and 0 not in chosen_pos:
                chosen_pos[0] = 0
            held = fresh.iloc[chosen_pos]["station_id"].astype(str).tolist()
            rest = [s for s in fresh["station_id"].astype(str).tolist() if s not in held]
        else:
            held = []
            rest = fresh["station_id"].astype(str).tolist()

        sealed_stations.extend(held)
        new_dev_stations.extend(rest)
        per_region_summary[str(reg)] = {
            "n_total": int(len(grp)),
            "n_prev_used_dev": int(len(used)),
            "n_new_dev": int(len(rest)),
            "n_sealed_stations": int(len(held)),
            "sealed_station_ids": held,
            "sealed_elevs_ft": [round(float(x)) for x in fresh[fresh["station_id"].isin(held)]["elevation_ft"].tolist()],
        }

    # Check zero overlap
    assert set(sealed_stations).isdisjoint(set(used_dev_only)), "Used station leaked into sealed_stations!"
    assert set(sealed_stations).isdisjoint(set(new_dev_stations)), "Overlap between dev and sealed stations!"

    dev_wys = [2022, 2024, 2025, 2026] if include_wy2022_in_dev else [2024, 2025, 2026]
    payload = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "sealed_winter_wy": SEALED_WINTER_WY,
        "dev_winters": dev_wys,
        "include_wy2022_in_dev": bool(include_wy2022_in_dev),
        "n_stations_total": int(len(st_df)),
        "n_prev_used_dev_only": int(len(used_dev_only)),
        "n_new_dev_stations": int(len(new_dev_stations)),
        "n_sealed_stations": int(len(sealed_stations)),
        "previously_used_station_ids": sorted(used_dev_only),
        "sealed_station_ids": sorted(sealed_stations),
        "per_region": per_region_summary,
    }
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    payload["sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    SPLITS_V3_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[splits-v3] Sealed split written: {SPLITS_V3_JSON} "
        f"(sealed_wy={SEALED_WINTER_WY}, dev_wys={dev_wys}, "
        f"sealed_stations={len(sealed_stations)}, sha256={payload['sha256'][:16]}...)",
        flush=True,
    )
    return payload


def assign_split_column(df: pd.DataFrame, splits: dict | None = None) -> pd.Series:
    """Assign 'dev', 'sealed_test', or 'excluded' strictly per Rule 2."""
    if splits is None:
        splits = json.loads(SPLITS_V3_JSON.read_text(encoding="utf-8"))
    sealed_st = set(splits["sealed_station_ids"])
    used_st = set(splits["previously_used_station_ids"])
    sealed_wy = int(splits["sealed_winter_wy"])
    dev_wys = set(int(w) for w in splits["dev_winters"])

    sid = df["station_id"].astype(str)
    wy = df["water_year"].astype(int)
    in_sealed_st = sid.isin(sealed_st)
    in_used_st = sid.isin(used_st)

    # Strict rule:
    # - Sealed station -> sealed_test (only on sealed_wy or dev_wys, never mixing unknown)
    # - WY2023 on previously_used station -> excluded (no WY2023 weather in dev, no used stn in sealed_test)
    # - WY2023 on unused station -> sealed_test
    # - dev_wys on non-sealed station -> dev
    out = np.full(len(df), "excluded", dtype=object)
    out[(wy.isin(dev_wys) & ~in_sealed_st).to_numpy()] = "dev"
    out[((wy == sealed_wy) & ~in_used_st).to_numpy()] = "sealed_test"
    out[(in_sealed_st & (wy.isin(dev_wys) | (wy == sealed_wy))).to_numpy()] = "sealed_test"
    return pd.Series(out, index=df.index, name="split")


if __name__ == "__main__":
    build_splits_v3()

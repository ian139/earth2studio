"""Stage 5: Freeze recommended snowfall model v3 bundle and manifest.

Only promotes a Stage 4 model over Stage 3 (`s3_eb_rel_k60`) in a region if it
passed the Rule-7 bar on dev_oof AND did NOT regress on the one-shot Stage 4
sealed test opening (i.e. verdict_vs_stage3 == 'better' or 'no clear difference'
with positive mean gain; any 'worse' stays on Stage 3 honest range!).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from snowfall.v3.metrics_v3 import WINDOWS_DAYS
from snowfall.v3.paths import REPORTS_DIR, V3_DATA_DIR, ensure_dirs

FROZEN_V3_JOBLIB = V3_DATA_DIR / "frozen_model_v3.joblib"
FROZEN_V3_MANIFEST = V3_DATA_DIR / "frozen_model_v3_manifest.json"
HISTORICAL_CUTOFF_UTC = "2026-05-31T23:59:59Z"


def _git_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def freeze_v3() -> dict:
    ensure_dirs()
    s3_data = joblib.load(V3_DATA_DIR / "stage3_honest_range.joblib")
    s4_data = joblib.load(V3_DATA_DIR / "stage4_fitted_bundles.joblib")
    s4_verdicts = pd.read_csv(REPORTS_DIR / "stage4_verdicts.csv")

    # Build final per-region routing table strictly honoring sealed-test verdicts:
    # Keep Stage 4 ONLY when sealed-test verdict vs Stage 3 is 'better'.
    # Otherwise keep Stage 3 (`s3_eb_rel_k60`, NBM-only, ready 13:10Z)!
    routing: dict[str, str] = {}
    for r in s4_verdicts.itertuples(index=False):
        if str(r.chosen_model) != "s3_eb_rel_k60" and str(r.verdict_vs_stage3) == "better":
            routing[str(r.region)] = str(r.chosen_model)
        else:
            routing[str(r.region)] = "s3_eb_rel_k60"

    needed_ml = set()
    for m in routing.values():
        if m == "s3_eb_rel_k60":
            continue
        if m in ("h6_blend_tree_emos_s3", "h7_blend_tail_fix"):
            needed_ml.add("h4_nbm_hrrr_gfs_gefs")
            needed_ml.add("h5_emos_gefs")
        else:
            needed_ml.add(m)

    ml_bundles = {k: v for k, v in s4_data["bundles"].items() if k in needed_ml}
    payload = {
        "version": "frozen_model_v3",
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "historical_cutoff_utc": HISTORICAL_CUTOFF_UTC,
        "git_commit": _git_short(),
        "routing": routing,
        "s3_tables": s3_data["tables"],
        "ml_bundles": ml_bundles,
        "windows_days": list(WINDOWS_DAYS),
    }
    joblib.dump(payload, FROZEN_V3_JOBLIB, compress=3)
    sha = hashlib.sha256(FROZEN_V3_JOBLIB.read_bytes()).hexdigest()
    size_bytes = FROZEN_V3_JOBLIB.stat().st_size

    manifest = {
        "version": "frozen_model_v3",
        "frozen_at_utc": payload["frozen_at_utc"],
        "git_commit": payload["git_commit"],
        "historical_cutoff_utc": HISTORICAL_CUTOFF_UTC,
        "joblib_filename": FROZEN_V3_JOBLIB.name,
        "joblib_sha256": sha,
        "joblib_bytes": size_bytes,
        "windows_days": list(WINDOWS_DAYS),
        "routing": routing,
        "n_regions_s4_ml": int(sum(1 for v in routing.values() if v != "s3_eb_rel_k60")),
        "n_regions_s3_nbm_only": int(sum(1 for v in routing.values() if v == "s3_eb_rel_k60")),
        "needed_ml_bundles": sorted(needed_ml),
    }
    FROZEN_V3_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[freeze-v3] Wrote {FROZEN_V3_JOBLIB.name} ({size_bytes} bytes, sha256={sha})", flush=True)
    print(f"[freeze-v3] Routing: {manifest['n_regions_s4_ml']} ML region(s), {manifest['n_regions_s3_nbm_only']} Stage 3 NBM-only region(s).", flush=True)
    return manifest


if __name__ == "__main__":
    freeze_v3()

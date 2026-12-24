"""One-command CLI for the pilot snowfall backtest and scoreboard."""

from __future__ import annotations

import argparse
import json

from snowfall.backtest.backfill import run_backfill
from snowfall.backtest.report import generate_html_report
from snowfall.backtest.score import (
    DIAG_JSON,
    REPORTS_DIR,
    load_baseline_forecasts,
    replay_prod_current,
    score_models,
    upsert_scores_csv,
)
from snowfall.backtest.splits import write_frozen_splits
from snowfall.backtest.truth import build_frozen_truth, load_truth


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot snowfall backtest CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_truth = sub.add_parser("truth", help="Fetch and freeze GHCN truth + splits")
    p_truth.add_argument("--force", action="store_true")

    p_bf = sub.add_parser("backfill", help="Backfill NBM, HRRR, GFS, IFS archives")
    p_bf.add_argument("--sources", default="nbm,hrrr,gfs,ifs")
    p_bf.add_argument("--stride-days", type=int, default=3)
    p_bf.add_argument("--max-workers", type=int, default=8)
    p_bf.add_argument("--limit-cycles", type=int, default=None)

    p_run = sub.add_parser("run", help="Score baselines + prod_current and refresh reports")
    p_run.add_argument("--experiment", default="exp000_baseline")
    p_run.add_argument("--stage", default="Stage 1: Scoreboard Built")
    p_run.add_argument(
        "--next-action", default="Step 2: Fix grid-cell elevation scaling and NBM bias"
    )
    p_run.add_argument("--candidate-model", default="prod_current")
    p_run.add_argument("--include-test", action="store_true")

    args = parser.parse_args()

    if args.cmd == "truth":
        st, tr, audit = build_frozen_truth(force=args.force)
        write_frozen_splits(force=args.force)
        print(f"Frozen truth: stations={len(st)} rows={len(tr)} snow_days={audit['total_snow_days']}")
        return

    if args.cmd == "backfill":
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]
        counts = run_backfill(
            sources=sources,
            stride_days=args.stride_days,
            max_workers=args.max_workers,
            limit_cycles=args.limit_cycles,
        )
        print("Backfill row counts:", counts)
        return

    if args.cmd == "run":
        stations_df, _ = load_truth()
        frames = load_baseline_forecasts()
        if "nbm" not in frames:
            raise SystemExit("NBM forecast parquet missing; run `backfill --sources nbm` first")
        frames["prod_current"] = replay_prod_current(frames["nbm"], stations_df)
        scores_df, diag = score_models(
            frames,
            experiment_id=args.experiment,
            include_test=args.include_test,
        )
        if scores_df.empty:
            raise SystemExit("Scoreboard produced zero rows!")
        upsert_scores_csv(scores_df)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        DIAG_JSON.write_text(json.dumps(diag, separators=(",", ":")), encoding="utf-8")
        generate_html_report(
            stage=args.stage,
            next_action=args.next_action,
            candidate_model=args.candidate_model,
        )
        pe = scores_df[(scores_df["region"] == "pilot_eq") & (scores_df["lead_bucket"].isin(["d1-3", "all"]))]
        print(pe[["split", "lead_bucket", "model", "n_pairs", "n_snow_days", "crps_in", "crps_skill_vs_nbm", "snow_day_bias_in", "coverage_80"]].to_string(index=False))


if __name__ == "__main__":
    main()

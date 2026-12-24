"""Deployment readiness checks for Snowfall R2/KV payloads and macOS launchd scheduling."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import plistlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from snowfall.catalog import load_pilot_catalog
from snowfall.serve.payload import validate_resort_payload

DEFAULT_PLIST_PATH = Path("snowfall/serve/com.ski-tracker.snowfall.plist")
DEFAULT_PAYLOADS_DIR = Path("snowfall/data/payloads")
DEFAULT_R2_BUCKET = "ski-tracker-data"
DEFAULT_R2_PREFIX = "snowfall/v1"
CACHE_CONTROL_FORECAST = "public, max-age=900"
CACHE_CONTROL_SCORECARD = "public, max-age=3600"


def _measure_bytes(raw_data: bytes) -> dict[str, Any]:
    raw_bytes = len(raw_data)
    gzip_data = gzip.compress(raw_data, compresslevel=6, mtime=0)
    gzip_bytes = len(gzip_data)
    gzip_kb = round(gzip_bytes / 1024.0, 4)
    compression_ratio = round(raw_bytes / gzip_bytes, 4) if gzip_bytes > 0 else 0.0
    sha256 = hashlib.sha256(raw_data).hexdigest()
    return {
        "raw_bytes": raw_bytes,
        "gzip_bytes": gzip_bytes,
        "gzip_kb": gzip_kb,
        "compression_ratio": compression_ratio,
        "sha256": sha256,
    }


def _build_r2_key(prefix: str, rel_path: str) -> str:
    clean_prefix = prefix.strip("/")
    clean_rel = rel_path.lstrip("/")
    return f"{clean_prefix}/{clean_rel}" if clean_prefix else clean_rel


def inspect_payload_bundle(
    payloads_dir: Path | str,
    *,
    max_resort_gzip_kb: float = 32.0,
    expected_resorts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Validate a generated payload bundle, measure gzip sizes, and build R2 key inventory.

    Compression ratios are reported as ``raw_bytes / gzip_bytes`` (higher means
    stronger compression).
    """
    root = Path(payloads_dir)
    errors: list[str] = []
    warnings: list[str] = []
    files: list[dict[str, Any]] = []
    r2_keys: list[str] = []
    degraded_resorts: list[str] = []
    found_resort_slugs: list[str] = []
    manifest_resorts: list[str] | None = None

    if not root.is_dir():
        errors.append(f"Payloads directory does not exist: {root}")
        missing_expected = sorted(set(expected_resorts)) if expected_resorts is not None else []
        if missing_expected:
            errors.append(f"Missing expected resorts: {', '.join(missing_expected)}")
        return {
            "payloads_dir": str(root),
            "passed": False,
            "errors": errors,
            "warnings": warnings,
            "files": files,
            "resort_count": 0,
            "degraded_resorts": degraded_resorts,
            "missing_expected_resorts": missing_expected,
            "max_resort_gzip_kb": float(max_resort_gzip_kb),
            "total_raw_bytes": 0,
            "total_gzip_bytes": 0,
            "overall_compression_ratio": 0.0,
            "r2_keys": r2_keys,
        }

    # 1. manifest.json
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        errors.append("Missing manifest.json")
    else:
        raw_data = manifest_path.read_bytes()
        metrics = _measure_bytes(raw_data)
        valid = True
        try:
            manifest_obj = json.loads(raw_data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            valid = False
            errors.append(f"Invalid JSON in manifest.json: {exc}")
        else:
            if not isinstance(manifest_obj, dict):
                valid = False
                errors.append("manifest.json root must be a JSON object")
            else:
                if "schema_version" not in manifest_obj:
                    valid = False
                    errors.append("manifest.json missing 'schema_version'")
                resorts_field = manifest_obj.get("resorts")
                if not isinstance(resorts_field, list) or not all(
                    isinstance(s, str) for s in resorts_field
                ):
                    valid = False
                    errors.append("manifest.json 'resorts' must be a list of strings")
                else:
                    manifest_resorts = list(resorts_field)

        rel_path = "manifest.json"
        r2_key = _build_r2_key(DEFAULT_R2_PREFIX, rel_path)
        r2_keys.append(r2_key)
        files.append(
            {
                "kind": "manifest",
                "slug": None,
                "local_path": str(manifest_path),
                "rel_path": rel_path,
                "r2_key": r2_key,
                "valid": valid,
                "degraded": False,
                **metrics,
            }
        )

    # 2. scorecard.json
    scorecard_path = root / "scorecard.json"
    if not scorecard_path.is_file():
        errors.append("Missing scorecard.json")
    else:
        raw_data = scorecard_path.read_bytes()
        metrics = _measure_bytes(raw_data)
        valid = True
        try:
            scorecard_obj = json.loads(raw_data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            valid = False
            errors.append(f"Invalid JSON in scorecard.json: {exc}")
        else:
            if not isinstance(scorecard_obj, dict):
                valid = False
                errors.append("scorecard.json root must be a JSON object")
            else:
                if "schema_version" not in scorecard_obj:
                    valid = False
                    errors.append("scorecard.json missing 'schema_version'")
                if not isinstance(scorecard_obj.get("rows"), list):
                    valid = False
                    errors.append("scorecard.json 'rows' must be a list")

        rel_path = "scorecard.json"
        r2_key = _build_r2_key(DEFAULT_R2_PREFIX, rel_path)
        r2_keys.append(r2_key)
        files.append(
            {
                "kind": "scorecard",
                "slug": None,
                "local_path": str(scorecard_path),
                "rel_path": rel_path,
                "r2_key": r2_key,
                "valid": valid,
                "degraded": False,
                **metrics,
            }
        )

    # 3. resorts/*.json
    resorts_dir = root / "resorts"
    if not resorts_dir.is_dir():
        errors.append("Missing resorts/ directory")
    else:
        resort_files = sorted(resorts_dir.glob("*.json"))
        if not resort_files:
            errors.append("No resort JSON files found in resorts/")
        for resort_path in resort_files:
            slug = resort_path.stem
            found_resort_slugs.append(slug)
            raw_data = resort_path.read_bytes()
            metrics = _measure_bytes(raw_data)
            valid = True
            degraded = False

            try:
                resort_obj = json.loads(raw_data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                valid = False
                errors.append(f"Invalid JSON in resorts/{resort_path.name}: {exc}")
            else:
                if not isinstance(resort_obj, dict):
                    valid = False
                    errors.append(f"resorts/{resort_path.name} root must be a JSON object")
                else:
                    try:
                        validate_resort_payload(resort_obj)
                    except (ValueError, TypeError, KeyError) as exc:
                        valid = False
                        errors.append(f"Validation failed for {slug}: {exc}")
                    else:
                        if resort_obj.get("resort_slug") != slug:
                            valid = False
                            errors.append(
                                f"Filename slug {slug!r} does not match payload resort_slug "
                                f"{resort_obj.get('resort_slug')!r}"
                            )
                        meta = resort_obj.get("metadata")
                        if isinstance(meta, Mapping) and bool(meta.get("degraded", False)):
                            degraded = True
                            degraded_resorts.append(slug)
                            warnings.append(f"Resort {slug!r} is marked degraded")

            if metrics["gzip_kb"] > max_resort_gzip_kb:
                valid = False
                errors.append(
                    f"Resort {slug!r} gzip size {metrics['gzip_kb']:.2f} KB exceeds "
                    f"budget {max_resort_gzip_kb:.2f} KB"
                )

            rel_path = f"resorts/{resort_path.name}"
            r2_key = _build_r2_key(DEFAULT_R2_PREFIX, rel_path)
            r2_keys.append(r2_key)
            files.append(
                {
                    "kind": "resort",
                    "slug": slug,
                    "local_path": str(resort_path),
                    "rel_path": rel_path,
                    "r2_key": r2_key,
                    "valid": valid,
                    "degraded": degraded,
                    **metrics,
                }
            )

    found_set = set(found_resort_slugs)
    if manifest_resorts is not None:
        manifest_set = set(manifest_resorts)
        missing_from_disk = sorted(manifest_set - found_set)
        if missing_from_disk:
            errors.append(
                f"Resorts listed in manifest.json but missing on disk: {', '.join(missing_from_disk)}"
            )
        extra_on_disk = sorted(found_set - manifest_set)
        if extra_on_disk:
            warnings.append(
                f"Resort files present on disk but not in manifest.json: {', '.join(extra_on_disk)}"
            )

    missing_expected_resorts: list[str] = []
    if expected_resorts is not None:
        missing_expected_resorts = sorted(set(expected_resorts) - found_set)
        if missing_expected_resorts:
            errors.append(
                f"Missing expected resorts: {', '.join(missing_expected_resorts)}"
            )

    total_raw_bytes = sum(int(f["raw_bytes"]) for f in files)
    total_gzip_bytes = sum(int(f["gzip_bytes"]) for f in files)
    overall_compression_ratio = (
        round(total_raw_bytes / total_gzip_bytes, 4) if total_gzip_bytes > 0 else 0.0
    )

    return {
        "payloads_dir": str(root),
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "files": files,
        "resort_count": len(found_resort_slugs),
        "degraded_resorts": sorted(degraded_resorts),
        "missing_expected_resorts": missing_expected_resorts,
        "max_resort_gzip_kb": float(max_resort_gzip_kb),
        "total_raw_bytes": total_raw_bytes,
        "total_gzip_bytes": total_gzip_bytes,
        "overall_compression_ratio": overall_compression_ratio,
        "r2_keys": r2_keys,
    }


def check_launchd_health(
    plist_path: Path | str = DEFAULT_PLIST_PATH,
) -> dict[str, Any]:
    """Validate the macOS launchd plist for 00Z/12Z operational forecast scheduling."""
    path = Path(plist_path)
    errors: list[str] = []
    warnings: list[str] = []
    label: str | None = None
    working_directory: str | None = None
    program_arguments: list[str] = []
    schedule: list[dict[str, int]] = []
    installed = False
    launch_agent_path: str | None = None

    if not path.is_file():
        errors.append(f"Launchd plist not found: {path}")
        return {
            "passed": False,
            "plist_path": str(path),
            "label": label,
            "working_directory": working_directory,
            "program_arguments": program_arguments,
            "schedule": schedule,
            "installed": installed,
            "launch_agent_path": launch_agent_path,
            "errors": errors,
            "warnings": warnings,
        }

    try:
        data = plistlib.loads(path.read_bytes())
    except Exception as exc:
        errors.append(f"Failed to parse plist XML: {exc}")
        return {
            "passed": False,
            "plist_path": str(path),
            "label": label,
            "working_directory": working_directory,
            "program_arguments": program_arguments,
            "schedule": schedule,
            "installed": installed,
            "launch_agent_path": launch_agent_path,
            "errors": errors,
            "warnings": warnings,
        }

    if not isinstance(data, dict):
        errors.append("Plist root must be a <dict>")
    else:
        raw_label = data.get("Label")
        if isinstance(raw_label, str) and raw_label.strip():
            label = raw_label.strip()
            agent_plist = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"
            launch_agent_path = str(agent_plist)
            installed = agent_plist.is_file()
        else:
            errors.append("Plist missing non-empty string 'Label'")

        raw_wd = data.get("WorkingDirectory")
        if isinstance(raw_wd, str) and raw_wd.strip():
            working_directory = raw_wd.strip()
            if not Path(working_directory).is_dir():
                errors.append(f"WorkingDirectory does not exist: {working_directory}")
        else:
            errors.append("Plist missing non-empty string 'WorkingDirectory'")

        raw_args = data.get("ProgramArguments")
        if (
            isinstance(raw_args, list)
            and len(raw_args) > 0
            and all(isinstance(a, str) and a for a in raw_args)
        ):
            program_arguments = list(raw_args)
            python_exec = Path(program_arguments[0])
            if not python_exec.is_file():
                errors.append(f"Python executable does not exist: {python_exec}")
            if "run-forecast" not in program_arguments:
                errors.append("ProgramArguments must include 'run-forecast'")
        else:
            errors.append("Plist missing non-empty string array 'ProgramArguments'")

        raw_interval = data.get("StartCalendarInterval")
        if not isinstance(raw_interval, list) or len(raw_interval) != 2:
            errors.append(
                "StartCalendarInterval must contain exactly 2 entries aligned with 00Z/12Z cycles"
            )
        else:
            hours: list[int] = []
            valid_entries = True
            for idx, entry in enumerate(raw_interval):
                if not isinstance(entry, dict):
                    errors.append(f"StartCalendarInterval[{idx}] must be a dict")
                    valid_entries = False
                    continue
                hour = entry.get("Hour")
                minute = entry.get("Minute")
                if (
                    isinstance(hour, bool)
                    or not isinstance(hour, int)
                    or not (0 <= hour <= 23)
                ):
                    errors.append(f"StartCalendarInterval[{idx}] has invalid Hour: {hour!r}")
                    valid_entries = False
                    continue
                if (
                    isinstance(minute, bool)
                    or not isinstance(minute, int)
                    or not (0 <= minute <= 59)
                ):
                    errors.append(f"StartCalendarInterval[{idx}] has invalid Minute: {minute!r}")
                    valid_entries = False
                    continue
                schedule.append({"Hour": hour, "Minute": minute})
                hours.append(hour)

            if valid_entries and len(hours) == 2:
                if abs(hours[1] - hours[0]) != 12:
                    errors.append(
                        f"StartCalendarInterval hours {hours} are not 12 hours apart (00Z/12Z cadence)"
                    )
                if schedule[0]["Minute"] != schedule[1]["Minute"]:
                    warnings.append(
                        f"StartCalendarInterval minutes differ across cycles: "
                        f"{schedule[0]['Minute']} vs {schedule[1]['Minute']}"
                    )

    return {
        "passed": len(errors) == 0,
        "plist_path": str(path),
        "label": label,
        "working_directory": working_directory,
        "program_arguments": program_arguments,
        "schedule": schedule,
        "installed": installed,
        "launch_agent_path": launch_agent_path,
        "errors": errors,
        "warnings": warnings,
    }


def build_r2_upload_plan(
    report: Mapping[str, Any],
    *,
    bucket: str = DEFAULT_R2_BUCKET,
    prefix: str = DEFAULT_R2_PREFIX,
) -> list[dict[str, Any]]:
    """Build a dry-run Cloudflare R2/KV upload manifest from an inspection report."""
    plan: list[dict[str, Any]] = []
    for entry in report.get("files", []):
        local_path = str(entry["local_path"])
        rel_path = entry.get("rel_path")
        if not rel_path:
            existing_key = str(entry.get("r2_key", ""))
            if existing_key.startswith(f"{DEFAULT_R2_PREFIX}/"):
                rel_path = existing_key[len(DEFAULT_R2_PREFIX) + 1 :]
            else:
                rel_path = Path(local_path).name

        kind = entry.get("kind")
        if kind == "scorecard" or rel_path == "scorecard.json":
            cache_control = CACHE_CONTROL_SCORECARD
        else:
            cache_control = CACHE_CONTROL_FORECAST

        sha256 = entry.get("sha256")
        raw_bytes = entry.get("raw_bytes")
        gzip_bytes = entry.get("gzip_bytes")
        if not sha256 or raw_bytes is None or gzip_bytes is None:
            measured = _measure_bytes(Path(local_path).read_bytes())
            sha256 = sha256 or measured["sha256"]
            raw_bytes = measured["raw_bytes"] if raw_bytes is None else int(raw_bytes)
            gzip_bytes = measured["gzip_bytes"] if gzip_bytes is None else int(gzip_bytes)

        plan.append(
            {
                "bucket": bucket,
                "local_path": local_path,
                "r2_key": _build_r2_key(prefix, str(rel_path)),
                "content_type": "application/json",
                "cache_control": cache_control,
                "raw_bytes": int(raw_bytes),
                "gzip_bytes": int(gzip_bytes),
                "sha256": str(sha256),
            }
        )
    return plan


def _format_summary_table(
    bundle_report: Mapping[str, Any],
    launchd_report: Mapping[str, Any] | None,
    upload_plan: Sequence[Mapping[str, Any]],
    *,
    bucket: str,
    prefix: str,
) -> str:
    lines: list[str] = []
    bundle_status = "PASS" if bundle_report["passed"] else "FAIL"
    lines.append(f"Payload Bundle Check: {bundle_status} ({bundle_report['payloads_dir']})")
    lines.append(
        f"  Resorts: {bundle_report['resort_count']} | "
        f"Raw: {bundle_report['total_raw_bytes']:,} B | "
        f"Gzip(6): {bundle_report['total_gzip_bytes']:,} B | "
        f"Ratio: {bundle_report['overall_compression_ratio']:.2f}x | "
        f"Budget: <= {bundle_report['max_resort_gzip_kb']:.1f} KB/resort"
    )

    files = bundle_report.get("files", [])
    if files:
        lines.append("")
        lines.append(f"{'R2 Key':<48} {'Raw B':>9} {'Gzip B':>9} {'Ratio':>7} {'Status':>8}")
        lines.append("-" * 86)
        for f in files:
            status = "DEGRADED" if f.get("degraded") else ("OK" if f.get("valid") else "FAIL")
            lines.append(
                f"{f['r2_key']:<48} {f['raw_bytes']:>9,} {f['gzip_bytes']:>9,} "
                f"{f['compression_ratio']:>6.2f}x {status:>8}"
            )

    if launchd_report is not None:
        launchd_status = "PASS" if launchd_report["passed"] else "FAIL"
        lines.append("")
        lines.append(
            f"Launchd Health Check: {launchd_status} "
            f"(label={launchd_report['label']}, installed={launchd_report['installed']})"
        )

    lines.append("")
    lines.append(
        f"R2 Dry-Run Upload Plan: {len(upload_plan)} objects -> r2://{bucket}/{prefix.strip('/')}"
    )

    all_warnings = list(bundle_report.get("warnings", []))
    if launchd_report is not None:
        all_warnings.extend(launchd_report.get("warnings", []))
    if all_warnings:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in all_warnings)

    all_errors = list(bundle_report.get("errors", []))
    if launchd_report is not None:
        all_errors.extend(launchd_report.get("errors", []))
    if all_errors:
        lines.append("")
        lines.append("Errors:")
        lines.extend(f"  - {err}" for err in all_errors)

    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m snowfall.serve.deploy_check",
        description="Verify Snowfall payload bundle, launchd schedule, and R2/KV upload plan.",
    )
    parser.add_argument(
        "--payloads-dir",
        type=Path,
        default=DEFAULT_PAYLOADS_DIR,
        help="Directory containing manifest.json, scorecard.json, and resorts/*.json.",
    )
    parser.add_argument(
        "--bucket",
        default=DEFAULT_R2_BUCKET,
        help="Target Cloudflare R2 bucket name for dry-run upload plan.",
    )
    parser.add_argument(
        "--prefix",
        default=DEFAULT_R2_PREFIX,
        help="Target R2 key prefix (default: snowfall/v1).",
    )
    parser.add_argument(
        "--max-resort-gzip-kb",
        type=float,
        default=32.0,
        help="Maximum allowed gzip-level-6 size in KiB per resort payload.",
    )
    parser.add_argument(
        "--plist",
        type=Path,
        default=DEFAULT_PLIST_PATH,
        help="Path to the macOS launchd plist to validate.",
    )
    parser.add_argument(
        "--skip-launchd",
        action="store_true",
        help="Skip macOS launchd plist validation.",
    )
    parser.add_argument(
        "--expected-pilot-resorts",
        action="store_true",
        help="Require all pilot catalog resorts to be present in the bundle.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output the full structured report as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for deployment readiness checks."""
    args = _build_arg_parser().parse_args(argv)
    expected: list[str] | None = None
    if args.expected_pilot_resorts:
        expected = sorted(load_pilot_catalog().resorts_by_slug.keys())

    bundle_report = inspect_payload_bundle(
        args.payloads_dir,
        max_resort_gzip_kb=args.max_resort_gzip_kb,
        expected_resorts=expected,
    )
    launchd_report = None if args.skip_launchd else check_launchd_health(args.plist)
    upload_plan = build_r2_upload_plan(
        bundle_report,
        bucket=args.bucket,
        prefix=args.prefix,
    )

    overall_passed = bool(bundle_report["passed"]) and (
        True if launchd_report is None else bool(launchd_report["passed"])
    )

    if args.json:
        output = {
            "passed": overall_passed,
            "bundle": bundle_report,
            "launchd": launchd_report,
            "upload_plan": upload_plan,
        }
        print(json.dumps(output, indent=2))
    else:
        print(
            _format_summary_table(
                bundle_report,
                launchd_report,
                upload_plan,
                bucket=args.bucket,
                prefix=args.prefix,
            )
        )

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

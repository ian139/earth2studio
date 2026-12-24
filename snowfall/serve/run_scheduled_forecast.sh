#!/usr/bin/env bash
# Scheduled operational forecast + ski-tracker publish wrapper for macOS launchd.
# Writes new payloads into a staging directory first so a failed run never
# corrupts previously published payloads. KV upload stays off unless
# SNOWFALL_UPLOAD_KV=1.
set -euo pipefail

export PATH="/opt/homebrew/bin:${HOME}/.local/bin:${PATH}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${SNOWFALL_REPO_DIR:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PAYLOADS_DIR="${SNOWFALL_PAYLOADS_DIR:-${REPO_DIR}/snowfall/data/payloads}"
SKI_TRACKER_DIR="${SKI_TRACKER_DIR:-/Users/ian/Projects/ski-tracker}"
UPLOAD_KV="${SNOWFALL_UPLOAD_KV:-0}"
WRANGLER_CONFIG="${WRANGLER_CONFIG:-/Users/ian/Projects/ski-tracker/wrangler.jsonc}"
STORE_DIR="${SNOWFALL_STORE_DIR:-}"
PILOT_ONLY="${SNOWFALL_PILOT_ONLY:-0}"

if [[ "${1:-}" == "--pilot-only" ]]; then
    PILOT_ONLY=1
fi

export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

log() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

cd "${REPO_DIR}"

if [[ -x "${REPO_DIR}/.venv/bin/python" ]]; then
    PYTHON_CMD=("${REPO_DIR}/.venv/bin/python")
elif [[ -x "/Users/ian/Projects/earth2studio/.venv/bin/python" ]]; then
    PYTHON_CMD=("/Users/ian/Projects/earth2studio/.venv/bin/python")
elif command -v uv >/dev/null 2>&1; then
    PYTHON_CMD=(uv run python)
else
    PYTHON_CMD=(python3)
fi

mkdir -p "$(dirname "${PAYLOADS_DIR}")"
STAGE_DIR="$(mktemp -d "$(dirname "${PAYLOADS_DIR}")/.payloads-stage.XXXXXX")"
BACKUP_DIR=""

cleanup() {
    rm -rf "${STAGE_DIR}"
    if [[ -n "${BACKUP_DIR}" && -d "${BACKUP_DIR}" ]]; then
        rm -rf "${BACKUP_DIR}"
    fi
}
trap cleanup EXIT

if [[ "${PILOT_ONLY}" == "1" ]]; then
    log "Starting pilot snowfall run-forecast into staging dir ${STAGE_DIR}"
    "${PYTHON_CMD[@]}" -m snowfall.cli run-forecast --out-dir "${STAGE_DIR}"
else
    log "Starting NA grid_fetch forecast into staging dir ${STAGE_DIR}"
    "${PYTHON_CMD[@]}" -m snowfall.ensemble.grid_fetch --out-dir "${STAGE_DIR}"
fi

if [[ ! -f "${STAGE_DIR}/manifest.json" || ! -d "${STAGE_DIR}/resorts" ]]; then
    log "ERROR: forecast command did not produce manifest.json and resorts/; keeping previous payloads"
    exit 1
fi

if [[ -d "${PAYLOADS_DIR}" ]]; then
    BACKUP_DIR="$(mktemp -d "$(dirname "${PAYLOADS_DIR}")/.payloads-bak.XXXXXX")"
    mv "${PAYLOADS_DIR}" "${BACKUP_DIR}/previous"
fi
mv "${STAGE_DIR}" "${PAYLOADS_DIR}"
STAGE_DIR="$(mktemp -d "$(dirname "${PAYLOADS_DIR}")/.payloads-stage.XXXXXX")"
log "Promoted staged payloads to ${PAYLOADS_DIR}"

SCORECARD_BASE_DIR="${STORE_DIR:-${REPO_DIR}/snowfall/data}"
SCORECARD_PATH="${SCORECARD_BASE_DIR}/na_scorecard.json"
if [[ -d "${SKI_TRACKER_DIR}/public/history" ]]; then
    log "Computing regional verification scorecard into ${SCORECARD_PATH}"
    if ! "${PYTHON_CMD[@]}" -m snowfall.verify.regional_scorecard \
        --payloads-dir "${PAYLOADS_DIR}" \
        --archive-dir "${SCORECARD_BASE_DIR}/na_forecast_archive" \
        --history-dir "${SKI_TRACKER_DIR}/public/history" \
        --ski-tracker-forecast "${SKI_TRACKER_DIR}/public/data/forecast.json" \
        --pilot-scorecard "${SCORECARD_BASE_DIR}/payloads/scorecard.json" \
        --out "${SCORECARD_PATH}"; then
        log "WARNING: regional_scorecard failed; continuing publish without updated scorecard"
    fi
else
    log "History directory ${SKI_TRACKER_DIR}/public/history missing; skipping regional_scorecard"
fi

PUBLISH_ARGS=(
    --payloads-dir "${PAYLOADS_DIR}"
    --ski-tracker-dir "${SKI_TRACKER_DIR}"
    --wrangler-config "${WRANGLER_CONFIG}"
    --scorecard-path "${SCORECARD_PATH}"
)
if [[ -n "${STORE_DIR}" ]]; then
    PUBLISH_ARGS+=(--store-dir "${STORE_DIR}")
fi
if [[ "${UPLOAD_KV}" == "1" ]]; then
    PUBLISH_ARGS+=(--upload-kv)
fi

log "Publishing split index, region bundles, and DEMs to ${SKI_TRACKER_DIR} (upload_kv=${UPLOAD_KV})"
"${PYTHON_CMD[@]}" -m snowfall.serve.publish_ski_tracker "${PUBLISH_ARGS[@]}"
log "Scheduled snowfall forecast and publish completed successfully"

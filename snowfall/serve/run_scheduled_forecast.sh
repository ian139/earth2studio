#!/usr/bin/env bash
# Hourly snowfall job: publish the newest complete NBM cycle (map grids, resort
# forecasts, verification scorecard) to snow.immemorized.com, which
# ski.immemorized.com proxies. Exits early when that cycle is already live.
set -euo pipefail

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:${PATH}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DATA_DIR="${SNOWFALL_DATA_DIR:-/Users/ian/Projects/earth2studio/snowfall/data}"
SKI_TRACKER_DIR="${SKI_TRACKER_DIR:-/Users/ian/Projects/ski-tracker}"
PYTHON="${SNOWFALL_PYTHON:-/Users/ian/Projects/earth2studio/.venv/bin/python}"
MANIFEST_URL="${SNOWFALL_MANIFEST_URL:-https://snow.immemorized.com/api/conus/manifest}"
DEPLOY="${SNOWFALL_DEPLOY:-0}"
FORCE="${SNOWFALL_FORCE:-0}"
KEEP_CYCLES=3

export PYTHONPATH="${REPO_DIR}"
CONUS_DIR="${DATA_DIR}/conus"
LOCK_DIR="${DATA_DIR}/.scheduled_forecast.lock"

log() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

cycle_id_of() {
    "${PYTHON}" -c 'import json,sys; print(json.load(sys.stdin).get("cycle_id") or "")' 2>/dev/null || true
}

live_cycle() {
    { curl -fsS --max-time 20 "${MANIFEST_URL}?t=$(date +%s)" || true; } | cycle_id_of
}

trap 'log "ERROR: failed at line ${LINENO}"' ERR

mkdir -p "${CONUS_DIR}"
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
    owner="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
    if [[ -n "${owner}" ]] && kill -0 "${owner}" 2>/dev/null; then
        log "Another run (pid ${owner}) is active; exiting"
        exit 0
    fi
    log "Removing stale lock left by pid ${owner:-unknown}"
    rm -rf "${LOCK_DIR}"
    mkdir "${LOCK_DIR}"
fi
echo "$$" > "${LOCK_DIR}/pid"
DIST_DIR="$(mktemp -d "${TMPDIR:-/tmp}/snowfall-dist.XXXXXX")"
trap 'rm -rf "${LOCK_DIR}" "${DIST_DIR}"' EXIT

cd "${REPO_DIR}"

score_cycle() {
    "${PYTHON}" -m snowfall.verify.regional_scorecard \
        --data-dir "${DATA_DIR}" \
        --cycle-dir "${CONUS_DIR}/cycles/$1" \
        --history-dir "${SKI_TRACKER_DIR}/public/history" \
        --ski-tracker-forecast "${SKI_TRACKER_DIR}/public/data/forecast.json"
}

LATEST="${SNOWFALL_CYCLE_ID:-$("${PYTHON}" -c 'from snowfall.conus import find_latest_nbm_cycle; print(find_latest_nbm_cycle()[0])')}"
LOCAL="$({ cat "${CONUS_DIR}/latest.json" 2>/dev/null || true; } | cycle_id_of)"
LIVE="$(live_cycle)"

if [[ "${LIVE}" == "${LATEST}" && "${FORCE}" != "1" ]]; then
    # The daily NWS/HRDPS refresh can land after a cycle was first archived.
    if [[ "${LOCAL}" == "${LATEST}" ]]; then
        score_cycle "${LATEST}"
    fi
    log "Cycle ${LATEST} is already live"
    exit 0
fi

log "Publishing cycle ${LATEST} (live: ${LIVE:-none}, local: ${LOCAL:-none})"
if [[ "${LOCAL}" != "${LATEST}" || "${FORCE}" == "1" ]]; then
    "${PYTHON}" -m snowfall.cli --store "${DATA_DIR}" run-conus \
        --out-dir "${CONUS_DIR}" \
        --lut-cache "${CONUS_DIR}/luts" \
        --resorts-json "${SKI_TRACKER_DIR}/worker/resorts.json" \
        --cycle-id "${LATEST}"
fi

if ! score_cycle "${LATEST}"; then
    log "WARNING: scorecard failed; publishing the forecast with the previous scorecard"
fi

DEPLOY_ARGS=(--payloads-dir "${DATA_DIR}/payloads" --out-dir "${DIST_DIR}")
if [[ "${DEPLOY}" != "1" ]]; then
    DEPLOY_ARGS+=(--dry-run)
fi
"${PYTHON}" -m snowfall.cli --store "${DATA_DIR}" deploy-cf "${DEPLOY_ARGS[@]}"

find "${CONUS_DIR}/cycles" -mindepth 1 -maxdepth 1 -type d -name '[0-9]*T[0-9]*Z' \
    | sort -r | tail -n "+$((KEEP_CYCLES + 1))" | while IFS= read -r old; do
    log "Pruning ${old##*/}"
    rm -rf "${old}"
done

if [[ "${DEPLOY}" == "1" ]]; then
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do
        LIVE="$(live_cycle)"
        [[ "${LIVE}" == "${LATEST}" ]] && break
        sleep 10
    done
    if [[ "${LIVE}" != "${LATEST}" ]]; then
        log "ERROR: deployed ${LATEST} but the live site reports ${LIVE:-nothing}"
        exit 1
    fi
    log "Cycle ${LATEST} is live"
else
    log "Dry run finished for cycle ${LATEST}"
fi

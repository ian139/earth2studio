/**
 * The ski site's resorts: the list as places, and each one's forecast. The
 * forecast is the ski site's own, adjusted to mid-mountain, so both sites agree.
 */

let resorts = null;

export function loadResorts() {
  resorts ??= fetch('/api/conus/summary')
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.json();
    })
    .then((rows) =>
      rows.map(({ slug, name, state, score_region, lat, lon, mid_ft }) => ({
        id: slug,
        name,
        state,
        lat,
        lon,
        elev_ft: mid_ft,
        score_region,
        kind: 'resort',
      })),
    )
    .catch((error) => {
      resorts = null;
      throw error;
    });
  return resorts;
}

/** Published totals, keyed by the lead hour each ends at. */
const WINDOWS = { 24: '24h', 72: '72h', 168: '7d', 264: '11d' };
const forecasts = new Map();

/** The ski site's second forecast, from our own model. There is not always one. */
const EXPERIMENTAL_BASE = 'https://ski.immemorized.com/api/experimental';
const EXPERIMENTAL_MAX_AGE_MS = 36 * 3600e3;
const EXPERIMENTAL_KEY = 'snow-experimental';

let experimentalManifest = null;
let experimentalSummary = null;
let experimentalOn = null;

/** Resolves to the parsed file, or to null when it is missing or cannot be read. */
const experimentalFile = (name) =>
  fetch(`${EXPERIMENTAL_BASE}/${name}`)
    .then((response) => (response.ok ? response.json() : null))
    .catch(() => null);

/**
 * Resolves to the second forecast's manifest, its grids served from `grid_url`,
 * or to null when there is no recent one. Asked for once per page load.
 */
export function loadExperimentalManifest() {
  experimentalManifest ??= experimentalFile('manifest').then((manifest) =>
    manifest?.grids?.conus && Date.now() - Date.parse(manifest.init_time_utc) <= EXPERIMENTAL_MAX_AGE_MS
      ? { ...manifest, grid_url: `${EXPERIMENTAL_BASE}/grid` }
      : null,
  );
  return experimentalManifest;
}

/**
 * Resolves to a resort's second-forecast totals, `{ p10, p50, p90 }` inches keyed
 * by lead hour, or to null when it has none. The file is asked for once per page load.
 */
export function loadExperimentalTotals(slug) {
  experimentalSummary ??= experimentalFile('summary');
  return experimentalSummary.then((rows) => {
    const row = rows?.find((r) => r.slug === slug);
    if (!row?.experimental) return null;
    return Object.fromEntries(Object.entries(WINDOWS).map(([lead, key]) => [lead, row.totals[key]]));
  });
}

/** Whether the reader left the experimental forecast switched on. */
export function getExperimentalOn() {
  if (experimentalOn === null) {
    try {
      experimentalOn = localStorage.getItem(EXPERIMENTAL_KEY) === 'on';
    } catch {
      experimentalOn = false;
    }
  }
  return experimentalOn;
}

export function setExperimentalOn(on) {
  experimentalOn = on;
  try {
    localStorage.setItem(EXPERIMENTAL_KEY, on ? 'on' : 'off');
  } catch {
    // Storage is blocked: the choice lasts for this visit.
  }
}

/** Mid-mountain forecast steps in the shape of the map's `samplePoint` frames. */
function toFrames({ steps, windows }) {
  let expected = 0;
  let qpf = 0;
  return steps.map(({ mid, ...step }) => {
    expected += mid.p50_in;
    qpf += step.qpf_in;
    return {
      lead_hours: step.lead_hours,
      valid_time_utc: step.valid_time_utc,
      cum_p10_in: mid.cum_p10_in,
      cum_p50_in: windows[WINDOWS[step.lead_hours]]?.mid.p50_in ?? expected,
      cum_p90_in: mid.cum_p90_in,
      cum_qpf_in: qpf,
      snow_level_ft: step.snow_level_ft,
      slr: step.slr,
      ptype: step.ptype,
      gust_mph: step.gust_mph,
    };
  });
}

/** Resolves to `{ initTime, frames, resort }` for a resort. */
export function loadResortForecast(slug) {
  if (!forecasts.has(slug)) {
    const prefetched =
      window.__initialResort?.slug === slug ? window.__initialResort.promise : null;
    if (prefetched) window.__initialResort = null;
    const source = prefetched
      ? prefetched.then((data) => {
          if (data) return data;
          throw new Error('Prefetched resort missing');
        })
      : fetch(`/api/conus/resort/${encodeURIComponent(slug)}`).then((response) => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return response.json();
        });
    const forecast = source.then((data) => ({
      initTime: Date.parse(data.init_time_utc),
      frames: toFrames(data),
      resort: data.resort,
    }));
    forecast.catch(() => forecasts.delete(slug));
    forecasts.set(slug, forecast);
  }
  return forecasts.get(slug);
}

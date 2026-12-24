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
      rows.map(({ slug, name, state, lat, lon, mid_ft }) => ({
        id: slug,
        name,
        state,
        lat,
        lon,
        elev_ft: mid_ft,
        kind: 'resort',
      })),
    )
    .catch((error) => {
      resorts = null;
      throw error;
    });
  return resorts;
}

const Z90 = 1.28155;
/** Published totals, keyed by the lead hour each ends at. */
const WINDOWS = { 24: '24h', 72: '72h', 168: '7d', 264: '11d' };
const forecasts = new Map();

/**
 * Mid-mountain forecast steps in the shape of the map's `samplePoint` frames.
 * Low and high ends do not add up, so spread accumulates as in
 * snowfall/conus/resorts.py; the published totals are used where they exist.
 */
function toFrames({ steps, windows }) {
  let p50 = 0;
  let sigmas = 0;
  let squares = 0;
  let qpf = 0;
  return steps.map(({ mid, ...step }) => {
    const sigma = (mid.p90_in - mid.p10_in) / (2 * Z90);
    p50 += mid.p50_in;
    sigmas += sigma;
    squares += sigma * sigma;
    qpf += step.qpf_in;
    const spread = Z90 * Math.sqrt(0.75 * sigmas * sigmas + 0.25 * squares);
    const total = windows[WINDOWS[step.lead_hours]]?.mid;
    return {
      lead_hours: step.lead_hours,
      valid_time_utc: step.valid_time_utc,
      cum_p10_in: total?.p10_in ?? Math.max(0, p50 - spread),
      cum_p50_in: total?.p50_in ?? p50,
      cum_p90_in: total?.p90_in ?? p50 + spread,
      cum_qpf_in: qpf,
      snow_level_ft: step.snow_level_ft,
      slr: step.slr,
      ptype: step.ptype,
      gust_mph: step.gust_mph,
    };
  });
}

/** Resolves to `{ initTime, frames }` for a resort. */
export function loadResortForecast(slug) {
  if (!forecasts.has(slug)) {
    const forecast = fetch(`/api/conus/resort/${encodeURIComponent(slug)}`)
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then((data) => ({ initTime: Date.parse(data.init_time_utc), frames: toFrames(data) }));
    forecast.catch(() => forecasts.delete(slug));
    forecasts.set(slug, forecast);
  }
  return forecasts.get(slug);
}

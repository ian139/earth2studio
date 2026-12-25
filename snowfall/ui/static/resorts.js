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

/** Published totals, keyed by the lead hour each ends at. */
const WINDOWS = { 24: '24h', 72: '72h', 168: '7d', 264: '11d' };
const forecasts = new Map();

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

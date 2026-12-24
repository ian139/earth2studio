/**
 * Snowfall Studio: weather.gov-style forecast map.
 *
 * Pane order, bottom to top:
 *   tilePane     light gray land and water
 *   weatherPane  stepped forecast raster, computed from resort forecasts and the regional DEM
 *   labelsPane   roads, boundaries and town names
 *   markerPane   resort points and stations
 *
 * Raster pipeline, per time step:
 *   1. Tabulate each resort's forecast as a function of elevation.
 *   2. Blend resorts at every DEM cell (precomputed inverse-distance weights),
 *      reading each table at that cell's real elevation.
 *   3. Upsample the continuous field onto a Web Mercator canvas, then bin it, so
 *      band edges are smooth contours instead of grid cells.
 */

import {
  BANDS,
  MIX_HALF_FT,
  PERCENTILE_KEYS,
  TOTAL_WINDOWS,
  clamp,
  cumulativeSeries,
  escapeHtml,
  fmtSnow,
  normalizePtype,
  rainSnowLine,
  snowLevelAt,
  stepIndexAt,
  toNum,
} from './charts.js';

const L = window.L;

const ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services';
const RASTER_OPACITY = 0.84;

/* -------------------------------------------------------------------------- */
/* Color scales (also drive the colorbar)                                     */
/* -------------------------------------------------------------------------- */

/** Bins ordered low to high; `min` is the inclusive lower bound of each color. */
const SNOW_BINS = [
  { min: 0.1, color: '#bdd7e7' },
  { min: 1, color: '#9ecae1' },
  { min: 2, color: '#6baed6' },
  { min: 3, color: '#3182bd' },
  { min: 4, color: '#08519c' },
  { min: 6, color: '#ffff99' },
  { min: 8, color: '#fed976' },
  { min: 12, color: '#fd8d3c' },
  { min: 18, color: '#e31a1c' },
  { min: 24, color: '#bd0026' },
  { min: 30, color: '#800026' },
  { min: 36, color: '#4d0018' },
  { min: 48, color: '#bcbddc' },
  { min: 60, color: '#807dba' },
];

const PROB_BINS = [
  { min: 10, color: '#c6dbef' },
  { min: 25, color: '#6baed6' },
  { min: 50, color: '#2171b5' },
  { min: 75, color: '#6a51a3' },
  { min: 90, color: '#3f007d' },
];

const SLR_BINS = [
  { min: 0, color: '#f2a65a', label: '<8:1' },
  { min: 8, color: '#fde08b', label: '8–10' },
  { min: 10, color: '#a6dba0', label: '10–12' },
  { min: 12, color: '#67a9cf', label: '12–15' },
  { min: 15, color: '#2c6fb3', label: '15–18' },
  { min: 18, color: '#5e3c99', label: '18+:1' },
];

const LEVEL_BINS = [
  { min: 0, color: '#5e4fa2', label: '<2k' },
  { min: 2000, color: '#3288bd', label: '2–3k' },
  { min: 3000, color: '#66c2a5', label: '3–4k' },
  { min: 4000, color: '#abdda4', label: '4–5k' },
  { min: 5000, color: '#e6f598', label: '5–6k' },
  { min: 6000, color: '#fee08b', label: '6–8k' },
  { min: 8000, color: '#f46d43', label: '8–10k' },
  { min: 10000, color: '#9e0142', label: '10k+' },
];

/** Precipitation intensity class edges, in inches of snow per 6 h aloft. */
const INTENSITY = [0.05, 0.5, 2];

/** Rows match intensity class: none, light, moderate, heavy. */
const PTYPE_COLORS = {
  rain: ['#d3eadd', '#6ee7b7', '#10b981', '#047857'],
  mix: ['#fbe3b5', '#f59e0b', '#ec4899', '#ec4899'],
  snow: ['#dbe8f8', '#93c5fd', '#2563eb', '#1e3a8a'],
};

const cells = (bins) => bins.map(({ color, label }) => ({ color, label })).reverse();
const edges = (bins, unit, top) => ({
  blocks: bins.map((b) => ({ color: b.color, label: `${b.min}${unit}` })).reverse(),
  top,
});

/** Colorbar content per mode, blocks listed top to bottom. */
export const COLORBARS = {
  snowfall: { title: 'Inches', ...edges(SNOW_BINS, '"', '72"+') },
  prob6: { title: 'Chance', ...edges(PROB_BINS, '%', null) },
  slr: { title: 'SLR', blocks: cells(SLR_BINS) },
  snowlevel: { title: 'Feet', blocks: cells(LEVEL_BINS) },
  precip: {
    title: 'Type',
    blocks: [
      { color: PTYPE_COLORS.snow[3], label: 'Heavy snow' },
      { color: PTYPE_COLORS.snow[2], label: 'Moderate' },
      { color: PTYPE_COLORS.snow[1], label: 'Light' },
      { color: PTYPE_COLORS.snow[0], label: 'Above line' },
      { color: PTYPE_COLORS.mix[2], label: 'Heavy mix', gap: true },
      { color: PTYPE_COLORS.mix[1], label: 'Light mix' },
      { color: PTYPE_COLORS.mix[0], label: 'Snow line' },
      { color: PTYPE_COLORS.rain[0], label: 'Below line', gap: true },
      { color: PTYPE_COLORS.rain[1], label: 'Light' },
      { color: PTYPE_COLORS.rain[2], label: 'Moderate' },
      { color: PTYPE_COLORS.rain[3], label: 'Heavy rain' },
    ],
  },
};

/* -------------------------------------------------------------------------- */
/* Forecast lookups                                                           */
/* -------------------------------------------------------------------------- */

/** Published-total window whose end is closest to `lead`. */
export function nearestWindow(lead) {
  return TOTAL_WINDOWS.reduce((a, b) => (Math.abs(b.lead - lead) < Math.abs(a.lead - lead) ? b : a));
}

/**
 * Snowfall at the resort's base / mid / summit through `lead`, or null when the
 * resort's own forecast has already ended.
 */
export function snowProfile(resort, { lead, percentile, accum }) {
  const i = stepIndexAt(resort, lead);
  if (i < 0) return null;
  if (accum === 'step') {
    const key = PERCENTILE_KEYS[percentile];
    return BANDS.map((band) => toNum(resort.timeline[i][band]?.[key]) ?? 0);
  }
  const series = cumulativeSeries(resort)[percentile];
  return BANDS.map((band) => series[band][i]);
}

/** Chance (%) of 6 inches or more at base / mid / summit. */
export function probProfile(resort, lead) {
  if (stepIndexAt(resort, lead) < 0) return null;
  const key = nearestWindow(lead).key;
  return BANDS.map((band) => (toNum(resort.elevations?.[band]?.totals?.[key]?.prob_6in) ?? 0) * 100);
}

/**
 * Rain/snow line over steps `from..to`, weighted by when the snow actually falls.
 * Steps without one count as snowing at the base, as their types nearly all say.
 */
function stormSnowLine(resort, from, to) {
  let sum = 0;
  let weight = 0;
  for (let s = from; s <= to; s++) {
    const step = resort.timeline[s];
    const w = (toNum(step.summit?.p50_in) ?? 0) + 1e-3;
    sum += w * (rainSnowLine(resort, step) ?? resort.base_ft);
    weight += w;
  }
  return sum / weight;
}

/**
 * Feet above the rain/snow line as a function of elevation. Without a snow
 * level it follows the forecast precipitation type at base / mid / summit.
 */
function heightAboveLine(resort, step) {
  const line = rainSnowLine(resort, step);
  if (line !== null) return (z) => z - line;
  const height = { snow: 2 * MIX_HALF_FT, mix: 0, rain: -2 * MIX_HALF_FT, unknown: 0 };
  const [vb, vm, vs] = BANDS.map((band) => height[normalizePtype(step[band]?.precip_type)]);
  const { base_ft: base, mid_ft: mid, summit_ft: summit } = resort;
  return (z) => {
    if (z <= mid) return vb + (vm - vb) * clamp((z - base) / (mid - base), 0, 1);
    return vm + (vs - vm) * clamp((z - mid) / (summit - mid), 0, 1);
  };
}

/** 6 h precipitation strength: the most snow falling at any band of the resort. */
function intensityOf(step) {
  return Math.max(...BANDS.map((band) => toNum(step[band]?.p50_in) ?? 0));
}

/**
 * Forecast at elevation `z` from values at base / mid / summit. Below the base
 * it keeps half the lapse and melts out toward the valley floor; above the
 * summit it keeps half the lapse, capped at 25% over the summit value.
 */
function valueAtElevation(elev, values, snowLine, z) {
  const [base, mid, summit] = elev;
  const [vb, vm, vs] = values;
  if (z < base) {
    const lapse = Math.max(0, (vm - vb) / (mid - base));
    const meltTop = Math.min(base, snowLine);
    const meltDepth = clamp(1500 - 0.4 * (snowLine - base), 700, 1500);
    const t = clamp((z - meltTop) / meltDepth + 1, 0, 1);
    return Math.max(0, vb - 0.5 * lapse * (base - z)) * t * t * (3 - 2 * t);
  }
  if (z <= mid) return vb + ((vm - vb) * (z - base)) / (mid - base);
  if (z <= summit) return vm + ((vs - vm) * (z - mid)) / (summit - mid);
  const lapse = Math.max(0, (vs - vm) / (summit - mid));
  return Math.min(vs * 1.25, vs + 0.5 * lapse * (z - summit));
}

/** Drier snow aloft, wet snow near and below the rain/snow line. */
const slrLift = (z, snowLine) => clamp(((z - snowLine) / 1000) * 0.3, -3, 1.5);

/* -------------------------------------------------------------------------- */
/* Terrain raster                                                             */
/* -------------------------------------------------------------------------- */

const UPSCALE = 4;
const ELEV_BIN_FT = 25;
const SHADES = 16;
const DEG = Math.PI / 180;

const mercatorY = (lat) => Math.asinh(Math.tan(lat * DEG));
const inverseMercatorY = (y) => Math.atan(Math.sinh(y)) / DEG;

/** Pack a CSS hex color as a little-endian RGBA word. */
function pack(hex, shade = 1) {
  const n = parseInt(hex.slice(1), 16);
  const ch = (shift) => Math.min(255, Math.round(((n >> shift) & 255) * shade));
  return ((255 << 24) | (ch(0) << 16) | (ch(8) << 8) | ch(16)) >>> 0;
}

/** Lookup from quantized value to packed color; 0 is transparent. */
function binLookup(bins, resolution) {
  const size = Math.ceil(bins[bins.length - 1].min / resolution) + 2;
  const table = new Uint32Array(size);
  for (const { min, color } of bins) {
    table.fill(pack(color), Math.round(min / resolution));
  }
  return { table, scale: 1 / resolution, last: size - 1 };
}

const SNOW_LUT = binLookup(SNOW_BINS, 0.05);
const PROB_LUT = binLookup(PROB_BINS, 0.5);
const SLR_LUT = binLookup(SLR_BINS, 0.05);

const shadeFactor = (s) => 0.86 + (0.2 * s) / (SHADES - 1);
const shadedRamp = (hex) => Array.from({ length: SHADES }, (_, s) => pack(hex, shadeFactor(s)));
const LEVEL_PALETTE = Uint32Array.from(LEVEL_BINS.flatMap((b) => shadedRamp(b.color)));
/** Palette row for each 1000 ft of snow level. */
const LEVEL_ROW = Uint8Array.from(
  { length: LEVEL_BINS[LEVEL_BINS.length - 1].min / 1000 + 1 },
  (_, k) => LEVEL_BINS.findLastIndex((b) => b.min <= k * 1000) * SHADES
);
/** Indexed [type][intensity][shade]; only the no-precip class shows relief. */
const PTYPE_PALETTE = Uint32Array.from(
  ['rain', 'mix', 'snow'].flatMap((type) =>
    PTYPE_COLORS[type].flatMap((hex, i) => (i === 0 ? shadedRamp(hex) : Array(SHADES).fill(pack(hex))))
  )
);

/** Decode the DEM and precompute everything that does not change with time. */
function buildTerrain(dem, resorts) {
  const { width: w, height: h, bounds } = dem;
  const [[south, west], [north, east]] = bounds;
  const bytes = Uint8Array.from(atob(dem.elev_ft_b64), (c) => c.charCodeAt(0));
  const elev = new Int16Array(bytes.buffer);

  const count = w * h;
  const K = resorts.length;
  const cosLat = Math.cos(((south + north) / 2) * DEG);
  const latAt = (r) => north - ((north - south) * r) / (h - 1);
  const lonAt = (c) => west + ((east - west) * c) / (w - 1);

  // Inverse-distance weights with an 8 km core, so neighbors blend smoothly.
  const weights = new Float32Array(count * K);
  const elevBin = new Uint16Array(count);
  let topBin = 0;
  for (let r = 0, p = 0; r < h; r++) {
    for (let c = 0; c < w; c++, p++) {
      let sum = 0;
      for (let k = 0; k < K; k++) {
        const dy = (latAt(r) - resorts[k].lat) * 111.2;
        const dx = (lonAt(c) - resorts[k].lon) * 111.2 * cosLat;
        const weight = (dx * dx + dy * dy + 64) ** -1.5;
        weights[p * K + k] = weight;
        sum += weight;
      }
      for (let k = 0; k < K; k++) weights[p * K + k] /= sum;
      elevBin[p] = Math.round(Math.max(0, elev[p]) / ELEV_BIN_FT);
      topBin = Math.max(topBin, elevBin[p]);
    }
  }

  // Output rows are evenly spaced in Web Mercator, as the map draws them.
  const outW = w * UPSCALE;
  const outH = h * UPSCALE;
  const colCell = new Uint16Array(outW);
  const colFrac = new Float32Array(outW);
  for (let x = 0; x < outW; x++) {
    const u = ((x + 0.5) / outW) * (w - 1);
    colCell[x] = Math.min(w - 2, Math.floor(u));
    colFrac[x] = u - colCell[x];
  }
  const rowCell = new Uint16Array(outH);
  const rowFrac = new Float32Array(outH);
  const yTop = mercatorY(north);
  const ySpan = yTop - mercatorY(south);
  for (let y = 0; y < outH; y++) {
    const lat = inverseMercatorY(yTop - ((y + 0.5) / outH) * ySpan);
    const v = ((north - lat) / (north - south)) * (h - 1);
    rowCell[y] = Math.min(h - 2, Math.floor(v));
    rowFrac[y] = v - rowCell[y];
  }

  const terrain = {
    w, h, K, bounds, elev, weights, elevBin,
    bins: topBin + 1,
    outW, outH, colCell, colFrac, rowCell, rowFrac,
    fields: [new Float32Array(count), new Float32Array(count)],
    rows: [new Float32Array(outW), new Float32Array(outW)],
    lines: new Float32Array(w),
  };

  // Hillshade lit from the northwest, stored as a palette index per output pixel.
  const cellX = ((east - west) / (w - 1)) * 111.2 * cosLat * 3280.84;
  const cellY = ((north - south) / (h - 1)) * 111.2 * 3280.84;
  const relief = terrain.fields[0];
  for (let r = 0, p = 0; r < h; r++) {
    for (let c = 0; c < w; c++, p++) {
      const gx = (elev[r * w + Math.min(w - 1, c + 1)] - elev[r * w + Math.max(0, c - 1)]) / (2 * cellX);
      const gy = (elev[Math.min(h - 1, r + 1) * w + c] - elev[Math.max(0, r - 1) * w + c]) / (2 * cellY);
      relief[p] = 0.7 + 3 * (gx + gy);
    }
  }
  const shade = new Uint8Array(outW * outH);
  for (let y = 0; y < outH; y++) {
    const line = upsampleRow(terrain, relief, y, terrain.rows[0]);
    for (let x = 0; x < outW; x++) {
      shade[y * outW + x] = Math.round(clamp(line[x], 0, 1) * (SHADES - 1));
    }
  }
  terrain.shade = shade;
  return terrain;
}

/** Bilinearly sample one output row of `field` into `out`. */
function upsampleRow(terrain, field, y, out) {
  const { w, outW, colCell, colFrac, rowCell, rowFrac, lines } = terrain;
  const a = rowCell[y] * w;
  const b = a + w;
  const fy = rowFrac[y];
  for (let c = 0; c < w; c++) lines[c] = field[a + c] + (field[b + c] - field[a + c]) * fy;
  for (let x = 0; x < outW; x++) {
    const c = colCell[x];
    out[x] = lines[c] + (lines[c + 1] - lines[c]) * colFrac[x];
  }
  return out;
}

/**
 * Blend resorts into `out`. `sources[k]` is a function of elevation, a constant,
 * or null for a resort with no forecast at this time.
 */
function blend(terrain, sources, out) {
  const { K, bins, weights, elevBin } = terrain;
  const table = new Float32Array(bins * K);
  const active = sources.map((s) => (s === null ? 0 : 1));
  for (let k = 0; k < K; k++) {
    const source = sources[k];
    if (source === null) continue;
    for (let b = 0; b < bins; b++) {
      table[b * K + k] = typeof source === 'function' ? source(b * ELEV_BIN_FT) : source;
    }
  }
  const complete = active.every(Boolean);
  for (let p = 0, i = 0; p < out.length; p++) {
    let t = elevBin[p] * K;
    let sum = 0;
    if (complete) {
      for (let k = 0; k < K; k++) sum += weights[i++] * table[t++];
      out[p] = sum;
    } else {
      let norm = 0;
      for (let k = 0; k < K; k++, i++, t++) {
        sum += weights[i] * table[t];
        norm += weights[i] * active[k];
      }
      out[p] = sum / norm;
    }
  }
  return out;
}

function paintBins(terrain, field, lut, pixels) {
  const { outW, outH, rows } = terrain;
  const { table, scale, last } = lut;
  for (let y = 0, o = 0; y < outH; y++) {
    const line = upsampleRow(terrain, field, y, rows[0]);
    for (let x = 0; x < outW; x++, o++) {
      const i = (line[x] * scale + 1e-3) | 0;
      pixels[o] = table[i < last ? i : last];
    }
  }
}

function paintLevels(terrain, field, pixels) {
  const { outW, outH, rows, shade } = terrain;
  const last = LEVEL_ROW.length - 1;
  for (let y = 0, o = 0; y < outH; y++) {
    const line = upsampleRow(terrain, field, y, rows[0]);
    for (let x = 0; x < outW; x++, o++) {
      const k = (line[x] * 0.001) | 0;
      pixels[o] = LEVEL_PALETTE[LEVEL_ROW[k < last ? k : last] + shade[o]];
    }
  }
}

function paintPtype(terrain, height, intensity, pixels) {
  const { outW, outH, rows, shade } = terrain;
  const [light, moderate, heavy] = INTENSITY;
  const classes = PTYPE_COLORS.snow.length;
  for (let y = 0, o = 0; y < outH; y++) {
    const above = upsampleRow(terrain, height, y, rows[0]);
    const rate = upsampleRow(terrain, intensity, y, rows[1]);
    for (let x = 0; x < outW; x++, o++) {
      const type = above[x] >= MIX_HALF_FT ? 2 : above[x] > -MIX_HALF_FT ? 1 : 0;
      const v = rate[x];
      const level = v < light ? 0 : v < moderate ? 1 : v < heavy ? 2 : 3;
      pixels[o] = PTYPE_PALETTE[(type * classes + level) * SHADES + shade[o]];
    }
  }
}

/** Compute the raster for one view into a packed RGBA pixel buffer. */
function renderRaster(terrain, resorts, view, pixels) {
  const { fields } = terrain;
  const { mode, lead } = view;
  const steps = resorts.map((r) => r.timeline[stepIndexAt(r, lead)] ?? null);
  const elevations = resorts.map((r) => [r.base_ft, r.mid_ft, r.summit_ft]);

  if (mode === 'snowfall' || mode === 'prob6') {
    const sources = resorts.map((r, k) => {
      const values = mode === 'prob6' ? probProfile(r, lead) : snowProfile(r, view);
      if (!values) return null;
      const i = stepIndexAt(r, lead);
      const single = mode === 'snowfall' && view.accum === 'step';
      const line = stormSnowLine(r, single ? i : 0, i);
      return (z) => valueAtElevation(elevations[k], values, line, z);
    });
    paintBins(terrain, blend(terrain, sources, fields[0]), mode === 'prob6' ? PROB_LUT : SNOW_LUT, pixels);
    return;
  }

  if (mode === 'slr') {
    // The published ratio is the mid-mountain value; shift it with elevation.
    const sources = steps.map((s, k) => {
      if (!s) return null;
      const line = rainSnowLine(resorts[k], s) ?? resorts[k].base_ft;
      const atMid = slrLift(resorts[k].mid_ft, line);
      return (z) => Math.max(0, s.slr + slrLift(z, line) - atMid);
    });
    paintBins(terrain, blend(terrain, sources, fields[0]), SLR_LUT, pixels);
    return;
  }

  if (mode === 'snowlevel') {
    const levels = steps.map((s) => s && snowLevelAt(s));
    if (levels.every((v) => v === null)) pixels.fill(0);
    else paintLevels(terrain, blend(terrain, levels, fields[0]), pixels);
    return;
  }
  const height = blend(terrain, steps.map((s, k) => s && heightAboveLine(resorts[k], s)), fields[0]);
  const intensity = blend(terrain, steps.map((s) => s && intensityOf(s)), fields[1]);
  paintPtype(terrain, height, intensity, pixels);
}

/** An image overlay backed by a canvas, so repainting needs no image encoding. */
const CanvasOverlay = L?.ImageOverlay.extend({
  _initImage() {
    this._image = this._url;
    this._image.classList.add('leaflet-image-layer', 'weather-raster');
    if (this._zoomAnimated) this._image.classList.add('leaflet-zoom-animated');
  },
});

/* -------------------------------------------------------------------------- */
/* Point labels                                                               */
/* -------------------------------------------------------------------------- */

function shortName(name) {
  const trimmed = name.replace(/ (Ski Area|Mountain Resort|Resort)$/, '');
  return trimmed === 'Powder Mountain' ? trimmed : trimmed.replace(/ Mountain$/, '');
}

function markerText(resort, view) {
  const { mode, lead } = view;
  if (mode === 'snowfall') {
    const values = snowProfile(resort, view);
    return values ? fmtSnow(values[2]) : '—';
  }
  if (mode === 'prob6') {
    const values = probProfile(resort, lead);
    return values ? `${Math.round(values[2])}%` : '—';
  }
  const step = resort.timeline[stepIndexAt(resort, lead)];
  if (!step) return '—';
  if (mode === 'slr') return `${Math.round(step.slr)}:1`;
  if (mode === 'snowlevel') {
    const level = snowLevelAt(step);
    return level === null ? '—' : `${(level / 1000).toFixed(1)}k`;
  }
  const ptype = normalizePtype(step.summit?.precip_type);
  return ptype[0].toUpperCase() + ptype.slice(1);
}

const LABEL_VALUE_W = 34;
const LABEL_CHAR_W = 6.1;

/** Boxes, relative to the point, that each label placement would cover. */
const PLACEMENTS = {
  stack: (nameW) => [
    [-LABEL_VALUE_W / 2, -23, LABEL_VALUE_W / 2, -6],
    [-nameW / 2, 6, nameW / 2, 20],
  ],
  right: (nameW) => [[7, -9, 12 + LABEL_VALUE_W + nameW, 9]],
  left: (nameW) => [[-12 - LABEL_VALUE_W - nameW, -9, -7, 9]],
  value: () => [[-LABEL_VALUE_W / 2, -23, LABEL_VALUE_W / 2, -6]],
};

const overlaps = (a, b) => a[0] < b[2] && a[2] > b[0] && a[1] < b[3] && a[3] > b[1];

function stationPopup(station) {
  const obs = station.latest_obs;
  const row = (label, value, unit, digits = 0) => {
    const n = toNum(value);
    return n === null ? '' : `<div class="tip-row"><span>${label}</span><b>${n.toFixed(digits)}${unit}</b></div>`;
  };
  const readings = obs
    ? row('Snow depth', obs.snow_depth_in, '"') +
      row('Snow water', obs.swe_in, '"', 1) +
      row('New snow', obs.new_snow_24h_in, '"', 1) +
      row('Temperature', obs.temp_f, '°F')
    : '';
  const when = obs?.obs_date ? ` · ${escapeHtml(obs.obs_date)}` : '';
  return `<div class="station-pop">
    <strong>${escapeHtml(station.name)}</strong>
    <p>${escapeHtml(station.network)} · ${Math.round(station.elevation_ft).toLocaleString('en-US')} ft${when}</p>
    ${readings || '<p>No recent observation.</p>'}
  </div>`;
}

/* -------------------------------------------------------------------------- */
/* Controller                                                                 */
/* -------------------------------------------------------------------------- */

/** Returns null when Leaflet failed to load. */
export function createMap({ container, resorts, stations, onResortSelect, onBackgroundClick, onTerrain, onTerrainError }) {
  if (!L) return null;

  const map = L.map(container, {
    zoomControl: false,
    minZoom: 6,
    maxZoom: 13,
  });
  map.attributionControl.setPrefix(false);

  const weatherPane = map.createPane('weatherPane');
  weatherPane.style.zIndex = 350;
  weatherPane.style.pointerEvents = 'none';
  const labelsPane = map.createPane('labelsPane');
  labelsPane.style.zIndex = 450;
  labelsPane.style.pointerEvents = 'none';

  const tiles = (service, options) =>
    L.tileLayer(`${ESRI}/${service}/MapServer/tile/{z}/{y}/{x}`, { maxZoom: 16, ...options }).addTo(map);
  tiles('Canvas/World_Light_Gray_Base', {
    attribution: 'Forecast interpolated between resorts over AWS terrain · Map &copy; Esri, HERE, Garmin, USGS',
  });
  tiles('Reference/World_Transportation', { pane: 'labelsPane', opacity: 0.55 });
  tiles('Canvas/World_Light_Gray_Reference', { pane: 'labelsPane' });

  const markerLayer = L.layerGroup().addTo(map);
  const stationLayer = L.layerGroup();
  const demRequests = new Set();
  const terrains = new Map();

  let view = null;
  let shown = [];
  let points = [];
  let overlay = null;
  let overlayRegion = null;
  let image = null;
  let pixels = null;

  /* ------------------------------- raster -------------------------------- */

  function loadTerrain(region) {
    if (demRequests.has(region)) return;
    fetch(`/api/dem/${region}`)
      .then((response) => {
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        return response.json();
      })
      .then((dem) => {
        const list = resorts.filter((r) => r.region === region);
        terrains.set(region, buildTerrain(dem, list));
        onTerrain(region, dem.source);
        if (view.region === region) paint();
      })
      .catch(onTerrainError);
    demRequests.add(region);
  }

  function paint() {
    const terrain = terrains.get(view.region);
    if (!terrain) {
      overlay?.remove();
      overlay = null;
      overlayRegion = null;
      loadTerrain(view.region);
      return;
    }
    if (overlayRegion !== view.region) {
      overlay?.remove();
      const canvas = document.createElement('canvas');
      canvas.width = terrain.outW;
      canvas.height = terrain.outH;
      image = new ImageData(terrain.outW, terrain.outH);
      pixels = new Uint32Array(image.data.buffer);
      overlay = new CanvasOverlay(canvas, terrain.bounds, { pane: 'weatherPane', opacity: RASTER_OPACITY });
      overlay.addTo(map);
      overlayRegion = view.region;
    }
    renderRaster(terrain, shown, view, pixels);
    overlay.getElement().getContext('2d').putImageData(image, 0, 0);
  }

  /* ------------------------------- points -------------------------------- */

  function buildPoints() {
    markerLayer.clearLayers();
    points = shown.map((resort) => {
      const name = shortName(resort.name);
      const marker = L.marker([resort.lat, resort.lon], {
        icon: L.divIcon({
          className: 'pt',
          iconSize: [16, 16],
          html: `<i></i><span class="pt-label"><b></b><em>${escapeHtml(name)}</em></span>`,
        }),
        riseOnHover: true,
      });
      marker.on('click', () => onResortSelect(resort.resort_slug));
      marker.addTo(markerLayer);
      const node = marker.getElement();
      return { resort, name, marker, node, value: node.querySelector('b') };
    });
    // Tallest mountains claim label space first, so labels never swap mid-scrub.
    points.sort((a, b) => b.resort.summit_ft - b.resort.base_ft - (a.resort.summit_ft - a.resort.base_ft));
  }

  /** Give each point the roomiest label placement that collides with nothing. */
  function placeLabels() {
    const at = new Map(points.map((p) => [p, map.latLngToLayerPoint(p.marker.getLatLng())]));
    const dotBox = (p) => [at.get(p).x - 6, at.get(p).y - 6, at.get(p).x + 6, at.get(p).y + 6];
    const taken = [];
    const selectedFirst = points
      .slice()
      .sort((a, b) => isSelected(b) - isSelected(a));
    for (const p of selectedFirst) {
      const { x, y } = at.get(p);
      const others = points.filter((q) => q !== p).map(dotBox);
      const nameW = p.name.length * LABEL_CHAR_W;
      const fit = Object.entries(PLACEMENTS).find(([, boxes]) =>
        boxes(nameW).every((b) => {
          const box = [b[0] + x, b[1] + y, b[2] + x, b[3] + y];
          return !taken.some((t) => overlaps(box, t)) && !others.some((t) => overlaps(box, t));
        })
      );
      const place = fit ? fit[0] : 'dot';
      p.node.dataset.place = place;
      if (fit) taken.push(...fit[1](nameW).map((b) => [b[0] + x, b[1] + y, b[2] + x, b[3] + y]));
    }
  }

  const isSelected = (p) => p.resort.resort_slug === view.selectedSlug;

  function updatePoints() {
    for (const p of points) {
      const text = markerText(p.resort, view);
      p.value.textContent = text;
      p.node.setAttribute('aria-label', `${p.resort.name}: ${text}`);
      p.node.classList.toggle('is-selected', isSelected(p));
    }
  }

  function buildStations() {
    stationLayer.clearLayers();
    for (const s of stations) {
      if (s.region !== view.region) continue;
      L.marker([s.lat, s.lon], {
        icon: L.divIcon({ className: 'station', iconSize: [14, 14], html: '<i></i>' }),
        title: s.name,
        zIndexOffset: -500,
      })
        .bindPopup(stationPopup(s), { closeButton: false, offset: [0, -2] })
        .addTo(stationLayer);
    }
  }

  function fitRegion(animate) {
    const { x: width, y: height } = map.getSize();
    // Keep every resort clear of the floating controls. On short, wide windows
    // the map sits beside the header instead of under it, to stay a zoom closer.
    let topLeft = [60, 140];
    let bottomRight = [110, 115];
    if (width <= 720) {
      topLeft = [110, 222];
      bottomRight = [70, 118];
    } else if (width > 1100 && height < 780) {
      topLeft = [500, 80];
    }
    map.fitBounds(L.latLngBounds(shown.map((r) => [r.lat, r.lon])), {
      animate,
      paddingTopLeft: topLeft,
      paddingBottomRight: bottomRight,
    });
  }

  map.on('zoomend', placeLabels);
  map.on('click', onBackgroundClick);

  return {
    update(next) {
      const previous = view;
      view = { ...next };
      if (view.region !== previous?.region) {
        shown = resorts.filter((r) => r.region === view.region);
        if (!terrains.has(view.region)) demRequests.delete(view.region); // Retry a failed load.
        fitRegion(Boolean(previous)); // Leaflet creates marker elements only once the map has a view.
        buildPoints();
        buildStations();
        placeLabels();
      } else if (view.selectedSlug !== previous.selectedSlug) {
        placeLabels();
      }
      if (view.showStations) stationLayer.addTo(map);
      else stationLayer.remove();
      updatePoints();
      paint();
    },

    /** Horizontal screen position of a resort, 0 (left) to 1 (right). */
    screenFraction(slug) {
      const p = points.find((q) => q.resort.resort_slug === slug);
      return map.latLngToContainerPoint(p.marker.getLatLng()).x / map.getSize().x;
    },

    focusResort(slug) {
      points.find((q) => q.resort.resort_slug === slug)?.node.focus({ preventScroll: true });
    },
  };
}

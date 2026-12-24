/**
 * Snowfall Studio: weather.gov-style forecast map.
 *
 * Layer order, bottom to top:
 *   land, hillshade, water   OpenFreeMap vectors over AWS terrain relief
 *   weather                  stepped forecast raster, computed from resort forecasts and the regional DEM
 *   roads, borders, names    OpenFreeMap vectors
 *   markers                  resort points and stations
 *
 * Raster pipeline:
 *   1. Tabulate each resort's forecast as a function of elevation.
 *   2. Blend resorts at every DEM cell (precomputed inverse-distance weights),
 *      reading each table at that cell's real elevation.
 *   3. Sample the continuous field at screen resolution over the visible area,
 *      then bin it, so band edges stay sharp contours at every zoom.
 * A new time step or layer runs all three; panning and zooming repeat only step 3.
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

const maplibregl = window.maplibregl;

const BASEMAP_STYLE = 'https://tiles.openfreemap.org/styles/positron';
const TERRAIN_TILES = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png';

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

const ELEV_BIN_FT = 25;
const DEG = Math.PI / 180;

const mercatorY = (lat) => Math.asinh(Math.tan(lat * DEG));
const inverseMercatorY = (y) => Math.atan(Math.sinh(y)) / DEG;

/** Pack a CSS hex color as a little-endian RGBA word. */
function pack(hex, alpha = 255) {
  const n = parseInt(hex.slice(1), 16);
  return ((alpha << 24) | ((n & 255) << 16) | (n & 0xff00) | (n >> 16)) >>> 0;
}

/** Mix two packed colors; `t` runs from 0 (all `a`) to 1 (all `b`). */
function mixPacked(a, b, t) {
  const wb = (t * 256) | 0;
  const wa = 256 - wb;
  const rb = ((a & 0xff00ff) * wa + (b & 0xff00ff) * wb) >>> 8;
  const ag = ((a >>> 8) & 0xff00ff) * wa + ((b >>> 8) & 0xff00ff) * wb;
  return ((rb & 0xff00ff) | (ag & 0xff00ff00)) >>> 0;
}

/**
 * Edges between consecutive colors. Values under the first bin are transparent.
 * `bias` keeps rounding noise in a flat field from straddling an edge.
 */
function colorScale(bins, bias) {
  const colors = bins.map((b) => pack(b.color));
  const mins = bins.map((b) => b.min);
  if (mins[0] > 0) colors.unshift(pack(bins[0].color, 0));
  else mins.shift();
  return { edges: Float64Array.from(mins), colors: Uint32Array.from(colors), bias };
}

const SNOW_SCALE = colorScale(SNOW_BINS, 5e-5);
const PROB_SCALE = colorScale(PROB_BINS, 5e-4);
const SLR_SCALE = colorScale(SLR_BINS, 5e-5);
const LEVEL_SCALE = colorScale(LEVEL_BINS, 0.05);

const TYPE_EDGES = Float64Array.of(-MIX_HALF_FT, MIX_HALF_FT);
const INTENSITY_EDGES = Float64Array.from(INTENSITY);
const INTENSITY_BIAS = 5e-5;
const INTENSITY_CLASSES = PTYPE_COLORS.snow.length;
/** Indexed [type][intensity]. */
const PTYPE_PALETTE = Uint32Array.from(
  ['rain', 'mix', 'snow'].flatMap((type) => PTYPE_COLORS[type].map((hex) => pack(hex)))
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

  return {
    w, h, K, bounds, weights, elevBin,
    bins: topBin + 1,
    fields: [new Float32Array(count), new Float32Array(count)],
    lines: new Float32Array(w),
  };
}

/* -------------------------------------------------------------------------- */
/* Screen-resolution sampling                                                 */
/* -------------------------------------------------------------------------- */

/** Part of the DEM's width and height over which the raster fades out at its edge. */
const EDGE_FADE = 0.05;
/** Half the width of a blended contour edge, in output pixels. */
const FEATHER = 0.6;

const edgeFade = (t) => clamp(Math.min(t, 1 - t) / EDGE_FADE, 0, 1);

/**
 * Where each output pixel falls on the DEM grid. Rows are evenly spaced in Web
 * Mercator, as the map draws them. One extra row and column let the painters
 * measure the field's slope at the last pixel.
 */
function buildGrid(terrain, clip, outW, outH) {
  const { w, h, bounds } = terrain;
  const [[south, west], [north, east]] = bounds;

  const colCell = new Uint16Array(4 * (outW + 1));
  const colWeight = new Float32Array(4 * (outW + 1));
  const fadeX = new Float32Array(outW);
  for (let x = 0; x <= outW; x++) {
    const t = (clip.west - west + ((x + 0.5) / outW) * (clip.east - clip.west)) / (east - west);
    const u = clamp(t, 0, 1) * (w - 1);
    const cell = Math.min(w - 2, Math.floor(u));
    const f = u - cell;
    const f2 = f * f;
    const f3 = f2 * f;
    colCell.set([Math.max(0, cell - 1), cell, cell + 1, Math.min(w - 1, cell + 2)], 4 * x);
    colWeight.set(
      [(2 * f2 - f - f3) / 2, (2 - 5 * f2 + 3 * f3) / 2, (f + 4 * f2 - 3 * f3) / 2, (f3 - f2) / 2],
      4 * x
    );
    if (x < outW) fadeX[x] = edgeFade(t);
  }

  const rowCell = new Uint16Array(outH + 1);
  const rowFrac = new Float32Array(outH + 1);
  const fadeY = new Float32Array(outH);
  const yNorth = mercatorY(north);
  const ySouth = mercatorY(south);
  const yTop = mercatorY(clip.north);
  const ySpan = yTop - mercatorY(clip.south);
  for (let y = 0; y <= outH; y++) {
    const my = yTop - ((y + 0.5) / outH) * ySpan;
    const v = clamp((north - inverseMercatorY(my)) / (north - south), 0, 1) * (h - 1);
    rowCell[y] = Math.min(h - 2, Math.floor(v));
    rowFrac[y] = v - rowCell[y];
    if (y < outH) fadeY[y] = edgeFade((yNorth - my) / (yNorth - ySouth));
  }

  const row = () => new Float32Array(outW + 1);
  return {
    clip, outW, outH, colCell, colWeight, fadeX, rowCell, rowFrac, fadeY,
    rows: [row(), row(), row(), row()],
  };
}

/** 1D Catmull-Rom cubic interpolation between p1 and p2 at t in [0, 1]. */
function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return (
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
  );
}

/** Bicubically (Catmull-Rom) sample one output row of `field` into `out`. */
function sampleRow(terrain, grid, field, y, out) {
  const { w, h, lines } = terrain;
  const { outW, colCell, colWeight, rowCell, rowFrac } = grid;
  const r = rowCell[y];
  const o0 = Math.max(0, r - 1) * w;
  const o1 = r * w;
  const o2 = o1 + w;
  const o3 = Math.min(h - 1, r + 2) * w;
  const fy = rowFrac[y];
  const lastCell = colCell[4 * outW + 3];
  for (let c = colCell[0]; c <= lastCell; c++) {
    lines[c] = catmullRom(field[o0 + c], field[o1 + c], field[o2 + c], field[o3 + c], fy);
  }
  for (let x = 0, i = 0; x <= outW; x++, i += 4) {
    out[x] =
      lines[colCell[i]] * colWeight[i] +
      lines[colCell[i + 1]] * colWeight[i + 1] +
      lines[colCell[i + 2]] * colWeight[i + 2] +
      lines[colCell[i + 3]] * colWeight[i + 3];
  }
}

/** Half-width of an edge's blend, in field units, from the slope at pixel `x`. */
function featherAt(line, next, x) {
  const dx = line[x + 1] - line[x];
  const dy = next[x] - line[x];
  return FEATHER * Math.sqrt(dx * dx + dy * dy);
}

/**
 * Bin index of `v`, fractional within `half` of an edge: 2.3 is 30% of the way
 * from color 2 to color 3. The search starts at `hint`, the previous pixel's bin.
 */
function binPosition(edges, v, half, hint) {
  let i = hint;
  while (i < edges.length && v >= edges[i]) i++;
  while (i > 0 && v < edges[i - 1]) i--;
  const above = i > 0 ? v - edges[i - 1] : Infinity;
  const below = i < edges.length ? edges[i] - v : Infinity;
  const reach = Math.min(half, (above + below) / 2);
  if (above < reach) return i - 0.5 + above / (2 * reach);
  if (below < reach) return i + 0.5 - below / (2 * reach);
  return i;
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

function paintBins(terrain, grid, field, scale, pixels) {
  const { outW, outH, rows } = grid;
  const { edges, colors, bias } = scale;
  let [line, next] = rows;
  let i = 0;
  sampleRow(terrain, grid, field, 0, line);
  for (let y = 0, o = 0; y < outH; y++) {
    sampleRow(terrain, grid, field, y + 1, next);
    for (let x = 0; x < outW; x++, o++) {
      const at = binPosition(edges, line[x] + bias, featherAt(line, next, x), i);
      i = at | 0;
      pixels[o] = at === i ? colors[i] : mixPacked(colors[i], colors[i + 1], at - i);
    }
    [line, next] = [next, line];
  }
}

function paintPtype(terrain, grid, height, intensity, pixels) {
  const { outW, outH, rows } = grid;
  let [above, aboveNext, rate, rateNext] = rows;
  let type = 0;
  let level = 0;
  sampleRow(terrain, grid, height, 0, above);
  sampleRow(terrain, grid, intensity, 0, rate);
  for (let y = 0, o = 0; y < outH; y++) {
    sampleRow(terrain, grid, height, y + 1, aboveNext);
    sampleRow(terrain, grid, intensity, y + 1, rateNext);
    for (let x = 0; x < outW; x++, o++) {
      const typeAt = binPosition(TYPE_EDGES, above[x], featherAt(above, aboveNext, x), type);
      const levelAt = binPosition(INTENSITY_EDGES, rate[x] + INTENSITY_BIAS, featherAt(rate, rateNext, x), level);
      type = typeAt | 0;
      level = levelAt | 0;
      const p = type * INTENSITY_CLASSES + level;
      const q = p + INTENSITY_CLASSES;
      let color = PTYPE_PALETTE[p];
      if (levelAt !== level) color = mixPacked(color, PTYPE_PALETTE[p + 1], levelAt - level);
      if (typeAt !== type) {
        let other = PTYPE_PALETTE[q];
        if (levelAt !== level) other = mixPacked(other, PTYPE_PALETTE[q + 1], levelAt - level);
        color = mixPacked(color, other, typeAt - type);
      }
      pixels[o] = color;
    }
    [above, aboveNext] = [aboveNext, above];
    [rate, rateNext] = [rateNext, rate];
  }
}

/** Fade the raster's outer edge so the DEM boundary is not a hard rectangle. */
function fadeEdges(grid, pixels) {
  const { outW, outH, fadeX, fadeY } = grid;
  const inner = fadeX.findIndex((f) => f === 1);
  const outer = fadeX.findLastIndex((f) => f === 1);
  for (let y = 0; y < outH; y++) {
    const fy = fadeY[y];
    for (let x = 0; x < outW; x++) {
      if (fy === 1 && x === inner) x = outer + 1;
      if (x >= outW) break;
      const o = y * outW + x;
      const alpha = Math.round((pixels[o] >>> 24) * fy * fadeX[x]);
      pixels[o] = (pixels[o] & 0xffffff) | (alpha << 24);
    }
  }
}

/**
 * Blend one view's forecast over the DEM. Returns a painter that draws it for
 * any grid, valid until the terrain's next blend.
 */
function forecastPainter(terrain, resorts, view) {
  const { fields } = terrain;
  const { mode, lead } = view;
  const steps = resorts.map((r) => r.timeline[stepIndexAt(r, lead)] ?? null);
  const elevations = resorts.map((r) => [r.base_ft, r.mid_ft, r.summit_ft]);
  const binned = (sources, scale) => {
    const field = blend(terrain, sources, fields[0]);
    return (grid, pixels) => paintBins(terrain, grid, field, scale, pixels);
  };

  if (mode === 'snowfall' || mode === 'prob6') {
    const sources = resorts.map((r, k) => {
      const values = mode === 'prob6' ? probProfile(r, lead) : snowProfile(r, view);
      if (!values) return null;
      const i = stepIndexAt(r, lead);
      const single = mode === 'snowfall' && view.accum === 'step';
      const line = stormSnowLine(r, single ? i : 0, i);
      return (z) => valueAtElevation(elevations[k], values, line, z);
    });
    return binned(sources, mode === 'prob6' ? PROB_SCALE : SNOW_SCALE);
  }

  if (mode === 'slr') {
    // The published ratio is the mid-mountain value; shift it with elevation.
    const sources = steps.map((s, k) => {
      if (!s) return null;
      const line = rainSnowLine(resorts[k], s) ?? resorts[k].base_ft;
      const atMid = slrLift(resorts[k].mid_ft, line);
      return (z) => Math.max(0, s.slr + slrLift(z, line) - atMid);
    });
    return binned(sources, SLR_SCALE);
  }

  if (mode === 'snowlevel') {
    const levels = steps.map((s) => s && snowLevelAt(s));
    if (levels.every((v) => v === null)) return (grid, pixels) => pixels.fill(0);
    return binned(levels, LEVEL_SCALE);
  }
  const height = blend(terrain, steps.map((s, k) => s && heightAboveLine(resorts[k], s)), fields[0]);
  const intensity = blend(terrain, steps.map((s) => s && intensityOf(s)), fields[1]);
  return (grid, pixels) => paintPtype(terrain, grid, height, intensity, pixels);
}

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

/** Raster resolution limits, which keep a repaint within a few milliseconds. */
const MAX_PIXEL_RATIO = 1.5;
const MIN_RASTER = 128;
const MAX_RASTER_W = 1100;
const MAX_RASTER_H = 900;
/** Extra raster drawn past each side of the screen, as a fraction of its size. */
const VIEW_PAD = 0.08;

/** Returns null when MapLibre failed to load or the browser has no WebGL. */
export function createMap({ container, resorts, stations, onResortSelect, onBackgroundClick, onTerrain, onTerrainError }) {
  if (!maplibregl) return null;

  let map;
  try {
    map = new maplibregl.Map({
      container,
      style: BASEMAP_STYLE,
      center: [-72.8, 44.0],
      zoom: 7.5,
      minZoom: 6,
      maxZoom: 14.5,
      dragRotate: false,
      pitchWithRotate: false,
      touchPitch: false,
      attributionControl: false,
    });
  } catch (error) {
    console.error(error);
    return null;
  }
  map.touchZoomRotate.disableRotation();
  map.keyboard.disableRotation();
  map.addControl(
    new maplibregl.AttributionControl({
      compact: false,
      customAttribution: 'Forecast interpolated over AWS terrain',
    })
  );

  const canvas = document.createElement('canvas');
  const context = canvas.getContext('2d');
  const demRequests = new Set();
  const terrains = new Map();

  let view = null;
  let shown = [];
  let points = [];
  let stationMarkers = [];
  let stationsShown = false;
  let weatherSource = null;
  let painter = null;
  let grid = null;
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

  function addLayers() {
    const { layers } = map.getStyle();
    const water = layers.find((l) => l.id === 'water') ?? layers.find((l) => l.id === 'waterway');
    const lines = layers.find(
      (l) => l['source-layer'] === 'transportation' || l['source-layer'] === 'boundary' || l.type === 'symbol'
    );

    map.addSource('terrain-dem', {
      type: 'raster-dem',
      tiles: [TERRAIN_TILES],
      encoding: 'terrarium',
      tileSize: 256,
      maxzoom: 15,
    });
    map.addLayer(
      {
        id: 'terrain-hillshade',
        type: 'hillshade',
        source: 'terrain-dem',
        paint: {
          'hillshade-exaggeration': 0.45,
          'hillshade-shadow-color': '#64748b',
          'hillshade-highlight-color': '#ffffff',
          'hillshade-accent-color': '#475569',
        },
      },
      water?.id
    );

    // Hidden until the first draw sets its real position.
    const [[west, south], [east, north]] = map.getBounds().toArray();
    map.addSource('weather-src', { type: 'canvas', canvas, coordinates: corners({ west, south, east, north }), animate: false });
    map.addLayer(
      {
        id: 'weather-layer',
        type: 'raster',
        source: 'weather-src',
        layout: { visibility: 'none' },
        paint: { 'raster-opacity': 0.78, 'raster-resampling': 'linear', 'raster-fade-duration': 0 },
      },
      lines?.id
    );
    weatherSource = map.getSource('weather-src');
    drawWeather();
  }

  const corners = ({ west, south, east, north }) => [[west, north], [east, north], [east, south], [west, south]];

  /** Grid over the visible part of the DEM at screen resolution, or null when off screen. */
  function visibleGrid(terrain) {
    const [[west, south], [east, north]] = map.getBounds().toArray();
    const [[minLat, minLon], [maxLat, maxLon]] = terrain.bounds;
    const padX = (east - west) * VIEW_PAD;
    const padY = (north - south) * VIEW_PAD;
    const clip = {
      west: Math.max(west - padX, minLon),
      east: Math.min(east + padX, maxLon),
      south: Math.max(south - padY, minLat),
      north: Math.min(north + padY, maxLat),
    };
    if (clip.west >= clip.east || clip.south >= clip.north) return null;

    const topLeft = map.project([clip.west, clip.north]);
    const bottomRight = map.project([clip.east, clip.south]);
    const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
    const outW = clamp(Math.round((bottomRight.x - topLeft.x) * ratio), MIN_RASTER, MAX_RASTER_W);
    const outH = clamp(Math.round((bottomRight.y - topLeft.y) * ratio), MIN_RASTER, MAX_RASTER_H);
    const unchanged =
      grid?.terrain === terrain &&
      grid.outW === outW &&
      grid.outH === outH &&
      Object.keys(clip).every((side) => grid.clip[side] === clip[side]);
    return unchanged ? grid : { ...buildGrid(terrain, clip, outW, outH), terrain };
  }

  /** Draw the blended forecast for the current view. */
  function drawWeather({ onlyIfMoved = false } = {}) {
    if (!weatherSource) return;
    const previous = grid;
    grid = painter && visibleGrid(terrains.get(view.region));
    map.setLayoutProperty('weather-layer', 'visibility', grid ? 'visible' : 'none');
    if (!grid || (onlyIfMoved && grid === previous)) return;

    const { outW, outH } = grid;
    if (image?.width !== outW || image.height !== outH) {
      canvas.width = outW;
      canvas.height = outH;
      image = new ImageData(outW, outH);
      pixels = new Uint32Array(image.data.buffer);
    }
    painter(grid, pixels);
    fadeEdges(grid, pixels);
    context.putImageData(image, 0, 0);
    if (grid !== previous) weatherSource.setCoordinates(corners(grid.clip));
    // A static canvas source uploads its pixels only when paused from playing.
    weatherSource.play();
    weatherSource.pause();
  }

  function paint() {
    const terrain = terrains.get(view.region);
    painter = terrain ? forecastPainter(terrain, shown, view) : null;
    drawWeather();
    if (!terrain) loadTerrain(view.region);
  }

  /* ------------------------------- points -------------------------------- */

  function createMarker(element, { lon, lat }) {
    return new maplibregl.Marker({ element, anchor: 'center' }).setLngLat([lon, lat]);
  }

  function buildPoints() {
    for (const p of points) p.marker.remove();
    points = shown.map((resort) => {
      const name = shortName(resort.name);
      const node = document.createElement('button');
      node.type = 'button';
      node.className = 'pt';
      node.innerHTML = `<i></i><span class="pt-label"><b></b><em>${escapeHtml(name)}</em></span>`;
      node.addEventListener('click', () => onResortSelect(resort.resort_slug));
      const marker = createMarker(node, resort).addTo(map);
      return { resort, name, marker, node, value: node.querySelector('b') };
    });
    // Tallest mountains claim label space first, so labels never swap mid-scrub.
    points.sort((a, b) => b.resort.summit_ft - b.resort.base_ft - (a.resort.summit_ft - a.resort.base_ft));
  }

  /** Give each point the roomiest label placement that collides with nothing. */
  function placeLabels() {
    const at = new Map(points.map((p) => [p, map.project([p.resort.lon, p.resort.lat])]));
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
    showStations(false);
    stationMarkers = stations
      .filter((s) => s.region === view.region)
      .map((s) => {
        const node = document.createElement('div');
        node.className = 'station';
        node.title = s.name;
        node.setAttribute('role', 'button');
        node.setAttribute('aria-label', s.name);
        node.innerHTML = '<i></i>';
        const popup = new maplibregl.Popup({ offset: 10, maxWidth: '240px', closeButton: false });
        return createMarker(node, s).setPopup(popup.setHTML(stationPopup(s)));
      });
  }

  function showStations(on) {
    if (on === stationsShown) return;
    for (const marker of stationMarkers) {
      if (on) marker.addTo(map);
      else marker.remove();
    }
    stationsShown = on;
  }

  function fitRegion(animate) {
    const { clientWidth: width, clientHeight: height } = container;
    // Keep every resort clear of the floating controls. On short, wide windows
    // the map sits beside the header instead of under it, to stay a zoom closer.
    let padding = { left: 60, top: 140, right: 110, bottom: 115 };
    if (width <= 720) {
      padding = { left: 110, top: 222, right: 70, bottom: 118 };
    } else if (width > 1100 && height < 780) {
      padding = { ...padding, left: 500, top: 80 };
    }
    const lons = shown.map((r) => r.lon);
    const lats = shown.map((r) => r.lat);
    map.fitBounds(
      [
        [Math.min(...lons), Math.min(...lats)],
        [Math.max(...lons), Math.max(...lats)],
      ],
      { padding, duration: animate ? 450 : 0 }
    );
  }

  function settleView() {
    drawWeather({ onlyIfMoved: true });
    placeLabels();
  }

  map.once('style.load', addLayers);
  map.on('zoomend', settleView);
  map.on('moveend', settleView);
  map.on('click', (event) => {
    if (!event.originalEvent.target.closest('.pt, .station')) onBackgroundClick();
  });

  return {
    update(next) {
      const previous = view;
      view = { ...next };
      if (view.region !== previous?.region) {
        shown = resorts.filter((r) => r.region === view.region);
        if (!terrains.has(view.region)) demRequests.delete(view.region); // Retry a failed load.
        buildPoints();
        buildStations();
        fitRegion(Boolean(previous));
        placeLabels();
      } else if (view.selectedSlug !== previous.selectedSlug) {
        placeLabels();
      }
      showStations(Boolean(view.showStations));
      updatePoints();
      paint();
    },

    /** Horizontal screen position of a resort, 0 (left) to 1 (right). */
    screenFraction(slug) {
      const { resort } = points.find((q) => q.resort.resort_slug === slug);
      return map.project([resort.lon, resort.lat]).x / container.clientWidth;
    },

    focusResort(slug) {
      points.find((q) => q.resort.resort_slug === slug)?.node.focus({ preventScroll: true });
    },
  };
}

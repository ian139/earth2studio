/**
 * Snowfall Studio: weather.gov-style forecast map.
 *
 * Layer order, bottom to top:
 *   land, hillshade, water   OpenFreeMap vectors over AWS terrain relief
 *   weather                  stepped forecast colors, computed from resort forecasts and the regional DEM
 *   roads, borders, names    OpenFreeMap vectors
 *   markers                  resort points and stations
 *
 * Weather pipeline:
 *   1. Tabulate each resort's forecast as a function of elevation.
 *   2. Blend resorts at every DEM cell (precomputed inverse-distance weights),
 *      reading each table at that cell's real elevation.
 *   3. Upload that field as a small texture. A shader interpolates it at every
 *      screen pixel, then bins it, so band edges stay sharp contours at every zoom.
 * A new time step or layer runs all three; panning and zooming only redraw one
 * quad on the GPU.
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
import { ConusTextureArrayLayer } from './conus_layer.js';
import { US_PLACES } from './places.js';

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
  { min: 2, color: '#f2a65a', label: '2–8:1' },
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
  mix: ['#fbe3b5', '#f59e0b', '#ec4899', '#be185d'],
  snow: ['#dbe8f8', '#93c5fd', '#2563eb', '#1e3a8a'],
};

const cells = (bins) => bins.map(({ color, label }) => ({ color, label })).reverse();
const edges = (bins, unit, top) => ({
  blocks: bins.map((b) => ({ color: b.color, label: `${b.min}${unit}` })).reverse(),
  top,
});

/** Colorbar content per mode, blocks listed top to bottom. */
export const COLORBARS = {
  snowfall: { title: 'Inches', ...edges(SNOW_BINS, '"', '60"+') },
  prob6: { title: 'Chance', ...edges(PROB_BINS, '%', null) },
  slr: { title: 'SLR', blocks: cells(SLR_BINS) },
  snowlevel: { title: 'Feet', blocks: cells(LEVEL_BINS) },
  precip: {
    title: 'Type',
    blocks: [
      { color: PTYPE_COLORS.snow[3], label: 'Heavy snow' },
      { color: PTYPE_COLORS.snow[2], label: 'Moderate' },
      { color: PTYPE_COLORS.snow[1], label: 'Light' },
      { color: PTYPE_COLORS.snow[0], label: 'Lightest snow' },
      { color: PTYPE_COLORS.mix[2], label: 'Heavy mix', gap: true },
      { color: PTYPE_COLORS.mix[1], label: 'Light mix' },
      { color: PTYPE_COLORS.mix[0], label: 'Lightest mix' },
      { color: PTYPE_COLORS.rain[0], label: 'Lightest rain', gap: true },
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

/** Decode the DEM and precompute everything that does not change with time. */
function buildTerrain(dem, resorts) {
  const { width: w, height: h, bounds } = dem;
  const [[south, west], [north, east]] = bounds;
  const binary = atob(dem.elev_ft_b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = binary.charCodeAt(i);
  const elev = new Int16Array(bytes.buffer);

  const count = w * h;
  const K = resorts.length;
  const cosLat = Math.cos(((south + north) / 2) * DEG);
  const latAt = (r) => north - ((north - south) * r) / (h - 1);
  const lonAt = (c) => west + ((east - west) * c) / (w - 1);

  // Inverse-distance weights with an 8 km core; keep the top 4 nearest resorts
  // per cell (1/d^3 decays rapidly) for an unrolled 4-tap blend inner loop.
  const TOP_K = Math.min(4, K);
  const topW = new Float32Array(count * 4);
  const topIdx = new Uint8Array(count * 4);
  const elevOffset = new Uint32Array(count);
  const tmpW = new Float32Array(K);
  let topBin = 0;
  for (let r = 0, p = 0; r < h; r++) {
    const lat = latAt(r);
    for (let c = 0; c < w; c++, p++) {
      const lon = lonAt(c);
      for (let k = 0; k < K; k++) {
        const dy = (lat - resorts[k].lat) * 111.2;
        const dx = (lon - resorts[k].lon) * 111.2 * cosLat;
        const d2 = dx * dx + dy * dy + 64;
        tmpW[k] = 1 / (d2 * Math.sqrt(d2));
      }
      const base = p * 4;
      let sum = 0;
      for (let j = 0; j < TOP_K; j++) {
        let bestK = 0;
        let bestW = -1;
        for (let k = 0; k < K; k++) {
          if (tmpW[k] > bestW) {
            bestW = tmpW[k];
            bestK = k;
          }
        }
        topIdx[base + j] = bestK;
        topW[base + j] = bestW;
        sum += bestW;
        tmpW[bestK] = -1;
      }
      const invSum = sum > 0 ? 1 / sum : 0;
      for (let j = 0; j < TOP_K; j++) topW[base + j] *= invSum;
      const bin = Math.round(Math.max(0, elev[p]) / ELEV_BIN_FT);
      elevOffset[p] = bin * K;
      if (bin > topBin) topBin = bin;
    }
  }

  const { x: x0, y: y0 } = maplibregl.MercatorCoordinate.fromLngLat([west, north]);
  const { x: x1, y: y1 } = maplibregl.MercatorCoordinate.fromLngLat([east, south]);

  return {
    w, h, K, bounds, topW, topIdx, elevOffset,
    quad: { x0, y0, dx: x1 - x0, dy: y1 - y0 },
    bins: topBin + 1,
    table: new Float32Array((topBin + 1) * K),
    fields: [new Float32Array(count), new Float32Array(count)],
    texels: new Uint8Array(4 * count),
  };
}

/**
 * Blend resorts into `out`. `sources[k]` is a function of elevation, a constant,
 * or null for a resort with no forecast at this time.
 */
function blend(terrain, sources, out) {
  const { K, bins, topW, topIdx, elevOffset, table } = terrain;
  const active = new Uint8Array(K);
  let complete = true;
  let fallbackK = 0;
  for (let k = 0; k < K; k++) {
    const source = sources[k];
    if (source === null) {
      complete = false;
    } else {
      active[k] = 1;
      fallbackK = k;
    }
    const isFn = typeof source === 'function';
    const val = isFn ? 0 : (source ?? 0);
    for (let b = 0, off = k; b < bins; b++, off += K) {
      table[off] = isFn ? source(b * ELEV_BIN_FT) : val;
    }
  }
  const len = out.length;
  if (complete) {
    for (let p = 0, i = 0; p < len; p++, i += 4) {
      const off = elevOffset[p];
      out[p] =
        topW[i] * table[off + topIdx[i]] +
        topW[i + 1] * table[off + topIdx[i + 1]] +
        topW[i + 2] * table[off + topIdx[i + 2]] +
        topW[i + 3] * table[off + topIdx[i + 3]];
    }
  } else {
    for (let p = 0, i = 0; p < len; p++, i += 4) {
      const off = elevOffset[p];
      const k0 = topIdx[i], k1 = topIdx[i + 1], k2 = topIdx[i + 2], k3 = topIdx[i + 3];
      const w0 = active[k0] ? topW[i] : 0;
      const w1 = active[k1] ? topW[i + 1] : 0;
      const w2 = active[k2] ? topW[i + 2] : 0;
      const w3 = active[k3] ? topW[i + 3] : 0;
      const norm = w0 + w1 + w2 + w3;
      out[p] =
        norm > 0
          ? (w0 * table[off + k0] + w1 * table[off + k1] + w2 * table[off + k2] + w3 * table[off + k3]) / norm
          : table[off + fallbackK];
    }
  }
  return out;
}

/**
 * Each resort's forecast for one view, as `blend` sources: one list per texture
 * channel pair.
 */
function forecastSources(resorts, view) {
  const { mode, lead } = view;
  const steps = resorts.map((r) => r.timeline[stepIndexAt(r, lead)] ?? null);

  if (mode === 'snowfall' || mode === 'prob6') {
    const sources = resorts.map((r) => {
      const values = mode === 'prob6' ? probProfile(r, lead) : snowProfile(r, view);
      if (!values) return null;
      const i = stepIndexAt(r, lead);
      const single = mode === 'snowfall' && view.accum === 'step';
      const line = stormSnowLine(r, single ? i : 0, i);
      const elevations = [r.base_ft, r.mid_ft, r.summit_ft];
      return (z) => valueAtElevation(elevations, values, line, z);
    });
    return [sources];
  }

  if (mode === 'slr') {
    // The published ratio is the mid-mountain value; shift it with elevation.
    const sources = steps.map((s, k) => {
      if (!s) return null;
      const line = rainSnowLine(resorts[k], s) ?? resorts[k].base_ft;
      const atMid = slrLift(resorts[k].mid_ft, line);
      return (z) => Math.max(0, s.slr + slrLift(z, line) - atMid);
    });
    return [sources];
  }

  if (mode === 'snowlevel') return [steps.map((s) => s && snowLevelAt(s))];

  return [
    steps.map((s, k) => s && heightAboveLine(resorts[k], s)),
    steps.map((s) => s && intensityOf(s)),
  ];
}

/**
 * Blend one view's forecast over the DEM into `terrain.texels`. Returns false
 * when no resort has a forecast to draw.
 */
function renderField(terrain, resorts, view) {
  const channels = forecastSources(resorts, view);
  if (channels[0].every((s) => s === null)) return false;
  const { min, span } = SCALES[view.mode];
  channels.forEach((sources, c) => {
    packField(blend(terrain, sources, terrain.fields[c]), min[c], span[c], terrain.texels, 2 * c);
  });
  return true;
}

/** Write `field` as big-endian 16-bit fixed point at byte `offset` of each RGBA texel. */
function packField(field, min, span, texels, offset) {
  const scale = FIXED_MAX / span;
  for (let p = 0, o = offset; p < field.length; p++, o += 4) {
    const q = clamp((field[p] - min) * scale, 0, FIXED_MAX) + 0.5;
    texels[o] = q >> 8;
    texels[o + 1] = q;
  }
}

/* -------------------------------------------------------------------------- */
/* Weather layer                                                              */
/* -------------------------------------------------------------------------- */

const FIXED_MAX = 65535;
const WEATHER_OPACITY = 0.78;
/** Part of the DEM's width and height over which the colors fade out at its edge. */
const EDGE_FADE = 0.05;
const MAX_COLORS = 16;

/** CSS hex color as RGBA in 0..1. */
function rgba(hex, alpha = 1) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, alpha];
}

/**
 * Shader inputs for one mode. `domains` are the [min, max] each channel pair
 * encodes. `biased` nudges a channel up by one fixed-point step, so a flat
 * field sitting on a bin's lower bound rounds into that bin.
 */
function shaderScale(edges, colors, domains, biased) {
  const pair = (read) => Float32Array.from([0, 1], (c) => (domains[c] ? read(domains[c], c) : 0));
  const span = pair(([lo, hi]) => hi - lo);
  const paddedEdges = new Float32Array(MAX_COLORS);
  paddedEdges.set(edges);
  const paddedColors = new Float32Array(4 * MAX_COLORS);
  paddedColors.set(colors.flat());
  return {
    edges: paddedEdges,
    edgeCount: edges.length,
    colors: paddedColors,
    min: pair(([lo]) => lo),
    span,
    bias: span.map((s, c) => (biased[c] ? s / FIXED_MAX : 0)),
    // Only keeps the blend width above zero where the field is flat.
    minFeather: span.map((s) => Math.max(s, 1) * 3e-7),
  };
}

/** Values under a first bin that starts above zero are transparent. */
function binScale(bins, max) {
  const colors = bins.map((b) => rgba(b.color));
  const mins = bins.map((b) => b.min);
  if (mins[0] > 0) colors.unshift(rgba(bins[0].color, 0));
  else mins.shift();
  return shaderScale(mins, colors, [[0, max]], [true]);
}

const SCALES = {
  snowfall: binScale(SNOW_BINS, 80),
  prob6: binScale(PROB_BINS, 100),
  slr: binScale(SLR_BINS, 30),
  snowlevel: binScale(LEVEL_BINS, 16000),
  // Two type edges, then three intensity edges; colors indexed [type * 4 + intensity].
  precip: shaderScale(
    [-MIX_HALF_FT, MIX_HALF_FT, ...INTENSITY],
    ['rain', 'mix', 'snow'].flatMap((type) => PTYPE_COLORS[type].map((hex) => rgba(hex))),
    [[-4000, 4000], [0, 4]],
    [false, true]
  ),
};

const VERTEX_SHADER = `
uniform mat4 u_matrix;
attribute vec2 a_uv;
varying vec2 v_uv;
void main() {
  v_uv = a_uv;
  gl_Position = u_matrix * vec4(a_uv, 0.0, 1.0);
}`;

const FRAGMENT_SHADER = `
uniform sampler2D u_field;
uniform vec2 u_size;
uniform float u_latSpan;
uniform float u_mercSpan;
uniform float u_sinhNorth;
uniform float u_coshNorth;
uniform vec2 u_min;
uniform vec2 u_span;
uniform vec2 u_bias;
uniform vec2 u_minFeather;
uniform bool u_precip;
uniform int u_edgeCount;
uniform float u_edges[${MAX_COLORS}];
uniform vec4 u_colors[${MAX_COLORS}];
varying vec2 v_uv;

// Fraction of the way down the DEM's evenly spaced latitudes, from the fraction
// down its Mercator height. This is atan(sinh(y)) taken as a difference from the
// north edge: subtracting two latitudes in 32-bit floats would jitter by a pixel
// at high zoom. The series are exact to float precision over a few degrees.
float latFraction(float v) {
  float h = 0.5 * u_mercSpan * v;
  float h2 = h * h;
  float sinhH = h * (1.0 + h2 / 6.0 * (1.0 + h2 / 20.0));
  float coshH = 1.0 + h2 / 2.0 * (1.0 + h2 / 12.0);
  float t = sinhH / (u_coshNorth * coshH - u_sinhNorth * sinhH);
  float t2 = t * t;
  return 2.0 * t * (1.0 - t2 * (1.0 / 3.0 - t2 / 5.0)) / u_latSpan;
}

vec2 fieldAt(vec2 cell) {
  vec4 b = floor(texture2D(u_field, (cell + 0.5) / u_size) * 255.0 + 0.5);
  return (b.rb * 256.0 + b.ga) / ${FIXED_MAX}.0;
}

vec4 catmullRom(float f) {
  float f2 = f * f;
  float f3 = f2 * f;
  return 0.5 * vec4(2.0 * f2 - f - f3, 2.0 - 5.0 * f2 + 3.0 * f3, f + 4.0 * f2 - 3.0 * f3, f3 - f2);
}

vec2 sampleField(vec2 at) {
  vec2 cell = min(floor(at), u_size - 2.0);
  vec4 wx = catmullRom(at.x - cell.x);
  vec4 wy = catmullRom(at.y - cell.y);
  vec2 sum = vec2(0.0);
  for (int r = 0; r < 4; r++) {
    vec2 row = vec2(0.0);
    for (int c = 0; c < 4; c++) row += wx[c] * fieldAt(cell + vec2(float(c) - 1.0, float(r) - 1.0));
    sum += wy[r] * row;
  }
  return sum;
}

// 0 below an edge, 1 above it, blended over about a pixel.
float crossing(float edge, float value, float feather) {
  return smoothstep(edge - feather, edge + feather, value);
}

vec4 binColor(float value, float feather) {
  vec4 color = u_colors[0];
  for (int i = 0; i < ${MAX_COLORS - 1}; i++) {
    if (i >= u_edgeCount) break;
    color = mix(color, u_colors[i + 1], crossing(u_edges[i], value, feather));
  }
  return color;
}

vec4 precipColor(vec2 value, vec2 feather) {
  vec3 rate = vec3(
    crossing(u_edges[2], value.y, feather.y),
    crossing(u_edges[3], value.y, feather.y),
    crossing(u_edges[4], value.y, feather.y)
  );
  vec4 rain = mix(mix(mix(u_colors[0], u_colors[1], rate.x), u_colors[2], rate.y), u_colors[3], rate.z);
  vec4 mixed = mix(mix(mix(u_colors[4], u_colors[5], rate.x), u_colors[6], rate.y), u_colors[7], rate.z);
  vec4 snow = mix(mix(mix(u_colors[8], u_colors[9], rate.x), u_colors[10], rate.y), u_colors[11], rate.z);
  vec4 color = mix(rain, mixed, crossing(u_edges[0], value.x, feather.x));
  return mix(color, snow, crossing(u_edges[1], value.x, feather.x));
}

void main() {
  vec2 uv = clamp(v_uv, 0.0, 1.0);
  vec2 at = clamp(vec2(uv.x, latFraction(uv.y)), 0.0, 1.0) * (u_size - 1.0);
  vec2 value = u_min + u_span * sampleField(at);
  vec2 feather = max(fwidth(value) * 0.75, u_minFeather);
  value += u_bias;
  vec4 color = u_precip ? precipColor(value, feather) : binColor(value.x, feather.x);

  vec2 fade = clamp(min(uv, 1.0 - uv) / ${EDGE_FADE}, 0.0, 1.0);
  float alpha = color.a * fade.x * fade.y * ${WEATHER_OPACITY};
  gl_FragColor = vec4(color.rgb * alpha, alpha);
}`;

/** The shaders are written in GLSL ES 1.00; WebGL2 needs 3.00 for `fwidth`. */
const WEBGL2_VERTEX_HEADER = `#version 300 es
#define attribute in
#define varying out
`;
const WEBGL2_FRAGMENT_HEADER = `#version 300 es
precision highp float;
#define varying in
#define texture2D texture
#define gl_FragColor fragColor
out vec4 fragColor;
`;
const WEBGL1_FRAGMENT_HEADER = `#extension GL_OES_standard_derivatives : require
precision highp float;
`;

function buildProgram(gl) {
  const webgl2 = 'texStorage2D' in gl;
  if (!webgl2) gl.getExtension('OES_standard_derivatives');
  const program = gl.createProgram();
  const attach = (type, source) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    return shader;
  };
  const shaders = [
    attach(gl.VERTEX_SHADER, (webgl2 ? WEBGL2_VERTEX_HEADER : '') + VERTEX_SHADER),
    attach(gl.FRAGMENT_SHADER, (webgl2 ? WEBGL2_FRAGMENT_HEADER : WEBGL1_FRAGMENT_HEADER) + FRAGMENT_SHADER),
  ];
  gl.bindAttribLocation(program, 0, 'a_uv');
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) {
    const log = [gl.getProgramInfoLog(program), ...shaders.map((s) => gl.getShaderInfoLog(s))];
    throw new Error(`Weather shader failed: ${log.filter(Boolean).join('\n')}`);
  }
  for (const shader of shaders) gl.deleteShader(shader);
  return program;
}

/**
 * MapLibre custom layer that draws a terrain's `texels` as one quad. GL uploads
 * wait for the next frame, where MapLibre expects custom layers to change state.
 */
function createWeatherLayer(id) {
  let map = null;
  let program = null;
  let buffer = null;
  let texture = null;
  let textureSize = '';
  let uniforms = null;
  let shownTerrain = null;
  let shownMode = null;
  let stale = false;
  const matrix = new Float32Array(16);

  function init(gl) {
    program = buildProgram(gl);
    uniforms = {};
    const count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i++) {
      const name = gl.getActiveUniform(program, i).name.replace('[0]', '');
      uniforms[name] = gl.getUniformLocation(program, name);
    }
    buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
    texture = gl.createTexture();
    textureSize = '';
    stale = true;
  }

  /** Send the field and everything else that is constant between data changes. */
  function upload(gl) {
    const { w, h, bounds, texels } = shownTerrain;
    if (textureSize === `${w}x${h}`) {
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, texels);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, texels);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      textureSize = `${w}x${h}`;
    }

    const south = bounds[0][0];
    const north = bounds[1][0];
    const yNorth = mercatorY(north);
    const scale = SCALES[shownMode];
    gl.uniform1i(uniforms.u_field, 0);
    gl.uniform2f(uniforms.u_size, w, h);
    gl.uniform1f(uniforms.u_latSpan, (north - south) * DEG);
    gl.uniform1f(uniforms.u_mercSpan, yNorth - mercatorY(south));
    gl.uniform1f(uniforms.u_sinhNorth, Math.sinh(yNorth));
    gl.uniform1f(uniforms.u_coshNorth, Math.cosh(yNorth));
    gl.uniform2fv(uniforms.u_min, scale.min);
    gl.uniform2fv(uniforms.u_span, scale.span);
    gl.uniform2fv(uniforms.u_bias, scale.bias);
    gl.uniform2fv(uniforms.u_minFeather, scale.minFeather);
    gl.uniform1i(uniforms.u_precip, shownMode === 'precip' ? 1 : 0);
    gl.uniform1i(uniforms.u_edgeCount, scale.edgeCount);
    gl.uniform1fv(uniforms.u_edges, scale.edges);
    gl.uniform4fv(uniforms.u_colors, scale.colors);
    stale = false;
  }

  /**
   * Compose MapLibre's Mercator matrix with the quad's origin and size in 64-bit
   * floats, so the quad does not shake at high zoom.
   */
  function setQuadMatrix(m) {
    const { x0, y0, dx, dy } = shownTerrain.quad;
    for (let i = 0; i < 4; i++) {
      matrix[i] = m[i] * dx;
      matrix[4 + i] = m[4 + i] * dy;
      matrix[8 + i] = m[8 + i];
      matrix[12 + i] = m[i] * x0 + m[4 + i] * y0 + m[12 + i];
    }
  }

  return {
    id,
    type: 'custom',
    renderingMode: '2d',

    onAdd(owner, gl) {
      map = owner;
      init(gl);
      // A restored context has lost every GL object.
      map.on('webglcontextrestored', () => {
        init(gl);
        map.triggerRepaint();
      });
    },

    // MapLibre marks its cached GL state dirty after this call, so bindings need no restoring.
    render(gl, args) {
      if (!shownTerrain) return;
      gl.useProgram(program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      if (stale) upload(gl);

      const isMatrix = Array.isArray(args) || ArrayBuffer.isView(args);
      setQuadMatrix(isMatrix ? args : args.defaultProjectionData?.mainMatrix ?? args.modelViewProjectionMatrix);
      gl.uniformMatrix4fv(uniforms.u_matrix, false, matrix);

      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.disableVertexAttribArray(0);
    },

    /** Draw `terrain`'s current texels with `mode`'s colors, or nothing when `terrain` is null. */
    show(terrain, mode) {
      shownTerrain = terrain;
      shownMode = mode;
      stale = true;
      map?.triggerRepaint();
    },
  };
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

/** View settings that change the forecast field; anything else only touches markers. */
const FIELD_KEYS = ['region', 'mode', 'lead', 'percentile', 'accum'];

/** Regional DEM, from the page's early request when there is one. */
async function fetchDem(region) {
  const key = `dem_${region}`;
  const early = window.__PREFETCH?.[key];
  if (early) {
    delete window.__PREFETCH[key];
    const dem = await early;
    if (dem) return dem;
  }
  const response = await fetch(`/api/dem/${region}`);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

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

  const weather = createWeatherLayer('weather-layer');
  const demRequests = new Set();
  const terrains = new Map();

  let view = null;
  let shown = [];
  let points = [];
  let stationMarkers = [];
  let stationsShown = false;

  /* ------------------------------- weather ------------------------------- */

  function loadTerrain(region) {
    if (demRequests.has(region)) return;
    fetchDem(region)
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

    map.addLayer(weather, lines?.id);
  }

  function paint() {
    const terrain = terrains.get(view.region);
    const drawn = terrain && renderField(terrain, shown, view);
    weather.show(drawn ? terrain : null, view.mode);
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
      return {
        resort, marker, node,
        nameW: name.length * LABEL_CHAR_W,
        value: node.querySelector('b'),
        lastText: null,
        lastPlace: null,
      };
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
      const fit = Object.entries(PLACEMENTS).find(([, boxes]) =>
        boxes(p.nameW).every((b) => {
          const box = [b[0] + x, b[1] + y, b[2] + x, b[3] + y];
          return !taken.some((t) => overlaps(box, t)) && !others.some((t) => overlaps(box, t));
        })
      );
      const place = fit ? fit[0] : 'dot';
      if (p.lastPlace !== place) {
        p.node.dataset.place = place;
        p.lastPlace = place;
      }
      if (fit) taken.push(...fit[1](p.nameW).map((b) => [b[0] + x, b[1] + y, b[2] + x, b[3] + y]));
    }
  }

  const isSelected = (p) => p.resort.resort_slug === view.selectedSlug;

  function updatePoints() {
    for (const p of points) {
      const text = markerText(p.resort, view);
      if (p.lastText !== text) {
        p.value.textContent = text;
        p.node.setAttribute('aria-label', `${p.resort.name}: ${text}`);
        p.lastText = text;
      }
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

  map.once('style.load', addLayers);
  // Panning moves every label alike, so only a zoom can change what collides.
  map.on('zoomend', placeLabels);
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
      if (FIELD_KEYS.some((key) => view[key] !== previous?.[key])) paint();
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

/* -------------------------------------------------------------------------- */
/* Full-USA CONUS map controller                                              */
/* -------------------------------------------------------------------------- */

export const CONUS_CAMERAS = {
  usa: { label: 'USA', center: [-98.5, 39.2], zoom: 4.1, bounds: [[24.5, -125.0], [49.5, -67.0]] },
  pnw: { label: 'PNW', center: [-121.6, 46.2], zoom: 6.9, bounds: [[42.0, -124.2], [49.2, -116.5]] },
  sierra: { label: 'Sierra', center: [-119.9, 38.6], zoom: 7.4, bounds: [[36.0, -121.8], [40.8, -118.0]] },
  wasatch: { label: 'Wasatch', center: [-111.5, 41.2], zoom: 7.2, bounds: [[39.8, -112.6], [44.6, -109.6]] },
  rockies: { label: 'Rockies', center: [-106.4, 39.5], zoom: 7.0, bounds: [[37.2, -109.0], [41.2, -104.8]] },
  northeast: { label: 'Northeast', center: [-72.2, 43.8], zoom: 6.8, bounds: [[41.2, -76.5], [46.5, -68.5]] },
};

function summarySnowValue(resort, leadHours, stat = 'p50') {
  const totals = resort.totals ?? resort;
  const pick = (win, flat) => {
    const obj = totals?.[win];
    if (obj && typeof obj === 'object') {
      return toNum(obj[stat] ?? obj[`${stat}_in`] ?? obj.p50 ?? obj.p50_in);
    }
    return toNum(flat);
  };
  if (leadHours <= 24) return pick('24h', totals.snow_24h_in ?? totals.p50_24h_in ?? resort.snow_24h_in);
  if (leadHours <= 72) return pick('72h', totals.snow_72h_in ?? totals.p50_72h_in ?? resort.snow_72h_in);
  if (leadHours <= 168) return pick('7d', totals.snow_7d_in ?? totals.p50_7d_in ?? resort.snow_7d_in);
  return pick('11d', totals.snow_11d_in ?? totals.p50_11d_in ?? totals.snow_7d_in ?? resort.snow_11d_in);
}

function resortPriority(r) {
  const vert = (toNum(r.summit_ft) ?? 0) - (toNum(r.base_ft) ?? 0);
  const snow = summarySnowValue(r, 72) ?? 0;
  return (r.tier === 1 || r.featured ? 5000 : 0) + vert * 1.2 + snow * 120;
}

function formatPlaceValue(sample, view) {
  if (!sample) return '—';
  if (view.mode === 'snowfall') {
    const key = `${view.accum === 'step' ? 'step' : 'cum'}_${view.percentile}_in`;
    return fmtSnow(sample[key] ?? sample.cum_p50_in);
  }
  if (view.mode === 'precip') {
    const map = { snow: 'Snow', mix: 'Mix', rain: 'Rain', none: '—' };
    return map[sample.ptype] ?? '—';
  }
  if (view.mode === 'snowlevel') {
    const ft = sample.snow_level_ft;
    if (!Number.isFinite(ft) || ft < 0) return '—';
    return ft < 1000 ? `${Math.round(ft)} ft` : `${(ft / 1000).toFixed(1)}k`;
  }
  if (view.mode === 'slr') {
    const slr = sample.slr;
    return Number.isFinite(slr) && slr >= 2 ? `${Math.round(slr)}:1` : '—';
  }
  return `${Math.round(sample.prob6 ?? 0)}%`;
}

/**
 * Full-USA map backed by a WebGL2 TEXTURE_2D_ARRAY layer and decluttered
 * city/pass or nationwide resort markers.
 */
export function createConusMap({
  container,
  manifest,
  resorts,
  layerTarget = 'places',
  onResortSelect,
  onPointClick,
  onBackgroundClick,
  onCorridorStatus,
}) {
  if (!maplibregl) return null;

  let map;
  try {
    map = new maplibregl.Map({
      container,
      style: BASEMAP_STYLE,
      center: CONUS_CAMERAS.usa.center,
      zoom: CONUS_CAMERAS.usa.zoom,
      minZoom: 3,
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
      customAttribution: 'NBM 2.5km · WebGL2 Texture Array',
    })
  );

  const weatherLayer = new ConusTextureArrayLayer({
    id: 'conus-weather-layer',
    manifest,
    onCorridorStatus,
    onGridLoaded: () => {
      if (view.layerTarget === 'places') updatePlaceValues();
      else updateMarkerValues();
    },
  });

  // Sort once by priority so decluttering always favors major mountains / places.
  const rankedResorts = (resorts ?? []).slice().sort((a, b) => resortPriority(b) - resortPriority(a));
  const rankedPlaces = US_PLACES.slice().sort((a, b) => a.priority - b.priority || (a.kind === 'pass' ? -1 : 1));
  const markerMap = new Map();
  const placeMarkerMap = new Map();
  let pinMarker = null;
  let view = {
    mode: 'snowfall',
    percentile: 'p50',
    accum: 'total',
    frame: 0,
    lead: 72,
    layerTarget,
    selectedSlug: null,
    selectedPlaceId: null,
  };

  function setPin(lat, lon) {
    if (!pinMarker) {
      const node = document.createElement('div');
      node.className = 'map-pin';
      node.setAttribute('aria-label', 'Selected point');
      node.innerHTML = '<i></i>';
      pinMarker = new maplibregl.Marker({ element: node, anchor: 'center' });
    }
    pinMarker.setLngLat([lon, lat]).addTo(map);
  }

  function clearPin() {
    pinMarker?.remove();
  }

  function getOrCreatePlaceEntry(place) {
    let entry = placeMarkerMap.get(place.id);
    if (entry) return entry;
    const node = document.createElement('button');
    node.type = 'button';
    node.className = `pt pt-conus pt-place ${place.kind === 'pass' ? 'pt-pass' : 'pt-city'}`;
    node.innerHTML = `<i></i><span class="pt-label"><b></b><em>${escapeHtml(place.name)}</em></span>`;
    node.addEventListener('click', (event) => {
      event.stopPropagation();
      clearPin();
      onPointClick?.({ lat: place.lat, lon: place.lon, place });
    });
    const marker = new maplibregl.Marker({ element: node, anchor: 'center' }).setLngLat([
      place.lon,
      place.lat,
    ]);
    entry = {
      place,
      id: place.id,
      node,
      marker,
      value: node.querySelector('b'),
      nameW: place.name.length * LABEL_CHAR_W,
      mounted: false,
      lastText: null,
      lastPlace: null,
    };
    placeMarkerMap.set(place.id, entry);
    return entry;
  }

  function updatePlaceValues() {
    for (const entry of placeMarkerMap.values()) {
      if (!entry.mounted) continue;
      const sample = weatherLayer.samplePointAtFrame(entry.place.lat, entry.place.lon, view.frame);
      const text = formatPlaceValue(sample, view);
      if (entry.lastText !== text) {
        entry.value.textContent = text;
        entry.node.setAttribute('aria-label', `${entry.place.name}, ${entry.place.state}: ${text}`);
        entry.lastText = text;
      }
      entry.node.classList.toggle('is-selected', entry.id === view.selectedPlaceId);
    }
  }

  function unmountAllResorts() {
    for (const entry of markerMap.values()) {
      if (entry.mounted) {
        entry.marker.remove();
        entry.mounted = false;
      }
    }
  }

  function unmountAllPlaces() {
    for (const entry of placeMarkerMap.values()) {
      if (entry.mounted) {
        entry.marker.remove();
        entry.mounted = false;
      }
    }
  }

  function getOrCreateEntry(resort) {
    const slug = resort.resort_slug ?? resort.slug;
    let entry = markerMap.get(slug);
    if (entry) return entry;
    const name = shortName(resort.name ?? slug);
    const node = document.createElement('button');
    node.type = 'button';
    node.className = 'pt pt-conus';
    node.innerHTML = `<i></i><span class="pt-label"><b></b><em>${escapeHtml(name)}</em></span>`;
    node.addEventListener('click', () => onResortSelect(slug));
    const marker = new maplibregl.Marker({ element: node, anchor: 'center' }).setLngLat([
      resort.lon,
      resort.lat,
    ]);
    entry = {
      resort,
      slug,
      node,
      marker,
      value: node.querySelector('b'),
      nameW: name.length * LABEL_CHAR_W,
      mounted: false,
      lastText: null,
      lastPlace: null,
    };
    markerMap.set(slug, entry);
    return entry;
  }

  function updateMarkerValues() {
    for (const entry of markerMap.values()) {
      if (!entry.mounted) continue;
      const sample = weatherLayer.samplePointAtFrame(entry.resort.lat, entry.resort.lon, view.frame);
      let text = '—';
      if (sample) {
        text = formatPlaceValue(sample, view);
      } else if (view.mode === 'prob6') {
        const p = toNum(entry.resort.totals?.[nearestWindow(view.lead).key]?.prob_6in);
        text = p === null ? '—' : `${Math.round(p * 100)}%`;
      } else if (view.mode === 'precip') {
        const ptypeMap = { snow: 'Snow', mix: 'Mix', rain: 'Rain', none: '—' };
        text = ptypeMap[entry.resort.ptype] ?? '—';
      } else if (view.mode === 'snowlevel') {
        const ft = toNum(entry.resort.snow_level_ft);
        text = ft === null || ft < 0 ? '—' : ft < 1000 ? `${Math.round(ft)} ft` : `${(ft / 1000).toFixed(1)}k`;
      } else {
        const snow = summarySnowValue(entry.resort, view.lead);
        text = snow === null ? '—' : fmtSnow(snow);
      }
      if (entry.lastText !== text) {
        entry.value.textContent = text;
        entry.node.setAttribute('aria-label', `${entry.resort.name ?? entry.slug}: ${text}`);
        entry.lastText = text;
      }
      entry.node.classList.toggle('is-selected', entry.slug === view.selectedSlug);
    }
  }

  function layoutPlaces() {
    if (!map) return;
    const zoom = map.getZoom();
    const bounds = map.getBounds();
    const padLon = (bounds.getEast() - bounds.getWest()) * 0.1;
    const padLat = (bounds.getNorth() - bounds.getSouth()) * 0.1;
    const w = bounds.getWest() - padLon;
    const e = bounds.getEast() + padLon;
    const s = bounds.getSouth() - padLat;
    const n = bounds.getNorth() + padLat;

    const minSpacingPx = zoom < 4.6 ? 90 : zoom < 5.8 ? 72 : zoom < 7.0 ? 52 : zoom < 8.4 ? 34 : 0;
    const maxVisible = zoom < 4.6 ? 26 : zoom < 5.8 ? 48 : zoom < 7.0 ? 80 : 120;

    const accepted = [];
    const nextMounted = new Set();

    if (view.selectedPlaceId) {
      const sel = rankedPlaces.find((p) => p.id === view.selectedPlaceId);
      if (sel) {
        accepted.push(map.project([sel.lon, sel.lat]));
        nextMounted.add(sel.id);
      }
    }

    for (const p of rankedPlaces) {
      if (nextMounted.size >= maxVisible) break;
      if (nextMounted.has(p.id)) continue;
      if (p.lon < w || p.lon > e || p.lat < s || p.lat > n) continue;
      const pt = map.project([p.lon, p.lat]);
      if (minSpacingPx > 0) {
        let tooClose = false;
        for (const a of accepted) {
          const dx = pt.x - a.x;
          const dy = pt.y - a.y;
          if (dx * dx + dy * dy < minSpacingPx * minSpacingPx) {
            tooClose = true;
            break;
          }
        }
        if (tooClose) continue;
      }
      accepted.push(pt);
      nextMounted.add(p.id);
    }

    for (const [id, entry] of placeMarkerMap.entries()) {
      if (!nextMounted.has(id) && entry.mounted) {
        entry.marker.remove();
        entry.mounted = false;
      }
    }

    const taken = [];
    const entries = [];
    for (const id of nextMounted) {
      const place = rankedPlaces.find((p) => p.id === id);
      if (!place) continue;
      const entry = getOrCreatePlaceEntry(place);
      if (!entry.mounted) {
        entry.marker.addTo(map);
        entry.mounted = true;
      }
      entries.push(entry);
    }

    entries.sort((a, b) => (b.id === view.selectedPlaceId) - (a.id === view.selectedPlaceId));
    const at = new Map(entries.map((p) => [p, map.project([p.place.lon, p.place.lat])]));
    const dotBox = (p) => [at.get(p).x - 6, at.get(p).y - 6, at.get(p).x + 6, at.get(p).y + 6];

    for (const p of entries) {
      const { x, y } = at.get(p);
      const others = entries.filter((q) => q !== p).map(dotBox);
      const allowedPlacements = zoom < 5.0 ? [['value', PLACEMENTS.value], ['right', PLACEMENTS.right]] : Object.entries(PLACEMENTS);
      const fit = allowedPlacements.find(([, boxes]) =>
        boxes(p.nameW).every((b) => {
          const box = [b[0] + x, b[1] + y, b[2] + x, b[3] + y];
          return !taken.some((t) => overlaps(box, t)) && !others.some((t) => overlaps(box, t));
        })
      );
      const placePos = fit ? fit[0] : 'dot';
      if (p.lastPlace !== placePos) {
        p.node.dataset.place = placePos;
        p.lastPlace = placePos;
      }
      if (fit) taken.push(...fit[1](p.nameW).map((b) => [b[0] + x, b[1] + y, b[2] + x, b[3] + y]));
    }

    updatePlaceValues();
  }

  function layoutMarkers() {
    if (!map) return;
    if (view.layerTarget === 'places') {
      unmountAllResorts();
      layoutPlaces();
      return;
    }
    unmountAllPlaces();
    const zoom = map.getZoom();
    const bounds = map.getBounds();
    const padLon = (bounds.getEast() - bounds.getWest()) * 0.1;
    const padLat = (bounds.getNorth() - bounds.getSouth()) * 0.1;
    const w = bounds.getWest() - padLon;
    const e = bounds.getEast() + padLon;
    const s = bounds.getSouth() - padLat;
    const n = bounds.getNorth() + padLat;

    // Spatial grid decluttering tuned by zoom level.
    const minSpacingPx = zoom < 4.8 ? 84 : zoom < 6.2 ? 62 : zoom < 7.6 ? 44 : zoom < 9.0 ? 28 : 0;
    const maxVisible = zoom < 4.8 ? 28 : zoom < 6.2 ? 60 : zoom < 7.6 ? 130 : 400;

    const accepted = [];
    const nextMounted = new Set();

    // Always keep the selected resort mounted if it exists.
    if (view.selectedSlug) {
      const sel = rankedResorts.find((r) => (r.resort_slug ?? r.slug) === view.selectedSlug);
      if (sel) {
        const pt = map.project([sel.lon, sel.lat]);
        accepted.push(pt);
        nextMounted.add(sel.resort_slug ?? sel.slug);
      }
    }

    for (const r of rankedResorts) {
      if (nextMounted.size >= maxVisible) break;
      const slug = r.resort_slug ?? r.slug;
      if (nextMounted.has(slug)) continue;
      if (r.lon < w || r.lon > e || r.lat < s || r.lat > n) continue;
      const pt = map.project([r.lon, r.lat]);
      if (minSpacingPx > 0) {
        let tooClose = false;
        for (const a of accepted) {
          const dx = pt.x - a.x;
          const dy = pt.y - a.y;
          if (dx * dx + dy * dy < minSpacingPx * minSpacingPx) {
            tooClose = true;
            break;
          }
        }
        if (tooClose) continue;
      }
      accepted.push(pt);
      nextMounted.add(slug);
    }

    // Unmount markers no longer visible.
    for (const [slug, entry] of markerMap.entries()) {
      if (!nextMounted.has(slug) && entry.mounted) {
        entry.marker.remove();
        entry.mounted = false;
      }
    }

    // Mount newly visible markers and assign collision-free label placements.
    const taken = [];
    const entries = [];
    for (const slug of nextMounted) {
      const resort = rankedResorts.find((r) => (r.resort_slug ?? r.slug) === slug);
      if (!resort) continue;
      const entry = getOrCreateEntry(resort);
      if (!entry.mounted) {
        entry.marker.addTo(map);
        entry.mounted = true;
      }
      entries.push(entry);
    }

    entries.sort((a, b) => (b.slug === view.selectedSlug) - (a.slug === view.selectedSlug));
    const at = new Map(entries.map((p) => [p, map.project([p.resort.lon, p.resort.lat])]));
    const dotBox = (p) => [at.get(p).x - 6, at.get(p).y - 6, at.get(p).x + 6, at.get(p).y + 6];

    for (const p of entries) {
      const { x, y } = at.get(p);
      const others = entries.filter((q) => q !== p).map(dotBox);
      const allowedPlacements =
        zoom < 5.5
          ? [['value', PLACEMENTS.value]]
          : Object.entries(PLACEMENTS);
      const fit = allowedPlacements.find(([, boxes]) =>
        boxes(p.nameW).every((b) => {
          const box = [b[0] + x, b[1] + y, b[2] + x, b[3] + y];
          return !taken.some((t) => overlaps(box, t)) && !others.some((t) => overlaps(box, t));
        })
      );
      const place = fit ? fit[0] : zoom < 5.5 ? 'dot' : 'dot';
      if (p.lastPlace !== place) {
        p.node.dataset.place = place;
        p.lastPlace = place;
      }
      if (fit) taken.push(...fit[1](p.nameW).map((b) => [b[0] + x, b[1] + y, b[2] + x, b[3] + y]));
    }

    updateMarkerValues();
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
          'hillshade-exaggeration': 0.42,
          'hillshade-shadow-color': '#64748b',
          'hillshade-highlight-color': '#ffffff',
          'hillshade-accent-color': '#475569',
        },
      },
      water?.id
    );
    map.addLayer(weatherLayer, lines?.id);
  }

  function flyToPreset(presetId, animate = true) {
    const preset = CONUS_CAMERAS[presetId] ?? CONUS_CAMERAS.usa;
    const { clientWidth: width, clientHeight: height } = container;
    let padding = { left: 56, top: 140, right: 90, bottom: 112 };
    if (width <= 720) {
      padding = { left: 24, top: 205, right: 24, bottom: 112 };
    } else if (width > 1100 && height < 780) {
      padding = { ...padding, left: 480, top: 80 };
    }
    if (preset.bounds) {
      const [[south, west], [north, east]] = preset.bounds;
      map.fitBounds(
        [
          [west, south],
          [east, north],
        ],
        { padding, duration: animate ? 650 : 0, maxZoom: presetId === 'usa' ? 5.2 : 8.5 }
      );
    } else {
      map.flyTo({ center: preset.center, zoom: preset.zoom, duration: animate ? 650 : 0 });
    }
  }

  map.once('style.load', () => {
    addLayers();
    layoutMarkers();
  });
  map.on('moveend', layoutMarkers);
  map.on('zoomend', layoutMarkers);
  map.on('click', (event) => {
    if (event.originalEvent.target.closest('.pt, .station, .map-pin')) return;
    if (onPointClick) {
      const { lat, lng } = event.lngLat;
      setPin(lat, lng);
      onPointClick({ lat, lon: lng });
    } else {
      onBackgroundClick?.();
    }
  });

  return {
    update(next) {
      const prev = view;
      view = { ...view, ...next };
      weatherLayer.setState({
        mode: view.mode,
        percentile: view.percentile,
        accum: view.accum,
        frame: view.frame,
      });
      if (
        view.layerTarget !== prev.layerTarget ||
        view.selectedSlug !== prev.selectedSlug ||
        view.selectedPlaceId !== prev.selectedPlaceId
      ) {
        layoutMarkers();
      } else if (
        view.layerTarget === 'places' &&
        (view.frame !== prev.frame ||
          view.mode !== prev.mode ||
          view.percentile !== prev.percentile ||
          view.accum !== prev.accum)
      ) {
        updatePlaceValues();
      } else if (view.layerTarget === 'resorts' && view.lead !== prev.lead) {
        updateMarkerValues();
      }
    },

    setFrame(frame) {
      view.frame = frame;
      weatherLayer.setFrame(frame);
      if (view.layerTarget === 'places') updatePlaceValues();
    },

    setPin,
    clearPin,

    samplePoint(lat, lon) {
      return weatherLayer.samplePoint(lat, lon);
    },

    flyToPreset,

    pointScreenFraction(lat, lon) {
      return map.project([lon, lat]).x / container.clientWidth;
    },

    screenFraction(slug) {
      const resort = rankedResorts.find((r) => (r.resort_slug ?? r.slug) === slug);
      if (!resort) return 0.5;
      return map.project([resort.lon, resort.lat]).x / container.clientWidth;
    },

    focusResort(slug) {
      markerMap.get(slug)?.node.focus({ preventScroll: true });
    },
  };
}

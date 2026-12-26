/**
 * Snow Forecast: Full-USA CONUS WebGL2 TEXTURE_2D_ARRAY MapLibre custom layer.
 *
 * Uploads each grid's (frames, height, width, 4) RGBA8 blobs ONCE into a pair of
 * TEXTURE_2D_ARRAY textures (`snow_qpf` and `phase_env`). Scrubbing the timeline
 * only updates `uniform float u_frame` with zero CPU texture re-uploads.
 *
 * `snow_qpf` is all the opening view needs. `phase_env` is several times larger
 * and is fetched only once a layer or an open point card asks for it.
 *
 * Zoomed in (CORRIDOR_MIN_ZOOM), the high-resolution mountain corridors that fill
 * a real part of the view are fetched and blended over the CONUS base with
 * feathered edges. Falls back to WebGL1 2D texture slices if WebGL2 is
 * unavailable.
 */

import { MIX_HALF_FT } from './charts.js';

export const CORRIDOR_IDS = [
  'pnw',
  'sierra',
  'wasatch_tetons',
  'colorado_rockies',
  'northern_rockies',
  'northeast',
  'canadian_rockies',
];

export const CORRIDOR_MIN_ZOOM = 6;
/** A corridor is worth downloading once it covers this share of the view, or its middle. */
const CORRIDOR_VIEW_SHARE = 0.30;

const DEG = Math.PI / 180;
const WEATHER_OPACITY = 0.78;
const MAX_COLORS = 16;

/* Color scales (NWS snowfall palette); `SCALES_LEGEND` draws them under the map. */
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
  { min: 2, color: '#f2a65a' },
  { min: 8, color: '#fde08b' },
  { min: 10, color: '#a6dba0' },
  { min: 12, color: '#67a9cf' },
  { min: 15, color: '#2c6fb3' },
  { min: 18, color: '#5e3c99' },
];

const LEVEL_BINS = [
  { min: 0, color: '#5e4fa2' },
  { min: 2000, color: '#3288bd' },
  { min: 3000, color: '#66c2a5' },
  { min: 4000, color: '#abdda4' },
  { min: 5000, color: '#e6f598' },
  { min: 6000, color: '#fee08b' },
  { min: 8000, color: '#f46d43' },
  { min: 10000, color: '#9e0142' },
];

const INTENSITY = [0.05, 0.5, 2];

const PTYPE_COLORS = {
  rain: ['#d3eadd', '#6ee7b7', '#10b981', '#047857'],
  mix: ['#fbe3b5', '#f59e0b', '#ec4899', '#ec4899'],
  snow: ['#dbe8f8', '#93c5fd', '#2563eb', '#1e3a8a'],
};

const legend = (bins, labels) => bins.map((b) => ({ color: b.color, label: labels[b.min] }));

/** A few labelled steps per layer, each label at the value where its color starts. */
export const SCALES_LEGEND = {
  snowfall: legend(SNOW_BINS, { 1: '1″', 6: '6″', 12: '12″', 24: '24″', 48: '48″' }),
  prob6: legend(PROB_BINS, { 10: '10%', 25: '25%', 50: '50%', 75: '75%', 90: '90%' }),
  slr: legend(SLR_BINS, { 2: 'Heavy', 10: '10:1', 12: '12:1', 15: '15:1', 18: 'Fluffy' }),
  snowlevel: legend(LEVEL_BINS, { 2000: '2k ft', 4000: '4k', 6000: '6k', 10000: '10k' }),
  precip: [['rain', 'Rain'], ['mix', 'Mix'], ['snow', 'Snow']].flatMap(([type, name], t) =>
    PTYPE_COLORS[type].map((color, i) => ({ color, label: i ? '' : name, gap: t > 0 && i === 0 }))
  ),
};

const MODE_CODES = {
  snowfall: 0,
  precip: 1,
  snowlevel: 2,
  slr: 3,
  prob6: 4,
};

const PERCENTILE_CODES = {
  p50: 0,
  p90: 1,
  p10: 2,
};

function rgba(hex, alpha = 1) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, alpha];
}

function packScale(edges, colors) {
  const paddedEdges = new Float32Array(MAX_COLORS);
  paddedEdges.set(edges);
  const paddedColors = new Float32Array(4 * MAX_COLORS);
  paddedColors.set(colors.flat());
  return { edges: paddedEdges, edgeCount: edges.length, colors: paddedColors };
}

function binScale(bins) {
  const colors = bins.map((b) => rgba(b.color));
  const mins = bins.map((b) => b.min);
  if (mins[0] > 0) colors.unshift(rgba(bins[0].color, 0));
  else mins.shift();
  return packScale(mins, colors);
}

const SCALES = {
  snowfall: binScale(SNOW_BINS),
  prob6: binScale(PROB_BINS),
  slr: binScale(SLR_BINS),
  snowlevel: binScale(LEVEL_BINS),
  precip: packScale(
    [-MIX_HALF_FT, MIX_HALF_FT, ...INTENSITY],
    ['rain', 'mix', 'snow'].flatMap((type) => PTYPE_COLORS[type].map((hex) => rgba(hex)))
  ),
};

const mercX = (lon) => (lon + 180) / 360;
const mercYRad = (lat) => Math.asinh(Math.tan(lat * DEG));
const mercY01 = (lat) => 0.5 - mercYRad(lat) / (2 * Math.PI);

/** Bounds format: [[south, west], [north, east]] */
function buildQuad(bounds) {
  const [[south, west], [north, east]] = bounds;
  const x0 = mercX(west);
  const x1 = mercX(east);
  const y0 = mercY01(north);
  const y1 = mercY01(south);
  const yNorth = mercYRad(north);
  const ySouth = mercYRad(south);
  return {
    x0,
    y0,
    dx: x1 - x0,
    dy: y1 - y0,
    southRad: south * DEG,
    northRad: north * DEG,
    latSpanRad: (north - south) * DEG,
    yNorth,
    mercSpan: yNorth - ySouth,
  };
}

function fillsView(gridBounds, viewBounds) {
  const [[south, west], [north, east]] = gridBounds;
  const { lat, lng } = viewBounds.getCenter();
  if (pointInBounds(gridBounds, lat, lng)) return true;
  const width = Math.min(east, viewBounds.getEast()) - Math.max(west, viewBounds.getWest());
  const height = Math.min(north, viewBounds.getNorth()) - Math.max(south, viewBounds.getSouth());
  if (width <= 0 || height <= 0) return false;
  const view = (viewBounds.getEast() - viewBounds.getWest()) * (viewBounds.getNorth() - viewBounds.getSouth());
  return width * height >= CORRIDOR_VIEW_SHARE * view;
}

function boundsIntersect(gridBounds, viewBounds) {
  const [[gSouth, gWest], [gNorth, gEast]] = gridBounds;
  const vSouth = viewBounds.getSouth();
  const vNorth = viewBounds.getNorth();
  const vWest = viewBounds.getWest();
  const vEast = viewBounds.getEast();
  return gWest <= vEast && gEast >= vWest && gSouth <= vNorth && gNorth >= vSouth;
}

const UNPACK_WORKER_SRC = `
function undoTdSd(bytes, offset, frames, hw, width) {
  for (let t = 0; t < frames; t++) {
    const tBase = offset + t * hw;
    for (let y = 0; y < hw; y += width) {
      const row = tBase + y;
      let acc = 0;
      for (let x = 0; x < width; x++) {
        acc = (acc + bytes[row + x]) & 255;
        bytes[row + x] = acc;
      }
    }
    if (t > 0) {
      const prevBase = tBase - hw;
      for (let i = 0; i < hw; i++) {
        bytes[tBase + i] = (bytes[tBase + i] + bytes[prevBase + i]) & 255;
      }
    }
  }
}
function undoSd(bytes, offset, frames, hw, width) {
  const end = offset + frames * hw;
  for (let row = offset; row < end; row += width) {
    let acc = 0;
    for (let x = 0; x < width; x++) {
      acc = (acc + bytes[row + x]) & 255;
      bytes[row + x] = acc;
    }
  }
}
self.onmessage = async (ev) => {
  const { id, buffer, packing, frames, height, width } = ev.data;
  try {
    let bytes = new Uint8Array(buffer);
    if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b && typeof DecompressionStream !== 'undefined') {
      const ds = new DecompressionStream('gzip');
      const stream = new Blob([bytes]).stream().pipeThrough(ds);
      bytes = new Uint8Array(await new Response(stream).arrayBuffer());
    }
    const hw = height * width;
    const plane = frames * hw;
    if (packing === 'planar_td_sd_1ch') {
      undoTdSd(bytes, 0, frames, hw, width);
      self.postMessage({ id, buffer: bytes.buffer }, [bytes.buffer]);
      return;
    }
    if (packing === 'gust_v1') {
      undoSd(bytes, 0, frames, hw, width);
      self.postMessage({ id, buffer: bytes.buffer }, [bytes.buffer]);
      return;
    }
    if (packing === 'snow_extra_v1' || packing === 'phase_map_v1') {
      if (packing === 'snow_extra_v1') {
        undoTdSd(bytes, 0, frames, hw, width);
        undoTdSd(bytes, plane, frames, hw, width);
        undoSd(bytes, plane * 2, frames, hw, width);
      } else {
        undoSd(bytes, 0, frames, hw, width);
        undoSd(bytes, plane, frames, hw, width);
        // channel 2 (ptype) is stored raw.
      }
      const out = new Uint8Array(plane * 4);
      for (let i = 0; i < plane; i++) {
        const dst = i * 4;
        out[dst] = bytes[i];
        out[dst + 1] = bytes[plane + i];
        out[dst + 2] = bytes[plane * 2 + i];
      }
      self.postMessage({ id, buffer: out.buffer }, [out.buffer]);
      return;
    }
    if (packing === 'planar_td_sd_v3') {
      for (let c = 0; c < 4; c++) undoTdSd(bytes, c * plane, frames, hw, width);
      const out = new Uint8Array(plane * 4);
      for (let i = 0; i < plane; i++) {
        const dst = i * 4;
        out[dst] = bytes[i];
        out[dst + 1] = bytes[plane + i];
        out[dst + 2] = bytes[plane * 2 + i];
        out[dst + 3] = bytes[plane * 3 + i];
      }
      self.postMessage({ id, buffer: out.buffer }, [out.buffer]);
      return;
    }
    self.postMessage({ id, buffer: bytes.buffer }, [bytes.buffer]);
  } catch (err) {
    self.postMessage({ id, error: String(err) });
  }
};
`;

let _unpackWorker = null;
let _unpackSeq = 0;
const _unpackPending = new Map();

function getUnpackWorker() {
  if (_unpackWorker !== null) return _unpackWorker;
  if (typeof Worker === 'undefined' || typeof Blob === 'undefined' || typeof URL === 'undefined') {
    _unpackWorker = false;
    return false;
  }
  try {
    const blobUrl = URL.createObjectURL(new Blob([UNPACK_WORKER_SRC], { type: 'text/javascript' }));
    const w = new Worker(blobUrl);
    URL.revokeObjectURL(blobUrl);
    w.onmessage = (ev) => {
      const { id, buffer, error } = ev.data;
      const entry = _unpackPending.get(id);
      if (!entry) return;
      _unpackPending.delete(id);
      if (error) entry.reject(new Error(error));
      else entry.resolve(new Uint8Array(buffer));
    };
    w.onerror = () => {
      for (const [, entry] of _unpackPending) entry.reject(new Error('Unpack worker failed'));
      _unpackPending.clear();
      _unpackWorker = false;
    };
    _unpackWorker = w;
  } catch {
    _unpackWorker = false;
  }
  return _unpackWorker;
}

function undoTdSdMain(bytes, offset, frames, hw, width) {
  for (let t = 0; t < frames; t++) {
    const tBase = offset + t * hw;
    for (let y = 0; y < hw; y += width) {
      const row = tBase + y;
      let acc = 0;
      for (let x = 0; x < width; x++) {
        acc = (acc + bytes[row + x]) & 255;
        bytes[row + x] = acc;
      }
    }
    if (t > 0) {
      const prevBase = tBase - hw;
      for (let i = 0; i < hw; i++) {
        bytes[tBase + i] = (bytes[tBase + i] + bytes[prevBase + i]) & 255;
      }
    }
  }
}

function undoSdMain(bytes, offset, frames, hw, width) {
  const end = offset + frames * hw;
  for (let row = offset; row < end; row += width) {
    let acc = 0;
    for (let x = 0; x < width; x++) {
      acc = (acc + bytes[row + x]) & 255;
      bytes[row + x] = acc;
    }
  }
}

function decodePlanarTdSdMain(bytes, frames, height, width) {
  const hw = height * width;
  const plane = frames * hw;
  for (let c = 0; c < 4; c++) undoTdSdMain(bytes, c * plane, frames, hw, width);
  const out = new Uint8Array(plane * 4);
  for (let i = 0; i < plane; i++) {
    const dst = i * 4;
    out[dst] = bytes[i];
    out[dst + 1] = bytes[plane + i];
    out[dst + 2] = bytes[plane * 2 + i];
    out[dst + 3] = bytes[plane * 3 + i];
  }
  return out;
}

async function unpackBuffer(buffer, packing, frames, height, width) {
  const worker = getUnpackWorker();
  if (worker) {
    return new Promise((resolve, reject) => {
      const id = ++_unpackSeq;
      _unpackPending.set(id, { resolve, reject });
      worker.postMessage({ id, buffer, packing, frames, height, width }, [buffer]);
    });
  }
  let bytes = new Uint8Array(buffer);
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b && typeof DecompressionStream !== 'undefined') {
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([bytes]).stream().pipeThrough(ds);
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const hw = height * width;
  const plane = frames * hw;
  if (packing === 'planar_td_sd_1ch') {
    undoTdSdMain(bytes, 0, frames, hw, width);
    return bytes;
  }
  if (packing === 'gust_v1') {
    undoSdMain(bytes, 0, frames, hw, width);
    return bytes;
  }
  if (packing === 'snow_extra_v1' || packing === 'phase_map_v1') {
    if (packing === 'snow_extra_v1') {
      undoTdSdMain(bytes, 0, frames, hw, width);
      undoTdSdMain(bytes, plane, frames, hw, width);
      undoSdMain(bytes, plane * 2, frames, hw, width);
    } else {
      undoSdMain(bytes, 0, frames, hw, width);
      undoSdMain(bytes, plane, frames, hw, width);
    }
    const out = new Uint8Array(plane * 4);
    for (let i = 0; i < plane; i++) {
      const dst = i * 4;
      out[dst] = bytes[i];
      out[dst + 1] = bytes[plane + i];
      out[dst + 2] = bytes[plane * 2 + i];
    }
    return out;
  }
  if (packing === 'planar_td_sd_v3') return decodePlanarTdSdMain(bytes, frames, height, width);
  return bytes;
}

const LAYER_PACKING = {
  snow_p50: 'planar_td_sd_1ch',
  snow_extra: 'snow_extra_v1',
  phase_map: 'phase_map_v1',
  gust: 'gust_v1',
};

export function warmUnpackWorker() {
  getUnpackWorker();
}

/** A grid file of the forecast `manifest` describes, unpacked. `grid_url` names a forecast served elsewhere. */
async function fetchLayerBlob(manifest, gridId, layerName) {
  getUnpackWorker();
  const version = manifest.generated_at_utc || manifest.cycle_id || '';
  const qs = version ? `?v=${encodeURIComponent(version)}` : '';
  const url = `${manifest.grid_url ?? '/api/conus/grid'}/${encodeURIComponent(gridId)}/${encodeURIComponent(layerName)}.bin${qs}`;
  // The page asks for the normal forecast's overview grid before this module runs.
  const prefetched =
    !manifest.grid_url && gridId === 'conus' && (layerName === 'snow_qpf' || layerName === 'snow_p50') && window.__conusSnowQpf
      ? window.__conusSnowQpf
      : null;
  let buffer = null;
  if (prefetched) {
    window.__conusSnowQpf = null;
    const resolved = await prefetched;
    if (resolved && resolved.layer === layerName) buffer = resolved.buf;
    else if (resolved instanceof ArrayBuffer && layerName === 'snow_qpf') buffer = resolved;
  }
  if (!buffer) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
    buffer = await response.arrayBuffer();
  }
  const { frames, height, width } = manifest.grids[gridId];
  const packing = LAYER_PACKING[layerName] ?? (manifest.packing || '');
  return unpackBuffer(buffer, packing, frames, height, width);
}

/* -------------------------------------------------------------------------- */
/* Shaders                                                                    */
/* -------------------------------------------------------------------------- */

const VERTEX_CORE = `
uniform mat4 u_matrix;
attribute vec2 a_uv;
varying vec2 v_uv;
void main() {
  v_uv = a_uv;
  gl_Position = u_matrix * vec4(a_uv, 0.0, 1.0);
}`;

const SHARED_COLOR_FUNCTIONS = `
// Exact Mercator v (0=north, 1=south) -> linear latitude fraction (0=north, 1=south).
float latFraction(float v) {
  float y = u_yNorth - v * u_mercSpan;
  float lat = atan(sinh(y));
  return clamp((u_northRad - lat) / u_latSpanRad, 0.0, 1.0);
}

// Shared contract decoders for normalized RGBA8 texels.
vec4 decodeSnowQpf(vec4 s) {
  return vec4(
    u_snowMax * s.r * s.r,
    u_snowMax * s.g * s.g,
    u_snowMax * s.b * s.b,
    16.0 * s.a * s.a
  );
}

vec4 decodePhaseEnv(vec4 p) {
  return vec4(
    p.r * 255.0 * 60.0,
    p.g * u_slrMax,
    p.b,
    p.a * 255.0 * 0.5
  );
}

float pickPercentile(vec4 snow) {
  if (u_percentile == 1) return snow.g;
  if (u_percentile == 2) return snow.b;
  return snow.r;
}

// A&S 7.1.26 erf approximation to standard normal CDF.
float normCdf(float z) {
  float x = abs(z) * 0.7071067811865476;
  float t = 1.0 / (1.0 + 0.3275911 * x);
  float poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  float erfv = 1.0 - poly * exp(-x * x);
  return 0.5 * (1.0 + (z >= 0.0 ? erfv : -erfv));
}

// Chance of 6"+. The range is lopsided, so each side has its own spread.
float prob6(float low, float mid, float high) {
  float side = mid < 6.0 ? high - mid : mid - low;
  return 100.0 * (1.0 - normCdf((6.0 - mid) / max(0.25, side / 1.28155)));
}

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

vec4 precipColor(float ptype, float rateIn, float fType, float fRate) {
  if (ptype < 0.16 && fType < 0.05) return vec4(0.0);
  float alpha = smoothstep(0.08, 0.22, ptype);
  vec3 rate = vec3(
    crossing(u_edges[2], rateIn, fRate),
    crossing(u_edges[3], rateIn, fRate),
    crossing(u_edges[4], rateIn, fRate)
  );
  vec4 rain = mix(mix(mix(u_colors[0], u_colors[1], rate.x), u_colors[2], rate.y), u_colors[3], rate.z);
  vec4 mixed = mix(mix(mix(u_colors[4], u_colors[5], rate.x), u_colors[6], rate.y), u_colors[7], rate.z);
  vec4 snow = mix(mix(mix(u_colors[8], u_colors[9], rate.x), u_colors[10], rate.y), u_colors[11], rate.z);
  vec4 color = mix(rain, mixed, smoothstep(0.45, 0.55, ptype));
  color = mix(color, snow, smoothstep(0.78, 0.88, ptype));
  color.a *= alpha;
  return color;
}
`;

const WEBGL2_VERTEX = `#version 300 es
#define attribute in
#define varying out
${VERTEX_CORE}`;

const WEBGL2_FRAGMENT = `#version 300 es
precision highp float;
precision highp sampler2DArray;
#define varying in
out vec4 fragColor;

uniform sampler2DArray u_snowTex;
uniform sampler2DArray u_snowP50Tex;
uniform sampler2DArray u_phaseTex;
uniform float u_frame;
uniform float u_maxFrame;
uniform float u_snowMax;
uniform float u_slrMax;
uniform int u_hasFastSnow;
uniform int u_hasSnowExtra;
uniform vec2 u_gridSize;
uniform float u_yNorth;
uniform float u_mercSpan;
uniform float u_northRad;
uniform float u_latSpanRad;
uniform int u_mode;
uniform int u_percentile;
uniform float u_edgeFade;
uniform float u_opacity;
uniform int u_edgeCount;
uniform float u_edges[${MAX_COLORS}];
uniform vec4 u_colors[${MAX_COLORS}];
uniform int u_holeCount;
uniform vec4 u_holes[8];
varying vec2 v_uv;

${SHARED_COLOR_FUNCTIONS}

vec4 fetchSnowTexel(ivec3 coord) {
  if (u_hasFastSnow == 1) {
    float r = texelFetch(u_snowP50Tex, coord, 0).r;
    if (u_hasSnowExtra == 1) {
      vec3 e = texelFetch(u_snowTex, coord, 0).rgb;
      return decodeSnowQpf(vec4(r, e.r, e.g, e.b));
    }
    return vec4(u_snowMax * r * r, 0.0, 0.0, 0.0);
  }
  return decodeSnowQpf(texelFetch(u_snowTex, coord, 0));
}

vec4 sampleSnowSlice(vec2 uv, int slice) {
  vec2 maxIdx = max(vec2(0.0), u_gridSize - 1.0);
  vec2 pos = clamp(uv * maxIdx, vec2(0.0), maxIdx);
  ivec2 p0 = ivec2(floor(pos));
  ivec2 p1 = min(p0 + ivec2(1), ivec2(maxIdx));
  vec2 t = pos - vec2(p0);
  vec4 c00 = fetchSnowTexel(ivec3(p0.x, p0.y, slice));
  vec4 c10 = fetchSnowTexel(ivec3(p1.x, p0.y, slice));
  vec4 c01 = fetchSnowTexel(ivec3(p0.x, p1.y, slice));
  vec4 c11 = fetchSnowTexel(ivec3(p1.x, p1.y, slice));
  return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
}

float sampleSnowP50Slice(vec2 uv, int slice) {
  vec2 maxIdx = max(vec2(0.0), u_gridSize - 1.0);
  vec2 pos = clamp(uv * maxIdx, vec2(0.0), maxIdx);
  ivec2 p0 = ivec2(floor(pos));
  ivec2 p1 = min(p0 + ivec2(1), ivec2(maxIdx));
  vec2 t = pos - vec2(p0);
  float r00 = texelFetch(u_snowP50Tex, ivec3(p0.x, p0.y, slice), 0).r;
  float r10 = texelFetch(u_snowP50Tex, ivec3(p1.x, p0.y, slice), 0).r;
  float r01 = texelFetch(u_snowP50Tex, ivec3(p0.x, p1.y, slice), 0).r;
  float r11 = texelFetch(u_snowP50Tex, ivec3(p1.x, p1.y, slice), 0).r;
  float c00 = u_snowMax * r00 * r00;
  float c10 = u_snowMax * r10 * r10;
  float c01 = u_snowMax * r01 * r01;
  float c11 = u_snowMax * r11 * r11;
  return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
}

float sampleSnowP50At(vec2 uv, float frameIdx) {
  float f = clamp(frameIdx, 0.0, u_maxFrame);
  int f0 = int(floor(f));
  float frac = f - float(f0);
  float a = sampleSnowP50Slice(uv, f0);
  if (frac < 0.001) return a;
  int f1 = min(f0 + 1, int(u_maxFrame));
  return mix(a, sampleSnowP50Slice(uv, f1), frac);
}

vec4 sampleSnowAt(vec2 uv, float frameIdx) {
  float f = clamp(frameIdx, 0.0, u_maxFrame);
  int f0 = int(floor(f));
  float frac = f - float(f0);
  vec4 a = sampleSnowSlice(uv, f0);
  if (frac < 0.001) return a;
  int f1 = min(f0 + 1, int(u_maxFrame));
  return mix(a, sampleSnowSlice(uv, f1), frac);
}

vec4 samplePhaseAt(vec2 uv, float frameIdx) {
  float f = clamp(frameIdx, 0.0, u_maxFrame);
  float f0 = floor(f);
  float frac = f - f0;
  vec4 a = decodePhaseEnv(texture(u_phaseTex, vec3(uv, f0)));
  if (frac < 0.001) return a;
  float f1 = min(f0 + 1.0, u_maxFrame);
  vec4 b = decodePhaseEnv(texture(u_phaseTex, vec3(uv, f1)));
  return mix(a, b, frac);
}

vec4 samplePhaseNearest(vec2 uv, float frameIdx) {
  ivec2 p = clamp(ivec2(floor(uv * u_gridSize)), ivec2(0), ivec2(u_gridSize) - 1);
  int slice = int(floor(clamp(frameIdx, 0.0, u_maxFrame) + 0.5));
  return texelFetch(u_phaseTex, ivec3(p, slice), 0);
}

void main() {
  vec2 uv = clamp(v_uv, 0.0, 1.0);
  vec2 fade = clamp(min(uv, 1.0 - uv) / max(u_edgeFade, 0.001), 0.0, 1.0);
  float holeMask = 0.0;
  for (int i = 0; i < 8; i++) {
    if (i >= u_holeCount) break;
    vec4 h = u_holes[i];
    vec2 huv = (uv - h.xy) / max(h.zw - h.xy, vec2(1e-5));
    vec2 hf = clamp(min(huv, 1.0 - huv) / 0.08, 0.0, 1.0);
    holeMask = max(holeMask, hf.x * hf.y);
  }
  if (holeMask >= 0.999 || fade.x <= 0.0 || fade.y <= 0.0) discard;

  vec2 texUv = vec2(uv.x, latFraction(uv.y));
  vec4 color = vec4(0.0);
  if (u_mode == 0) {
    float v = (u_percentile == 0 && u_hasFastSnow == 1)
      ? sampleSnowP50At(texUv, u_frame)
      : pickPercentile(sampleSnowAt(texUv, u_frame));
    float feather = max(fwidth(v) * 0.75, 0.01);
    color = binColor(v, feather);
  } else if (u_mode == 1) {
    vec4 phaseNearest = samplePhaseNearest(texUv, u_frame);
    float ptype = phaseNearest.b;
    float fType = max(fwidth(ptype) * 0.75, 0.01);
    if (ptype >= 0.08) {
      vec4 snow = sampleSnowAt(texUv, u_frame);
      vec4 snowPrev = u_frame < 0.5 ? vec4(0.0) : sampleSnowAt(texUv, max(0.0, u_frame - 1.0));
      vec4 stepSnow = max(vec4(0.0), snow - snowPrev);
      float rateIn = max(stepSnow.r, snow.a * 8.0);
      float fRate = max(fwidth(rateIn) * 0.75, 0.01);
      color = precipColor(ptype, rateIn, fType, fRate);
    }
  } else if (u_mode == 2) {
    vec4 phaseNearest = samplePhaseNearest(texUv, u_frame);
    vec4 phase = samplePhaseAt(texUv, u_frame);
    if (phaseNearest.r <= 254.5 / 255.0 && phase.r <= 254.5 * 60.0) {
      float level = phase.r;
      float feather = max(fwidth(level) * 0.75, 10.0);
      color = binColor(level, feather);
    }
  } else if (u_mode == 3) {
    vec4 phase = samplePhaseAt(texUv, u_frame);
    float slr = phase.g;
    if (slr >= 2.0) {
      float feather = max(fwidth(slr) * 0.75, 0.05);
      color = binColor(slr, feather);
    }
  } else {
    vec4 snow = sampleSnowAt(texUv, u_frame);
    float prob = prob6(snow.b, snow.r, snow.g);
    float feather = max(fwidth(prob) * 0.75, 0.1);
    color = binColor(prob, feather);
  }

  float alpha = color.a * fade.x * fade.y * (1.0 - holeMask) * u_opacity;
  fragColor = vec4(color.rgb * alpha, alpha);
}`;

const WEBGL1_FRAGMENT = `#extension GL_OES_standard_derivatives : require
precision highp float;

uniform sampler2D u_snow0;
uniform sampler2D u_snow1;
uniform sampler2D u_snowPrev0;
uniform sampler2D u_snowPrev1;
uniform sampler2D u_phase0;
uniform sampler2D u_phase1;
uniform float u_frame;
uniform float u_frameFrac;
uniform float u_snowMax;
uniform float u_slrMax;
uniform vec2 u_gridSize;
uniform float u_yNorth;
uniform float u_mercSpan;
uniform float u_northRad;
uniform float u_latSpanRad;
uniform int u_mode;
uniform int u_percentile;
uniform float u_edgeFade;
uniform float u_opacity;
uniform int u_edgeCount;
uniform float u_edges[${MAX_COLORS}];
uniform vec4 u_colors[${MAX_COLORS}];
uniform int u_holeCount;
uniform vec4 u_holes[8];
varying vec2 v_uv;

${SHARED_COLOR_FUNCTIONS}

vec4 sampleSnow2D(sampler2D tex, vec2 uv) {
  vec2 maxIdx = max(vec2(0.0), u_gridSize - 1.0);
  vec2 pos = clamp(uv * maxIdx, vec2(0.0), maxIdx);
  vec2 p0 = floor(pos);
  vec2 p1 = min(p0 + 1.0, maxIdx);
  vec2 t = pos - p0;
  vec2 uv00 = (p0 + 0.5) / u_gridSize;
  vec2 uv10 = (vec2(p1.x, p0.y) + 0.5) / u_gridSize;
  vec2 uv01 = (vec2(p0.x, p1.y) + 0.5) / u_gridSize;
  vec2 uv11 = (p1 + 0.5) / u_gridSize;
  vec4 c00 = decodeSnowQpf(texture2D(tex, uv00));
  vec4 c10 = decodeSnowQpf(texture2D(tex, uv10));
  vec4 c01 = decodeSnowQpf(texture2D(tex, uv01));
  vec4 c11 = decodeSnowQpf(texture2D(tex, uv11));
  return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
}

void main() {
  vec2 uv = clamp(v_uv, 0.0, 1.0);
  vec2 fade = clamp(min(uv, 1.0 - uv) / max(u_edgeFade, 0.001), 0.0, 1.0);
  float holeMask = 0.0;
  for (int i = 0; i < 8; i++) {
    if (i >= u_holeCount) break;
    vec4 h = u_holes[i];
    vec2 huv = (uv - h.xy) / max(h.zw - h.xy, vec2(1e-5));
    vec2 hf = clamp(min(huv, 1.0 - huv) / 0.08, 0.0, 1.0);
    holeMask = max(holeMask, hf.x * hf.y);
  }
  if (holeMask >= 0.999 || fade.x <= 0.0 || fade.y <= 0.0) discard;

  vec2 texUv = vec2(uv.x, latFraction(uv.y));
  vec4 color = vec4(0.0);
  if (u_mode == 0) {
    vec4 snow = u_frameFrac < 0.001
      ? sampleSnow2D(u_snow0, texUv)
      : mix(sampleSnow2D(u_snow0, texUv), sampleSnow2D(u_snow1, texUv), u_frameFrac);
    float v = pickPercentile(snow);
    float feather = max(fwidth(v) * 0.75, 0.01);
    color = binColor(v, feather);
  } else if (u_mode == 1) {
    vec2 nearestUv = (clamp(floor(texUv * u_gridSize), vec2(0.0), u_gridSize - 1.0) + 0.5) / u_gridSize;
    vec4 phaseNearest = u_frameFrac < 0.5 ? texture2D(u_phase0, nearestUv) : texture2D(u_phase1, nearestUv);
    float ptype = phaseNearest.b;
    float fType = max(fwidth(ptype) * 0.75, 0.01);
    if (ptype >= 0.08) {
      vec4 snow = u_frameFrac < 0.001
        ? sampleSnow2D(u_snow0, texUv)
        : mix(sampleSnow2D(u_snow0, texUv), sampleSnow2D(u_snow1, texUv), u_frameFrac);
      vec4 snowPrev = u_frame < 0.5
        ? vec4(0.0)
        : u_frameFrac < 0.001
          ? sampleSnow2D(u_snowPrev0, texUv)
          : mix(sampleSnow2D(u_snowPrev0, texUv), sampleSnow2D(u_snowPrev1, texUv), u_frameFrac);
      vec4 stepSnow = max(vec4(0.0), snow - snowPrev);
      float rateIn = max(stepSnow.r, snow.a * 8.0);
      float fRate = max(fwidth(rateIn) * 0.75, 0.01);
      color = precipColor(ptype, rateIn, fType, fRate);
    }
  } else if (u_mode == 2) {
    vec2 nearestUv = (clamp(floor(texUv * u_gridSize), vec2(0.0), u_gridSize - 1.0) + 0.5) / u_gridSize;
    vec4 phaseNearest = u_frameFrac < 0.5 ? texture2D(u_phase0, nearestUv) : texture2D(u_phase1, nearestUv);
    vec4 phase = u_frameFrac < 0.001
      ? decodePhaseEnv(texture2D(u_phase0, texUv))
      : mix(decodePhaseEnv(texture2D(u_phase0, texUv)), decodePhaseEnv(texture2D(u_phase1, texUv)), u_frameFrac);
    if (phaseNearest.r <= 254.5 / 255.0 && phase.r <= 254.5 * 60.0) {
      float level = phase.r;
      float feather = max(fwidth(level) * 0.75, 10.0);
      color = binColor(level, feather);
    }
  } else if (u_mode == 3) {
    vec4 phase = u_frameFrac < 0.001
      ? decodePhaseEnv(texture2D(u_phase0, texUv))
      : mix(decodePhaseEnv(texture2D(u_phase0, texUv)), decodePhaseEnv(texture2D(u_phase1, texUv)), u_frameFrac);
    float slr = phase.g;
    if (slr >= 2.0) {
      float feather = max(fwidth(slr) * 0.75, 0.05);
      color = binColor(slr, feather);
    }
  } else {
    vec4 snow = u_frameFrac < 0.001
      ? sampleSnow2D(u_snow0, texUv)
      : mix(sampleSnow2D(u_snow0, texUv), sampleSnow2D(u_snow1, texUv), u_frameFrac);
    float prob = prob6(snow.b, snow.r, snow.g);
    float feather = max(fwidth(prob) * 0.75, 0.1);
    color = binColor(prob, feather);
  }

  float alpha = color.a * fade.x * fade.y * (1.0 - holeMask) * u_opacity;
  gl_FragColor = vec4(color.rgb * alpha, alpha);
}`;

function startProgramLink(gl, webgl2) {
  if (!webgl2) gl.getExtension('OES_standard_derivatives');
  const program = gl.createProgram();
  const make = (type, src) => {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    return shader;
  };
  const vs = make(gl.VERTEX_SHADER, webgl2 ? WEBGL2_VERTEX : VERTEX_CORE);
  const fs = make(gl.FRAGMENT_SHADER, webgl2 ? WEBGL2_FRAGMENT : WEBGL1_FRAGMENT);
  gl.bindAttribLocation(program, 0, 'a_uv');
  gl.linkProgram(program);
  return { program, vs, fs };
}

/* -------------------------------------------------------------------------- */
/* Binary decoding & CPU point sampling                                       */
/* -------------------------------------------------------------------------- */

const INV_255 = 1 / 255;

function decodePtypeByte(b) {
  if (b < 43) return 'none';
  if (b < 128) return 'rain';
  if (b < 213) return 'mix';
  return 'snow';
}

function normCdf(z) {
  const x = Math.abs(z) * Math.SQRT1_2;
  const t = 1.0 / (1.0 + 0.3275911 * x);
  const poly =
    t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erfv = 1.0 - poly * Math.exp(-x * x);
  return 0.5 * (1.0 + (z >= 0.0 ? erfv : -erfv));
}

/** Percent chance of 6"+. The range is lopsided, so each side has its own spread. */
export function prob6(low, mid, high) {
  const side = mid < 6 ? high - mid : mid - low;
  return 100 * (1 - normCdf((6 - mid) / Math.max(0.25, side / 1.28155)));
}

function pointInBounds(bounds, lat, lon) {
  const [[south, west], [north, east]] = bounds;
  return lat >= south && lat <= north && lon >= west && lon <= east;
}

/**
 * Sample one frame of snow_qpf and phase_env with bilinear interpolation.
 * C-order layout: (t, y, x, 4), y=0 North -> y=H-1 South, x=0 West -> x=W-1 East.
 */
function sampleGridFrame(entry, frameIdx, x0, y0, x1, y1, tx, ty, nx, ny, snowMax = 96) {
  const { width, height } = entry.meta;
  const frameStride = width * height * 4;
  const rowStride = width * 4;
  const base = frameIdx * frameStride;

  const i00 = base + y0 * rowStride + x0 * 4;
  const i10 = base + y0 * rowStride + x1 * 4;
  const i01 = base + y1 * rowStride + x0 * 4;
  const i11 = base + y1 * rowStride + x1 * 4;

  const w00 = (1 - tx) * (1 - ty);
  const w10 = tx * (1 - ty);
  const w01 = (1 - tx) * ty;
  const w11 = tx * ty;

  const sb = entry.snowBuf;
  const sp = entry.snowP50Buf;
  const se = entry.snowExtraBuf;
  const pb = entry.phaseBuf;
  const gb = entry.gustBuf;
  const pixelIdx = frameIdx * (width * height) + y0 * width + x0;
  const p10i = frameIdx * (width * height) + y0 * width + x1;
  const p01i = frameIdx * (width * height) + y1 * width + x0;
  const p11i = frameIdx * (width * height) + y1 * width + x1;

  // Decode snow_qpf before interpolating so squared curves stay accurate.
  const sq = (byte, max) => {
    const n = byte * INV_255;
    return max * n * n;
  };

  let p50 = 0;
  let p90 = 0;
  let p10 = 0;
  let qpf = 0;
  if (sb) {
    p50 =
      w00 * sq(sb[i00], snowMax) +
      w10 * sq(sb[i10], snowMax) +
      w01 * sq(sb[i01], snowMax) +
      w11 * sq(sb[i11], snowMax);
    p90 =
      w00 * sq(sb[i00 + 1], snowMax) +
      w10 * sq(sb[i10 + 1], snowMax) +
      w01 * sq(sb[i01 + 1], snowMax) +
      w11 * sq(sb[i11 + 1], snowMax);
    p10 =
      w00 * sq(sb[i00 + 2], snowMax) +
      w10 * sq(sb[i10 + 2], snowMax) +
      w01 * sq(sb[i01 + 2], snowMax) +
      w11 * sq(sb[i11 + 2], snowMax);
    qpf =
      w00 * sq(sb[i00 + 3], 16) +
      w10 * sq(sb[i10 + 3], 16) +
      w01 * sq(sb[i01 + 3], 16) +
      w11 * sq(sb[i11 + 3], 16);
  } else {
    if (sp) {
      p50 =
        w00 * sq(sp[pixelIdx], snowMax) +
        w10 * sq(sp[p10i], snowMax) +
        w01 * sq(sp[p01i], snowMax) +
        w11 * sq(sp[p11i], snowMax);
      p90 = p50;
      p10 = p50;
    }
    if (se) {
      p90 =
        w00 * sq(se[i00], snowMax) +
        w10 * sq(se[i10], snowMax) +
        w01 * sq(se[i01], snowMax) +
        w11 * sq(se[i11], snowMax);
      p10 =
        w00 * sq(se[i00 + 1], snowMax) +
        w10 * sq(se[i10 + 1], snowMax) +
        w01 * sq(se[i01 + 1], snowMax) +
        w11 * sq(se[i11 + 1], snowMax);
      qpf =
        w00 * sq(se[i00 + 2], 16) +
        w10 * sq(se[i10 + 2], 16) +
        w01 * sq(se[i01 + 2], 16) +
        w11 * sq(se[i11 + 2], 16);
    }
  }

  if (!pb) {
    return { p10, p50, p90, qpf, snowLevel: NaN, slr: 0, ptype: 'none', gust: 0 };
  }

  let slSum = 0;
  let slW = 0;
  for (const [w, byte] of [[w00, pb[i00]], [w10, pb[i10]], [w01, pb[i01]], [w11, pb[i11]]]) {
    if (byte === 255) continue;
    slSum += w * byte;
    slW += w;
  }
  const snowLevel = slW > 0 ? (slSum / slW) * 60 : NaN;
  const slrScale = entry.isPhaseMap ? 1.0 : 30 * INV_255;
  const slr =
    (w00 * pb[i00 + 1] + w10 * pb[i10 + 1] + w01 * pb[i01 + 1] + w11 * pb[i11 + 1]) * slrScale;
  const gust = entry.isPhaseMap
    ? gb
      ? w00 * gb[pixelIdx] + w10 * gb[p10i] + w01 * gb[p01i] + w11 * gb[p11i]
      : 0
    : (w00 * pb[i00 + 3] + w10 * pb[i10 + 3] + w01 * pb[i01 + 3] + w11 * pb[i11 + 3]) * 0.5;
  const ptype = decodePtypeByte(pb[base + ny * rowStride + nx * 4 + 2]);

  return { p10, p50, p90, qpf, snowLevel, slr, ptype, gust };
}

const TEXTURE_KEYS = ['snowTex', 'snowP50Tex', 'phaseTex', 'snowTex0', 'snowTex1', 'snowPrevTex0', 'snowPrevTex1', 'phaseTex0', 'phaseTex1'];

/* -------------------------------------------------------------------------- */
/* Layer                                                                      */
/* -------------------------------------------------------------------------- */

export class ConusTextureArrayLayer {
  constructor({ id, manifest, onGridLoaded, onGridError, onPhaseState }) {
    this.id = id;
    this.type = 'custom';
    this.renderingMode = '2d';
    this.manifest = manifest;
    this.onGridLoaded = onGridLoaded;
    this.onGridError = onGridError;
    this.onPhaseState = onPhaseState;
    /** 'ready' (nothing outstanding) | 'loading' | 'error' (failed, being retried) */
    this.phaseState = 'ready';

    this.map = null;
    this.gl = null;
    this.webgl2 = false;
    this.visible = true;
    this.program = null;
    this.pendingShaders = null;
    this.programReady = false;
    this.parallelExt = null;
    this.parallelChecked = false;
    this.uniforms = {};
    this.buffer = null;
    this.matrix = new Float32Array(16);

    this.state = {
      mode: 'snowfall',
      percentile: 'p50',
      frame: 0,
    };

    const fastLayers = Array.isArray(manifest?.fast_layers) ? manifest.fast_layers : [];
    this.hasFastSnow = fastLayers.includes('snow_p50') && fastLayers.includes('snow_extra');
    this.hasPhaseMap = fastLayers.includes('phase_map');
    this.hasGustLayer = fastLayers.includes('gust');

    /** Map<gridId, entry> */
    this.grids = new Map();
    for (const [gridId, meta] of Object.entries(manifest?.grids ?? {})) {
      this.grids.set(gridId, {
        id: gridId,
        meta,
        quad: buildQuad(meta.bounds),
        isCorridor: gridId !== 'conus',
        isPhaseMap: false,
        status: 'idle', // idle | loading | ready | error
        extraStatus: 'idle', // idle | loading | ready | error
        phaseStatus: 'idle', // idle | loading | ready | error
        gustStatus: 'idle', // idle | loading | ready | error
        phaseFailures: 0,
        phaseFailedAt: 0,
        phaseRetry: null,
        snowBuf: null,
        snowP50Buf: null,
        snowExtraBuf: null,
        phaseBuf: null,
        gustBuf: null,
        uploaded: false,
        extraUploaded: false,
        phaseUploaded: false,
        snowP50Slices: null,
        snowSlices: null,
        phaseSlices: null,
        snowP50ReadyCount: 0,
        snowReadyCount: 0,
        phaseReadyCount: 0,
        /** Settles to whether snow_qpf or snow_p50 arrived. */
        request: null,
        // WebGL2 TEXTURE_2D_ARRAY handles
        snowTex: null,
        snowP50Tex: null,
        phaseTex: null,
        // WebGL1 fallback 2D slice handles
        snowTex0: null,
        snowTex1: null,
        snowPrevTex0: null,
        snowPrevTex1: null,
        phaseTex0: null,
        phaseTex1: null,
        uploadedSlice0: -1,
        uploadedSlice1: -1,
        uploadedPrevSlice0: -1,
        uploadedPrevSlice1: -1,
      });
    }

    this._onMoveEnd = () => {
      if (!this.visible || !this.map) return;
      this._loadForView();
      this._evictFarCorridors();
    };
    this._onContextRestored = () => {
      if (!this.gl) return;
      this._initGL(this.gl);
      // The old context took the textures with it.
      for (const entry of this.grids.values()) this._forgetTextures(entry);
      this.map?.triggerRepaint();
    };
  }

  onAdd(map, gl) {
    this.map = map;
    this.gl = gl;
    this._initGL(gl);
    map.on('moveend', this._onMoveEnd);
    map.on('webglcontextrestored', this._onContextRestored);

    // Eagerly fetch the CONUS overview grid once.
    this.preloadGrid('conus');
    this._loadForView();
  }

  onRemove(map, gl) {
    map.off('moveend', this._onMoveEnd);
    map.off('webglcontextrestored', this._onContextRestored);
    for (const entry of this.grids.values()) clearTimeout(entry.phaseRetry);
    if (gl) {
      for (const entry of this.grids.values()) this._deleteEntryTextures(gl, entry);
      if (this.pendingShaders) {
        gl.deleteShader(this.pendingShaders.vs);
        gl.deleteShader(this.pendingShaders.fs);
      }
      if (this.buffer) gl.deleteBuffer(this.buffer);
      if (this.program) gl.deleteProgram(this.program);
    }
    this.pendingShaders = null;
    this.programReady = false;
    this.program = null;
    this.buffer = null;
    this.map = null;
    this.gl = null;
  }

  _initGL(gl) {
    if (this.pendingShaders) {
      gl.deleteShader(this.pendingShaders.vs);
      gl.deleteShader(this.pendingShaders.fs);
      this.pendingShaders = null;
    }
    this.programReady = false;
    this.parallelChecked = false;
    this.parallelExt = null;
    this.webgl2 = typeof gl.texImage3D === 'function';
    const linked = startProgramLink(gl, this.webgl2);
    this.program = linked.program;
    this.pendingShaders = { vs: linked.vs, fs: linked.fs };
    this.uniforms = {};
    this.buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  }

  _ensureProgramReady(gl) {
    if (this.programReady) return true;
    if (!this.program) return false;
    if (!this.parallelChecked) {
      this.parallelChecked = true;
      this.parallelExt = gl.getExtension('KHR_parallel_shader_compile');
    }
    if (this.parallelExt && !gl.getProgramParameter(this.program, this.parallelExt.COMPLETION_STATUS_KHR)) {
      this.map?.triggerRepaint();
      return false;
    }
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS) && !gl.isContextLost()) {
      const vs = this.pendingShaders?.vs;
      const fs = this.pendingShaders?.fs;
      const log = [gl.getProgramInfoLog(this.program), vs ? gl.getShaderInfoLog(vs) : '', fs ? gl.getShaderInfoLog(fs) : ''];
      throw new Error(`CONUS shader failed: ${log.filter(Boolean).join('\n')}`);
    }
    if (this.pendingShaders) {
      gl.deleteShader(this.pendingShaders.vs);
      gl.deleteShader(this.pendingShaders.fs);
      this.pendingShaders = null;
    }
    this.uniforms = {};
    const count = gl.getProgramParameter(this.program, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i++) {
      const name = gl.getActiveUniform(this.program, i).name.replace('[0]', '');
      this.uniforms[name] = gl.getUniformLocation(this.program, name);
    }
    this.programReady = true;
    return true;
  }

  _deleteEntryTextures(gl, entry) {
    for (const key of TEXTURE_KEYS) {
      if (entry[key]) gl.deleteTexture(entry[key]);
    }
    this._forgetTextures(entry);
  }

  /** The next draw uploads the grid again. */
  _forgetTextures(entry) {
    for (const key of TEXTURE_KEYS) entry[key] = null;
    entry.uploaded = false;
    entry.extraUploaded = false;
    entry.phaseUploaded = false;
    entry.snowP50Slices = null;
    entry.snowSlices = null;
    entry.phaseSlices = null;
    entry.snowP50ReadyCount = 0;
    entry.snowReadyCount = 0;
    entry.phaseReadyCount = 0;
    entry.uploadedSlice0 = -1;
    entry.uploadedSlice1 = -1;
    entry.uploadedPrevSlice0 = -1;
    entry.uploadedPrevSlice1 = -1;
  }

  setVisible(visible) {
    this.visible = Boolean(visible);
    this.map?.triggerRepaint();
  }

  _evictFarCorridors() {
    if (!this.gl || !this.map) return;
    const viewBounds = this.map.getBounds();
    const spanLat = viewBounds.getNorth() - viewBounds.getSouth();
    const spanLon = viewBounds.getEast() - viewBounds.getWest();
    if (spanLon >= 180) return;
    const vSouth = viewBounds.getSouth() - spanLat;
    const vNorth = viewBounds.getNorth() + spanLat;
    const vWest = viewBounds.getWest() - spanLon;
    const vEast = viewBounds.getEast() + spanLon;
    for (const entry of this.grids.values()) {
      if (!entry.isCorridor) continue;
      if (!TEXTURE_KEYS.some((key) => entry[key])) continue;
      const [[gSouth, gWest], [gNorth, gEast]] = entry.meta.bounds;
      const near = gWest <= vEast && gEast >= vWest && gSouth <= vNorth && gNorth >= vSouth;
      if (!near) this._deleteEntryTextures(this.gl, entry);
    }
  }

  _needsPhase(mode = this.state.mode) {
    return mode === 'precip' || mode === 'snowlevel' || mode === 'slr';
  }

  _needsSnowExtra(mode = this.state.mode, percentile = this.state.percentile) {
    return mode === 'prob6' || mode === 'precip' || (mode === 'snowfall' && percentile !== 'p50');
  }

  _useFastSnow() {
    return this.hasFastSnow && this.webgl2 && !this.manifest?.grid_url;
  }

  /** Fetch a grid's snow once; resolves to whether it can be drawn. */
  preloadGrid(gridId) {
    const entry = this.grids.get(gridId);
    if (!entry) return Promise.resolve(false);
    if (entry.status !== 'idle') return entry.request;
    entry.status = 'loading';
    const useFast = this._useFastSnow();
    const layerName = useFast ? 'snow_p50' : 'snow_qpf';

    entry.request = fetchLayerBlob(this.manifest, gridId, layerName)
      .then((data) => {
        if (useFast) entry.snowP50Buf = data;
        else entry.snowBuf = data;
        entry.status = 'ready';
        entry.uploaded = false;
        this.onGridLoaded();
        this.map?.triggerRepaint();
        if (useFast && this._needsSnowExtra()) this.ensureSnowExtraLoaded(gridId);
        if (this._needsPhase()) this.ensurePhaseLoaded(gridId);
        return true;
      })
      .catch((error) => {
        console.warn(`CONUS grid "${gridId}" failed to load:`, error);
        entry.status = 'error';
        this.onGridError(gridId);
        return false;
      });
    return entry.request;
  }

  ensureSnowExtraLoaded(gridId) {
    const entry = this.grids.get(gridId);
    if (!entry || !this._useFastSnow() || entry.extraStatus === 'loading' || entry.extraStatus === 'ready') return;
    entry.extraStatus = 'loading';
    fetchLayerBlob(this.manifest, gridId, 'snow_extra')
      .then((data) => {
        entry.snowExtraBuf = data;
        entry.extraStatus = 'ready';
        entry.extraUploaded = false;
        this.onGridLoaded();
        this.map?.triggerRepaint();
      })
      .catch((error) => {
        console.warn(`CONUS snow_extra "${gridId}" failed to load:`, error);
        entry.extraStatus = 'error';
      });
  }

  ensureGustLoaded(gridId) {
    const entry = this.grids.get(gridId);
    if (!entry || !this.hasGustLayer || entry.gustStatus === 'loading' || entry.gustStatus === 'ready') return;
    entry.gustStatus = 'loading';
    fetchLayerBlob(this.manifest, gridId, 'gust')
      .then((data) => {
        entry.gustBuf = data;
        entry.gustStatus = 'ready';
        this.onGridLoaded();
      })
      .catch((error) => {
        console.warn(`CONUS gust "${gridId}" failed to load:`, error);
        entry.gustStatus = 'error';
      });
  }

  ensurePhaseLoaded(gridId) {
    const entry = this.grids.get(gridId);
    if (!entry || entry.phaseStatus === 'loading' || entry.phaseStatus === 'ready') return;
    // The experimental forecast has snow only.
    if (!entry.meta.layers.includes('phase_env')) return;
    // A pan or a tap right after a failure waits for the scheduled retry.
    if (entry.phaseStatus === 'error' && Date.now() - entry.phaseFailedAt < 1000) return;
    clearTimeout(entry.phaseRetry);
    entry.phaseStatus = 'loading';
    this._reportPhaseState();
    const usePhaseMap = this.hasPhaseMap && !this.manifest?.grid_url;
    const layerName = usePhaseMap ? 'phase_map' : 'phase_env';
    fetchLayerBlob(this.manifest, gridId, layerName)
      .then((data) => {
        entry.phaseBuf = data;
        entry.isPhaseMap = usePhaseMap;
        entry.phaseStatus = 'ready';
        entry.phaseUploaded = false;
        entry.uploadedSlice0 = -1;
        entry.uploadedSlice1 = -1;
        this._reportPhaseState();
        this.onGridLoaded();
        this.map?.triggerRepaint();
      })
      .catch((error) => {
        console.warn(`CONUS ${layerName} "${gridId}" failed to load:`, error);
        entry.phaseStatus = 'error';
        entry.phaseFailedAt = Date.now();
        const delay = Math.min(30_000, 2000 * 2 ** entry.phaseFailures++);
        entry.phaseRetry = setTimeout(() => this.ensurePhaseLoaded(gridId), delay);
        this._reportPhaseState();
      });
  }

  _reportPhaseState() {
    const entries = [...this.grids.values()];
    // 'error' holds through the retries, so a message about it does not flicker.
    const state = entries.some((e) => e.phaseFailures && e.phaseStatus !== 'ready')
      ? 'error'
      : entries.some((e) => e.phaseStatus === 'loading')
        ? 'loading'
        : 'ready';
    if (state === this.phaseState) return;
    this.phaseState = state;
    this.onPhaseState(state);
  }

  /** Fetch the snow a view needs, before the layer is on the map; resolves to whether the overview arrived. */
  async loadSnow(map) {
    const wanted = ['conus'];
    if (map.getZoom() >= CORRIDOR_MIN_ZOOM) {
      const viewBounds = map.getBounds();
      wanted.push(...CORRIDOR_IDS.filter((id) => this.grids.has(id) && fillsView(this.grids.get(id).meta.bounds, viewBounds)));
    }
    const [ok] = await Promise.all(wanted.map((id) => this.preloadGrid(id)));
    return ok;
  }

  /** Fetch what the current view and layer need beyond the CONUS snow grid. */
  _loadForView() {
    const needsPhase = this._needsPhase();
    const needsExtra = this._needsSnowExtra();
    const zoomed = Boolean(this.map && this.map.getZoom() >= CORRIDOR_MIN_ZOOM);
    if (zoomed) {
      const viewBounds = this.map.getBounds();
      const center = viewBounds.getCenter();
      const matching = CORRIDOR_IDS.filter((id) => {
        const entry = this.grids.get(id);
        return entry && fillsView(entry.meta.bounds, viewBounds);
      });
      // Prioritize corridors containing the viewport center ahead of peripheral ones and conus.
      matching.sort((a, b) => {
        const ca = pointInBounds(this.grids.get(a).meta.bounds, center.lat, center.lng) ? 0 : 1;
        const cb = pointInBounds(this.grids.get(b).meta.bounds, center.lat, center.lng) ? 0 : 1;
        return ca - cb;
      });
      for (const id of matching) {
        this.preloadGrid(id);
        if (needsExtra) this.ensureSnowExtraLoaded(id);
        if (needsPhase) this.ensurePhaseLoaded(id);
      }
    }
    if (needsExtra) this.ensureSnowExtraLoaded('conus');
    if (needsPhase) this.ensurePhaseLoaded('conus');
  }

  setState(next) {
    let load = false;
    if (next.mode !== undefined && next.mode !== this.state.mode) {
      this.state.mode = next.mode;
      load = true;
    }
    if (next.percentile !== undefined && next.percentile !== this.state.percentile) {
      this.state.percentile = next.percentile;
      load = true;
    }
    if (load) this._loadForView();
    if (next.frame !== undefined) this.state.frame = Math.max(0, next.frame);
    this.map?.triggerRepaint();
  }

  /** Pick the highest-resolution loaded grid covering (lat, lon). */
  _pickGrid(lat, lon, requirePhase) {
    let best = null;
    let bestScore = -1;
    for (const entry of this.grids.values()) {
      if (entry.status !== 'ready' || (!entry.snowBuf && !entry.snowP50Buf)) continue;
      if (requirePhase && !entry.phaseBuf) continue;
      if (!pointInBounds(entry.meta.bounds, lat, lon)) continue;
      const [[south, west], [north, east]] = entry.meta.bounds;
      const area = Math.max(1e-6, (north - south) * (east - west));
      // Prefer corridors over CONUS overview, then highest pixel density.
      const density = (entry.meta.width * entry.meta.height) / area;
      const score = (entry.isCorridor ? 1e9 : 0) + density;
      if (score > bestScore) {
        bestScore = score;
        best = entry;
      }
    }
    return best;
  }

  _gridCoords(entry, lat, lon) {
    const [[south, west], [north, east]] = entry.meta.bounds;
    const { width, height } = entry.meta;
    const u = Math.min(1, Math.max(0, (lon - west) / (east - west)));
    const v = Math.min(1, Math.max(0, (north - lat) / (north - south)));
    const fx = u * (width - 1);
    const fy = v * (height - 1);
    const x0 = Math.floor(fx);
    const y0 = Math.floor(fy);
    const x1 = Math.min(width - 1, x0 + 1);
    const y1 = Math.min(height - 1, y0 + 1);
    return {
      x0, y0, x1, y1,
      tx: fx - x0,
      ty: fy - y0,
      nx: Math.round(fx),
      ny: Math.round(fy),
    };
  }

  /**
   * Bilinearly sample every forecast frame at (lat, lon) from the highest-resolution
   * loaded grid covering that coordinate. Snow amounts come first: until
   * `phaseReady`, the fields from the second file are null and this call starts
   * its download.
   */
  samplePoint(lat, lon) {
    const entry = this._pickGrid(lat, lon, false);
    if (!entry) return null;
    if (!entry.snowBuf && !entry.snowExtraBuf) this.ensureSnowExtraLoaded(entry.id);
    const phaseReady = entry.phaseBuf !== null;
    if (!phaseReady) this.ensurePhaseLoaded(entry.id);
    else if (entry.isPhaseMap && !entry.gustBuf) this.ensureGustLoaded(entry.id);
    const { frames } = entry.meta;
    const leads = this.manifest?.lead_hours ?? [];
    const validTimes = this.manifest?.valid_times_utc ?? [];
    const initMs = Date.parse(this.manifest?.init_time_utc ?? 0);
    const { x0, y0, x1, y1, tx, ty, nx, ny } = this._gridCoords(entry, lat, lon);

    const out = new Array(frames);
    const snowMax = this.manifest?.snow_max_in ?? 96;
    let prevP10 = 0;
    let prevP50 = 0;
    let prevP90 = 0;
    let cumQpf = 0;
    for (let t = 0; t < frames; t++) {
      const s = sampleGridFrame(entry, t, x0, y0, x1, y1, tx, ty, nx, ny, snowMax);
      cumQpf += s.qpf;
      const leadHours = leads[t] ?? t * 6;
      const validTime = validTimes[t] ?? (Number.isFinite(initMs) ? new Date(initMs + leadHours * 3600_000).toISOString() : '');
      out[t] = {
        lead_hours: leadHours,
        valid_time_utc: validTime,
        cum_p10_in: s.p10,
        cum_p50_in: s.p50,
        cum_p90_in: s.p90,
        step_qpf_in: s.qpf,
        cum_qpf_in: cumQpf,
        step_p10_in: Math.max(0, s.p10 - prevP10),
        step_p50_in: Math.max(0, s.p50 - prevP50),
        step_p90_in: Math.max(0, s.p90 - prevP90),
        snow_level_ft: phaseReady ? s.snowLevel : null,
        slr: phaseReady ? s.slr : null,
        ptype: phaseReady ? s.ptype : null,
        gust_mph: phaseReady ? s.gust : null,
      };
      prevP10 = s.p10;
      prevP50 = s.p50;
      prevP90 = s.p90;
    }
    return { gridId: entry.id, phaseReady, frames: out };
  }

  /** One frame at (lat, lon), for the place pills. */
  samplePointAtFrame(lat, lon, frameIdx) {
    const entry = this._pickGrid(lat, lon, this._needsPhase());
    if (!entry) return null;
    const maxFrame = Math.max(0, entry.meta.frames - 1);
    const f = Math.min(maxFrame, Math.max(0, Math.round(frameIdx)));
    const { x0, y0, x1, y1, tx, ty, nx, ny } = this._gridCoords(entry, lat, lon);
    const snowMax = this.manifest?.snow_max_in ?? 96;
    const s = sampleGridFrame(entry, f, x0, y0, x1, y1, tx, ty, nx, ny, snowMax);
    return {
      gridId: entry.id,
      cum_p10_in: s.p10,
      cum_p50_in: s.p50,
      cum_p90_in: s.p90,
      snow_level_ft: s.snowLevel,
      slr: s.slr,
      ptype: s.ptype,
      gust_mph: s.gust,
      prob6: prob6(s.p10, s.p50, s.p90),
    };
  }

  _uploadSliced3D(gl, entry, { texKey, slicesKey, countKey, data, isRed, filter, priority, budget, forcePriority }) {
    const { width, height, frames } = entry.meta;
    const channels = isRed ? 1 : 4;
    const sliceBytes = width * height * channels;
    const expected = sliceBytes * frames;
    if (data.byteLength < expected) {
      throw new Error(`Grid "${entry.id}" ${texKey} truncated: expected ${expected} bytes`);
    }

    if (!entry[slicesKey]) {
      if (entry[texKey]) gl.deleteTexture(entry[texKey]);
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(
        gl.TEXTURE_2D_ARRAY,
        0,
        isRed ? gl.R8 : gl.RGBA8,
        width,
        height,
        frames,
        0,
        isRed ? gl.RED : gl.RGBA,
        gl.UNSIGNED_BYTE,
        null
      );
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (gl.TEXTURE_WRAP_R) {
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      }
      entry[texKey] = tex;
      entry[slicesKey] = new Uint8Array(frames);
      entry[countKey] = 0;
    }

    const slices = entry[slicesKey];
    const cost = isRed ? 1 : 2;
    const maxBg = isRed ? 8 : 4;
    const format = isRed ? gl.RED : gl.RGBA;
    const missingPriority = priority.some((idx) => slices[idx] === 0);
    if (missingPriority && !forcePriority && budget.remaining <= 0) {
      return { ready: false, needsMore: true };
    }

    gl.bindTexture(gl.TEXTURE_2D_ARRAY, entry[texKey]);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    const putSlice = (idx) => {
      const start = idx * sliceBytes;
      gl.texSubImage3D(
        gl.TEXTURE_2D_ARRAY,
        0,
        0,
        0,
        idx,
        width,
        height,
        1,
        format,
        gl.UNSIGNED_BYTE,
        data.subarray(start, start + sliceBytes)
      );
      slices[idx] = 1;
      entry[countKey]++;
      budget.remaining = Math.max(0, budget.remaining - cost);
    };

    for (const idx of priority) {
      if (slices[idx] === 0) putSlice(idx);
    }

    let bgUploaded = 0;
    if (entry[countKey] < frames && budget.remaining > 0) {
      for (let i = 0; i < frames && bgUploaded < maxBg && budget.remaining > 0; i++) {
        if (slices[i] !== 0) continue;
        putSlice(i);
        bgUploaded++;
      }
    }

    return {
      ready: priority.every((idx) => slices[idx] === 1),
      needsMore: entry[countKey] < frames,
    };
  }

  _uploadWebGL2(gl, entry, budget, { needSnow, needExtra, needPhase }, forcePriority = false) {
    const makeDummy = (filter, isRed = false) => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(
        gl.TEXTURE_2D_ARRAY,
        0,
        isRed ? gl.R8 : gl.RGBA8,
        1,
        1,
        1,
        0,
        isRed ? gl.RED : gl.RGBA,
        gl.UNSIGNED_BYTE,
        isRed ? new Uint8Array([0]) : new Uint8Array([255, 0, 0, 0])
      );
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      if (gl.TEXTURE_WRAP_R) {
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE);
      }
      return tex;
    };

    const maxFrame = Math.max(0, entry.meta.frames - 1);
    const f = Math.min(maxFrame, Math.max(0, this.state.frame));
    const f0 = Math.floor(f);
    const f1 = Math.min(f0 + 1, maxFrame);
    const priority = f1 !== f0 && f - f0 >= 0.001 ? [f0, f1] : [f0];
    if (this.state.mode === 'precip' && f >= 0.5) {
      const pf = Math.max(0, f - 1.0);
      const pf0 = Math.floor(pf);
      const pf1 = Math.min(pf0 + 1, maxFrame);
      if (!priority.includes(pf0)) priority.push(pf0);
      if (pf1 !== pf0 && pf - pf0 >= 0.001 && !priority.includes(pf1)) priority.push(pf1);
    }

    let ready = true;
    let needsMore = false;

    if (needSnow && entry.snowP50Buf) {
      const r = this._uploadSliced3D(gl, entry, {
        texKey: 'snowP50Tex',
        slicesKey: 'snowP50Slices',
        countKey: 'snowP50ReadyCount',
        data: entry.snowP50Buf,
        isRed: true,
        filter: gl.NEAREST,
        priority,
        budget,
        forcePriority,
      });
      if (!r.ready) ready = false;
      if (r.needsMore) needsMore = true;
      entry.uploaded = !r.needsMore;
    } else if (needSnow && entry.snowBuf) {
      const r = this._uploadSliced3D(gl, entry, {
        texKey: 'snowTex',
        slicesKey: 'snowSlices',
        countKey: 'snowReadyCount',
        data: entry.snowBuf,
        isRed: false,
        filter: gl.NEAREST,
        priority,
        budget,
        forcePriority,
      });
      if (!r.ready) ready = false;
      if (r.needsMore) needsMore = true;
      entry.uploaded = !r.needsMore;
    } else if (needSnow) {
      ready = false;
    }

    if (needExtra && entry.snowExtraBuf) {
      const r = this._uploadSliced3D(gl, entry, {
        texKey: 'snowTex',
        slicesKey: 'snowSlices',
        countKey: 'snowReadyCount',
        data: entry.snowExtraBuf,
        isRed: false,
        filter: gl.NEAREST,
        priority,
        budget,
        forcePriority,
      });
      if (!r.ready) ready = false;
      if (r.needsMore) needsMore = true;
      entry.extraUploaded = !r.needsMore;
    } else if (needExtra && !entry.snowBuf) {
      ready = false;
    }

    if (needPhase && entry.phaseBuf) {
      const phaseNearestIdx = Math.min(maxFrame, Math.max(0, Math.floor(f + 0.5)));
      const phasePriority = priority.includes(phaseNearestIdx) ? priority : [...priority, phaseNearestIdx];
      const r = this._uploadSliced3D(gl, entry, {
        texKey: 'phaseTex',
        slicesKey: 'phaseSlices',
        countKey: 'phaseReadyCount',
        data: entry.phaseBuf,
        isRed: false,
        filter: gl.LINEAR,
        priority: phasePriority,
        budget,
        forcePriority,
      });
      if (!r.ready) ready = false;
      if (r.needsMore) needsMore = true;
      entry.phaseUploaded = !r.needsMore;
    } else if (needPhase) {
      ready = false;
    }

    if (!entry.snowP50Tex) entry.snowP50Tex = makeDummy(gl.NEAREST, true);
    if (!entry.snowTex) entry.snowTex = makeDummy(gl.NEAREST, false);
    if (!entry.phaseTex) entry.phaseTex = makeDummy(gl.LINEAR, false);

    return { ready, needsMore };
  }

  _ensureWebGL1Slices(gl, entry, f0, f1, pf0, pf1) {
    const { width, height } = entry.meta;
    const frameBytes = width * height * 4;
    const createSliceTex = (filter) => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, filter);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return tex;
    };
    const uploadSlice = (tex, data, sliceIdx) => {
      const start = sliceIdx * frameBytes;
      const view = data.subarray(start, start + frameBytes);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, view);
    };

    if (!entry.snowTex0) {
      entry.snowTex0 = createSliceTex(gl.NEAREST);
      entry.snowTex1 = createSliceTex(gl.NEAREST);
      entry.snowPrevTex0 = createSliceTex(gl.NEAREST);
      entry.snowPrevTex1 = createSliceTex(gl.NEAREST);
      entry.phaseTex0 = createSliceTex(gl.LINEAR);
      entry.phaseTex1 = createSliceTex(gl.LINEAR);
    }
    if (entry.uploadedSlice0 !== f0) {
      uploadSlice(entry.snowTex0, entry.snowBuf, f0);
      if (entry.phaseBuf) uploadSlice(entry.phaseTex0, entry.phaseBuf, f0);
      entry.uploadedSlice0 = f0;
    }
    if (entry.uploadedSlice1 !== f1) {
      uploadSlice(entry.snowTex1, entry.snowBuf, f1);
      if (entry.phaseBuf) uploadSlice(entry.phaseTex1, entry.phaseBuf, f1);
      entry.uploadedSlice1 = f1;
    }
    if (entry.uploadedPrevSlice0 !== pf0) {
      uploadSlice(entry.snowPrevTex0, entry.snowBuf, pf0);
      entry.uploadedPrevSlice0 = pf0;
    }
    if (entry.uploadedPrevSlice1 !== pf1) {
      uploadSlice(entry.snowPrevTex1, entry.snowBuf, pf1);
      entry.uploadedPrevSlice1 = pf1;
    }
    entry.uploaded = true;
  }

  _setQuadMatrix(m, quad) {
    const out = this.matrix;
    const { x0, y0, dx, dy } = quad;
    for (let i = 0; i < 4; i++) {
      out[i] = m[i] * dx;
      out[4 + i] = m[4 + i] * dy;
      out[8 + i] = m[8 + i];
      out[12 + i] = m[i] * x0 + m[4 + i] * y0 + m[12 + i];
    }
  }

  _drawEntry(gl, m, entry, scale, coverEntries = []) {
    const u = this.uniforms;
    const maxFrame = Math.max(0, entry.meta.frames - 1);
    const frame = Math.min(maxFrame, Math.max(0, this.state.frame));

    if (this.webgl2) {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, entry.snowTex);
      gl.uniform1i(u.u_snowTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, entry.phaseTex);
      gl.uniform1i(u.u_phaseTex, 1);
      if (u.u_snowP50Tex != null) {
        gl.activeTexture(gl.TEXTURE2);
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, entry.snowP50Tex);
        gl.uniform1i(u.u_snowP50Tex, 2);
      }
      if (u.u_hasFastSnow != null) gl.uniform1i(u.u_hasFastSnow, entry.snowP50Buf ? 1 : 0);
      if (u.u_hasSnowExtra != null) gl.uniform1i(u.u_hasSnowExtra, entry.snowExtraBuf ? 1 : 0);
      gl.uniform1f(u.u_frame, frame);
      gl.uniform1f(u.u_maxFrame, maxFrame);
    } else {
      const f0 = Math.floor(frame);
      const f1 = Math.min(f0 + 1, maxFrame);
      const prevFrame = Math.max(0, frame - 1.0);
      const pf0 = Math.floor(prevFrame);
      const pf1 = Math.min(pf0 + 1, maxFrame);
      this._ensureWebGL1Slices(gl, entry, f0, f1, pf0, pf1);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, entry.snowTex0);
      gl.uniform1i(u.u_snow0, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, entry.snowTex1);
      gl.uniform1i(u.u_snow1, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, entry.phaseTex0);
      gl.uniform1i(u.u_phase0, 2);
      gl.activeTexture(gl.TEXTURE3);
      gl.bindTexture(gl.TEXTURE_2D, entry.phaseTex1);
      gl.uniform1i(u.u_phase1, 3);
      gl.activeTexture(gl.TEXTURE4);
      gl.bindTexture(gl.TEXTURE_2D, entry.snowPrevTex0);
      gl.uniform1i(u.u_snowPrev0, 4);
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, entry.snowPrevTex1);
      gl.uniform1i(u.u_snowPrev1, 5);
      gl.uniform1f(u.u_frame, frame);
      gl.uniform1f(u.u_frameFrac, frame - f0);
    }

    gl.uniform1f(u.u_snowMax, this.manifest?.snow_max_in ?? 96.0);
    if (u.u_slrMax != null) gl.uniform1f(u.u_slrMax, entry.isPhaseMap ? 255.0 : 30.0);
    gl.uniform2f(u.u_gridSize, entry.meta.width, entry.meta.height);

    const q = entry.quad;
    this._setQuadMatrix(m, q);
    gl.uniformMatrix4fv(u.u_matrix, false, this.matrix);
    gl.uniform1f(u.u_yNorth, q.yNorth);
    gl.uniform1f(u.u_mercSpan, q.mercSpan);
    gl.uniform1f(u.u_northRad, q.northRad);
    gl.uniform1f(u.u_latSpanRad, q.latSpanRad);
    gl.uniform1f(u.u_edgeFade, entry.isCorridor ? 0.08 : 0.025);
    gl.uniform1f(u.u_opacity, WEATHER_OPACITY);

    gl.uniform1i(u.u_mode, MODE_CODES[this.state.mode] ?? 0);
    gl.uniform1i(u.u_percentile, PERCENTILE_CODES[this.state.percentile] ?? 0);
    gl.uniform1i(u.u_edgeCount, scale.edgeCount);
    gl.uniform1fv(u.u_edges, scale.edges);
    gl.uniform4fv(u.u_colors, scale.colors);

    const holeCount = Math.min(8, coverEntries.length);
    if (u.u_holeCount != null) gl.uniform1i(u.u_holeCount, holeCount);
    if (holeCount > 0 && u.u_holes != null) {
      if (!this._holeBuf) this._holeBuf = new Float32Array(32);
      for (let i = 0; i < holeCount; i++) {
        const cq = coverEntries[i].quad;
        this._holeBuf[i * 4 + 0] = (cq.x0 - q.x0) / q.dx;
        this._holeBuf[i * 4 + 1] = (cq.y0 - q.y0) / q.dy;
        this._holeBuf[i * 4 + 2] = (cq.x0 + cq.dx - q.x0) / q.dx;
        this._holeBuf[i * 4 + 3] = (cq.y0 + cq.dy - q.y0) / q.dy;
      }
      gl.uniform4fv(u.u_holes, this._holeBuf);
    }

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  render(gl, args) {
    if (!this.visible || !this.program || !this._ensureProgramReady(gl)) return;

    const isMatrix = Array.isArray(args) || ArrayBuffer.isView(args);
    const m = isMatrix ? args : args.defaultProjectionData?.mainMatrix ?? args.modelViewProjectionMatrix;
    const scale = SCALES[this.state.mode] ?? SCALES.snowfall;

    gl.useProgram(this.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    // A layer drawn from phase_env/phase_map or snow_extra shows only the grids that have it.
    const needsPhase = this._needsPhase();
    const needsExtra = this._needsSnowExtra();
    const needsSnow = this.state.mode === 'snowfall' || this.state.mode === 'prob6' || this.state.mode === 'precip';
    const drawable = (entry) =>
      entry?.status === 'ready' &&
      (!needsPhase || entry.phaseBuf !== null) &&
      (!needsExtra || entry.snowBuf !== null || entry.snowExtraBuf !== null);
    const activeCorridors = [];
    if (this.map && this.map.getZoom() >= CORRIDOR_MIN_ZOOM) {
      const viewBounds = this.map.getBounds();
      for (const id of CORRIDOR_IDS) {
        const entry = this.grids.get(id);
        if (!drawable(entry)) continue;
        if (boundsIntersect(entry.meta.bounds, viewBounds)) {
          activeCorridors.push(entry);
        }
      }
    }

    const conus = this.grids.get('conus');
    let needsMore = false;
    let drawConus = drawable(conus);
    let drawCorridors = activeCorridors;
    if (this.webgl2) {
      const budget = { remaining: 8 };
      const req = { needSnow: needsSnow, needExtra: needsExtra, needPhase: needsPhase };
      if (drawConus) {
        const status = this._uploadWebGL2(gl, conus, budget, req, true);
        drawConus = status.ready;
        if (status.needsMore) needsMore = true;
      }
      const readyCorridors = [];
      for (const entry of activeCorridors) {
        const status = this._uploadWebGL2(gl, entry, budget, req, false);
        if (status.ready) readyCorridors.push(entry);
        if (status.needsMore) needsMore = true;
      }
      drawCorridors = readyCorridors;
    }

    if (drawConus) {
      this._drawEntry(gl, m, conus, scale, drawCorridors);
    }

    for (let i = 0; i < drawCorridors.length; i++) {
      this._drawEntry(gl, m, drawCorridors[i], scale, drawCorridors.slice(i + 1));
    }

    gl.disableVertexAttribArray(0);
    if (needsMore) this.map?.triggerRepaint();
  }
}

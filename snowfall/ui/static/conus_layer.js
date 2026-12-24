/**
 * Snowfall Studio: Full-USA CONUS WebGL2 TEXTURE_2D_ARRAY MapLibre custom layer.
 *
 * Uploads each grid's (frames, height, width, 4) RGBA8 blobs ONCE into a pair of
 * TEXTURE_2D_ARRAY textures (`snow_qpf` and `phase_env`). Scrubbing the timeline
 * only updates `uniform float u_frame` with zero CPU texture re-uploads.
 *
 * At zoom >= 6.5, up to 6 high-resolution mountain corridors are fetched lazily
 * when they intersect the viewport and blended seamlessly over the CONUS base
 * with feathered edges. Falls back to WebGL1 2D texture slices if WebGL2 is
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

export const CORRIDOR_MIN_ZOOM = 5.5;

const DEG = Math.PI / 180;
const WEATHER_OPACITY = 0.78;
const MAX_COLORS = 16;

/* Color scales matching map.js / NWS Snowfall Studio palette exactly. */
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
  { min: 0.5, color: '#f2a65a' },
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

function boundsIntersect(gridBounds, viewBounds) {
  const [[gSouth, gWest], [gNorth, gEast]] = gridBounds;
  const vSouth = viewBounds.getSouth();
  const vNorth = viewBounds.getNorth();
  const vWest = viewBounds.getWest();
  const vEast = viewBounds.getEast();
  return gWest <= vEast && gEast >= vWest && gSouth <= vNorth && gNorth >= vSouth;
}

async function fetchLayerBlob(gridId, layerName, version = '') {
  const qs = version ? `?v=${encodeURIComponent(version)}` : '';
  const url = `/api/conus/grid/${encodeURIComponent(gridId)}/${encodeURIComponent(layerName)}.bin${qs}`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status} for ${url}`);
  const buffer = await response.arrayBuffer();
  let bytes = new Uint8Array(buffer);
  // If a static proxy served raw gzip bytes without Content-Encoding: gzip, inflate in browser.
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b && typeof DecompressionStream !== 'undefined') {
    const ds = new DecompressionStream('gzip');
    const stream = new Blob([bytes]).stream().pipeThrough(ds);
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  return bytes;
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
    p.g * 30.0,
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
uniform sampler2DArray u_phaseTex;
uniform float u_frame;
uniform float u_maxFrame;
uniform float u_snowMax;
uniform vec2 u_gridSize;
uniform float u_yNorth;
uniform float u_mercSpan;
uniform float u_northRad;
uniform float u_latSpanRad;
uniform int u_mode;
uniform int u_percentile;
uniform int u_accum;
uniform float u_edgeFade;
uniform float u_opacity;
uniform int u_edgeCount;
uniform float u_edges[${MAX_COLORS}];
uniform vec4 u_colors[${MAX_COLORS}];
uniform int u_holeCount;
uniform vec4 u_holes[8];
varying vec2 v_uv;

${SHARED_COLOR_FUNCTIONS}

vec4 sampleSnowSlice(vec2 uv, int slice) {
  vec2 maxIdx = max(vec2(0.0), u_gridSize - 1.0);
  vec2 pos = clamp(uv * maxIdx, vec2(0.0), maxIdx);
  ivec2 p0 = ivec2(floor(pos));
  ivec2 p1 = min(p0 + ivec2(1), ivec2(maxIdx));
  vec2 t = pos - vec2(p0);
  vec4 c00 = decodeSnowQpf(texelFetch(u_snowTex, ivec3(p0.x, p0.y, slice), 0));
  vec4 c10 = decodeSnowQpf(texelFetch(u_snowTex, ivec3(p1.x, p0.y, slice), 0));
  vec4 c01 = decodeSnowQpf(texelFetch(u_snowTex, ivec3(p0.x, p1.y, slice), 0));
  vec4 c11 = decodeSnowQpf(texelFetch(u_snowTex, ivec3(p1.x, p1.y, slice), 0));
  return mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y);
}

vec4 sampleSnowAt(vec2 uv, float frameIdx) {
  float f = clamp(frameIdx, 0.0, u_maxFrame);
  int f0 = int(floor(f));
  int f1 = min(f0 + 1, int(u_maxFrame));
  float frac = f - float(f0);
  return mix(sampleSnowSlice(uv, f0), sampleSnowSlice(uv, f1), frac);
}

vec4 samplePhaseAt(vec2 uv, float frameIdx) {
  float f = clamp(frameIdx, 0.0, u_maxFrame);
  float f0 = floor(f);
  float f1 = min(f0 + 1.0, u_maxFrame);
  float frac = f - f0;
  vec4 a = decodePhaseEnv(texture(u_phaseTex, vec3(uv, f0)));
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
  vec2 texUv = vec2(uv.x, latFraction(uv.y));

  vec4 snow = sampleSnowAt(texUv, u_frame);
  vec4 snowPrev = u_frame < 0.5 ? vec4(0.0) : sampleSnowAt(texUv, max(0.0, u_frame - 1.0));
  vec4 phase = samplePhaseAt(texUv, u_frame);
  vec4 phaseNearest = samplePhaseNearest(texUv, u_frame);
  vec4 stepSnow = max(vec4(0.0), snow - snowPrev);

  vec4 color = vec4(0.0);
  if (u_mode == 0) {
    float v = u_accum == 1 ? pickPercentile(snow) : pickPercentile(stepSnow);
    float feather = max(fwidth(v) * 0.75, 0.01);
    color = binColor(v, feather);
  } else if (u_mode == 1) {
    float ptype = phaseNearest.b;
    float rateIn = max(stepSnow.r, snow.a * 8.0);
    float fType = max(fwidth(ptype) * 0.75, 0.01);
    float fRate = max(fwidth(rateIn) * 0.75, 0.01);
    color = precipColor(ptype, rateIn, fType, fRate);
  } else if (u_mode == 2) {
    if (phaseNearest.r > 254.5 / 255.0 || phase.r > 254.5 * 60.0) {
      color = vec4(0.0);
    } else {
      float level = phase.r;
      float feather = max(fwidth(level) * 0.75, 10.0);
      color = binColor(level, feather);
    }
  } else if (u_mode == 3) {
    float slr = phase.g;
    float ptype = phaseNearest.b;
    if (slr < 0.5 || ptype < 0.78) {
      color = vec4(0.0);
    } else {
      float feather = max(fwidth(slr) * 0.75, 0.05);
      color = binColor(slr, feather);
    }
  } else {
    float sigma = max(0.25, (snow.g - snow.b) / 2.5631);
    float prob = 100.0 * (1.0 - normCdf((6.0 - snow.r) / sigma));
    float feather = max(fwidth(prob) * 0.75, 0.1);
    color = binColor(prob, feather);
  }

  vec2 fade = clamp(min(uv, 1.0 - uv) / max(u_edgeFade, 0.001), 0.0, 1.0);
  float holeMask = 0.0;
  for (int i = 0; i < 8; i++) {
    if (i >= u_holeCount) break;
    vec4 h = u_holes[i];
    vec2 huv = (uv - h.xy) / max(h.zw - h.xy, vec2(1e-5));
    vec2 hf = clamp(min(huv, 1.0 - huv) / 0.08, 0.0, 1.0);
    holeMask = max(holeMask, hf.x * hf.y);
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
uniform vec2 u_gridSize;
uniform float u_yNorth;
uniform float u_mercSpan;
uniform float u_northRad;
uniform float u_latSpanRad;
uniform int u_mode;
uniform int u_percentile;
uniform int u_accum;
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
  vec2 texUv = vec2(uv.x, latFraction(uv.y));

  vec4 snow = mix(sampleSnow2D(u_snow0, texUv), sampleSnow2D(u_snow1, texUv), u_frameFrac);
  vec4 snowPrev = u_frame < 0.5
    ? vec4(0.0)
    : mix(sampleSnow2D(u_snowPrev0, texUv), sampleSnow2D(u_snowPrev1, texUv), u_frameFrac);
  vec4 phase = mix(decodePhaseEnv(texture2D(u_phase0, texUv)), decodePhaseEnv(texture2D(u_phase1, texUv)), u_frameFrac);
  vec2 nearestUv = (clamp(floor(texUv * u_gridSize), vec2(0.0), u_gridSize - 1.0) + 0.5) / u_gridSize;
  vec4 phaseNearest = u_frameFrac < 0.5 ? texture2D(u_phase0, nearestUv) : texture2D(u_phase1, nearestUv);
  vec4 stepSnow = max(vec4(0.0), snow - snowPrev);

  vec4 color = vec4(0.0);
  if (u_mode == 0) {
    float v = u_accum == 1 ? pickPercentile(snow) : pickPercentile(stepSnow);
    float feather = max(fwidth(v) * 0.75, 0.01);
    color = binColor(v, feather);
  } else if (u_mode == 1) {
    float ptype = phaseNearest.b;
    float rateIn = max(stepSnow.r, snow.a * 8.0);
    float fType = max(fwidth(ptype) * 0.75, 0.01);
    float fRate = max(fwidth(rateIn) * 0.75, 0.01);
    color = precipColor(ptype, rateIn, fType, fRate);
  } else if (u_mode == 2) {
    if (phaseNearest.r > 254.5 / 255.0 || phase.r > 254.5 * 60.0) {
      color = vec4(0.0);
    } else {
      float level = phase.r;
      float feather = max(fwidth(level) * 0.75, 10.0);
      color = binColor(level, feather);
    }
  } else if (u_mode == 3) {
    float slr = phase.g;
    float ptype = phaseNearest.b;
    if (slr < 0.5 || ptype < 0.78) {
      color = vec4(0.0);
    } else {
      float feather = max(fwidth(slr) * 0.75, 0.05);
      color = binColor(slr, feather);
    }
  } else {
    float sigma = max(0.25, (snow.g - snow.b) / 2.5631);
    float prob = 100.0 * (1.0 - normCdf((6.0 - snow.r) / sigma));
    float feather = max(fwidth(prob) * 0.75, 0.1);
    color = binColor(prob, feather);
  }

  vec2 fade = clamp(min(uv, 1.0 - uv) / max(u_edgeFade, 0.001), 0.0, 1.0);
  float holeMask = 0.0;
  for (int i = 0; i < 8; i++) {
    if (i >= u_holeCount) break;
    vec4 h = u_holes[i];
    vec2 huv = (uv - h.xy) / max(h.zw - h.xy, vec2(1e-5));
    vec2 hf = clamp(min(huv, 1.0 - huv) / 0.08, 0.0, 1.0);
    holeMask = max(holeMask, hf.x * hf.y);
  }
  float alpha = color.a * fade.x * fade.y * (1.0 - holeMask) * u_opacity;
  gl_FragColor = vec4(color.rgb * alpha, alpha);
}`;

function compileProgram(gl, webgl2) {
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
  if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) {
    const log = [gl.getProgramInfoLog(program), gl.getShaderInfoLog(vs), gl.getShaderInfoLog(fs)];
    throw new Error(`CONUS shader failed: ${log.filter(Boolean).join('\n')}`);
  }
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  return program;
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

export function normCdf(z) {
  const x = Math.abs(z) * Math.SQRT1_2;
  const t = 1.0 / (1.0 + 0.3275911 * x);
  const poly =
    t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erfv = 1.0 - poly * Math.exp(-x * x);
  return 0.5 * (1.0 + (z >= 0.0 ? erfv : -erfv));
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
  const pb = entry.phaseBuf;

  // Decode snow_qpf before interpolating so squared curves stay accurate.
  const sq = (byte, max) => {
    const n = byte * INV_255;
    return max * n * n;
  };

  const p50 =
    w00 * sq(sb[i00], snowMax) +
    w10 * sq(sb[i10], snowMax) +
    w01 * sq(sb[i01], snowMax) +
    w11 * sq(sb[i11], snowMax);
  const p90 =
    w00 * sq(sb[i00 + 1], snowMax) +
    w10 * sq(sb[i10 + 1], snowMax) +
    w01 * sq(sb[i01 + 1], snowMax) +
    w11 * sq(sb[i11 + 1], snowMax);
  const p10 =
    w00 * sq(sb[i00 + 2], snowMax) +
    w10 * sq(sb[i10 + 2], snowMax) +
    w01 * sq(sb[i01 + 2], snowMax) +
    w11 * sq(sb[i11 + 2], snowMax);
  const qpf =
    w00 * sq(sb[i00 + 3], 16) +
    w10 * sq(sb[i10 + 3], 16) +
    w01 * sq(sb[i01 + 3], 16) +
    w11 * sq(sb[i11 + 3], 16);

  let slSum = 0;
  let slW = 0;
  for (const [w, byte] of [[w00, pb[i00]], [w10, pb[i10]], [w01, pb[i01]], [w11, pb[i11]]]) {
    if (byte === 255) continue;
    slSum += w * byte;
    slW += w;
  }
  const snowLevel = slW > 0 ? (slSum / slW) * 60 : NaN;
  const slr =
    (w00 * pb[i00 + 1] + w10 * pb[i10 + 1] + w01 * pb[i01 + 1] + w11 * pb[i11 + 1]) * (30 * INV_255);
  const gust =
    (w00 * pb[i00 + 3] + w10 * pb[i10 + 3] + w01 * pb[i01 + 3] + w11 * pb[i11 + 3]) * 0.5;
  const ptype = decodePtypeByte(pb[base + ny * rowStride + nx * 4 + 2]);

  return { p10, p50, p90, qpf, snowLevel, slr, ptype, gust };
}

/* -------------------------------------------------------------------------- */
/* Layer                                                                      */
/* -------------------------------------------------------------------------- */

export class ConusTextureArrayLayer {
  constructor({ id = 'conus-weather-layer', manifest, onCorridorStatus = null, onGridLoaded = null }) {
    this.id = id;
    this.type = 'custom';
    this.renderingMode = '2d';
    this.manifest = manifest;
    this.onCorridorStatus = onCorridorStatus;
    this.onGridLoaded = onGridLoaded;

    this.map = null;
    this.gl = null;
    this.webgl2 = false;
    this.program = null;
    this.uniforms = {};
    this.buffer = null;
    this.matrix = new Float32Array(16);

    this.visible = true;
    this.state = {
      mode: 'snowfall',
      percentile: 'p50',
      accum: 'total',
      frame: 0,
    };

    /** Map<gridId, entry> */
    this.grids = new Map();
    for (const [gridId, meta] of Object.entries(manifest?.grids ?? {})) {
      this.grids.set(gridId, {
        id: gridId,
        meta,
        quad: buildQuad(meta.bounds),
        isCorridor: gridId !== 'conus',
        status: 'idle', // idle | loading | ready | error
        snowData: null,
        phaseData: null,
        snowBuf: null,
        phaseBuf: null,
        uploaded: false,
        // WebGL2 TEXTURE_2D_ARRAY handles
        snowTex: null,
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

    this._onMoveEnd = () => this.checkCorridors();
    this._onContextRestored = () => {
      if (!this.gl) return;
      this._initGL(this.gl);
      for (const entry of this.grids.values()) {
        entry.uploaded = false;
        entry.snowTex = null;
        entry.phaseTex = null;
        entry.snowTex0 = null;
        entry.snowTex1 = null;
        entry.snowPrevTex0 = null;
        entry.snowPrevTex1 = null;
        entry.phaseTex0 = null;
        entry.phaseTex1 = null;
        entry.uploadedSlice0 = -1;
        entry.uploadedSlice1 = -1;
        entry.uploadedPrevSlice0 = -1;
        entry.uploadedPrevSlice1 = -1;
      }
      this.map?.triggerRepaint();
    };
  }

  onAdd(map, gl) {
    this.map = map;
    this.gl = gl;
    this._initGL(gl);
    map.on('moveend', this._onMoveEnd);
    map.on('zoomend', this._onMoveEnd);
    map.on('webglcontextrestored', this._onContextRestored);

    // Eagerly fetch the CONUS overview grid once.
    this.preloadGrid('conus');
    this.checkCorridors();
  }

  onRemove(map, gl) {
    map.off('moveend', this._onMoveEnd);
    map.off('zoomend', this._onMoveEnd);
    map.off('webglcontextrestored', this._onContextRestored);
    if (gl) {
      for (const entry of this.grids.values()) this._deleteEntryTextures(gl, entry);
      if (this.buffer) gl.deleteBuffer(this.buffer);
      if (this.program) gl.deleteProgram(this.program);
    }
    this.map = null;
    this.gl = null;
  }

  _initGL(gl) {
    this.webgl2 = typeof gl.texImage3D === 'function';
    this.program = compileProgram(gl, this.webgl2);
    this.uniforms = {};
    const count = gl.getProgramParameter(this.program, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i++) {
      const name = gl.getActiveUniform(this.program, i).name.replace('[0]', '');
      this.uniforms[name] = gl.getUniformLocation(this.program, name);
    }
    this.buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);
  }

  _deleteEntryTextures(gl, entry) {
    for (const key of ['snowTex', 'phaseTex', 'snowTex0', 'snowTex1', 'snowPrevTex0', 'snowPrevTex1', 'phaseTex0', 'phaseTex1']) {
      if (entry[key]) {
        gl.deleteTexture(entry[key]);
        entry[key] = null;
      }
    }
    entry.uploaded = false;
  }

  preloadGrid(gridId) {
    const entry = this.grids.get(gridId);
    if (!entry || entry.status !== 'idle') return;
    entry.status = 'loading';
    this.onCorridorStatus?.({ id: gridId, status: 'loading' });

    const version = this.manifest?.generated_at_utc || this.manifest?.cycle_id || '';
    Promise.all([fetchLayerBlob(gridId, 'snow_qpf', version), fetchLayerBlob(gridId, 'phase_env', version)])
      .then(([snowData, phaseData]) => {
        entry.snowData = snowData;
        entry.phaseData = phaseData;
        entry.snowBuf = snowData;
        entry.phaseBuf = phaseData;
        entry.status = 'ready';
        entry.uploaded = false;
        this.onCorridorStatus?.({ id: gridId, status: 'ready' });
        this.onGridLoaded?.(gridId, entry);
        this.map?.triggerRepaint();
      })
      .catch((error) => {
        console.warn(`CONUS grid "${gridId}" failed to load:`, error);
        entry.status = 'error';
        this.onCorridorStatus?.({ id: gridId, status: 'error', error });
      });
  }

  checkCorridors() {
    if (!this.map || this.map.getZoom() < CORRIDOR_MIN_ZOOM) return;
    const viewBounds = this.map.getBounds();
    for (const id of CORRIDOR_IDS) {
      const entry = this.grids.get(id);
      if (!entry || entry.status !== 'idle') continue;
      if (boundsIntersect(entry.meta.bounds, viewBounds)) {
        this.preloadGrid(id);
      }
    }
  }

  /** Fast path: updates ONLY `u_frame` and triggers a GPU redraw (0.00 ms CPU). */
  setFrame(frame) {
    this.state.frame = Math.max(0, frame);
    this.map?.triggerRepaint();
  }

  setState(next) {
    if (next.mode !== undefined) this.state.mode = next.mode;
    if (next.percentile !== undefined) this.state.percentile = next.percentile;
    if (next.accum !== undefined) this.state.accum = next.accum;
    if (next.frame !== undefined) this.state.frame = Math.max(0, next.frame);
    this.map?.triggerRepaint();
  }

  setVisible(on) {
    this.visible = Boolean(on);
    this.map?.triggerRepaint();
  }

  /** Pick the highest-resolution loaded grid covering (lat, lon). */
  _pickGrid(lat, lon) {
    let best = null;
    let bestScore = -1;
    for (const entry of this.grids.values()) {
      if (entry.status !== 'ready' || !entry.snowBuf || !entry.phaseBuf) continue;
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
   * loaded grid covering that coordinate.
   */
  samplePoint(lat, lon) {
    const entry = this._pickGrid(lat, lon);
    if (!entry) return null;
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
        snow_level_ft: s.snowLevel,
        slr: s.slr,
        ptype: s.ptype,
        gust_mph: s.gust,
      };
      prevP10 = s.p10;
      prevP50 = s.p50;
      prevP90 = s.p90;
    }
    return { gridId: entry.id, frames: out };
  }

  /** Fast single-frame point sample for visible city/pass markers. */
  samplePointAtFrame(lat, lon, frameIdx) {
    const entry = this._pickGrid(lat, lon);
    if (!entry) return null;
    const maxFrame = Math.max(0, entry.meta.frames - 1);
    const f = Math.min(maxFrame, Math.max(0, Math.round(frameIdx)));
    const { x0, y0, x1, y1, tx, ty, nx, ny } = this._gridCoords(entry, lat, lon);
    const snowMax = this.manifest?.snow_max_in ?? 96;
    const s = sampleGridFrame(entry, f, x0, y0, x1, y1, tx, ty, nx, ny, snowMax);
    let cumQpf = 0;
    for (let t = 0; t <= f; t++) {
      cumQpf += sampleGridFrame(entry, t, x0, y0, x1, y1, tx, ty, nx, ny, snowMax).qpf;
    }
    let stepP10 = s.p10;
    let stepP50 = s.p50;
    let stepP90 = s.p90;
    if (f > 0) {
      const prev = sampleGridFrame(entry, f - 1, x0, y0, x1, y1, tx, ty, nx, ny, snowMax);
      stepP10 = Math.max(0, s.p10 - prev.p10);
      stepP50 = Math.max(0, s.p50 - prev.p50);
      stepP90 = Math.max(0, s.p90 - prev.p90);
    }
    const sigma = Math.max(0.25, (s.p90 - s.p10) / 2.5631);
    const prob6 = 100 * (1 - normCdf((6 - s.p50) / sigma));
    return {
      gridId: entry.id,
      cum_p10_in: s.p10,
      cum_p50_in: s.p50,
      cum_p90_in: s.p90,
      step_qpf_in: s.qpf,
      cum_qpf_in: cumQpf,
      step_p10_in: stepP10,
      step_p50_in: stepP50,
      step_p90_in: stepP90,
      snow_level_ft: s.snowLevel,
      slr: s.slr,
      ptype: s.ptype,
      gust_mph: s.gust,
      prob6,
    };
  }

  _uploadWebGL2(gl, entry) {
    const { width, height, frames } = entry.meta;
    const expected = width * height * frames * 4;
    if (entry.snowData.byteLength < expected || entry.phaseData.byteLength < expected) {
      throw new Error(`Grid "${entry.id}" truncated: expected ${expected} bytes`);
    }

    const makeArrayTex = (data, filter) => {
      const tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texImage3D(
        gl.TEXTURE_2D_ARRAY,
        0,
        gl.RGBA8,
        width,
        height,
        frames,
        0,
        gl.RGBA,
        gl.UNSIGNED_BYTE,
        data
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

    if (entry.snowTex) gl.deleteTexture(entry.snowTex);
    if (entry.phaseTex) gl.deleteTexture(entry.phaseTex);
    entry.snowTex = makeArrayTex(entry.snowData, gl.NEAREST);
    entry.phaseTex = makeArrayTex(entry.phaseData, gl.LINEAR);
    entry.uploaded = true;
    // Free JS heap copy once uploaded to GPU VRAM.
    entry.snowData = null;
    entry.phaseData = null;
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
      uploadSlice(entry.snowTex0, entry.snowData, f0);
      uploadSlice(entry.phaseTex0, entry.phaseData, f0);
      entry.uploadedSlice0 = f0;
    }
    if (entry.uploadedSlice1 !== f1) {
      uploadSlice(entry.snowTex1, entry.snowData, f1);
      uploadSlice(entry.phaseTex1, entry.phaseData, f1);
      entry.uploadedSlice1 = f1;
    }
    if (entry.uploadedPrevSlice0 !== pf0) {
      uploadSlice(entry.snowPrevTex0, entry.snowData, pf0);
      entry.uploadedPrevSlice0 = pf0;
    }
    if (entry.uploadedPrevSlice1 !== pf1) {
      uploadSlice(entry.snowPrevTex1, entry.snowData, pf1);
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
      if (!entry.uploaded) this._uploadWebGL2(gl, entry);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, entry.snowTex);
      gl.uniform1i(u.u_snowTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D_ARRAY, entry.phaseTex);
      gl.uniform1i(u.u_phaseTex, 1);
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
    gl.uniform1i(u.u_accum, this.state.accum === 'total' ? 1 : 0);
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
    if (!this.visible || !this.program) return;

    const isMatrix = Array.isArray(args) || ArrayBuffer.isView(args);
    const m = isMatrix ? args : args.defaultProjectionData?.mainMatrix ?? args.modelViewProjectionMatrix;
    const scale = SCALES[this.state.mode] ?? SCALES.snowfall;

    gl.useProgram(this.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    const activeCorridors = [];
    if (this.map && this.map.getZoom() >= CORRIDOR_MIN_ZOOM) {
      const viewBounds = this.map.getBounds();
      for (const id of CORRIDOR_IDS) {
        const entry = this.grids.get(id);
        if (!entry || entry.status !== 'ready') continue;
        if (boundsIntersect(entry.meta.bounds, viewBounds)) {
          activeCorridors.push(entry);
        }
      }
    }

    const conus = this.grids.get('conus');
    if (conus && conus.status === 'ready') {
      this._drawEntry(gl, m, conus, scale, activeCorridors);
    }

    for (let i = 0; i < activeCorridors.length; i++) {
      this._drawEntry(gl, m, activeCorridors[i], scale, activeCorridors.slice(i + 1));
    }

    gl.disableVertexAttribArray(0);
  }
}

export function createConusLayer(options) {
  return new ConusTextureArrayLayer(options);
}

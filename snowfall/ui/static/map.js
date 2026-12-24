/**
 * Snowfall Studio — Leaflet map controller
 *
 * Renders:
 *  - Carto Dark Matter / OpenTopoMap basemap switcher
 *  - A custom Canvas IDW spatial field layer (snowfall / rain-snow tint / SLR)
 *  - Mode-aware resort DivIcon markers
 *  - SNOTEL / GHCN station triangle overlays with latest-observation popups
 */

const L = typeof window !== 'undefined' ? window.L : null;
const METRIC_KEYS = {
  p10: 'p10_in',
  p50: 'p50_in',
  p90: 'p90_in',
  prob6: 'prob_6in',
  prob12: 'prob_12in',
};

// Carto Dark Matter tiles now require an API key and return watermarked
// imagery, so the Dark basemap uses Esri's keyless Dark Gray Canvas (base +
// reference labels), which matches the same neutral slate aesthetic.
const BASEMAPS = {
  dark: {
    layers: [
      {
        url: 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
        options: {
          maxZoom: 16,
          attribution:
            'Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ, TomTom, Intermap, iPC, USGS, FAO, NPS, NRCAN, GeoBase, Kadaster NL, Ordnance Survey, Esri Japan, METI, Esri China (Hong Kong), and the GIS User Community',
        },
      },
      {
        url: 'https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
        options: {
          maxZoom: 16,
          zIndex: 2,
          className: 'basemap-dark-labels',
        },
      },
    ],
  },
  topo: {
    layers: [
      {
        url: 'https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',
        options: {
          maxZoom: 17,
          attribution:
            '&copy; OpenStreetMap contributors, SRTM | &copy; OpenTopoMap (CC-BY-SA)',
        },
      },
    ],
  },
};

const REGION_LABEL = {
  wasatch: 'Wasatch (UT)',
  green_mountains: 'Green Mtns (VT)',
};

const SNOW_STOPS = [
  [0, [30, 41, 59]],
  [2, [56, 189, 248]],
  [6, [99, 102, 241]],
  [12, [168, 85, 247]],
  [24, [240, 171, 252]],
];

const PRECIP_RGB = {
  snow: [56, 189, 248],
  mix: [245, 158, 11],
  rain: [52, 211, 153],
  unknown: [100, 116, 139],
};

const SLR_STOPS = [
  [5, [245, 158, 11]],
  [8.5, [245, 158, 11]],
  [10, [56, 189, 248]],
  [15, [56, 189, 248]],
  [17, [192, 132, 252]],
  [24, [192, 132, 252]],
];

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

function toNum(v) {
  if (v === null || v === undefined || v === '') return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function clamp(v, lo, hi) {
  return Math.min(hi, Math.max(lo, v));
}

function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function lerpRgb(a, b, t) {
  return [
    Math.round(a[0] + (b[0] - a[0]) * t),
    Math.round(a[1] + (b[1] - a[1]) * t),
    Math.round(a[2] + (b[2] - a[2]) * t),
  ];
}

function rgbToCss(rgb) {
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function stopRgb(stops, value) {
  if (!Number.isFinite(value)) return stops[0][1];
  if (value <= stops[0][0]) return stops[0][1];
  for (let i = 1; i < stops.length; i++) {
    if (value <= stops[i][0]) {
      const [v0, c0] = stops[i - 1];
      const [v1, c1] = stops[i];
      const t = v1 === v0 ? 0 : (value - v0) / (v1 - v0);
      return lerpRgb(c0, c1, clamp(t, 0, 1));
    }
  }
  return stops[stops.length - 1][1];
}

function snowRgb(value) {
  return stopRgb(SNOW_STOPS, value);
}

function snowCss(value) {
  return rgbToCss(snowRgb(value));
}

function slrRgb(value) {
  return stopRgb(SLR_STOPS, value);
}

function slrCss(value) {
  if (!Number.isFinite(value)) return '#94a3b8';
  if (value >= 15) return '#c084fc';
  if (value >= 10) return '#38bdf8';
  if (value < 8) return '#f59e0b';
  return '#94a3b8';
}

function normalizePtype(value) {
  const s = String(value ?? '').toLowerCase();
  if (!s) return 'unknown';
  if (s.includes('mix') || s.includes('sleet') || s.includes('freez') || s.includes('ice')) {
    return 'mix';
  }
  if (s.includes('snow')) return 'snow';
  if (s.includes('rain')) return 'rain';
  return 'unknown';
}

function precipCss(value) {
  return rgbToCss(PRECIP_RGB[normalizePtype(value)] || PRECIP_RGB.unknown);
}

function formatKft(ft) {
  const n = toNum(ft);
  if (n === null) return '—';
  if (n >= 1000) {
    const k = n / 1000;
    return `${k.toFixed(k >= 10 ? 1 : 1).replace(/\.0$/, '')}k ft`;
  }
  return `${Math.round(n)} ft`;
}

const SHORT_SUFFIX =
  /\b(ski resort|mountain resort|ski area|mountain|resort|ski basin|basin)\b/gi;

function shortName(name) {
  let n = String(name ?? '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!n) return 'Resort';
  const cleaned = n.replace(SHORT_SUFFIX, '').replace(/[\s,\-–—&]+$/g, '').trim();
  if (cleaned.length >= 2) n = cleaned;
  if (n.length > 16) {
    const words = n.split(' ');
    if (words.length > 2) n = words.slice(0, 2).join(' ');
    if (n.length > 16) n = `${n.slice(0, 15).trim()}…`;
  }
  return n || 'Resort';
}

function ptypeAt(step, level) {
  if (!step) return 'unknown';
  const band = step[level];
  const raw = band && band.precip_type != null ? band.precip_type : step.precip_type;
  return normalizePtype(raw);
}

function riskTitle(step) {
  const parts = [];
  if (step?.rime_risk) parts.push(`Rime: ${step.rime_risk}`);
  if (step?.wind_hold_risk) parts.push(`Wind hold: ${step.wind_hold_risk}`);
  return parts.join(' · ') || 'Elevated risk';
}

/* -------------------------------------------------------------------------- */
/* Canvas IDW field layer                                                     */
/* -------------------------------------------------------------------------- */

const FieldCanvasLayer = L
  ? L.Layer.extend({
  onAdd(map) {
    this._map = map;
    this._field = this._field || null;
    const canvas = L.DomUtil.create('canvas', 'leaflet-field-layer');
    canvas.setAttribute('aria-hidden', 'true');
    this._canvas = canvas;
    map.getPanes().overlayPane.appendChild(canvas);
    map.on('moveend zoomend resize', this._reset, this);
    map.on('move zoom', this._syncPosition, this);
    this._reset();
  },

  onRemove(map) {
    map.off('moveend zoomend resize', this._reset, this);
    map.off('move zoom', this._syncPosition, this);
    if (this._canvas && this._canvas.parentNode) {
      this._canvas.parentNode.removeChild(this._canvas);
    }
    this._canvas = null;
  },

  setField(field) {
    this._field = field;
    if (this._map && this._canvas) this._redraw();
  },

  _syncPosition() {
    if (!this._canvas || !this._map) return;
    const topLeft = this._map.containerPointToLayerPoint([0, 0]);
    L.DomUtil.setPosition(this._canvas, topLeft);
  },

  _reset() {
    if (!this._canvas || !this._map) return;
    const map = this._map;
    const size = map.getSize();
    L.DomUtil.setPosition(this._canvas, map.containerPointToLayerPoint([0, 0]));
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    this._dpr = dpr;
    this._size = { x: Math.max(1, size.x), y: Math.max(1, size.y) };
    this._canvas.width = Math.max(1, Math.round(size.x * dpr));
    this._canvas.height = Math.max(1, Math.round(size.y * dpr));
    this._canvas.style.width = `${size.x}px`;
    this._canvas.style.height = `${size.y}px`;
    this._redraw();
  },

  _redraw() {
    const canvas = this._canvas;
    const map = this._map;
    const field = this._field;
    const size = this._size;
    if (!canvas || !map || !field || !size) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const points = field.points;
    if (!Array.isArray(points) || points.length === 0) return;

    const projected = [];
    for (const p of points) {
      if (!Number.isFinite(p.lat) || !Number.isFinite(p.lon)) continue;
      const cp = map.latLngToContainerPoint([p.lat, p.lon]);
      projected.push({
        x: cp.x,
        y: cp.y,
        rgb: p.rgb,
        opacity: Number.isFinite(p.opacity) ? p.opacity : 1,
      });
    }
    if (!projected.length) return;

    const cell = field.cell ?? 8;
    const gw = Math.max(1, Math.ceil(size.x / cell));
    const gh = Math.max(1, Math.ceil(size.y / cell));
    const off = document.createElement('canvas');
    off.width = gw;
    off.height = gh;
    const octx = off.getContext('2d');
    if (!octx) return;
    const img = octx.createImageData(gw, gh);
    const data = img.data;

    const zoom = map.getZoom();
    const radius = clamp(96 * Math.pow(2, (zoom - 6) * 0.6), 60, 460);
    const maxAlpha = clamp(field.maxAlpha ?? 0.4, 0, 1);
    const eps = 250;

    for (let gy = 0; gy < gh; gy++) {
      const cy = (gy + 0.5) * cell;
      for (let gx = 0; gx < gw; gx++) {
        const cx = (gx + 0.5) * cell;
        let wsum = 0;
        let rsum = 0;
        let gsum = 0;
        let bsum = 0;
        let osum = 0;
        let dmin = Infinity;
        for (let i = 0; i < projected.length; i++) {
          const p = projected[i];
          const dx = p.x - cx;
          const dy = p.y - cy;
          const d2 = dx * dx + dy * dy;
          const d = Math.sqrt(d2);
          if (d < dmin) dmin = d;
          const w = 1 / (d2 + eps);
          wsum += w;
          rsum += p.rgb[0] * w;
          gsum += p.rgb[1] * w;
          bsum += p.rgb[2] * w;
          osum += p.opacity * w;
        }
        if (!wsum || dmin >= radius) continue;
        const t = 1 - dmin / radius;
        const fade = t * t * (3 - 2 * t);
        const alpha = fade * maxAlpha * (osum / wsum);
        if (alpha <= 0.004) continue;
        const idx = (gy * gw + gx) * 4;
        data[idx] = Math.round(Math.min(255, rsum / wsum));
        data[idx + 1] = Math.round(Math.min(255, gsum / wsum));
        data[idx + 2] = Math.round(Math.min(255, bsum / wsum));
        data[idx + 3] = Math.round(clamp(alpha, 0, 1) * 255);
      }
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  },
})
  : null;

/* -------------------------------------------------------------------------- */
/* Controller                                                                 */
/* -------------------------------------------------------------------------- */

export function createMapController({ container, onResortSelect }) {
  if (!container || !L) return null;

  const map = L.map(container, {
    zoomControl: false,
    attributionControl: true,
    minZoom: 3,
    maxZoom: 14,
    zoomSnap: 0.25,
    zoomDelta: 0.5,
    worldCopyJump: true,
  });

  L.control.zoom({ position: 'bottomleft' }).addTo(map);
  map.setView([40.2, -104], 5);

  const tileLayers = {};
  for (const [key, def] of Object.entries(BASEMAPS)) {
    tileLayers[key] = def.layers.map((layer) => L.tileLayer(layer.url, layer.options));
  }
  let currentBasemap = null;

  const fieldLayer = new FieldCanvasLayer();
  fieldLayer.addTo(map);

  const markerLayer = L.layerGroup().addTo(map);
  const stationLayer = L.layerGroup().addTo(map);

  const DATA = {
    resorts: [],
    stations: [],
    masterTimeline: [],
    version: 0,
  };

  const VIEW = {
    region: 'wasatch',
    mode: 'snowfall',
    windowKey: '72h',
    band: 'summit',
    metric: 'p50',
    timeIndex: 0,
    selectedSlug: null,
    basemap: 'dark',
    showStations: true,
  };

  let lastFieldKey = '';
  let lastMarkerKey = '';
  let lastStationKey = '';

  map.on('zoomend', () => {
    if (!DATA.resorts.length) return;
    lastMarkerKey = '';
    refreshMarkers(
      resortsForRegion(VIEW.region).filter((r) => r && typeof r === 'object')
    );
  });

  const stageEl = container.closest('.map-stage');

  /* ----------------------------- data helpers ---------------------------- */

  function stepForResort(resort, timeIndex) {
    const tl = Array.isArray(resort?.timeline) ? resort.timeline : null;
    if (!tl || !tl.length) return null;
    const lead = toNum(DATA.masterTimeline[timeIndex]?.lead_hours);
    if (lead !== null) {
      const match = tl.find((s) => toNum(s?.lead_hours) === lead);
      if (match) return match;
    }
    const idx = clamp(Math.trunc(Number(timeIndex) || 0), 0, tl.length - 1);
    return tl[idx] || null;
  }

  function totalsFor(resort, band, windowKey) {
    const t = resort?.elevations?.[band]?.totals?.[windowKey];
    return t && typeof t === 'object' ? t : null;
  }

  function resortsForRegion(region) {
    if (!region || region === 'both') return DATA.resorts;
    return DATA.resorts.filter((r) => r && r.region === region);
  }

  /* ----------------------------- basemap --------------------------------- */

  function applyBasemap(key) {
    const nextKey = key === 'topo' ? 'topo' : 'dark';
    if (currentBasemap === nextKey) return;
    if (currentBasemap && tileLayers[currentBasemap]) {
      for (const layer of tileLayers[currentBasemap]) map.removeLayer(layer);
    }
    currentBasemap = nextKey;
    for (const layer of tileLayers[nextKey]) layer.addTo(map);
    if (stageEl) stageEl.classList.toggle('basemap-topo', nextKey === 'topo');
  }

  /* ------------------------------ field ---------------------------------- */

  function buildField(resorts) {
    const points = [];
    const alphaScale = VIEW.basemap === 'topo' ? 0.82 : 1;

    if (VIEW.mode === 'snowfall') {
      const metricKey = METRIC_KEYS[VIEW.metric] || 'p50_in';
      for (const r of resorts) {
        const lat = toNum(r?.lat);
        const lon = toNum(r?.lon);
        if (lat === null || lon === null) continue;
        const totals = totalsFor(r, VIEW.band, VIEW.windowKey);
        const value = toNum(totals?.[metricKey]);
        if (value === null) continue;
        if (VIEW.metric === 'prob6' || VIEW.metric === 'prob12') {
          const pct = value <= 1 ? value * 100 : value;
          if (pct <= 1) continue;
          const scaled = (pct / 100) * 24;
          points.push({
            lat,
            lon,
            rgb: snowRgb(scaled),
            opacity: clamp(pct / 34, 0.25, 1),
          });
        } else {
          if (value <= 0.05) continue;
          points.push({
            lat,
            lon,
            rgb: snowRgb(value),
            opacity: clamp(value / 3.2, 0.25, 1),
          });
        }
      }
      return { points, maxAlpha: 0.36 * alphaScale, cell: 8 };
    }

    if (VIEW.mode === 'snowline') {
      for (const r of resorts) {
        const lat = toNum(r?.lat);
        const lon = toNum(r?.lon);
        if (lat === null || lon === null) continue;
        const step = stepForResort(r, VIEW.timeIndex);
        if (!step) continue;
        const ptype = ptypeAt(step, VIEW.band);
        points.push({
          lat,
          lon,
          rgb: PRECIP_RGB[ptype] || PRECIP_RGB.unknown,
          opacity: ptype === 'unknown' ? 0.5 : 1,
        });
      }
      return { points, maxAlpha: 0.28 * alphaScale, cell: 8 };
    }

    // SLR & Wind
    for (const r of resorts) {
      const lat = toNum(r?.lat);
      const lon = toNum(r?.lon);
      if (lat === null || lon === null) continue;
      const step = stepForResort(r, VIEW.timeIndex);
      const slr = toNum(step?.slr);
      if (slr === null) continue;
      points.push({ lat, lon, rgb: slrRgb(slr), opacity: 1 });
    }
    return { points, maxAlpha: 0.3 * alphaScale, cell: 8 };
  }

  /* ------------------------------ markers -------------------------------- */

  function markerHtml(resort, selected) {
    const name = escapeHtml(shortName(resort.name));
    const selectedClass = selected ? ' is-selected' : '';

    if (VIEW.mode === 'snowfall') {
      const totals = totalsFor(resort, VIEW.band, VIEW.windowKey);
      const metricKey = METRIC_KEYS[VIEW.metric] || 'p50_in';
      const raw = toNum(totals?.[metricKey]);
      let label = '—';
      let color = '#64748b';
      if (raw !== null) {
        if (VIEW.metric === 'prob6' || VIEW.metric === 'prob12') {
          const pct = raw <= 1 ? raw * 100 : raw;
          label = `${Math.round(pct)}%`;
          color = snowCss((pct / 100) * 24);
        } else {
          label = `${raw.toFixed(1)}"`;
          color = snowCss(raw);
        }
      }
      return `<div class="m-pill m-snowfall${selectedClass}" style="--c:${color}">
        <span class="m-name">${name}</span>
        <span class="m-val">${escapeHtml(label)}</span>
      </div>`;
    }

    if (VIEW.mode === 'snowline') {
      const step = stepForResort(resort, VIEW.timeIndex);
      const tiers = ['summit', 'mid', 'base']
        .map((level) => {
          const ptype = ptypeAt(step, level);
          return `<span class="m-tier is-${ptype}"></span>`;
        })
        .join('');
      const bandStep = step?.[VIEW.band] || {};
      const p50 = toNum(bandStep.p50_in ?? step?.p50_in);
      const pulse =
        p50 !== null && p50 > 0.1
          ? `<span class="pulse-dot" aria-hidden="true"></span>`
          : '';
      const snowLevel = formatKft(step?.snow_level_ft);
      return `<div class="m-pill m-snowline${selectedClass}">
        <span class="m-tiers" aria-hidden="true">${tiers}</span>
        <span class="m-col">
          <span class="m-name">${name}</span>
          <span class="m-sub">SL ${escapeHtml(snowLevel)}</span>
        </span>
        ${pulse}
      </div>`;
    }

    // SLR & Wind
    const step = stepForResort(resort, VIEW.timeIndex);
    const slr = toNum(step?.slr);
    const gust = toNum(step?.wind_gust_mph);
    const slrLabel = slr === null ? '—' : `${slr.toFixed(1)}:1`;
    const slrColor = slrCss(slr);
    const gustHtml =
      gust === null
        ? ''
        : `<span class="m-gust">${Math.round(gust)} mph</span>`;
    const highRisk =
      step &&
      (String(step.rime_risk).toLowerCase() === 'high' ||
        String(step.wind_hold_risk).toLowerCase() === 'high');
    const warnHtml = highRisk
      ? `<span class="warn-dot" title="${escapeHtml(riskTitle(step))}">!</span>`
      : '';
    return `<div class="m-pill m-slr${selectedClass}" style="--c:${slrColor}">
      <span class="m-name">${name}</span>
      <span class="m-val">${escapeHtml(slrLabel)}</span>
      ${gustHtml}
      ${warnHtml}
    </div>`;
  }

  function estimateMarkerWidth(resort) {
    const nameLen = shortName(resort.name).length;
    if (VIEW.mode === 'snowline') return 58 + nameLen * 6.4;
    if (VIEW.mode === 'slr') return 122 + nameLen * 6.4;
    return 62 + nameLen * 6.4;
  }

  function computeMarkerOffsets(resorts) {
    const offsets = new Map();
    const items = [];
    for (const resort of resorts) {
      const lat = toNum(resort?.lat);
      const lon = toNum(resort?.lon);
      if (lat === null || lon === null) continue;
      const pt = map.latLngToContainerPoint([lat, lon]);
      items.push({
        slug: resort.resort_slug,
        x: pt.x,
        y: pt.y,
        w: estimateMarkerWidth(resort),
        h: 30,
      });
    }
    items.sort((a, b) => a.y - b.y || a.x - b.x);

    // Greedy cartographic label placement: keep the pill near its true
    // location and fan outward only when pills would collide.
    const candidates = [
      [0, 0],
      [0, -34], [-98, -8], [98, -8],
      [0, 34], [-98, -46], [98, -46],
      [0, -68], [-98, 30], [98, 30],
      [0, 68], [-98, 64], [98, 64],
      [-98, -84], [98, -84], [0, -102], [0, 102],
      [-98, 98], [98, 98], [-98, -122], [98, -122],
      [0, -136], [0, 136], [-98, 132], [98, 132],
      [-98, -160], [98, -160], [0, -170], [0, 170],
      [-98, 166], [98, 166],
    ];
    const placed = [];
    const mapSize = map.getSize();
    const inBounds = (rect) =>
      rect.x1 >= 8 &&
      rect.x2 <= mapSize.x - 8 &&
      rect.y1 >= 8 &&
      rect.y2 <= mapSize.y - 8;
    const intersects = (a, b) =>
      !(a.x2 <= b.x1 + 4 || a.x1 >= b.x2 - 4 || a.y2 <= b.y1 + 4 || a.y1 >= b.y2 - 4);

    for (const item of items) {
      let chosen = [0, 0];
      let chosenRect = null;
      for (const [dx, dy] of candidates) {
        const rect = {
          x1: item.x + dx - item.w / 2,
          x2: item.x + dx + item.w / 2,
          y1: item.y + dy - item.h / 2,
          y2: item.y + dy + item.h / 2,
        };
        if (!inBounds(rect)) continue;
        if (!placed.some((r) => intersects(rect, r))) {
          chosen = [dx, dy];
          chosenRect = rect;
          break;
        }
      }
      if (!chosenRect) {
        chosen = [0, 0];
        chosenRect = {
          x1: item.x - item.w / 2,
          x2: item.x + item.w / 2,
          y1: item.y - item.h / 2,
          y2: item.y + item.h / 2,
        };
      }
      placed.push(chosenRect);
      offsets.set(item.slug, { dx: chosen[0], dy: chosen[1] });
    }
    return offsets;
  }

  function leaderHtml(dx, dy) {
    if (!dx && !dy) return '';
    const length = Math.hypot(dx, dy);
    const angle = (Math.atan2(-dy, -dx) * 180) / Math.PI;
    return `<span class="m-leader" aria-hidden="true" style="width:${length.toFixed(1)}px;transform:rotate(${angle.toFixed(2)}deg)"></span><span class="m-anchor" aria-hidden="true" style="left:${-dx}px;top:${-dy}px"></span>`;
  }

  function refreshMarkers(resorts) {
    const key = [
      DATA.version,
      VIEW.region,
      VIEW.mode,
      VIEW.mode === 'snowfall' ? `${VIEW.windowKey}|${VIEW.band}|${VIEW.metric}` : VIEW.timeIndex,
      VIEW.mode === 'snowfall' ? '' : VIEW.band,
      VIEW.selectedSlug || '',
      resorts.length,
      map.getZoom().toFixed(2),
    ].join('|');
    if (key === lastMarkerKey) return;
    lastMarkerKey = key;

    const offsets = computeMarkerOffsets(resorts);
    markerLayer.clearLayers();
    for (const resort of resorts) {
      const lat = toNum(resort?.lat);
      const lon = toNum(resort?.lon);
      if (lat === null || lon === null) continue;
      const selected = resort.resort_slug === VIEW.selectedSlug;
      const offset = offsets.get(resort.resort_slug) || { dx: 0, dy: 0 };
      const icon = L.divIcon({
        className: 'resort-marker-icon',
        html: leaderHtml(offset.dx, offset.dy) + markerHtml(resort, selected),
        iconSize: [0, 0],
        iconAnchor: [-offset.dx, -offset.dy],
      });
      const marker = L.marker([lat, lon], {
        icon,
        keyboard: true,
        alt: `${resort.name || 'Resort'} — open forecast details`,
        title: resort.name || 'Resort',
        riseOnHover: true,
        zIndexOffset: selected ? 1000 : 0,
      });
      marker.on('click', () => {
        if (typeof onResortSelect === 'function') onResortSelect(resort.resort_slug);
      });
      markerLayer.addLayer(marker);
      const el = marker.getElement();
      if (el) {
        el.setAttribute('role', 'button');
        el.setAttribute('aria-label', `${resort.name || 'Resort'} — open forecast details`);
      }
    }
  }

  /* ------------------------------ stations ------------------------------- */

  function stationPopupHtml(station) {
    const obs = station.latest_obs;
    const fmt = (v, unit) => {
      const n = toNum(v);
      return n === null ? '—' : `${n.toFixed(1)}${unit}`;
    };
    let body = '';
    if (obs && typeof obs === 'object') {
      body = `<div class="sp-grid">
        <span class="sp-k">Obs date</span><span class="sp-v">${escapeHtml(obs.obs_date ?? '—')}</span>
        <span class="sp-k">Snow depth</span><span class="sp-v">${escapeHtml(fmt(obs.snow_depth_in, ' in'))}</span>
        <span class="sp-k">SWE</span><span class="sp-v">${escapeHtml(fmt(obs.swe_in, ' in'))}</span>
        <span class="sp-k">New snow 24h</span><span class="sp-v">${escapeHtml(fmt(obs.new_snow_24h_in, ' in'))}</span>
        <span class="sp-k">Temperature</span><span class="sp-v">${escapeHtml(fmt(obs.temp_f, ' °F'))}</span>
      </div>`;
    } else {
      body = `<div class="sp-empty">No recent observations</div>`;
    }
    const metaParts = [
      station.network || null,
      REGION_LABEL[station.region] || station.region || null,
      toNum(station.elevation_ft) !== null
        ? `${Math.round(Number(station.elevation_ft)).toLocaleString('en-US')} ft`
        : null,
    ].filter(Boolean);
    return `<div class="station-popup">
      <h3>${escapeHtml(station.name || station.station_id || 'Station')}</h3>
      <div class="sp-meta">${escapeHtml(metaParts.join(' · ') || 'Observation station')}</div>
      ${body}
    </div>`;
  }

  function refreshStations() {
    const key = [
      DATA.version,
      VIEW.region,
      VIEW.showStations ? '1' : '0',
      DATA.stations.length,
    ].join('|');
    if (key === lastStationKey) return;
    lastStationKey = key;

    stationLayer.clearLayers();
    if (!VIEW.showStations) return;
    const stations = (DATA.stations || []).filter((st) => {
      if (VIEW.region === 'both') return true;
      return st && st.region === VIEW.region;
    });
    for (const station of stations) {
      const lat = toNum(station?.lat);
      const lon = toNum(station?.lon);
      if (lat === null || lon === null) continue;
      const network = String(station.network || '').toUpperCase();
      const color =
        network === 'SNOTEL'
          ? '#fbbf24'
          : network === 'GHCN'
            ? '#93c5fd'
            : '#e2e8f0';
      const icon = L.divIcon({
        className: 'station-marker-icon',
        html: `<span class="station-btn" aria-hidden="true"><i style="--c:${color}"></i></span>`,
        iconSize: [0, 0],
        iconAnchor: [0, 0],
      });
      const marker = L.marker([lat, lon], {
        icon,
        keyboard: true,
        title: station.name || station.station_id || 'Station',
        alt: `${station.name || 'Station'} observation`,
        zIndexOffset: -1000,
      });
      marker.bindPopup(stationPopupHtml(station), {
        closeButton: true,
        offset: [0, -4],
        maxWidth: 260,
        minWidth: 180,
      });
      stationLayer.addLayer(marker);
      const el = marker.getElement();
      if (el) {
        el.setAttribute('role', 'button');
        el.setAttribute('aria-label', `${station.name || 'Station'} — view latest observation`);
      }
    }
  }

  /* ------------------------------- update -------------------------------- */

  function update(next = {}) {
    Object.assign(VIEW, next);
    applyBasemap(VIEW.basemap);

    const resorts = resortsForRegion(VIEW.region).filter(
      (r) => r && typeof r === 'object'
    );

    const fieldKey = [
      DATA.version,
      VIEW.region,
      VIEW.mode,
      VIEW.windowKey,
      VIEW.band,
      VIEW.metric,
      VIEW.mode === 'snowfall' ? '' : VIEW.timeIndex,
      VIEW.basemap,
    ].join('|');
    if (fieldKey !== lastFieldKey) {
      lastFieldKey = fieldKey;
      fieldLayer.setField(buildField(resorts));
    }

    refreshMarkers(resorts);
    refreshStations();
  }

  function setData({ resorts, stations } = {}) {
    DATA.resorts = Array.isArray(resorts) ? resorts : [];
    DATA.stations = Array.isArray(stations) ? stations : [];
    let best = [];
    for (const r of DATA.resorts) {
      if (Array.isArray(r?.timeline) && r.timeline.length > best.length) {
        best = r.timeline;
      }
    }
    DATA.masterTimeline = best;
    DATA.version += 1;
    lastFieldKey = '';
    lastMarkerKey = '';
    lastStationKey = '';
  }

  function fitRegion(region, { animate = true } = {}) {
    let resorts = resortsForRegion(region);
    if (!resorts.length) resorts = DATA.resorts;
    const valid = resorts.filter(
      (r) => toNum(r?.lat) !== null && toNum(r?.lon) !== null
    );
    if (!valid.length) return;
    const bounds = L.latLngBounds(
      valid.map((r) => [Number(r.lat), Number(r.lon)])
    );
    const paddingTopLeft = [104, 56];
    const paddingBottomRight = [120, 138];
    const maxZoom = region === 'both' ? 5 : 9.25;
    if (animate) {
      map.flyToBounds(bounds, {
        paddingTopLeft,
        paddingBottomRight,
        maxZoom,
        duration: 0.9,
      });
    } else {
      map.fitBounds(bounds, {
        paddingTopLeft,
        paddingBottomRight,
        maxZoom,
        animate: false,
      });
    }
  }

  function flyToResort(resort) {
    const lat = toNum(resort?.lat);
    const lon = toNum(resort?.lon);
    if (lat === null || lon === null) return;
    const zoom = Math.max(map.getZoom(), 9);
    const size = map.getSize();
    const point = map.project([lat, lon], zoom);
    if (size.x >= 1100) {
      point.x += Math.min(220, (size.x - 420) / 2);
    }
    const target = map.unproject(point, zoom);
    map.flyTo(target, zoom, { duration: 0.75 });
  }

  function setSelected(slug) {
    update({ selectedSlug: slug || null });
  }

  fieldLayer.setField({ points: [], maxAlpha: 0.4 });

  return {
    map,
    setData,
    update,
    fitRegion,
    flyToResort,
    setSelected,
    applyBasemap,
    invalidateSize() {
      map.invalidateSize({ animate: false });
    },
    getView() {
      return { ...VIEW };
    },
  };
}

import { createMapController } from './map.js';
import { renderCrossSection, renderPlume } from './charts.js';

/* ==========================================================================
   Snowfall Studio — application orchestrator
   ========================================================================== */

const WINDOWS = ['24h', '72h', '7d', '15d'];
const BANDS = ['summit', 'mid', 'base'];
const ELEV_ORDER = ['base', 'mid', 'summit'];
const METRICS = ['p50', 'p90', 'p10', 'prob6', 'prob12'];

const METRIC_KEYS = {
  p10: 'p10_in',
  p50: 'p50_in',
  p90: 'p90_in',
  prob6: 'prob_6in',
  prob12: 'prob_12in',
};
const METRIC_LABELS = { p10: 'P10', p50: 'P50', p90: 'P90', prob6: 'P≥6"', prob12: 'P≥12"' };
const BAND_LABELS = { summit: 'Summit', mid: 'Mid', base: 'Base' };
const REGION_LABELS = {
  wasatch: 'Wasatch (UT)',
  green_mountains: 'Green Mtns (VT)',
  both: 'Both regions',
};
const REGION_SHORT = {
  wasatch: 'WASATCH',
  green_mountains: 'GREEN MTNS',
  both: 'BOTH',
};
const REGION_TZ = {
  wasatch: 'America/Denver',
  green_mountains: 'America/New_York',
};
const REGION_SUBTITLE = {
  wasatch: 'Wasatch Range · Utah',
  green_mountains: 'Green Mountains · Vermont',
};
const COMPASS = [
  'N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
  'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW',
];

const SNOW_STOPS = [
  [0, [30, 41, 59]],
  [2, [56, 189, 248]],
  [6, [99, 102, 241]],
  [12, [168, 85, 247]],
  [24, [240, 171, 252]],
];

const PRECIP_COLORS = {
  snow: '#38bdf8',
  mix: '#f59e0b',
  rain: '#34d399',
  unknown: '#94a3b8',
};

const RISK_RANK = {
  none: 0,
  low: 1,
  moderate: 2,
  medium: 2,
  high: 3,
  extreme: 4,
  severe: 4,
};

/* -------------------------------------------------------------------------- */
/* DOM references                                                             */
/* -------------------------------------------------------------------------- */

const $ = (id) => document.getElementById(id);

const el = {
  app: $('app'),
  workspace: $('workspace'),
  sidebar: $('sidebar'),
  sidebarToggle: $('sidebar-toggle'),
  sidebarCollapse: $('sidebar-collapse'),
  regionSwitch: $('region-switch'),
  modeSwitch: $('mode-switch'),
  basemapSwitch: $('basemap-switch'),
  stationsToggle: $('stations-toggle'),
  scorecardOpen: $('scorecard-open'),
  initBadge: $('init-badge'),
  calBadge: $('cal-badge'),
  calBadgeText: $('cal-badge-text'),

  sidebarCount: $('sidebar-count'),
  sidebarFilters: $('sidebar-filters'),
  windowPills: $('window-pills'),
  bandPills: $('band-pills'),
  metricPills: $('metric-pills'),
  sidebarSortline: $('sidebar-sortline'),
  resortList: $('resort-list'),
  sidebarFoot: $('sidebar-foot'),

  mapStage: $('map-stage'),
  map: $('map'),
  mapUnavailable: $('map-unavailable'),
  mapLegend: $('map-legend'),

  playBtn: $('play-btn'),
  leadBadge: $('lead-badge'),
  timeText: $('time-text'),
  quickJumps: $('quick-jumps'),
  timeSlider: $('time-slider'),
  sliderStart: $('slider-start'),
  sliderEnd: $('slider-end'),

  drawerScrim: $('drawer-scrim'),
  drawer: $('drawer'),
  drawerClose: $('drawer-close'),
  drawerScroll: $('drawer-scroll'),
  drawerHeader: $('drawer-header'),
  drawerSummary: $('drawer-summary'),
  drawerCross: $('drawer-cross'),
  drawerPlume: $('drawer-plume'),
  drawerConditions: $('drawer-conditions'),
  drawerMeta: $('drawer-meta'),

  scorecardModal: $('scorecard-modal'),
  scorecardClose: $('scorecard-close'),
  scorecardSub: $('scorecard-sub'),
  scorecardBody: $('scorecard-body'),

  loadingOverlay: $('loading-overlay'),
  errorOverlay: $('error-overlay'),
  errorMessage: $('error-message'),
  retryBtn: $('retry-btn'),
  toast: $('toast'),
};

/* -------------------------------------------------------------------------- */
/* State                                                                      */
/* -------------------------------------------------------------------------- */

const S = {
  bundle: null,
  region: 'wasatch',
  mode: 'snowfall',
  windowKey: '72h',
  band: 'summit',
  metric: 'p50',
  timeIndex: 0,
  basemap: 'dark',
  showStations: true,
  selectedSlug: null,
  chartZoom: '72h',
  playing: false,
  sidebarCollapsed: false,
};

let mapCtrl = null;
let chartCtrls = { cross: null, plume: null };
let playTimer = null;
let toastTimer = null;
let resizeTimer = null;
let lastFocused = null;

/* -------------------------------------------------------------------------- */
/* General helpers                                                            */
/* -------------------------------------------------------------------------- */

function toNum(value) {
  if (value === null || value === undefined || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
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

function rgbCss(rgb) {
  return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
}

function snowRgb(value) {
  if (!Number.isFinite(value) || value <= 0) return SNOW_STOPS[0][1];
  for (let i = 1; i < SNOW_STOPS.length; i++) {
    const [v0, c0] = SNOW_STOPS[i - 1];
    const [v1, c1] = SNOW_STOPS[i];
    if (value <= v1) {
      return lerpRgb(c0, c1, clamp((value - v0) / (v1 - v0), 0, 1));
    }
  }
  return SNOW_STOPS[SNOW_STOPS.length - 1][1];
}

function snowRampCss(value) {
  return rgbCss(snowRgb(value));
}

function snowTextColor(value) {
  if (!Number.isFinite(value)) return '#94a3b8';
  if (value >= 24) return '#f0abfc';
  if (value >= 12) return '#d3b0ff';
  if (value >= 6) return '#a5b4fc';
  if (value >= 2) return '#7dd3fc';
  if (value > 0) return '#bae6fd';
  return '#94a3b8';
}

function slrTextColor(value) {
  if (!Number.isFinite(value)) return '#94a3b8';
  if (value >= 15) return '#c084fc';
  if (value >= 10) return '#38bdf8';
  if (value < 8) return '#f59e0b';
  return '#cbd5e1';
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

function precipColor(ptype) {
  return PRECIP_COLORS[normalizePtype(ptype)] || PRECIP_COLORS.unknown;
}

function fmtIn(value) {
  const n = toNum(value);
  if (n === null) return '—';
  return `${n.toFixed(1)}"`;
}

function fmtKft(ft) {
  const n = toNum(ft);
  if (n === null) return '—';
  if (n >= 1000) {
    const k = n / 1000;
    return `${k.toFixed(1).replace(/\.0$/, '')}k ft`;
  }
  return `${Math.round(n)} ft`;
}

function fmtElev(ft) {
  const n = toNum(ft);
  if (n === null) return '—';
  return `${Math.round(n).toLocaleString('en-US')}'`;
}

function fmtNumCell(value, digits = 2) {
  const n = toNum(value);
  return n === null ? '—' : n.toFixed(digits);
}

function compassLabel(deg) {
  const n = toNum(deg);
  if (n === null) return '';
  const idx = Math.round((((n % 360) + 360) % 360) / 22.5) % 16;
  return COMPASS[idx];
}

function regionClassOf(resort) {
  return resort?.region === 'green_mountains' ? 'green_mountains' : 'wasatch';
}

function regionShortOf(resort) {
  const key = regionClassOf(resort);
  return REGION_SHORT[key] || String(resort?.region || '').toUpperCase();
}

function fmtRegionName(region) {
  if (!region) return '—';
  const key = String(region).toLowerCase();
  if (REGION_LABELS[key]) return REGION_LABELS[key];
  return String(region)
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/* -------------------------------------------------------------------------- */
/* Date / time formatting                                                     */
/* -------------------------------------------------------------------------- */

function formatInitBadge(iso) {
  if (!iso) return 'Init —';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return 'Init —';
  try {
    const mon = new Intl.DateTimeFormat('en-US', { month: 'short', timeZone: 'UTC' }).format(d);
    const day = new Intl.DateTimeFormat('en-US', { day: 'numeric', timeZone: 'UTC' }).format(d);
    const hh = new Intl.DateTimeFormat('en-US', {
      hour: '2-digit',
      hour12: false,
      hourCycle: 'h23',
      timeZone: 'UTC',
    }).format(d);
    return `Init ${hh}Z · ${mon} ${day}`;
  } catch {
    return `Init ${d.toISOString().slice(11, 13)}Z`;
  }
}

function formatGenerated(iso) {
  if (!iso) return null;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return null;
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
      hourCycle: 'h23',
      timeZone: 'UTC',
    }).formatToParts(d);
    const get = (type) => parts.find((p) => p.type === type)?.value || '';
    return `${get('month')} ${get('day')} ${get('hour')}:${get('minute')} UTC`;
  } catch {
    return null;
  }
}

function formatStepReadout(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      weekday: 'short',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
      hourCycle: 'h23',
      timeZone: 'UTC',
    }).formatToParts(d);
    const get = (type) => parts.find((p) => p.type === type)?.value || '';
    const datePart = `${get('weekday')} ${get('month')} ${get('day')}`;
    const utcPart = `${get('hour')}:${get('minute')} UTC`;

    const tz = REGION_TZ[S.region];
    const options = {
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
      hourCycle: 'h23',
      timeZoneName: 'short',
    };
    if (tz) options.timeZone = tz;
    const localParts = new Intl.DateTimeFormat('en-US', options).formatToParts(d);
    const lp = {};
    for (const p of localParts) lp[p.type] = p.value;
    const localPart = `${lp.hour || ''}:${lp.minute || ''} ${lp.timeZoneName || 'local'}`.trim();
    return `${datePart} · ${utcPart} / ${localPart}`;
  } catch {
    return d.toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
  }
}

/* -------------------------------------------------------------------------- */
/* Bundle data access                                                         */
/* -------------------------------------------------------------------------- */

function normalizeBundle(data) {
  return {
    generated_at_utc: data.generated_at_utc ?? null,
    init_time_utc: data.init_time_utc ?? null,
    schema_version: data.schema_version ?? null,
    degraded_resorts: Array.isArray(data.degraded_resorts) ? data.degraded_resorts : [],
    resorts: Array.isArray(data.resorts)
      ? data.resorts.filter((r) => r && typeof r === 'object')
      : [],
    stations: Array.isArray(data.stations)
      ? data.stations.filter((s) => s && typeof s === 'object')
      : [],
    scorecard:
      data.scorecard && typeof data.scorecard === 'object' && !Array.isArray(data.scorecard)
        ? data.scorecard
        : { rows: [] },
    ablation: Array.isArray(data.ablation) ? data.ablation : [],
  };
}

function allResorts() {
  return Array.isArray(S.bundle?.resorts) ? S.bundle.resorts : [];
}

function findResort(slug) {
  if (!slug) return null;
  return allResorts().find((r) => r.resort_slug === slug) || null;
}

function filteredResorts() {
  const all = allResorts();
  if (S.region === 'both') return all;
  return all.filter((r) => r && r.region === S.region);
}

function masterTimeline() {
  let best = [];
  for (const r of allResorts()) {
    if (Array.isArray(r?.timeline) && r.timeline.length > best.length) {
      best = r.timeline;
    }
  }
  return best;
}

function currentStep() {
  const tl = masterTimeline();
  return tl[S.timeIndex] || null;
}

function findStepIndexByLead(targetLead) {
  const tl = masterTimeline();
  if (!tl.length) return 0;
  let best = 0;
  let bestDist = Infinity;
  tl.forEach((step, idx) => {
    const lead = toNum(step?.lead_hours);
    if (lead === null) return;
    const dist = Math.abs(lead - targetLead);
    if (dist < bestDist) {
      bestDist = dist;
      best = idx;
    }
  });
  return best;
}

function stepForResort(resort, timeIndex) {
  const tl = Array.isArray(resort?.timeline) ? resort.timeline : null;
  if (!tl || !tl.length) return null;
  const lead = toNum(masterTimeline()[timeIndex]?.lead_hours);
  if (lead !== null) {
    const match = tl.find((s) => toNum(s?.lead_hours) === lead);
    if (match) return match;
  }
  return tl[clamp(timeIndex, 0, tl.length - 1)] || null;
}

function resortStepIndex(resort) {
  const tl = Array.isArray(resort?.timeline) ? resort.timeline : [];
  if (!tl.length) return 0;
  const lead = toNum(masterTimeline()[S.timeIndex]?.lead_hours);
  if (lead !== null) {
    const idx = tl.findIndex((s) => toNum(s?.lead_hours) === lead);
    if (idx >= 0) return idx;
  }
  return clamp(S.timeIndex, 0, tl.length - 1);
}

function totalsFor(resort, band, windowKey) {
  const totals = resort?.elevations?.[band]?.totals?.[windowKey];
  return totals && typeof totals === 'object' ? totals : null;
}

function elevationFor(resort, band) {
  const direct = toNum(resort?.elevations?.[band]?.elevation_ft);
  if (direct !== null) return direct;
  const fallback = {
    base: toNum(resort?.base_ft),
    mid: toNum(resort?.mid_ft),
    summit: toNum(resort?.summit_ft),
  }[band];
  return fallback ?? null;
}

function ptypeAt(step, level) {
  if (!step) return 'unknown';
  const band = step[level];
  const raw = band && band.precip_type != null ? band.precip_type : step.precip_type;
  return normalizePtype(raw);
}

function maxFeedAge(resorts) {
  let max = null;
  for (const r of resorts) {
    const ages = r?.metadata?.feed_ages_hours;
    if (ages && typeof ages === 'object') {
      for (const value of Object.values(ages)) {
        const n = toNum(value);
        if (n !== null && (max === null || n > max)) max = n;
      }
    }
  }
  return max;
}

function countStaleFeeds(resorts) {
  const names = new Set();
  for (const r of resorts) {
    const stale = r?.metadata?.stale_feeds;
    if (Array.isArray(stale)) {
      for (const s of stale) {
        if (s !== null && s !== undefined && s !== '') {
          names.add(typeof s === 'string' ? s : JSON.stringify(s));
        }
      }
    }
  }
  return names.size;
}

/* -------------------------------------------------------------------------- */
/* Navigation & calibration status                                            */
/* -------------------------------------------------------------------------- */

function updateCalibrationBadge() {
  const visible = filteredResorts();
  const resorts = visible.length ? visible : allResorts();
  let ml = false;
  let emos = false;
  for (const r of resorts) {
    const cal = r?.metadata?.calibration_applied;
    if (!cal || typeof cal !== 'object') continue;
    if (cal.phase2_ml) ml = true;
    if (cal.phase3_emos) emos = true;
  }
  let label = 'Physics only';
  let partial = true;
  if (ml && emos) {
    label = 'ML + EMOS';
    partial = false;
  } else if (ml) {
    label = 'Phase 2 ML';
  } else if (emos) {
    label = 'EMOS only';
  }
  if (!resorts.length) {
    label = 'ML + EMOS';
    partial = false;
  }
  el.calBadgeText.textContent = label;
  el.calBadge.classList.toggle('is-partial', partial);
  el.calBadge.title = partial
    ? `Calibration status: ${label}`
    : 'Phase 2 ML and Phase 3 EMOS calibration applied';
}

function renderNav() {
  for (const btn of el.regionSwitch.querySelectorAll('[data-region]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.region === S.region));
  }
  for (const btn of el.modeSwitch.querySelectorAll('[data-mode]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.mode === S.mode));
  }
  for (const btn of el.basemapSwitch.querySelectorAll('[data-basemap]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.basemap === S.basemap));
  }
  el.stationsToggle.setAttribute('aria-pressed', String(S.showStations));
  el.stationsToggle.title = S.showStations
    ? 'Hide SNOTEL / GHCN station observations'
    : 'Show SNOTEL / GHCN station observations';
  el.initBadge.textContent = formatInitBadge(S.bundle?.init_time_utc);
  updateCalibrationBadge();
}

/* -------------------------------------------------------------------------- */
/* Sidebar                                                                    */
/* -------------------------------------------------------------------------- */

function buildRowItem(resort) {
  const step = stepForResort(resort, S.timeIndex);
  let primary = '—';
  let primaryColor = '#94a3b8';
  let sub = '—';
  let sortVal = null;
  let p10 = null;
  let p50 = null;
  let p90 = null;
  let highRisk = false;

  if (S.mode === 'snowfall') {
    const totals = totalsFor(resort, S.band, S.windowKey);
    p10 = toNum(totals?.p10_in);
    p50 = toNum(totals?.p50_in);
    p90 = toNum(totals?.p90_in);
    const raw = toNum(totals?.[METRIC_KEYS[S.metric]]);
    if (raw !== null) {
      sortVal = raw;
      if (S.metric === 'prob6' || S.metric === 'prob12') {
        const pct = raw <= 1 ? raw * 100 : raw;
        primary = `${Math.round(pct)}%`;
        primaryColor = snowTextColor((pct / 100) * 24);
      } else {
        primary = fmtIn(raw);
        primaryColor = snowTextColor(raw);
      }
    }
    const elev = elevationFor(resort, S.band);
    sub = elev !== null ? fmtKft(elev) : BAND_LABELS[S.band];
  } else if (S.mode === 'snowline') {
    const bandStep = step?.[S.band] && typeof step[S.band] === 'object' ? step[S.band] : {};
    p10 = toNum(bandStep.p10_in ?? step?.p10_in);
    p50 = toNum(bandStep.p50_in ?? step?.p50_in);
    p90 = toNum(bandStep.p90_in ?? step?.p90_in);
    if (p50 !== null) {
      sortVal = p50;
      primary = fmtIn(p50);
      primaryColor = snowTextColor(p50);
    }
    sub = `SL ${fmtKft(step?.snow_level_ft)}`;
  } else {
    const slr = toNum(step?.slr);
    if (slr !== null) {
      sortVal = slr;
      primary = `${slr.toFixed(1)}:1`;
      primaryColor = slrTextColor(slr);
    }
    const gust = toNum(step?.wind_gust_mph);
    sub = gust !== null ? `gust ${Math.round(gust)} mph` : '—';
    highRisk = Boolean(
      step &&
        (String(step.rime_risk).toLowerCase() === 'high' ||
          String(step.wind_hold_risk).toLowerCase() === 'high')
    );
    const bandStep = step?.[S.band] && typeof step[S.band] === 'object' ? step[S.band] : {};
    p10 = toNum(bandStep.p10_in ?? step?.p10_in);
    p50 = toNum(bandStep.p50_in ?? step?.p50_in);
    p90 = toNum(bandStep.p90_in ?? step?.p90_in);
  }

  const smr = ['summit', 'mid', 'base'].map((level) => ({
    level,
    ptype: ptypeAt(step, level),
  }));

  return { resort, primary, primaryColor, sub, sortVal, p10, p50, p90, smr, highRisk };
}

function rowHtml(item, maxP90) {
  const r = item.resort;
  const slug = r.resort_slug || '';
  const selected = slug === S.selectedSlug;
  const region = regionClassOf(r);
  const regionShort = regionShortOf(r);
  const dots = item.smr
    .map(
      ({ ptype, level }) =>
        `<i class="is-${ptype}" title="${BAND_LABELS[level]}: ${ptype}">${BAND_LABELS[level][0]}</i>`
    )
    .join('');
  const smrTitle = item.smr
    .map(({ ptype, level }) => `${BAND_LABELS[level]}: ${ptype}`)
    .join(' · ');

  let barHtml = '<span class="range-bar is-empty" aria-hidden="true"></span>';
  if (item.p10 !== null && item.p50 !== null && item.p90 !== null) {
    const max = Math.max(maxP90, item.p90, 0.1);
    const left = clamp(item.p10 / max, 0, 1) * 100;
    const width = clamp((item.p90 - item.p10) / max, 0, 1) * 100;
    const med = clamp(item.p50 / max, 0, 1) * 100;
    const color = snowRampCss(item.p90);
    barHtml = `<span class="range-bar" title="P10 ${fmtIn(item.p10)} · P50 ${fmtIn(item.p50)} · P90 ${fmtIn(item.p90)}" aria-hidden="true">
      <span class="range-fill" style="left:${left.toFixed(1)}%;width:${Math.max(width, 1).toFixed(1)}%;--c:${color}"></span>
      <span class="range-med" style="left:${med.toFixed(1)}%"></span>
    </span>`;
  }

  const title = `${r.name || slug}: ${item.primary}${
    item.p50 !== null ? `, P10 ${fmtIn(item.p10)} – P90 ${fmtIn(item.p90)}` : ''
  }${item.highRisk ? ', high rime or wind-hold risk' : ''}`;

  return `<button type="button" class="resort-row${selected ? ' is-selected' : ''}" data-slug="${escapeHtml(slug)}" aria-pressed="${selected}" title="${escapeHtml(title)}">
    <span class="row-top">
      <span class="row-name">${escapeHtml(r.name || slug)}</span>
      <span class="row-value" style="--vcol:${item.primaryColor}">${escapeHtml(item.primary)}</span>
    </span>
    <span class="row-meta">
      <span class="region-chip region-${region}">${escapeHtml(regionShort)}</span>
      <span class="smr" title="${escapeHtml(smrTitle)}">${dots}</span>
      <span class="row-sub">${escapeHtml(item.sub)}${item.highRisk ? ' <span class="row-warn" title="High rime or wind-hold risk">!</span>' : ''}</span>
    </span>
    ${barHtml}
  </button>`;
}

function renderSidebarFoot(resorts) {
  const parts = [];
  const gen = formatGenerated(S.bundle?.generated_at_utc);
  if (gen) parts.push(`Generated ${gen}`);
  const age = maxFeedAge(resorts);
  if (age !== null) parts.push(`Feed age ≤ ${age.toFixed(1)}h`);
  const stale = countStaleFeeds(resorts);
  if (stale > 0) parts.push(`${stale} stale feed${stale === 1 ? '' : 's'}`);
  else if (resorts.length) parts.push('Feeds nominal');
  const degraded = S.bundle?.degraded_resorts?.length || 0;
  if (degraded > 0) parts.push(`${degraded} degraded`);
  el.sidebarFoot.innerHTML = parts.map((p) => `<span>${escapeHtml(p)}</span>`).join('');
}

function renderSidebar() {
  for (const btn of el.windowPills.querySelectorAll('[data-window]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.window === S.windowKey));
  }
  for (const btn of el.bandPills.querySelectorAll('[data-band]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.band === S.band));
  }
  for (const btn of el.metricPills.querySelectorAll('[data-metric]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.metric === S.metric));
  }

  const windowGroup = el.sidebarFilters.querySelector('[data-group="window"]');
  const metricGroup = el.sidebarFilters.querySelector('[data-group="metric"]');
  if (windowGroup) windowGroup.hidden = S.mode !== 'snowfall';
  if (metricGroup) metricGroup.hidden = S.mode !== 'snowfall';

  const resorts = filteredResorts();
  const items = resorts.map(buildRowItem).sort((a, b) => {
    const av = a.sortVal;
    const bv = b.sortVal;
    if (av === null && bv === null) {
      return String(a.resort.name || '').localeCompare(String(b.resort.name || ''));
    }
    if (av === null) return 1;
    if (bv === null) return -1;
    if (bv !== av) return bv - av;
    return String(a.resort.name || '').localeCompare(String(b.resort.name || ''));
  });

  const maxP90 = Math.max(0.1, ...items.map((it) => (it.p90 !== null ? it.p90 : 0)));

  el.sidebarCount.textContent = `${items.length} resort${items.length === 1 ? '' : 's'} · ${REGION_LABELS[S.region] || S.region}`;

  const lead = toNum(currentStep()?.lead_hours);
  if (S.mode === 'snowfall') {
    el.sidebarSortline.innerHTML = `Sorted by <strong>${escapeHtml(BAND_LABELS[S.band])} ${escapeHtml(METRIC_LABELS[S.metric])} · ${escapeHtml(S.windowKey)}</strong>`;
  } else if (S.mode === 'snowline') {
    el.sidebarSortline.innerHTML = `At <strong>${lead === null ? '—' : `+${Math.round(lead)}h`}</strong> · ranked by 6h snowfall (${escapeHtml(BAND_LABELS[S.band])} band)`;
  } else {
    el.sidebarSortline.innerHTML = `At <strong>${lead === null ? '—' : `+${Math.round(lead)}h`}</strong> · ranked by snow-to-liquid ratio`;
  }

  const scrollTop = el.resortList.scrollTop;
  if (!items.length) {
    el.resortList.innerHTML = `<div class="list-empty">
      <p class="list-empty-title">No resorts in this region</p>
      <p class="list-empty-sub">Try switching region or both regions.</p>
    </div>`;
  } else {
    el.resortList.innerHTML = items.map((it) => rowHtml(it, maxP90)).join('');
  }
  el.resortList.scrollTop = scrollTop;

  renderSidebarFoot(resorts);
}

/* -------------------------------------------------------------------------- */
/* Legend                                                                     */
/* -------------------------------------------------------------------------- */

function legendRow(color, label, key) {
  return `<div class="legend-row"><span class="legend-swatch" style="--c:${color}"></span><span>${escapeHtml(label)}</span>${
    key ? `<span class="legend-key">${escapeHtml(key)}</span>` : ''
  }</div>`;
}

function renderLegend() {
  const lead = toNum(currentStep()?.lead_hours);
  const scopeLead = lead === null ? '—' : `+${Math.round(lead)}h`;

  if (S.mode === 'snowfall') {
    const prob = S.metric === 'prob6' || S.metric === 'prob12';
    const ticks = prob
      ? ['0%', '25%', '50%', '75%', '100%']
      : ['0"', '2"', '6"', '12"', '24"+'];
    el.mapLegend.innerHTML = `
      <div class="legend-title">
        <span>Snowfall</span>
        <span class="legend-scope">${escapeHtml(S.windowKey)} · ${escapeHtml(METRIC_LABELS[S.metric])} · ${escapeHtml(BAND_LABELS[S.band])}</span>
      </div>
      <div class="legend-ramp${prob ? ' is-prob' : ''}"></div>
      <div class="legend-ticks">${ticks.map((t) => `<span>${escapeHtml(t)}</span>`).join('')}</div>
      <div class="legend-note">${
        prob
          ? `Probability of ${S.metric === 'prob12' ? '≥12"' : '≥6"'} snowfall over the selected window. `
          : 'Cumulative snowfall (inches). '
      }Resort pills show the active metric; field is inverse-distance blended.</div>`;
    return;
  }

  if (S.mode === 'snowline') {
    el.mapLegend.innerHTML = `
      <div class="legend-title">
        <span>Rain / Snow Line</span>
        <span class="legend-scope">${escapeHtml(scopeLead)}</span>
      </div>
      <div class="legend-rows">
        ${legendRow(PRECIP_COLORS.snow, 'Snow', 'above SL')}
        ${legendRow(PRECIP_COLORS.mix, 'Mix', '±350 ft')}
        ${legendRow(PRECIP_COLORS.rain, 'Rain', 'below SL')}
      </div>
      <div class="legend-note">Tiers show Summit / Mid / Base precip type. Snow level &amp; 6h totals at each resort. Pulsing dot = active snowfall &gt; 0.1".</div>`;
    return;
  }

  el.mapLegend.innerHTML = `
    <div class="legend-title">
      <span>SLR &amp; Wind</span>
      <span class="legend-scope">${escapeHtml(scopeLead)}</span>
    </div>
    <div class="legend-rows">
      ${legendRow('#c084fc', 'Blower', '≥15:1')}
      ${legendRow('#38bdf8', 'Ideal', '10–15:1')}
      ${legendRow('#f59e0b', 'Dense / wet', '<8:1')}
    </div>
    <div class="legend-note">Pills show SLR and wind gust. <span class="warn-dot" aria-hidden="true">!</span> marks high rime or wind-hold risk.</div>`;
}

/* -------------------------------------------------------------------------- */
/* Time scrubber & playback                                                   */
/* -------------------------------------------------------------------------- */

function renderTimeUI() {
  const tl = masterTimeline();
  const count = tl.length;
  const step = tl[S.timeIndex] || null;
  const lead = toNum(step?.lead_hours);

  el.leadBadge.textContent = lead === null ? '—' : `+${Math.round(lead)}h`;
  el.timeText.textContent = step ? formatStepReadout(step.valid_end_utc) : 'Timeline unavailable';
  el.timeSlider.disabled = count < 2;
  el.timeSlider.max = String(Math.max(0, count - 1));
  el.timeSlider.value = String(count ? S.timeIndex : 0);
  const progress = count > 1 ? (S.timeIndex / (count - 1)) * 100 : 0;
  el.timeSlider.style.setProperty('--progress', `${progress.toFixed(2)}%`);
  el.sliderStart.textContent = count ? `+${Math.round(toNum(tl[0].lead_hours) ?? 0)}h` : '—';
  el.sliderEnd.textContent = count ? `+${Math.round(toNum(tl[count - 1].lead_hours) ?? 0)}h` : '—';

  el.playBtn.disabled = count < 2;
  el.playBtn.classList.toggle('is-playing', S.playing);
  el.playBtn.setAttribute('aria-pressed', String(S.playing));
  el.playBtn.setAttribute('aria-label', S.playing ? 'Pause forecast animation' : 'Play forecast animation');

  for (const btn of el.quickJumps.querySelectorAll('[data-jump]')) {
    const target = Number(btn.dataset.jump);
    btn.disabled = count < 2;
    btn.classList.toggle('is-active', lead !== null && Math.abs(lead - target) < 1);
  }
}

function syncDrawerClock() {
  if (!S.selectedSlug) return;
  const resort = findResort(S.selectedSlug);
  if (!resort) return;
  const idx = resortStepIndex(resort);
  if (chartCtrls.cross) chartCtrls.cross.updateStep(idx);
  if (chartCtrls.plume) chartCtrls.plume.updateStep(idx);
}

function setTimeIndex(index, { pause = false } = {}) {
  const tl = masterTimeline();
  if (!tl.length) return;
  if (pause) pausePlay();
  const next = clamp(Math.round(Number(index) || 0), 0, tl.length - 1);
  S.timeIndex = next;
  renderTimeUI();
  renderSidebar();
  if (S.mode !== 'snowfall') updateMap();
  syncDrawerClock();
}

function pausePlay() {
  if (playTimer !== null) {
    clearInterval(playTimer);
    playTimer = null;
  }
  if (S.playing) {
    S.playing = false;
    renderTimeUI();
  }
}

function startPlay() {
  const tl = masterTimeline();
  if (tl.length < 2) return;
  clearInterval(playTimer);
  S.playing = true;
  renderTimeUI();
  playTimer = window.setInterval(() => {
    const len = masterTimeline().length;
    if (len < 2) {
      pausePlay();
      return;
    }
    setTimeIndex((S.timeIndex + 1) % len);
  }, 650);
}

function togglePlay() {
  if (S.playing) pausePlay();
  else startPlay();
}

function jumpToLead(targetLead) {
  if (!masterTimeline().length) return;
  pausePlay();
  setTimeIndex(findStepIndexByLead(targetLead));
}

/* -------------------------------------------------------------------------- */
/* Map sync                                                                   */
/* -------------------------------------------------------------------------- */

function updateMap() {
  if (!mapCtrl) return;
  mapCtrl.update({
    region: S.region,
    mode: S.mode,
    windowKey: S.windowKey,
    band: S.band,
    metric: S.metric,
    timeIndex: S.timeIndex,
    selectedSlug: S.selectedSlug,
    basemap: S.basemap,
    showStations: S.showStations,
  });
}

/* -------------------------------------------------------------------------- */
/* Drawer                                                                     */
/* -------------------------------------------------------------------------- */

function worstRisk(current, next) {
  const a = current == null ? null : String(current).toLowerCase();
  const b = next == null ? null : String(next).toLowerCase();
  if (!a && !b) return null;
  const ra = RISK_RANK[a] ?? 0;
  const rb = RISK_RANK[b] ?? 0;
  if (ra === 0 && !a) return b;
  if (rb === 0 && !b) return a;
  return rb > ra ? b : a;
}

function riskClass(risk) {
  const r = String(risk || '').toLowerCase();
  if (r === 'high' || r === 'extreme' || r === 'severe') return 'risk-high';
  if (r === 'moderate' || r === 'medium') return 'risk-moderate';
  if (r === 'low') return 'risk-low';
  return 'risk-unknown';
}

function risksOverWindow(resort) {
  const timeline = Array.isArray(resort?.timeline) ? resort.timeline : [];
  const maxLead = S.chartZoom === '15d' ? 360 : 72;
  const inside = timeline.filter((s) => {
    const lead = toNum(s?.lead_hours);
    return lead !== null && lead <= maxLead + 1e-6;
  });
  const steps = inside.length ? inside : timeline;
  let peakSlr = null;
  let peakGust = null;
  let rime = null;
  let hold = null;
  for (const step of steps) {
    const slr = toNum(step?.slr);
    if (slr !== null && (peakSlr === null || slr > peakSlr)) peakSlr = slr;
    const gust = toNum(step?.wind_gust_mph);
    if (gust !== null && (peakGust === null || gust > peakGust)) peakGust = gust;
    rime = worstRisk(rime, step?.rime_risk);
    hold = worstRisk(hold, step?.wind_hold_risk);
  }
  return { peakSlr, peakGust, rime, hold };
}

function renderDrawerHeader(resort) {
  const name = resort.name || resort.resort_slug || 'Resort';
  const region = regionClassOf(resort);
  const terrain = resort.terrain && typeof resort.terrain === 'object' ? resort.terrain : null;
  const meta = resort.metadata && typeof resort.metadata === 'object' ? resort.metadata : {};
  const cal = meta.calibration_applied && typeof meta.calibration_applied === 'object' ? meta.calibration_applied : {};

  const elevItems = ELEV_ORDER.map((band) => {
    const ft = elevationFor(resort, band);
    return `<div class="elev-item">
      <span class="elev-label">${BAND_LABELS[band]}</span>
      <span class="elev-value">${escapeHtml(fmtElev(ft))}</span>
    </div>`;
  }).join('');

  const terrainBits = [];
  if (terrain) {
    const slope = toNum(terrain.slope_deg);
    const aspect = toNum(terrain.aspect_deg);
    const shelter = toNum(terrain.shelter_index);
    if (slope !== null) terrainBits.push(`<span><span class="t-key">Slope</span><span class="mono">${slope.toFixed(0)}°</span></span>`);
    if (aspect !== null) {
      terrainBits.push(`<span><span class="t-key">Aspect</span><span class="mono">${Math.round(aspect)}° ${escapeHtml(compassLabel(aspect))}</span></span>`);
    }
    if (shelter !== null) terrainBits.push(`<span><span class="t-key">Shelter</span><span class="mono">${shelter.toFixed(2)}</span></span>`);
  }
  const terrainHtml = terrainBits.length
    ? terrainBits.join('')
    : '<span><span class="t-key">Terrain</span><span class="mono">—</span></span>';

  const pills = [];
  pills.push(
    cal.phase2_ml
      ? '<span class="cal-pill">Phase 2 · ML</span>'
      : '<span class="cal-pill is-off">Phase 2 ML off</span>'
  );
  pills.push(
    cal.phase3_emos
      ? '<span class="cal-pill">Phase 3 · EMOS</span>'
      : '<span class="cal-pill is-off">Phase 3 EMOS off</span>'
  );
  const degraded =
    Boolean(meta.degraded) ||
    (Array.isArray(S.bundle?.degraded_resorts) &&
      S.bundle.degraded_resorts.includes(resort.resort_slug));
  if (degraded) pills.push('<span class="cal-pill is-warn">Degraded</span>');
  const stale = Array.isArray(meta.stale_feeds) ? meta.stale_feeds.filter(Boolean) : [];
  if (stale.length) {
    pills.push(
      `<span class="cal-pill is-warn" title="${escapeHtml(stale.join(', '))}">${stale.length} stale feed${stale.length === 1 ? '' : 's'}</span>`
    );
  }
  if (!degraded && !stale.length) pills.push('<span class="cal-pill">Feeds nominal</span>');

  el.drawerHeader.innerHTML = `
    <div class="resort-title-row">
      <div>
        <h2 class="resort-title">${escapeHtml(name)}</h2>
        <div class="resort-subrow">
          <span class="region-chip region-${region}">${escapeHtml(regionShortOf(resort))}</span>
          <span class="resort-elev">${escapeHtml(REGION_SUBTITLE[region] || fmtRegionName(resort.region))}</span>
        </div>
      </div>
    </div>
    <div class="elev-grid">${elevItems}</div>
    <div class="terrain-line">${terrainHtml}</div>
    <div class="pill-row">${pills.join('')}</div>`;
}

function renderDrawerSummary(resort) {
  const cards = WINDOWS.map((win) => {
    const totals = totalsFor(resort, S.band, win) || {};
    const p10 = toNum(totals.p10_in);
    const p50 = toNum(totals.p50_in);
    const p90 = toNum(totals.p90_in);
    const p6 = toNum(totals.prob_6in);
    const p12 = toNum(totals.prob_12in);
    const active = win === S.windowKey;
    const p50Html =
      p50 === null
        ? '—'
        : `${p50.toFixed(1)}<span class="stat-unit">"</span>`;
    return `<button type="button" class="stat-card${active ? ' is-active' : ''}" data-win="${win}" aria-pressed="${active}" title="Set forecast window to ${escapeHtml(win)}">
      <span class="stat-win-row">
        <span class="stat-win">${escapeHtml(win)}</span>
        <span class="stat-tag">${active ? 'Active' : 'Total'}</span>
      </span>
      <span class="stat-p50">${p50Html}</span>
      <span class="stat-range">P10 ${escapeHtml(fmtIn(p10))} · P90 ${escapeHtml(fmtIn(p90))}</span>
      <span class="stat-chips">
        <span class="mini-chip">≥6" ${p6 === null ? '—' : `${Math.round(p6 <= 1 ? p6 * 100 : p6)}%`}</span>
        <span class="mini-chip is-violet">≥12" ${p12 === null ? '—' : `${Math.round(p12 <= 1 ? p12 * 100 : p12)}%`}</span>
      </span>
    </button>`;
  }).join('');

  el.drawerSummary.innerHTML = `<div class="card">
    <div class="section-head">
      <div>
        <div class="section-title">Snowfall totals</div>
        <div class="section-sub">${escapeHtml(BAND_LABELS[S.band])} band · probabilistic inches</div>
      </div>
      <div class="seg seg-xs" role="group" aria-label="Elevation band">
        ${BANDS.map(
          (band) =>
            `<button type="button" data-band="${band}" aria-pressed="${band === S.band}">${BAND_LABELS[band]}</button>`
        ).join('')}
      </div>
    </div>
    <div class="stat-grid">${cards}</div>
  </div>`;
}

function chartZoomToggle() {
  return `<div class="seg seg-xs" role="group" aria-label="Chart time range">
    <button type="button" data-chart-zoom="72h" aria-pressed="${S.chartZoom === '72h'}">72h</button>
    <button type="button" data-chart-zoom="15d" aria-pressed="${S.chartZoom === '15d'}">15d</button>
  </div>`;
}

function handleChartSelect(resortTimelineIndex) {
  const resort = S.selectedSlug ? findResort(S.selectedSlug) : null;
  const step = resort?.timeline?.[resortTimelineIndex];
  const lead = toNum(step?.lead_hours);
  if (lead === null) return;
  setTimeIndex(findStepIndexByLead(lead), { pause: true });
}

function renderDrawerCharts(resort) {
  const activeIdx = resortStepIndex(resort);
  const timeline = Array.isArray(resort.timeline) ? resort.timeline : [];

  el.drawerCross.innerHTML = `<div class="card chart-card">
    <div class="section-head">
      <div>
        <div class="section-title">Rain / snow line cross-section</div>
        <div class="section-sub">Snow level versus mountain elevation · next ${S.chartZoom === '15d' ? '15 days' : '72h'}</div>
      </div>
      ${chartZoomToggle()}
    </div>
    <div class="chart-mount" id="cross-chart-mount"></div>
  </div>`;
  const crossMount = el.drawerCross.querySelector('#cross-chart-mount');
  chartCtrls.cross = crossMount
    ? renderCrossSection(crossMount, {
        resort,
        timeline,
        band: S.band,
        zoom: S.chartZoom,
        activeStep: activeIdx,
        onSelectStep: handleChartSelect,
      })
    : null;

  el.drawerPlume.innerHTML = `<div class="card chart-card">
    <div class="section-head">
      <div>
        <div class="section-title">Snowfall probability plume</div>
        <div class="section-sub">Cumulative P10–P90 · ${escapeHtml(BAND_LABELS[S.band])} band · 6h increments</div>
      </div>
      ${chartZoomToggle()}
    </div>
    <div class="chart-mount" id="plume-chart-mount"></div>
  </div>`;
  const plumeMount = el.drawerPlume.querySelector('#plume-chart-mount');
  chartCtrls.plume = plumeMount
    ? renderPlume(plumeMount, {
        resort,
        timeline,
        band: S.band,
        zoom: S.chartZoom,
        activeStep: activeIdx,
        onSelectStep: handleChartSelect,
      })
    : null;
}

function slrNote(slr) {
  if (slr === null) return '—';
  if (slr >= 15) return 'blower';
  if (slr >= 10) return 'ideal';
  if (slr < 8) return 'dense / wet';
  return 'average';
}

function gustNote(gust) {
  if (gust === null) return '—';
  if (gust >= 50) return 'severe';
  if (gust >= 35) return 'strong';
  if (gust >= 20) return 'breezy';
  return 'light';
}

function renderDrawerConditions(resort) {
  const { peakSlr, peakGust, rime, hold } = risksOverWindow(resort);
  const scope = S.chartZoom === '15d' ? '15 days' : '72h';
  el.drawerConditions.innerHTML = `<div class="card">
    <div class="section-head">
      <div>
        <div class="section-title">Conditions</div>
        <div class="section-sub">Peak values over next ${scope}</div>
      </div>
    </div>
    <div class="cond-grid">
      <div class="cond">
        <span class="cond-label">Peak SLR</span>
        <span class="cond-value" style="color:${slrTextColor(peakSlr)}">${peakSlr === null ? '—' : `${peakSlr.toFixed(1)}:1`}</span>
        <span class="cond-note">${escapeHtml(slrNote(peakSlr))}</span>
      </div>
      <div class="cond">
        <span class="cond-label">Peak gust</span>
        <span class="cond-value">${peakGust === null ? '—' : `${Math.round(peakGust)} mph`}</span>
        <span class="cond-note">${escapeHtml(gustNote(peakGust))}</span>
      </div>
      <div class="cond">
        <span class="cond-label">Rime risk</span>
        <span class="risk ${riskClass(rime)}">${escapeHtml(rime || 'n/a')}</span>
        <span class="cond-note">riming potential</span>
      </div>
      <div class="cond">
        <span class="cond-label">Wind hold</span>
        <span class="risk ${riskClass(hold)}">${escapeHtml(hold || 'n/a')}</span>
        <span class="cond-note">lift wind risk</span>
      </div>
    </div>
  </div>`;
}

function formatMixWeight(value) {
  const n = toNum(value);
  if (n === null) return '—';
  if (Math.abs(n) <= 1) return `${Math.round(n * 100)}%`;
  return n.toFixed(2);
}

function renderDrawerMeta(resort) {
  const meta = resort.metadata && typeof resort.metadata === 'object' ? resort.metadata : {};
  const mix =
    meta.model_mix_weights && typeof meta.model_mix_weights === 'object'
      ? Object.entries(meta.model_mix_weights)
      : [];
  const ages =
    meta.feed_ages_hours && typeof meta.feed_ages_hours === 'object'
      ? Object.values(meta.feed_ages_hours).map(toNum).filter((n) => n !== null)
      : [];
  const stale = Array.isArray(meta.stale_feeds) ? meta.stale_feeds.filter(Boolean) : [];
  const nMembers = toNum(meta.n_members);
  const cal = meta.calibration_applied && typeof meta.calibration_applied === 'object' ? meta.calibration_applied : {};
  const degraded =
    Boolean(meta.degraded) ||
    (Array.isArray(S.bundle?.degraded_resorts) &&
      S.bundle.degraded_resorts.includes(resort.resort_slug));

  if (!mix.length && !ages.length && !stale.length && nMembers === null && !meta.calibration_applied) {
    el.drawerMeta.innerHTML = '';
    return;
  }

  const rows = [];
  if (mix.length) {
    const chips = mix
      .slice(0, 10)
      .map(
        ([key, value]) =>
          `<span class="mix-chip">${escapeHtml(String(key).replace(/_/g, ' '))} ${escapeHtml(formatMixWeight(value))}</span>`
      )
      .join('');
    rows.push(
      `<div class="meta-row"><span class="meta-key">Model mix</span><span class="meta-val"><span class="mix-chips">${chips}</span></span></div>`
    );
  }
  if (nMembers !== null) {
    rows.push(
      `<div class="meta-row"><span class="meta-key">Ensemble members</span><span class="meta-val">${Math.round(nMembers)}</span></div>`
    );
  }
  if (ages.length) {
    const minAge = Math.min(...ages);
    const maxAgeValue = Math.max(...ages);
    rows.push(
      `<div class="meta-row"><span class="meta-key">Feed ages</span><span class="meta-val">${minAge.toFixed(1)}–${maxAgeValue.toFixed(1)} h</span></div>`
    );
  }
  rows.push(
    `<div class="meta-row"><span class="meta-key">Stale feeds</span><span class="meta-val">${
      stale.length ? escapeHtml(stale.join(', ')) : 'None'
    }</span></div>`
  );
  const calBits = [];
  if (cal.phase2_ml) calBits.push('Phase 2 ML');
  if (cal.phase3_emos) calBits.push('Phase 3 EMOS');
  rows.push(
    `<div class="meta-row"><span class="meta-key">Calibration</span><span class="meta-val">${escapeHtml(calBits.length ? calBits.join(' + ') : 'Physics only')}</span></div>`
  );
  rows.push(
    `<div class="meta-row"><span class="meta-key">Feed status</span><span class="meta-val">${degraded ? 'Degraded' : 'Nominal'}</span></div>`
  );

  el.drawerMeta.innerHTML = `<div class="card">
    <div class="section-head">
      <div>
        <div class="section-title">Model &amp; feeds</div>
      </div>
    </div>
    <div class="meta-grid">${rows.join('')}</div>
  </div>`;
}

function renderDrawer({ keepScroll = false } = {}) {
  const resort = S.selectedSlug ? findResort(S.selectedSlug) : null;
  if (!resort) return;
  const scrollTop = keepScroll ? el.drawerScroll.scrollTop : 0;
  renderDrawerHeader(resort);
  renderDrawerSummary(resort);
  renderDrawerCharts(resort);
  renderDrawerConditions(resort);
  renderDrawerMeta(resort);
  el.drawerScroll.scrollTop = scrollTop;
}

function updateDrawerScrim() {
  el.drawerScrim.hidden = !(S.selectedSlug && window.innerWidth < 1100);
}

function openResort(slug) {
  const resort = findResort(slug);
  if (!resort) return;
  pausePlay();
  if (window.innerWidth <= 760 && !S.sidebarCollapsed) {
    setSidebarCollapsed(true);
  }
  S.selectedSlug = slug;
  el.drawer.classList.add('is-open');
  el.drawer.setAttribute('aria-hidden', 'false');
  el.workspace.classList.add('drawer-open');
  updateDrawerScrim();
  renderSidebar();
  updateMap();
  renderDrawer();
  if (mapCtrl) mapCtrl.flyToResort(resort);
}

function closeDrawer() {
  if (!S.selectedSlug && !el.drawer.classList.contains('is-open')) return;
  S.selectedSlug = null;
  el.drawer.classList.remove('is-open');
  el.drawer.setAttribute('aria-hidden', 'true');
  el.workspace.classList.remove('drawer-open');
  el.drawerScrim.hidden = true;
  chartCtrls = { cross: null, plume: null };
  for (const node of [el.drawerCross, el.drawerPlume]) {
    if (node) node.replaceChildren();
  }
  renderSidebar();
  updateMap();
}

/* -------------------------------------------------------------------------- */
/* Scorecard modal                                                            */
/* -------------------------------------------------------------------------- */

function bssClass(value) {
  const n = toNum(value);
  if (n === null) return 'is-neutral';
  if (n > 0) return 'is-good';
  if (n < 0) return 'is-bad';
  return 'is-neutral';
}

function decisionClass(decision) {
  const d = String(decision || '').toLowerCase();
  if (!d) return '';
  if (d.includes('adopt') || d.includes('accept') || d.includes('include') || d.includes('keep')) {
    return 'is-adopt';
  }
  if (d.includes('reject') || d.includes('drop') || d.includes('exclude') || d.includes('discard')) {
    return 'is-reject';
  }
  if (d.includes('watch') || d.includes('hold') || d.includes('defer') || d.includes('pending')) {
    return 'is-keep';
  }
  return '';
}

function renderScorecard() {
  const sc = S.bundle?.scorecard && typeof S.bundle.scorecard === 'object' ? S.bundle.scorecard : {};
  const rows = Array.isArray(sc.rows) ? sc.rows : [];
  const ablation = Array.isArray(S.bundle?.ablation) ? S.bundle.ablation : [];
  const gen = formatGenerated(sc.generated_at_utc || S.bundle?.generated_at_utc);
  const subParts = [];
  subParts.push(gen ? `Scorecard generated ${gen}` : 'Verification summary');
  const initLabel = formatInitBadge(S.bundle?.init_time_utc);
  if (initLabel !== 'Init —') subParts.push(initLabel);
  el.scorecardSub.textContent = subParts.join(' · ');

  const notesText = Array.isArray(sc.notes)
    ? sc.notes.filter(Boolean).join(' ')
    : typeof sc.notes === 'string'
      ? sc.notes
      : '';

  const scoreRows = rows
    .map((row) => {
      const r = row && typeof row === 'object' ? row : {};
      const nCount = toNum(r.n);
      return `<tr>
        <td class="cell-source">${escapeHtml(r.source ?? r.name ?? '—')}</td>
        <td class="td-left">${escapeHtml(fmtRegionName(r.region))}</td>
        <td class="num">${nCount === null ? '—' : Math.round(nCount).toLocaleString('en-US')}</td>
        <td class="num">${fmtNumCell(r.qpf_mae, 2)}</td>
        <td class="num">${fmtNumCell(r.qsf_mae, 2)}</td>
        <td class="num">${fmtNumCell(r.qsf_crps, 3)}</td>
        <td class="num">${fmtNumCell(r.qsf_bias, 2)}</td>
        <td class="num">${fmtNumCell(r.slr_mae, 2)}</td>
        <td class="num ${bssClass(r.bss_6in)}">${fmtNumCell(r.bss_6in, 3)}</td>
        <td class="num ${bssClass(r.bss_12in)}">${fmtNumCell(r.bss_12in, 3)}</td>
        <td class="td-left">${r.eval_mode ? `<span class="eval-chip">${escapeHtml(r.eval_mode)}</span>` : '—'}</td>
      </tr>`;
    })
    .join('');

  const ablationRows = ablation
    .map((row) => {
      const r = row && typeof row === 'object' ? row : {};
      const nCount = toNum(r.n);
      const delta = toNum(r.delta_crps_mm);
      const highlight =
        String(r.model || '').toLowerCase().includes('corrdiff') &&
        String(r.region || '').toLowerCase().includes('wasatch');
      const deltaClass = delta === null ? 'is-neutral' : delta < 0 ? 'is-good' : delta > 0 ? 'is-bad' : 'is-neutral';
      const deltaText =
        delta === null ? '—' : `${delta > 0 ? '+' : ''}${delta.toFixed(2)} mm`;
      return `<tr${highlight ? ' class="row-highlight"' : ''}>
        <td class="cell-source">${escapeHtml(r.model ?? '—')}</td>
        <td class="td-left">${escapeHtml(fmtRegionName(r.region))}</td>
        <td class="num">${nCount === null ? '—' : Math.round(nCount).toLocaleString('en-US')}</td>
        <td class="num">${fmtNumCell(r.fair_crps_mm, 2)}</td>
        <td class="num">${fmtNumCell(r.baseline_crps_mm, 2)}</td>
        <td class="num ${deltaClass} cell-strong">${escapeHtml(deltaText)}</td>
        <td class="num ${bssClass(r.bss_6in)}">${fmtNumCell(r.bss_6in, 3)}</td>
        <td class="td-left">${r.decision ? `<span class="decision ${decisionClass(r.decision)}">${escapeHtml(r.decision)}</span>` : '—'}</td>
      </tr>`;
    })
    .join('');

  const scoreSection = `<section class="score-section">
    <div class="score-head">
      <h3>Forecast verification scorecard</h3>
      <p>Lower MAE / CRPS is better · positive BSS indicates skill over climatology</p>
    </div>
    ${notesText ? `<div class="score-note">${escapeHtml(notesText)}</div>` : ''}
    ${
      rows.length
        ? `<div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Source</th>
                  <th class="th-left">Region</th>
                  <th>n</th>
                  <th>QPF MAE</th>
                  <th>QSF MAE</th>
                  <th>QSF CRPS</th>
                  <th>QSF bias</th>
                  <th>SLR MAE</th>
                  <th>BSS 6"</th>
                  <th>BSS 12"</th>
                  <th class="th-left">Eval mode</th>
                </tr>
              </thead>
              <tbody>${scoreRows}</tbody>
            </table>
          </div>`
        : '<div class="empty-state">No scorecard rows are available in this bundle.</div>'
    }
  </section>`;

  const ablationSection = `<section class="score-section">
    <div class="score-head">
      <h3>Model ablation</h3>
      <p>Fair CRPS in mm · Δ CRPS negative is better (highlighted: CorrDiff-ERA5-HRRR, Wasatch)</p>
    </div>
    ${
      ablation.length
        ? `<div class="table-scroll">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th class="th-left">Region</th>
                  <th>n</th>
                  <th>Fair CRPS (mm)</th>
                  <th>Baseline (mm)</th>
                  <th>Δ CRPS (mm)</th>
                  <th>BSS 6"</th>
                  <th class="th-left">Decision</th>
                </tr>
              </thead>
              <tbody>${ablationRows}</tbody>
            </table>
          </div>`
        : '<div class="empty-state">No ablation results are available in this bundle.</div>'
    }
  </section>`;

  el.scorecardBody.innerHTML = scoreSection + ablationSection;
}

function openScorecard() {
  pausePlay();
  renderScorecard();
  lastFocused = document.activeElement;
  el.scorecardModal.hidden = false;
  el.scorecardClose.focus();
}

function closeScorecard() {
  if (el.scorecardModal.hidden) return;
  el.scorecardModal.hidden = true;
  if (lastFocused && typeof lastFocused.focus === 'function') {
    lastFocused.focus();
  }
  lastFocused = null;
}

function trapModalFocus(event) {
  if (event.key !== 'Tab') return;
  const modal = el.scorecardModal.querySelector('.modal');
  if (!modal) return;
  const focusable = Array.from(
    modal.querySelectorAll(
      'button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])'
    )
  ).filter((node) => !node.disabled && node.getClientRects().length > 0);
  if (!focusable.length) {
    event.preventDefault();
    return;
  }
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (event.shiftKey && document.activeElement === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault();
    first.focus();
  } else if (!modal.contains(document.activeElement)) {
    event.preventDefault();
    first.focus();
  }
}

/* -------------------------------------------------------------------------- */
/* Sidebar collapse, toast, loading & errors                                  */
/* -------------------------------------------------------------------------- */

function setSidebarCollapsed(collapsed) {
  S.sidebarCollapsed = Boolean(collapsed);
  el.sidebar.classList.toggle('is-collapsed', S.sidebarCollapsed);
  el.sidebarToggle.setAttribute('aria-expanded', String(!S.sidebarCollapsed));
  el.sidebarToggle.setAttribute(
    'aria-label',
    S.sidebarCollapsed ? 'Expand resort sidebar' : 'Collapse resort sidebar'
  );
  el.sidebarToggle.title = S.sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar';
  window.setTimeout(() => {
    if (mapCtrl) mapCtrl.invalidateSize();
  }, 340);
}

function showToast(message) {
  if (!el.toast) return;
  el.toast.textContent = message;
  el.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => {
    el.toast.hidden = true;
    toastTimer = null;
  }, 3200);
}

function showLoading() {
  el.errorOverlay.classList.add('hidden');
  el.loadingOverlay.hidden = false;
}

function hideLoading() {
  el.loadingOverlay.hidden = true;
  el.errorOverlay.classList.add('hidden');
}

function showError(message) {
  el.loadingOverlay.hidden = true;
  el.errorOverlay.classList.remove('hidden');
  el.errorMessage.textContent = `Could not load /api/bundle. ${message}`;
}

/* -------------------------------------------------------------------------- */
/* State transitions                                                          */
/* -------------------------------------------------------------------------- */

function setRegion(region) {
  if (!REGION_LABELS[region] || S.region === region) return;
  S.region = region;
  if (S.selectedSlug) {
    const selected = findResort(S.selectedSlug);
    if (!selected || (region !== 'both' && selected.region !== region)) {
      closeDrawer();
    }
  }
  renderNav();
  renderSidebar();
  renderLegend();
  renderTimeUI();
  updateMap();
  if (S.selectedSlug) renderDrawer({ keepScroll: true });
  if (mapCtrl) mapCtrl.fitRegion(region, { animate: true });
}

function setMode(mode) {
  if (!['snowfall', 'snowline', 'slr'].includes(mode) || S.mode === mode) return;
  S.mode = mode;
  if (mode === 'snowfall') pausePlay();
  renderNav();
  renderSidebar();
  renderLegend();
  updateMap();
}

function setBasemap(key) {
  const next = key === 'topo' ? 'topo' : 'dark';
  if (S.basemap === next) return;
  S.basemap = next;
  renderNav();
  updateMap();
}

function toggleStations() {
  S.showStations = !S.showStations;
  renderNav();
  updateMap();
}

function setWindowKey(windowKey) {
  if (!WINDOWS.includes(windowKey) || S.windowKey === windowKey) return;
  S.windowKey = windowKey;
  renderSidebar();
  renderLegend();
  updateMap();
  if (S.selectedSlug) {
    const resort = findResort(S.selectedSlug);
    if (resort) {
      const scrollTop = el.drawerScroll.scrollTop;
      renderDrawerSummary(resort);
      el.drawerScroll.scrollTop = scrollTop;
    }
  }
}

function setBand(band) {
  if (!BANDS.includes(band) || S.band === band) return;
  S.band = band;
  renderSidebar();
  renderLegend();
  updateMap();
  if (S.selectedSlug) renderDrawer({ keepScroll: true });
}

function setMetric(metric) {
  if (!METRICS.includes(metric) || S.metric === metric) return;
  S.metric = metric;
  renderSidebar();
  renderLegend();
  updateMap();
}

function setChartZoom(zoom) {
  if (!['72h', '15d'].includes(zoom) || S.chartZoom === zoom) return;
  S.chartZoom = zoom;
  if (!S.selectedSlug) return;
  const resort = findResort(S.selectedSlug);
  if (!resort) return;
  const scrollTop = el.drawerScroll.scrollTop;
  renderDrawerCharts(resort);
  renderDrawerConditions(resort);
  el.drawerScroll.scrollTop = scrollTop;
}

/* -------------------------------------------------------------------------- */
/* Event wiring                                                               */
/* -------------------------------------------------------------------------- */

function handleKeydown(event) {
  if (!el.scorecardModal.hidden) {
    if (event.key === 'Escape') {
      event.preventDefault();
      closeScorecard();
      return;
    }
    trapModalFocus(event);
    return;
  }

  if (event.key === 'Escape' && S.selectedSlug) {
    event.preventDefault();
    closeDrawer();
    return;
  }

  const target = event.target;
  const tag = String(target?.tagName || '').toLowerCase();
  const typing = tag === 'input' || tag === 'textarea' || tag === 'select' || target?.isContentEditable;
  if (typing || event.metaKey || event.ctrlKey || event.altKey) return;

  if (event.key === 'p' || event.key === 'P') {
    event.preventDefault();
    togglePlay();
  } else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    if (!masterTimeline().length) return;
    event.preventDefault();
    const delta = event.key === 'ArrowRight' ? 1 : -1;
    setTimeIndex(S.timeIndex + delta, { pause: true });
  }
}

function handleResize() {
  updateDrawerScrim();
  clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => {
    if (mapCtrl) mapCtrl.invalidateSize();
  }, 160);
}

function bindEvents() {
  el.regionSwitch.addEventListener('click', (event) => {
    const btn = event.target.closest('button[data-region]');
    if (btn) setRegion(btn.dataset.region);
  });

  el.modeSwitch.addEventListener('click', (event) => {
    const btn = event.target.closest('button[data-mode]');
    if (btn) setMode(btn.dataset.mode);
  });

  el.basemapSwitch.addEventListener('click', (event) => {
    const btn = event.target.closest('button[data-basemap]');
    if (btn) setBasemap(btn.dataset.basemap);
  });

  el.stationsToggle.addEventListener('click', toggleStations);
  el.scorecardOpen.addEventListener('click', openScorecard);
  el.scorecardClose.addEventListener('click', closeScorecard);

  el.scorecardModal.addEventListener('click', (event) => {
    if (event.target === el.scorecardModal) closeScorecard();
  });

  el.sidebarToggle.addEventListener('click', () => {
    setSidebarCollapsed(!S.sidebarCollapsed);
  });
  el.sidebarCollapse.addEventListener('click', () => setSidebarCollapsed(true));

  el.sidebarFilters.addEventListener('click', (event) => {
    const winBtn = event.target.closest('[data-window]');
    if (winBtn) {
      setWindowKey(winBtn.dataset.window);
      return;
    }
    const bandBtn = event.target.closest('[data-band]');
    if (bandBtn) {
      setBand(bandBtn.dataset.band);
      return;
    }
    const metricBtn = event.target.closest('[data-metric]');
    if (metricBtn) setMetric(metricBtn.dataset.metric);
  });

  el.resortList.addEventListener('click', (event) => {
    const row = event.target.closest('.resort-row');
    if (row && row.dataset.slug) openResort(row.dataset.slug);
  });

  el.drawerClose.addEventListener('click', closeDrawer);
  el.drawerScrim.addEventListener('click', closeDrawer);

  el.drawerScroll.addEventListener('click', (event) => {
    const zoomBtn = event.target.closest('[data-chart-zoom]');
    if (zoomBtn) {
      setChartZoom(zoomBtn.dataset.chartZoom);
      return;
    }
    const bandBtn = event.target.closest('[data-band]');
    if (bandBtn) {
      setBand(bandBtn.dataset.band);
      return;
    }
    const winBtn = event.target.closest('[data-win]');
    if (winBtn) setWindowKey(winBtn.dataset.win);
  });

  el.playBtn.addEventListener('click', togglePlay);

  el.timeSlider.addEventListener('input', () => {
    setTimeIndex(Number(el.timeSlider.value), { pause: true });
  });

  el.quickJumps.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-jump]');
    if (btn) jumpToLead(Number(btn.dataset.jump));
  });

  el.retryBtn.addEventListener('click', () => {
    loadBundle();
  });

  document.addEventListener('keydown', handleKeydown);
  window.addEventListener('resize', handleResize);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) pausePlay();
  });
}

/* -------------------------------------------------------------------------- */
/* Boot                                                                       */
/* -------------------------------------------------------------------------- */

function initBundle(raw) {
  S.bundle = normalizeBundle(raw);

  const resorts = S.bundle.resorts;
  const hasWasatch = resorts.some((r) => r.region === 'wasatch');
  const hasGreen = resorts.some((r) => r.region === 'green_mountains');
  if (S.region === 'wasatch' && !hasWasatch) {
    S.region = hasGreen ? 'green_mountains' : 'both';
  } else if (S.region === 'green_mountains' && !hasGreen) {
    S.region = hasWasatch ? 'wasatch' : 'both';
  }

  if (S.selectedSlug && !findResort(S.selectedSlug)) {
    S.selectedSlug = null;
    el.drawer.classList.remove('is-open');
    el.drawer.setAttribute('aria-hidden', 'true');
    el.workspace.classList.remove('drawer-open');
    el.drawerScrim.hidden = true;
  }

  const tl = masterTimeline();
  S.timeIndex = tl.length ? findStepIndexByLead(24) : 0;

  if (window.innerWidth <= 760 && !S.sidebarCollapsed) {
    setSidebarCollapsed(true);
  }

  const mapOptions = {
    resorts: S.bundle.resorts,
    stations: S.bundle.stations,
  };

  if (!mapCtrl) {
    mapCtrl = createMapController({
      container: el.map,
      onResortSelect: (slug) => openResort(slug),
    });
    if (!mapCtrl) {
      if (el.mapUnavailable) el.mapUnavailable.classList.remove('hidden');
      showToast('Map library unavailable — charts remain available.');
    } else {
      mapCtrl.setData(mapOptions);
      updateMap();
      mapCtrl.fitRegion(S.region, { animate: false });
    }
  } else {
    mapCtrl.setData(mapOptions);
    updateMap();
    mapCtrl.fitRegion(S.region, { animate: true });
  }

  renderNav();
  renderSidebar();
  renderLegend();
  renderTimeUI();

  if (S.selectedSlug) renderDrawer({ keepScroll: true });
}

async function loadBundle() {
  pausePlay();
  showLoading();
  try {
    const response = await fetch('/api/bundle', {
      headers: { Accept: 'application/json' },
      cache: 'no-store',
    });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status} ${response.statusText || ''}`.trim());
    }
    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error('The response from /api/bundle was not valid JSON.');
    }
    if (!data || typeof data !== 'object' || Array.isArray(data)) {
      throw new Error('Unexpected bundle payload shape.');
    }
    initBundle(data);
    hideLoading();
  } catch (error) {
    const message = error && error.message ? error.message : 'Unknown network error.';
    showError(message);
  }
}

function boot() {
  bindEvents();
  loadBundle();
}

boot();

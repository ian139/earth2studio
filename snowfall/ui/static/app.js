/**
 * Snowfall Studio: application state, floating controls, resort card, scorecard.
 */

import {
  BANDS,
  cumulativeSeries,
  escapeHtml,
  fmtFt,
  fmtSnow,
  normalizePtype,
  regionTimeZone,
  renderCrossSection,
  renderPlume,
  snowLevelAt,
  stepIndexAt,
  toNum,
} from './charts.js';
import { normCdf } from './conus_layer.js';
import { COLORBARS, createConusMap, createMap, snowProfile } from './map.js';

const TITLES = {
  snowfall: 'Expected Snowfall',
  precip: 'Rain & Snow Line',
  snowlevel: 'Snow Level',
  slr: 'Snow-to-Liquid Ratio',
  prob6: 'Chance of 6"+',
};
const REGION_NAMES = {
  green_mountains: 'Green Mountains, Vermont',
  wasatch: 'Wasatch Range, Utah',
  pnw: 'Pacific Northwest',
  sierra: 'Sierra Nevada',
  wasatch_tetons: 'Wasatch & Tetons',
  colorado_rockies: 'Colorado Rockies',
  northern_rockies: 'Northern Rockies',
  northeast: 'Northeast',
};
const BAND_NAMES = { base: 'Base', mid: 'Mid', summit: 'Summit' };
const DEFAULT_LEAD = 72;
const PLAY_INTERVAL_MS = 450;

const el = Object.fromEntries(
  [
    'map', 'layer-title', 'valid-window', 'issued', 'snow-options',
    'percentile-switch', 'accum-switch', 'mode-switch', 'region-switch', 'conus-camera-switch',
    'target-switch', 'ski-tracker-link',
    'scorecard-open', 'stations-toggle', 'calibration', 'colorbar',
    'card', 'card-name', 'card-sub', 'card-close', 'card-bands', 'card-windows', 'card-facts',
    'cross-range', 'card-cross', 'plume-title', 'card-plume',
    'play', 'time-label', 'jump-switch', 'time-slider',
    'scorecard', 'scorecard-sub', 'scorecard-close', 'scorecard-body',
    'notice', 'notice-text', 'notice-retry',
  ].map((id) => [id.replace(/-(\w)/g, (_, c) => c.toUpperCase()), document.getElementById(id)])
);

const S = {
  bundle: null,
  conusMode: false,
  conusManifest: null,
  conusSummary: [],
  layerTarget: 'places',
  camera: 'usa',
  region: 'green_mountains',
  mode: 'snowfall',
  percentile: 'p50',
  accum: 'total',
  timeIndex: 0,
  selectedSlug: null,
  selectedPoint: null,
  band: 'summit',
  showStations: false,
};

let map = null;
let timeline = [];
let charts = [];
let playTimer = null;
let noticeTimer = null;
let frameRequest = null;
let colorbarMode = null;
let lastChartMaxLead = null;
/** Jump buttons with the timeline index each one selects. */
let jumps = [];
const syntheticTerrain = new Set();
const conusResortCache = new Map();

const lead = () => timeline[S.timeIndex]?.lead_hours ?? 0;
const regionResorts = () => S.bundle?.resorts.filter((r) => r.region === S.region) ?? [];
const selectedResort = () => {
  if (S.selectedPoint?.forecast) return S.selectedPoint.forecast;
  if (!S.selectedSlug) return null;
  if (S.conusMode) return conusResortCache.get(S.selectedSlug) ?? null;
  return S.bundle?.resorts.find((r) => r.resort_slug === S.selectedSlug) ?? null;
};

function fmtCoords(lat, lon) {
  const ns = lat >= 0 ? 'N' : 'S';
  const ew = lon >= 0 ? 'E' : 'W';
  return `${Math.abs(lat).toFixed(2)}°${ns}, ${Math.abs(lon).toFixed(2)}°${ew}`;
}
const activeInitTime = () => (S.conusMode ? S.conusManifest.init_time_utc : S.bundle.init_time_utc);
const activeGeneratedTime = () =>
  S.conusMode ? S.conusManifest.generated_at_utc ?? S.conusManifest.init_time_utc : S.bundle.generated_at_utc;
const isReady = () => Boolean(S.conusMode ? S.conusManifest : S.bundle);

/* -------------------------------------------------------------------------- */
/* Time formatting (always in the region's local time)                        */
/* -------------------------------------------------------------------------- */

const TIME_FORMATS = {
  hour: { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric' },
  issued: { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' },
  step: {
    weekday: 'short', month: 'short', day: 'numeric',
    hour: 'numeric', minute: '2-digit', timeZoneName: 'short',
  },
};
const formatters = new Map();

function timeParts(date, format) {
  const timeZone = regionTimeZone(S.region);
  const key = `${timeZone}|${format}`;
  let formatter = formatters.get(key);
  if (!formatter) {
    formatter = new Intl.DateTimeFormat('en-US', { timeZone, ...TIME_FORMATS[format] });
    formatters.set(key, formatter);
  }
  return Object.fromEntries(formatter.formatToParts(date).map((p) => [p.type, p.value]));
}

/** "Wed Dec 23 7 PM" */
function fmtHour(date) {
  const p = timeParts(date, 'hour');
  return `${p.weekday} ${p.month} ${p.day} ${p.hour} ${p.dayPeriod}`;
}

/** "Dec 23 6:11 PM" */
function fmtIssued(date) {
  const p = timeParts(date, 'issued');
  return `${p.month} ${p.day} ${p.hour}:${p.minute} ${p.dayPeriod}`;
}

/** "Fri Dec 25 · 1:00 AM EST" */
function fmtStep(date) {
  const p = timeParts(date, 'step');
  return `${p.weekday} ${p.month} ${p.day} · ${p.hour}:${p.minute} ${p.dayPeriod} ${p.timeZoneName}`;
}

const hoursAfter = (date, hours) => new Date(date.getTime() + hours * 3600e3);

/** The period the current map describes. */
function validWindow() {
  const init = new Date(activeInitTime());
  const end = new Date(timeline[S.timeIndex].valid_end_utc);
  if (S.mode === 'snowfall' && S.accum === 'total') return [init, end];
  if (S.mode === 'prob6') {
    const horizon = timeline[timeline.length - 1].lead_hours;
    return [init, hoursAfter(init, Math.min(horizon, nearestWindow(lead()).lead))];
  }
  return [hoursAfter(end, -6), end];
}

/* -------------------------------------------------------------------------- */
/* Floating controls                                                          */
/* -------------------------------------------------------------------------- */

function press(group, value) {
  for (const btn of group.querySelectorAll('button')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.value === String(value)));
  }
}

function renderControls() {
  el.layerTitle.textContent = TITLES[S.mode];
  document.title = `${TITLES[S.mode]} · Snowfall Studio`;
  el.snowOptions.hidden = S.mode !== 'snowfall';
  el.regionSwitch.hidden = S.conusMode;
  el.conusCameraSwitch.hidden = !S.conusMode;
  el.targetSwitch.hidden = !S.conusMode;
  el.skiTrackerLink.hidden = !S.conusMode;
  el.stationsToggle.hidden = S.conusMode;
  el.scorecardOpen.hidden = S.conusMode && !S.bundle;
  press(el.modeSwitch, S.mode);
  press(el.regionSwitch, S.region);
  press(el.conusCameraSwitch, S.camera);
  press(el.targetSwitch, S.layerTarget);
  press(el.percentileSwitch, S.percentile);
  press(el.accumSwitch, S.accum);
  el.stationsToggle.setAttribute('aria-pressed', String(S.showStations));
  if (colorbarMode !== S.mode) renderColorbar();
}

function renderColorbar() {
  colorbarMode = S.mode;
  const { title, blocks, top } = COLORBARS[S.mode];
  const onEdges = top !== undefined;
  el.colorbar.className = `surface colorbar${onEdges ? ' is-edges' : ''}`;
  el.colorbar.innerHTML = `<p>${title}</p>${
    onEdges && top ? `<span class="bar-top">${escapeHtml(top)}</span>` : ''
  }<ol>${blocks
    .map(
      (b) => `<li${b.gap ? ' class="has-gap"' : ''}><i style="background:${b.color}"></i><span>${escapeHtml(b.label)}</span></li>`
    )
    .join('')}</ol>`;
}

function renderCalibration() {
  const applied = S.bundle.resorts.map((r) => r.metadata?.calibration_applied ?? {});
  const names = [
    ['ML', applied.every((c) => c.phase2_ml)],
    ['EMOS', applied.every((c) => c.phase3_emos)],
  ].filter(([, on]) => on).map(([name]) => name);
  el.calibration.textContent = names.length ? names.join(' + ') : 'Uncalibrated';
  el.calibration.classList.toggle('is-off', names.length === 0);
  el.calibration.title = names.length
    ? 'Calibration applied to every resort forecast'
    : 'Some resort forecasts are uncalibrated';
}

/** Explains the map once the models stop supplying a snow level, else null. */
function missingSnowLevelNote() {
  if (snowLevelAt(timeline[S.timeIndex]) !== null) return null;
  if (S.mode === 'snowlevel') return 'no snow level forecast this far out';
  if (S.mode === 'precip') return 'from precipitation type; no snow level this far out';
  return null;
}

function renderTime() {
  if (!timeline.length) return;
  const [start, end] = validWindow();
  el.validWindow.textContent = `${fmtHour(start)} – ${fmtHour(end)}`;
  const notes = [`Issued ${fmtIssued(new Date(activeGeneratedTime()))}`];
  if (S.conusMode) {
    notes.push(
      S.layerTarget === 'places'
        ? 'Cities & mountain passes · Click anywhere'
        : `${S.conusSummary.length} US resorts · Click anywhere`
    );
  } else {
    const levelNote = missingSnowLevelNote();
    if (levelNote) notes.push(levelNote);
    if (syntheticTerrain.has(S.region)) notes.push('approximate terrain');
  }
  el.issued.textContent = ` · ${notes.join(' · ')}`;

  const label = `${fmtStep(new Date(timeline[S.timeIndex].valid_end_utc))} · +${lead()}h`;
  el.timeLabel.textContent = label;
  el.timeSlider.value = String(S.timeIndex);
  el.timeSlider.setAttribute('aria-valuetext', label);
  const denom = Math.max(1, timeline.length - 1);
  el.timeSlider.style.setProperty('--progress', `${(S.timeIndex / denom) * 100}%`);
  for (const { btn, index } of jumps) btn.setAttribute('aria-pressed', String(index === S.timeIndex));
}

/** Redraw everything that depends on state, at most once per frame. */
function render() {
  if (frameRequest !== null) return;
  frameRequest = requestAnimationFrame(() => {
    frameRequest = null;
    renderTime();
    if (S.conusMode) {
      map?.update({
        ...S,
        frame: S.timeIndex,
        lead: lead(),
        selectedPlaceId: S.selectedPoint?.place?.id ?? null,
      });
    } else {
      map?.update({ ...S, lead: lead() });
    }
    if ((S.selectedSlug || S.selectedPoint) && selectedResort()) renderCardValues();
  });
}

/* -------------------------------------------------------------------------- */
/* Time                                                                       */
/* -------------------------------------------------------------------------- */

function indexNearLead(target) {
  let best = 0;
  timeline.forEach((s, i) => {
    if (Math.abs(s.lead_hours - target) < Math.abs(timeline[best].lead_hours - target)) best = i;
  });
  return best;
}

function syncJumpButtons() {
  const maxLead = timeline[timeline.length - 1]?.lead_hours;
  const btns = Array.from(el.jumpSwitch.querySelectorAll('button'));
  if (btns.length && Number.isFinite(maxLead)) {
    const lastBtn = btns[btns.length - 1];
    lastBtn.dataset.value = String(maxLead);
    lastBtn.textContent = `${Math.max(1, Math.round(maxLead / 24))}d`;
  }
  jumps = btns.map((btn) => ({
    btn,
    index: indexNearLead(Number(btn.dataset.value)),
  }));
}

/** Use the region's longest timeline; some resorts end early. */
function selectTimeline(targetLead) {
  timeline = regionResorts().reduce((a, r) => (r.timeline.length > a.length ? r.timeline : a), []);
  S.timeIndex = indexNearLead(targetLead);
  el.timeSlider.max = String(timeline.length - 1);
  syncJumpButtons();
}

function setTime(index) {
  S.timeIndex = Math.min(timeline.length - 1, Math.max(0, index));
  render();
}

function setPlaying(on) {
  clearInterval(playTimer);
  playTimer = on
    ? setInterval(() => setTime((S.timeIndex + 1) % timeline.length), PLAY_INTERVAL_MS)
    : null;
  el.play.setAttribute('aria-pressed', String(on));
  el.play.setAttribute('aria-label', on ? 'Pause forecast' : 'Play forecast');
}

/* -------------------------------------------------------------------------- */
/* Resort card                                                                */
/* -------------------------------------------------------------------------- */

function renderPointWindows(sample) {
  const frames = sample?.frames ?? [];
  if (!frames.length) {
    el.cardWindows.innerHTML = '';
    return;
  }
  const maxLead = frames[frames.length - 1].lead_hours;
  const specs = [
    { label: '24h', target: 24 },
    { label: '72h', target: 72 },
    { label: '7d', target: 168 },
    { label: `${Math.max(1, Math.round(maxLead / 24))}d`, target: maxLead },
  ];
  const pickFrame = (target) => {
    let best = frames[0];
    for (const f of frames) {
      if (f.lead_hours <= target) best = f;
    }
    return best;
  };
  el.cardWindows.innerHTML = specs
    .map(({ label, target }) => {
      const f = pickFrame(target);
      return `<div>
        <span>${escapeHtml(label)}</span>
        <b>${escapeHtml(fmtSnow(f.cum_p50_in))}</b>
        <small>${escapeHtml(fmtSnow(f.cum_p10_in))}–${escapeHtml(fmtSnow(f.cum_p90_in))}</small>
      </div>`;
    })
    .join('');
}

function fmtSlr(slr) {
  const n = toNum(slr);
  return n !== null && n >= 2 ? `${Math.round(n)}:1` : '—';
}

function prob6Pct(p10, p50, p90) {
  const sigma = Math.max(0.25, ((toNum(p90) ?? 0) - (toNum(p10) ?? 0)) / 2.5631);
  return Math.round(100 * (1 - normCdf((6 - (toNum(p50) ?? 0)) / sigma)));
}

function renderCardValues() {
  const resort = selectedResort();
  if (!resort?.timeline?.length) return;
  const chartMaxLead = Math.max(24, lead());
  if (!el.card.hidden && chartMaxLead !== lastChartMaxLead) {
    renderCardCharts();
  }
  const i = stepIndexAt(resort, lead());
  const step = resort.timeline[i];
  const stepH =
    i > 0
      ? resort.timeline[i].lead_hours - resort.timeline[i - 1].lead_hours
      : (resort.timeline[0]?.lead_hours ?? 6);
  const span = S.accum === 'step' ? `in ${stepH} h` : `to +${lead()}h`;

  if (S.selectedPoint) {
    el.cardBands.hidden = true;
    el.cardWindows.hidden = false;
    renderPointWindows(S.selectedPoint.sample);
    const frame = S.selectedPoint.sample?.frames?.[i];
    const snowKey = `${S.accum === 'step' ? 'step' : 'cum'}_${S.percentile}_in`;
    const ptype = normalizePtype(step?.mid?.precip_type);
    const facts = step
      ? [
          ['Snowfall', `${S.percentile.toUpperCase()} ${span} · ${frame ? fmtSnow(frame[snowKey]) : '—'}`],
          ['Snow level', fmtFt(snowLevelAt(step))],
          ['SLR', fmtSlr(step.slr)],
          ['Gusts', `${Math.round(step.wind_gust_mph)} mph`],
          ['Type', ptype === 'unknown' ? 'dry' : ptype],
          ['Liquid', `${(toNum(S.accum === 'step' ? step.step_qpf_in : step.cum_qpf_in) ?? 0).toFixed(2)}"`],
          [`6"+ to +${lead()}h`, frame ? `${prob6Pct(frame.cum_p10_in, frame.cum_p50_in, frame.cum_p90_in)}%` : '—'],
        ]
      : [['Forecast ends', `+${resort.timeline[resort.timeline.length - 1].lead_hours}h`]];
    el.cardFacts.innerHTML = facts
      .map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`)
      .join('');
    for (const chart of charts) chart.updateStep(i);
    return;
  }

  el.cardBands.hidden = false;
  el.cardWindows.hidden = true;
  const snow = snowProfile(resort, { ...S, lead: lead() });

  el.cardBands.innerHTML = BANDS.map((band, b) => {
    const ptype = normalizePtype(step?.[band]?.precip_type);
    return `<button type="button" data-value="${band}" aria-pressed="${band === S.band}">
      <span>${BAND_NAMES[band]}</span>
      <b>${snow ? fmtSnow(snow[b]) : '—'}</b>
      <small>${fmtFt(resort[`${band}_ft`])}</small>
      <small class="ptype is-${ptype}">${step ? ptype : 'no data'}</small>
    </button>`;
  }).join('');

  const cum = i >= 0 ? cumulativeSeries(resort) : null;
  const p6 = cum
    ? prob6Pct(cum.p10[S.band][i], cum.p50[S.band][i], cum.p90[S.band][i])
    : null;
  const facts = step
    ? [
        ['Snowfall', `${S.percentile.toUpperCase()} ${span}`],
        ['Snow level', fmtFt(snowLevelAt(step))],
        ['SLR', fmtSlr(step.slr)],
        ['Gusts', `${Math.round(step.wind_gust_mph)} mph`],
        [`6"+ to +${lead()}h`, p6 === null ? '—' : `${p6}%`],
      ]
    : [['Forecast ends', `+${resort.timeline[resort.timeline.length - 1].lead_hours}h`]];
  el.cardFacts.innerHTML = facts
    .map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`)
    .join('');

  for (const chart of charts) chart.updateStep(i);
}

function renderCardCharts() {
  const resort = selectedResort();
  const chartMaxLead = Math.max(24, lead());
  lastChartMaxLead = chartMaxLead;
  if (el.crossRange) {
    el.crossRange.textContent =
      chartMaxLead > 72 ? `to +${Math.round(chartMaxLead / 24)}d` : `to +${chartMaxLead}h`;
  }
  el.plumeTitle.textContent = S.selectedPoint ? 'Snowfall plume' : `${BAND_NAMES[S.band]} snowfall`;
  for (const chart of charts) chart.destroy();
  const options = {
    resort,
    band: S.band,
    maxLead: chartMaxLead,
    activeStep: stepIndexAt(resort, lead()),
    onSelectStep: (index) => {
      setPlaying(false);
      setTime(indexNearLead(resort.timeline[index].lead_hours));
    },
  };
  charts = [renderCrossSection(el.cardCross, options), renderPlume(el.cardPlume, options)];
}

function showResortCard(resort, onRight, alreadyOpen) {
  const slug = resort.resort_slug ?? resort.slug;
  el.cardName.textContent = resort.name;
  const warnings = [];
  if (S.bundle?.degraded_resorts?.includes(slug)) warnings.push('degraded forecast');
  if (resort.metadata?.stale_feeds?.length) warnings.push('stale model feed');
  const loc = resort.state ? `${resort.state}` : REGION_NAMES[resort.region] ?? humanize(resort.region);
  el.cardSub.textContent = [loc, ...warnings].filter(Boolean).join(' · ');
  // Keep the card on the side of the map away from the resort.
  el.card.classList.toggle('is-left', onRight);
  el.card.hidden = false;
  if (!alreadyOpen) {
    renderCardCharts();
    render(); // Fills in the card values before the next paint.
  }
  el.card.scrollTop = 0;
  el.card.focus({ preventScroll: true });
}

function buildPointForecast(lat, lon, place, sample) {
  const elevFt = toNum(place?.elev_ft) ?? 0;
  const frames = sample.frames;
  const tl = frames.map((f) => {
    const bandData = {
      p10_in: f.step_p10_in,
      p50_in: f.step_p50_in,
      p90_in: f.step_p90_in,
      precip_type: f.ptype,
    };
    return {
      lead_hours: f.lead_hours,
      valid_time_utc: f.valid_time_utc,
      valid_end_utc: f.valid_time_utc,
      snow_level_ft: f.snow_level_ft,
      slr: f.slr,
      wind_gust_mph: f.gust_mph,
      step_qpf_in: f.step_qpf_in,
      cum_qpf_in: f.cum_qpf_in,
      base: bandData,
      mid: bandData,
      summit: bandData,
    };
  });
  const totals = {};
  for (const [winKey, target] of [['24h', 24], ['72h', 72], ['7d', 168], ['15d', 360]]) {
    let pick = frames[0];
    for (const f of frames) {
      if (f.lead_hours <= target) pick = f;
    }
    if (pick) {
      totals[winKey] = {
        p10_in: pick.cum_p10_in,
        p50_in: pick.cum_p50_in,
        p90_in: pick.cum_p90_in,
      };
    }
  }
  const elev = { elevation_ft: elevFt, totals };
  return {
    resort_slug: place?.id ?? `pin-${lat.toFixed(3)}-${lon.toFixed(3)}`,
    name: place ? place.name : fmtCoords(lat, lon),
    region: 'usa',
    state: place?.state ?? '',
    lat,
    lon,
    base_ft: elevFt,
    mid_ft: elevFt,
    summit_ft: elevFt,
    init_time_utc: S.conusManifest?.init_time_utc,
    timeline: tl,
    elevations: { base: elev, mid: elev, summit: elev },
  };
}

const TERRARIUM_TILE_ZOOM = 12;
const terrariumTileCache = new Map();

function loadTerrariumTile(tx, ty) {
  const key = `${TERRARIUM_TILE_ZOOM}/${tx}/${ty}`;
  if (terrariumTileCache.has(key)) return terrariumTileCache.get(key);
  const promise = new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = img.width;
        canvas.height = img.height;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0);
        resolve(ctx.getImageData(0, 0, img.width, img.height));
      } catch (err) {
        reject(err);
      }
    };
    img.onerror = reject;
    img.src = `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${key}.png`;
  });
  terrariumTileCache.set(key, promise);
  promise.catch(() => terrariumTileCache.delete(key));
  return promise;
}

async function fetchPointElevationFt(lat, lon) {
  const n = 2 ** TERRARIUM_TILE_ZOOM;
  const xFloat = ((lon + 180) / 360) * n;
  const latRad = (lat * Math.PI) / 180;
  const yFloat = ((1 - Math.log(Math.tan(latRad) + 1 / Math.cos(latRad)) / Math.PI) / 2) * n;
  const tx = Math.floor(xFloat);
  const ty = Math.floor(yFloat);
  if (ty < 0 || ty >= n) return null;
  const tile = await loadTerrariumTile(((tx % n) + n) % n, ty);
  const px = Math.min(tile.width - 1, Math.max(0, Math.floor((xFloat - tx) * tile.width)));
  const py = Math.min(tile.height - 1, Math.max(0, Math.floor((yFloat - ty) * tile.height)));
  const idx = (py * tile.width + px) * 4;
  const r = tile.data[idx];
  const g = tile.data[idx + 1];
  const b = tile.data[idx + 2];
  const meters = r * 256 + g + b / 256 - 32768;
  return Math.max(0, Math.round(meters * 3.28084));
}

function pointCardSubtitle(place, sample, lat, lon, elevFt) {
  const elevText = elevFt > 0 ? `${Math.round(elevFt).toLocaleString('en-US')} ft` : '';
  return place
    ? [place.state, elevText, place.kind === 'pass' ? 'Mountain pass' : '', fmtCoords(lat, lon)]
        .filter(Boolean)
        .join(' · ')
    : [elevText, `${sample.gridId === 'conus' ? 'CONUS 2.5km' : sample.gridId} grid`, 'Point forecast']
        .filter(Boolean)
        .join(' · ');
}

function openPoint({ lat, lon, place = null }) {
  const sample = map?.samplePoint?.(lat, lon);
  const onRight = Boolean(map?.pointScreenFraction) && map.pointScreenFraction(lat, lon) > 0.55;
  S.selectedSlug = null;
  if (place) map?.clearPin?.();
  if (!sample) {
    S.selectedPoint = { lat, lon, place, sample: null, forecast: null };
    el.cardName.textContent = place ? place.name : fmtCoords(lat, lon);
    el.cardSub.textContent = 'Forecast grid is still loading…';
    el.cardBands.hidden = true;
    el.cardWindows.hidden = true;
    el.cardFacts.innerHTML = '';
    el.cardCross.innerHTML = '';
    el.cardPlume.innerHTML = '';
    el.card.classList.toggle('is-left', onRight);
    el.card.hidden = false;
    return;
  }

  const knownElev = toNum(place?.elev_ft) ?? 0;
  const forecast = buildPointForecast(lat, lon, place, sample);
  S.selectedPoint = { lat, lon, place, sample, forecast };
  el.cardName.textContent = forecast.name;
  el.cardSub.textContent = pointCardSubtitle(place, sample, lat, lon, knownElev);
  el.card.classList.toggle('is-left', onRight);
  el.card.hidden = false;
  renderCardCharts();
  render();
  el.card.scrollTop = 0;
  el.card.focus({ preventScroll: true });

  if (knownElev <= 0) {
    fetchPointElevationFt(lat, lon)
      .then((elevFt) => {
        if (!elevFt || elevFt <= 0) return;
        if (S.selectedPoint?.lat !== lat || S.selectedPoint?.lon !== lon) return;
        const fc = S.selectedPoint.forecast;
        if (!fc) return;
        fc.base_ft = elevFt;
        fc.mid_ft = elevFt;
        fc.summit_ft = elevFt;
        for (const band of BANDS) {
          if (fc.elevations?.[band]) fc.elevations[band].elevation_ft = elevFt;
        }
        el.cardSub.textContent = pointCardSubtitle(place, sample, lat, lon, elevFt);
        renderCardCharts();
      })
      .catch(() => {});
  }
}

async function openResort(slug) {
  // Measure the map before touching the DOM so opening costs one layout.
  const onRight = Boolean(map) && map.screenFraction(slug) > 0.55;
  const alreadyOpen = S.selectedSlug === slug;
  S.selectedPoint = null;
  map?.clearPin?.();
  S.selectedSlug = slug;

  if (S.conusMode && !conusResortCache.has(slug)) {
    const summary = S.conusSummary.find((r) => (r.resort_slug ?? r.slug) === slug);
    el.cardName.textContent = summary?.name ?? slug;
    el.cardSub.textContent = 'Loading forecast…';
    el.cardBands.innerHTML = '';
    el.cardFacts.innerHTML = '';
    el.cardCross.innerHTML = '';
    el.cardPlume.innerHTML = '';
    el.card.classList.toggle('is-left', onRight);
    el.card.hidden = false;
    try {
      const response = await fetch(`/api/conus/resort/${encodeURIComponent(slug)}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const detail = await response.json();
      const normalized = normalizeConusDetail(detail, slug);
      conusResortCache.set(slug, normalized);
    } catch (error) {
      if (S.selectedSlug === slug) {
        el.cardSub.textContent = `Could not load detail (${error.message})`;
      }
      return;
    }
    if (S.selectedSlug !== slug) return; // User clicked another resort while loading.
  }

  const resort = selectedResort();
  if (!resort) return;
  showResortCard(resort, onRight, alreadyOpen && !S.conusMode);
}

function normalizeConusDetail(detail, slug) {
  if (detail.compact) {
    const out = expandBundle({
      compact: true,
      resorts: [detail],
      init_time_utc: detail.init_time_utc ?? S.conusManifest?.init_time_utc,
    }).resorts[0];
    out.resort_slug ??= out.slug ?? slug;
    return out;
  }
  if (Array.isArray(detail.timeline)) {
    detail.resort_slug ??= detail.slug ?? slug;
    return detail;
  }
  const meta = detail.resort ?? {};
  const rawSteps = Array.isArray(detail.steps) ? detail.steps : [];
  const windows = detail.windows ?? {};
  const timeline = rawSteps.map((s) => {
    const row = {
      lead_hours: s.lead_hours,
      valid_time_utc: s.valid_time_utc,
      snow_level_ft: toNum(s.snow_level_ft),
      slr: toNum(s.slr) ?? 0,
      wind_gust_mph: toNum(s.gust_mph) ?? 0,
      qpf_in: toNum(s.qpf_in) ?? 0,
    };
    for (const band of ['base', 'mid', 'summit']) {
      const b = s[band] ?? {};
      row[band] = {
        p10_in: toNum(b.p10_in ?? b.p10) ?? 0,
        p50_in: toNum(b.p50_in ?? b.p50) ?? 0,
        p90_in: toNum(b.p90_in ?? b.p90) ?? 0,
        precip_type: s.ptype ?? 'none',
      };
    }
    return row;
  });
  const elevations = {};
  for (const band of ['base', 'mid', 'summit']) {
    const totals = {};
    for (const winKey of ['24h', '72h', '7d', '15d']) {
      const w = windows[winKey]?.[band];
      if (w) {
        const p10 = toNum(w.p10_in ?? w.p10) ?? 0;
        const p50 = toNum(w.p50_in ?? w.p50) ?? 0;
        const p90 = toNum(w.p90_in ?? w.p90) ?? 0;
        const rawProb = toNum(w.prob_6in);
        const sigma = Math.max(0.25, (p90 - p10) / 2.5631);
        const prob6 = rawProb !== null ? rawProb : 1 - normCdf((6 - p50) / sigma);
        totals[winKey] = {
          p10_in: p10,
          p50_in: p50,
          p90_in: p90,
          snow_p10_in: p10,
          snow_p50_in: p50,
          snow_p90_in: p90,
          prob_6in: prob6,
        };
      }
    }
    elevations[band] = { elevation_ft: toNum(meta[`${band}_ft`]) ?? 0, totals };
  }
  return {
    resort_slug: meta.slug ?? slug,
    name: meta.name ?? slug,
    region: meta.region ?? 'usa',
    state: meta.state ?? '',
    lat: meta.lat,
    lon: meta.lon,
    base_ft: toNum(meta.base_ft) ?? 0,
    mid_ft: toNum(meta.mid_ft) ?? 0,
    summit_ft: toNum(meta.summit_ft) ?? 0,
    init_time_utc: detail.init_time_utc ?? S.conusManifest?.init_time_utc,
    timeline,
    elevations,
  };
}

function closeCard() {
  if (!S.selectedSlug && !S.selectedPoint) return;
  const hadFocus = el.card.contains(document.activeElement);
  const slug = S.selectedSlug;
  S.selectedSlug = null;
  S.selectedPoint = null;
  map?.clearPin?.();
  el.card.hidden = true;
  if (hadFocus && slug) map?.focusResort(slug);
  render();
}

/* -------------------------------------------------------------------------- */
/* Scorecard                                                                  */
/* -------------------------------------------------------------------------- */

const SOURCE_WORDS = {
  ml: 'ML', emos: 'EMOS', corrdiff: 'CorrDiff', oos: 'out-of-sample',
  phase1: 'Phase 1', phase2: 'Phase 2', phase3: 'Phase 3',
};

function humanize(key) {
  const words = String(key ?? '—').split(/[_\s]+/).map((w) => SOURCE_WORDS[w.toLowerCase()] ?? w);
  const text = words.join(' ');
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function regionLabel(region) {
  return { ALL: 'All', wasatch: 'Wasatch', green_mountains: 'Green Mtns' }[region] ?? humanize(region);
}

/** `columns` entries are [heading, row => text, options]. */
function table(columns, rows) {
  const cls = (options) => (options?.text ? ' class="is-text"' : '');
  return `<div class="table-scroll"><table>
    <thead><tr>${columns.map(([h, , o]) => `<th scope="col"${cls(o)}>${escapeHtml(h)}</th>`).join('')}</tr></thead>
    <tbody>${rows
      .map(
        (row) =>
          `<tr>${columns
            .map(([, get, o]) => {
              const value = get(row);
              const tone = o?.good && toNum(row[o.key]) !== null ? (o.good(row[o.key]) ? ' class="is-good"' : ' class="is-bad"') : cls(o);
              return `<td${tone}>${escapeHtml(value)}</td>`;
            })
            .join('')}</tr>`
      )
      .join('')}</tbody>
  </table></div>`;
}

const number = (key, digits) => (row) => {
  const n = toNum(row[key]);
  return n === null ? '—' : n.toFixed(digits).replace(/^-(0\.0+)$/, '$1');
};
const count = (row) => (toNum(row.n) === null ? '—' : row.n.toLocaleString('en-US'));
const skill = (key) => ({ key, good: (v) => v > 0 });

function renderScorecard() {
  const { scorecard, ablation } = S.bundle;
  const generated = scorecard.generated_at_utc ?? S.bundle.generated_at_utc;
  el.scorecardSub.textContent = `Forecasts checked against observed snowfall · ${fmtIssued(new Date(generated))}`;

  const scores = scorecard.rows.length
    ? table(
        [
          ['Source', (r) => humanize(r.source), { text: true }],
          ['Region', (r) => regionLabel(r.region), { text: true }],
          ['Samples', count],
          ['Snow MAE', number('qsf_mae', 1)],
          ['Snow CRPS', number('qsf_crps', 1)],
          ['Snow bias', number('qsf_bias', 1)],
          ['Liquid MAE', number('qpf_mae', 1)],
          ['SLR MAE', number('slr_mae', 1)],
          ['Skill 6"', number('bss_6in', 2), skill('bss_6in')],
          ['Skill 12"', number('bss_12in', 2), skill('bss_12in')],
          ['Evaluation', (r) => humanize(r.eval_mode), { text: true }],
        ],
        scorecard.rows
      )
    : '<p class="empty">No verification scores yet.</p>';

  const trials = ablation.length
    ? table(
        [
          ['Model', (r) => humanize(r.model), { text: true }],
          ['Region', (r) => regionLabel(r.region), { text: true }],
          ['Samples', count],
          ['CRPS', number('fair_crps_mm', 1)],
          ['Baseline', number('baseline_crps_mm', 1)],
          ['Change', number('delta_crps_mm', 1), { key: 'delta_crps_mm', good: (v) => v < 0 }],
          ['Skill 6"', number('bss_6in', 2), skill('bss_6in')],
          ['Decision', (r) => r.decision ?? '—', { text: true }],
        ],
        ablation
      )
    : '<p class="empty">No model trials recorded.</p>';

  el.scorecardBody.innerHTML = `
    <h3>Verification</h3>
    <p>Errors in mm; lower is better. Skill above 0 beats climatology.</p>
    ${scores}
    <h3>Model trials</h3>
    <p>Whether adding a model improves the blend. CRPS in mm; a negative change is better.</p>
    ${trials}`;
}

/* -------------------------------------------------------------------------- */
/* Notices, events, startup                                                   */
/* -------------------------------------------------------------------------- */

function notify(text, { retry = false, timeout = 0 } = {}) {
  clearTimeout(noticeTimer);
  el.noticeText.textContent = text;
  el.noticeRetry.hidden = !retry;
  el.notice.hidden = !text;
  if (timeout) noticeTimer = setTimeout(() => (el.notice.hidden = true), timeout);
}

function onSwitch(group, apply) {
  group.addEventListener('click', (event) => {
    const btn = event.target.closest('button[data-value]');
    if (btn && isReady()) apply(btn.dataset.value);
  });
}

function bindEvents() {
  for (const [group, key] of [
    [el.modeSwitch, 'mode'],
    [el.percentileSwitch, 'percentile'],
    [el.accumSwitch, 'accum'],
  ]) {
    onSwitch(group, (value) => {
      S[key] = value;
      renderControls();
      render();
    });
  }
  onSwitch(el.regionSwitch, (value) => {
    if (value === S.region) return;
    closeCard();
    const current = lead();
    S.region = value;
    selectTimeline(current);
    renderControls();
    render();
  });
  onSwitch(el.conusCameraSwitch, (value) => {
    S.camera = value;
    press(el.conusCameraSwitch, value);
    map?.flyToPreset?.(value, true);
  });
  onSwitch(el.targetSwitch, (value) => {
    if (value === S.layerTarget) return;
    closeCard();
    S.layerTarget = value;
    renderControls();
    render();
  });
  onSwitch(el.jumpSwitch, (value) => {
    setPlaying(false);
    setTime(indexNearLead(Number(value)));
  });
  onSwitch(el.cardBands, (value) => {
    S.band = value;
    renderCardCharts();
    renderCardValues();
    el.cardBands.querySelector(`[data-value="${value}"]`).focus();
  });

  el.stationsToggle.addEventListener('click', () => {
    if (!S.bundle) return;
    S.showStations = !S.showStations;
    renderControls();
    render();
  });
  el.timeSlider.addEventListener('input', () => {
    setPlaying(false);
    const idx = Number(el.timeSlider.value);
    if (S.conusMode) {
      S.timeIndex = Math.min(timeline.length - 1, Math.max(0, idx));
      // Fast path: update u_frame directly on the GPU without waiting on layout work.
      map?.setFrame?.(S.timeIndex);
      render();
    } else {
      setTime(idx);
    }
  });
  el.play.addEventListener('click', () => setPlaying(playTimer === null));
  el.cardClose.addEventListener('click', closeCard);

  el.scorecardOpen.addEventListener('click', () => {
    if (!S.bundle) return;
    setPlaying(false);
    renderScorecard();
    el.scorecard.showModal();
  });
  el.scorecardClose.addEventListener('click', () => el.scorecard.close());
  el.scorecard.addEventListener('click', (event) => {
    if (event.target === el.scorecard) el.scorecard.close();
  });

  el.noticeRetry.addEventListener('click', load);
  document.addEventListener('keydown', (event) => {
    if (!isReady() || el.scorecard.open || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === 'Escape') closeCard();
    else if (event.key.toLowerCase() === 'p') setPlaying(playTimer === null);
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) setPlaying(false);
  });
}

const PTYPES = ['snow', 'mix', 'rain']; // Any other code means unknown.
const RISKS = ['low', 'moderate', 'high'];

/** Inflate a `/api/bundle-fast` response into the shape of `/api/bundle`. */
function expandBundle(raw) {
  if (!raw.compact) return raw;
  const { compact, ...bundle } = raw;
  const validEnds = new Map(); // Resorts share the same few dozen timestamps.
  const validEnd = (ms) => {
    let iso = validEnds.get(ms);
    if (iso === undefined) {
      iso = `${new Date(ms).toISOString().slice(0, 19)}+00:00`;
      validEnds.set(ms, iso);
    }
    return iso;
  };
  const bandAt = (row, k) => ({
    p10_in: row[k],
    p50_in: row[k + 1],
    p90_in: row[k + 2],
    precip_type: PTYPES[row[k + 3]] ?? null,
  });
  bundle.resorts = raw.resorts.map(({ tl, ...resort }) => {
    const init = Date.parse(resort.init_time_utc ?? raw.init_time_utc);
    resort.timeline = tl.map((row) => ({
      valid_end_utc: validEnd(init + row[0] * 3600_000),
      lead_hours: row[0],
      snow_level_ft: row[1],
      slr: row[2],
      precip_type: PTYPES[row[3]] ?? null,
      rime_risk: RISKS[row[4]],
      wind_gust_mph: row[5],
      wind_hold_risk: RISKS[row[6]],
      base: bandAt(row, 7),
      mid: bandAt(row, 11),
      summit: bandAt(row, 15),
    }));
    return resort;
  });
  return bundle;
}

/** The request index.html already started, or a fresh one when retrying. */
async function fetchBundle() {
  const prefetched = window.__PREFETCH?.bundle;
  if (prefetched) {
    delete window.__PREFETCH.bundle;
    const raw = await prefetched;
    if (raw) return expandBundle(raw);
  }
  let response = await fetch('/api/bundle-fast');
  if (!response.ok) response = await fetch('/api/bundle');
  if (!response.ok) throw new Error(`the server answered ${response.status}`);
  return expandBundle(await response.json());
}

/** Fetch the other region's terrain while idle so switching to it is instant. */
function prefetchWasatch() {
  const start = () => {
    if (S.region === 'wasatch') return; // The map has already requested it.
    window.__PREFETCH ??= {};
    window.__PREFETCH.dem_wasatch = fetch('/api/dem/wasatch')
      .then((r) => (r.ok ? r.json() : null))
      .catch(() => null);
  };
  if (window.requestIdleCallback) requestIdleCallback(start, { timeout: 5000 });
  else setTimeout(start, 1500);
}

async function fetchConusManifest() {
  const prefetched = window.__PREFETCH?.conusManifest;
  if (prefetched !== undefined) {
    delete window.__PREFETCH.conusManifest;
    const raw = await prefetched;
    if (raw?.grids?.conus) return raw;
    return null;
  }
  try {
    const response = await fetch('/api/conus/manifest');
    if (!response.ok) return null;
    const raw = await response.json();
    return raw?.grids?.conus ? raw : null;
  } catch {
    return null;
  }
}

async function fetchConusSummary() {
  const response = await fetch('/api/conus/summary');
  if (!response.ok) return [];
  const data = await response.json();
  if (Array.isArray(data)) return data;
  return Array.isArray(data?.resorts) ? data.resorts : [];
}

function buildConusTimeline(manifest) {
  const leads = manifest.lead_hours ?? [];
  const validTimes = manifest.valid_times_utc ?? [];
  const initMs = Date.parse(manifest.init_time_utc);
  return leads.map((leadHours, i) => ({
    lead_hours: leadHours,
    valid_end_utc: validTimes[i] ?? new Date(initMs + leadHours * 3600_000).toISOString(),
  }));
}

async function loadConusMode(manifest) {
  S.conusMode = true;
  S.conusManifest = manifest;
  S.conusSummary = await fetchConusSummary().catch(() => []);
  timeline = buildConusTimeline(manifest);
  S.timeIndex = indexNearLead(DEFAULT_LEAD);
  el.timeSlider.max = String(Math.max(0, timeline.length - 1));
  el.timeSlider.disabled = timeline.length === 0;
  el.play.disabled = timeline.length === 0;
  syncJumpButtons();

  el.calibration.textContent = 'NBM 2.5km';
  el.calibration.classList.remove('is-off');
  el.calibration.title = 'Full-USA CONUS WebGL2 texture-array forecast';
  renderControls();

  map = createConusMap({
    container: el.map,
    manifest,
    resorts: S.conusSummary,
    layerTarget: S.layerTarget,
    onResortSelect: openResort,
    onPointClick: openPoint,
    onBackgroundClick: closeCard,
  });
  if (map) {
    notify('');
  } else {
    notify('The map library could not be loaded. Check your connection.');
  }
  render();
}

async function load() {
  notify('Loading forecast…');
  const manifest = await fetchConusManifest();
  if (manifest) {
    await loadConusMode(manifest);
    return;
  }

  // Fallback: existing 2-region pilot mode (/api/bundle-fast + /api/dem/<region>).
  let bundle;
  try {
    bundle = await fetchBundle();
  } catch (error) {
    notify(`The forecast could not be loaded: ${error.message}.`, { retry: true });
    return;
  }
  bundle.resorts = bundle.resorts.filter((r) => r.timeline.length > 0);
  if (!bundle.resorts.length) {
    notify('No resort forecasts have been generated yet.', { retry: true });
    return;
  }

  S.conusMode = false;
  S.bundle = bundle;
  if (!regionResorts().length) S.region = bundle.resorts[0].region;
  selectTimeline(DEFAULT_LEAD);
  el.timeSlider.disabled = false;
  el.play.disabled = false;
  renderControls();
  renderCalibration();

  map = createMap({
    container: el.map,
    resorts: bundle.resorts,
    stations: bundle.stations,
    onResortSelect: openResort,
    onBackgroundClick: closeCard,
    onTerrain: (region, source) => {
      if (source === 'synthetic') syntheticTerrain.add(region);
      renderTime();
    },
    onTerrainError: (error) =>
      notify(`Terrain could not be loaded (${error.message}), so only point forecasts are shown.`, { timeout: 6000 }),
  });
  if (map) {
    notify('');
  } else {
    notify('The map library could not be loaded. Check your connection.');
  }
  render();
  // Wait for the frame after the first render, so its paint is not delayed.
  if (map) requestAnimationFrame(() => requestAnimationFrame(prefetchWasatch));
}

bindEvents();
load();

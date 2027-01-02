/**
 * Snow Forecast: application state, header, layer menu, time bar and point card.
 */

import {
  TOTALS,
  escapeHtml,
  fmtFt,
  fmtSnow,
  fmtSnowRange,
  fmtSpeed,
  fmtWater,
  fmtWhen,
  frameAt,
  legendLabel,
  normalizePtype,
  renderRainSnowChart,
  renderSnowChart,
  sixInches,
  toNum,
} from './charts.js';
import { SCALES_LEGEND, prob6, warmUnpackWorker } from './conus_layer.js';
import { createMap } from './map.js';
import { US_PLACES } from './places.js';
import {
  getExperimentalOn,
  loadExperimentalManifest,
  loadExperimentalTotals,
  loadResortForecast,
  setExperimentalOn,
} from './resorts.js';
import { createSearch } from './search.js';
import { getUnits, setUnits } from './units.js';

const SITE = document.querySelector('meta[property="og:site_name"]').content;
const TITLES = {
  precip: () => 'Rain or snow',
  prob6: () => `Chance of ${sixInches()}+`,
  snowlevel: () => 'Snow level',
  slr: () => 'Snow ratio',
};
/** Layers drawn from the second data file. */
const PHASE_LAYERS = new Set(['precip', 'snowlevel', 'slr']);
/** Layers the experimental forecast has too. */
const SNOW_LAYERS = new Set(['snowfall', 'prob6']);
/** Safari rejects more than 100 history writes in half a minute. */
const URL_WRITE_MS = 500;
const SHARE_NOTE_MS = 2500;
const SNOW_TITLES = { p10: 'Low-end snowfall', p50: 'Expected snowfall', p90: 'High-end snowfall' };
const AMOUNT_NOTES = {
  p10: 'A cautious number: 3 in 4 chance of getting more.',
  p50: 'The best single estimate for the place and time.',
  p90: 'If the storms over-deliver: 1 in 4 chance of getting more.',
};
const DEFAULT_LEAD = 72;
const PLAY_INTERVAL_MS = 450;
const STALE_MS = 14 * 3600e3;

const el = Object.fromEntries(
  [
    'map', 'map-placeholder', 'header', 'header-actions', 'layer-title', 'valid-window', 'layer-button',
    'menu', 'layer-options', 'amount', 'amount-options', 'amount-note', 'unit-options', 'announce',
    'experimental-tag', 'menu-exp', 'menu-exp-switch', 'menu-exp-note', 'menu-ski-link',
    'card', 'card-name', 'card-sub', 'card-share', 'share-note', 'card-close', 'card-resort',
    'card-body', 'card-since', 'card-totals', 'card-snow',
    'card-exp', 'exp-switch', 'exp-block', 'exp-totals', 'exp-note',
    'card-details', 'card-facts', 'card-cross', 'card-cross-section',
    'timebar', 'scale', 'play', 'time-label', 'jumps', 'time-slider',
    'notice', 'notice-text', 'notice-retry',
  ].map((id) => [id.replace(/-(\w)/g, (_, c) => c.toUpperCase()), document.getElementById(id)])
);

const age = document.createElement('div');
age.className = 'maplibregl-ctrl data-age';

const S = {
  mode: 'snowfall',
  percentile: 'p50',
  timeIndex: 0,
  /**
   * `{ lat, lon, place, elevFt, frames, phaseReady, experimental }` for the open point card.
   * `experimental` is a resort's second-forecast totals: undefined until asked for, null without them.
   */
  selected: null,
};

/** The forecast the map and time bar are showing: the normal one, or the experimental one. */
let manifest = null;
let normalManifest = null;
/** The experimental forecast's manifest; null until checked, or when there is none to offer. */
let experimentalManifest = null;
let map = null;
let search = null;
let charts = [];
let playTimer = null;
let frameRequest = null;
let urlTimer = null;
let urlWritten = 0;
let shareTimer = null;
/** Resort slug from the address, kept there until the resort list arrives. */
let pendingResort = null;
/** Camera from the address, applied once MapLibre finishes loading. */
let pendingCamera = null;
/** The second data file: 'loading', 'error' (while it retries) or 'ready'. */
let phaseState = 'loading';

const leads = () => manifest.lead_hours;
const validDate = (index) => new Date(manifest.valid_times_utc[index]);

/** Index of the item whose `value` is closest to `target`. */
function nearest(items, target, value) {
  let best = 0;
  for (let i = 1; i < items.length; i++) {
    if (Math.abs(value(items[i]) - target) < Math.abs(value(items[best]) - target)) best = i;
  }
  return best;
}

const indexNearLead = (target) => nearest(leads(), target, (lead) => lead);
/** The time bar's step, and a card's frame, closest to a moment. A resort's frames may not share the bar's times. */
const stepNearTime = (time) => nearest(manifest.valid_times_utc, time, Date.parse);
const frameNearTime = (frames, time) => nearest(frames, time, (f) => Date.parse(f.valid_time_utc));

/* -------------------------------------------------------------------------- */
/* Header, menu, time bar                                                     */
/* -------------------------------------------------------------------------- */

function check(group, value) {
  for (const btn of group.querySelectorAll('button')) {
    const on = btn.dataset.value === value;
    btn.setAttribute('aria-checked', String(on));
    btn.tabIndex = on ? 0 : -1;
  }
}

function renderLayer() {
  el.layerTitle.textContent = TITLES[S.mode]?.() ?? SNOW_TITLES[S.percentile];
  const prob6 = el.layerOptions.querySelector('[data-value="prob6"]');
  prob6.querySelector('b').textContent = TITLES.prob6();
  prob6.querySelector('span').textContent =
    `Odds of at least ${getUnits() === 'metric' ? sixInches() : '6 inches'}`;
  check(el.layerOptions, S.mode);
  check(el.amountOptions, S.percentile);
  check(el.unitOptions, getUnits());
  renderMenuSwitch();
  el.amount.hidden = S.mode !== 'snowfall';
  el.amountNote.textContent = AMOUNT_NOTES[S.percentile];

  const blocks = SCALES_LEGEND[S.mode].map((b) => ({ ...b, label: b.label && legendLabel(S.mode, b.label) }));
  const unit = getUnits() === 'metric' ? 'centimeters' : 'inches';
  el.scale.setAttribute(
    'aria-label',
    `Map colors, ${TITLES[S.mode]?.() ?? `snowfall in ${unit}`}: ${blocks.filter((b) => b.label).map((b) => b.label).join(', ')}`
  );
  el.scale.innerHTML = blocks
    .map(
      (b) =>
        `<li${b.gap ? ' class="has-gap"' : ''}><i style="background:${b.color}"></i><span>${escapeHtml(b.label ?? '')}</span></li>`
    )
    .join('');
}

function renderMenuSwitch() {
  el.menuExp.hidden = !experimentalManifest;
  el.menuExpSwitch.setAttribute('aria-pressed', String(getExperimentalOn()));
  const covered = SNOW_LAYERS.has(S.mode);
  el.menuExpSwitch.disabled = !covered;
  el.menuExpNote.hidden = covered;
}

function renderTime() {
  const end = validDate(S.timeIndex);
  const accumulates = S.mode === 'snowfall' || S.mode === 'prob6';
  const when = fmtWhen(end);
  let status = `${accumulates ? 'Through' : 'Around'} ${when}`;
  if (PHASE_LAYERS.has(S.mode) && phaseState !== 'ready') {
    status = phaseState === 'error' ? 'Could not load, retrying…' : 'Loading this layer…';
    if (el.validWindow.textContent !== status) announce(status);
  }
  el.validWindow.textContent = status;

  const label = fmtWhen(end, 'long');
  el.timeLabel.textContent = label;
  el.timeSlider.value = String(S.timeIndex);
  el.timeSlider.setAttribute('aria-valuetext', label);
  el.timeSlider.style.setProperty('--progress', `${(S.timeIndex / Math.max(1, leads().length - 1)) * 100}%`);
  for (const btn of el.jumps.children) {
    btn.setAttribute('aria-pressed', String(indexNearLead(Number(btn.dataset.value)) === S.timeIndex));
  }
}

/** "Fri 4 AM", with "today" when it is. */
function runTime(init) {
  return `${fmtWhen(init, 'clock')}${init.toDateString() === new Date().toDateString() ? ' today' : ''}`;
}

function renderAge() {
  const init = new Date(manifest.init_time_utc);
  // The experimental forecast is daily, and not offered at all once it is old.
  const stale = manifest === normalManifest && Date.now() - init > STALE_MS;
  age.textContent = `Forecast from ${fmtWhen(init, 'clock')}${stale ? ' · may be out of date' : ''}`;
  age.classList.toggle('is-stale', stale);
}

/** Totals on the card add up from the start of its forecast, not from the moment of reading. */
function renderSince() {
  // A resort's main totals are always the normal forecast's.
  const source = S.selected.place?.kind === 'resort' ? normalManifest : manifest;
  el.cardSince.textContent = `Counted from ${runTime(new Date(source.init_time_utc))}.`;
}

/** Redraw everything that depends on state, at most once per frame. */
function render() {
  if (frameRequest !== null) return;
  frameRequest = requestAnimationFrame(() => {
    frameRequest = null;
    renderTime();
    map?.update({
      mode: S.mode,
      percentile: S.percentile,
      frame: S.timeIndex,
      selectedId: S.selected?.place?.id ?? null,
    });
    if (S.selected?.frames) {
      if (el.cardDetails.open) renderFacts();
      for (const { chart, frames } of charts) chart.updateStep(frameNearTime(frames, validDate(S.timeIndex)));
    }
    syncUrl();
  });
}

function announce(text) {
  el.announce.textContent = text;
}

/* -------------------------------------------------------------------------- */
/* Shareable address                                                          */
/* -------------------------------------------------------------------------- */

function pointQuery() {
  if (!S.selected) return pendingResort && `r=${encodeURIComponent(pendingResort)}`;
  const { lat, lon, place } = S.selected;
  if (place?.kind === 'resort') return `r=${encodeURIComponent(place.id)}`;
  if (place?.id) return `p=${encodeURIComponent(place.id)}`;
  return `at=${lat.toFixed(4)},${lon.toFixed(4)}`;
}

function writeUrl() {
  clearTimeout(urlTimer);
  urlTimer = null;
  const lead = leads()[S.timeIndex];
  const query = [
    pointQuery(),
    lead !== leads()[indexNearLead(DEFAULT_LEAD)] && `t=${lead}`,
    S.mode !== 'snowfall' && `layer=${S.mode}`,
    S.percentile !== 'p50' && `amount=${S.percentile}`,
  ]
    .filter(Boolean)
    .join('&');
  const search = query ? `?${query}` : '';
  if (search === location.search) return;
  urlWritten = Date.now();
  history.replaceState(history.state, '', location.pathname + search);
}

/** Write the address soon, without exceeding the browser's limit while the time plays or drags. */
function syncUrl() {
  urlTimer ??= setTimeout(writeUrl, Math.max(0, urlWritten + URL_WRITE_MS - Date.now()));
}

/** A view from the address, when all three numbers are present and in range. */
function parseCameraParams(params) {
  const raw = ['lat', 'lon', 'z'].map((key) => params.get(key));
  if (raw.some((value) => value === null || value.trim() === '')) return null;
  const [lat, lon, zoom] = raw.map(Number);
  if (![lat, lon, zoom].every(Number.isFinite)) return null;
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180 || zoom < 2 || zoom > 16) return null;
  return { lat, lon, zoom };
}

/** A link to the ski site's forecast, carrying over the units and, once there is a map, the view. */
function skiLink(path) {
  const params = new URLSearchParams({ units: getUnits() });
  const camera = map ? map.getCamera() : pendingCamera;
  if (camera) {
    params.set('lat', camera.lat.toFixed(4));
    params.set('lon', camera.lon.toFixed(4));
    params.set('z', camera.zoom.toFixed(2));
  }
  return `https://ski.immemorized.com${path}?${params}`;
}

function refreshResortLink() {
  if (S.selected?.place?.kind === 'resort') {
    el.cardResort.href = skiLink(`/resort/${encodeURIComponent(S.selected.place.id)}`);
  }
}

/** Apply the address the page was opened with; anything unknown is ignored. */
function restore() {
  const params = new URLSearchParams(location.search);
  const unitsParam = params.get('units');
  if (unitsParam === 'imperial' || unitsParam === 'metric') setUnits(unitsParam);
  pendingCamera = parseCameraParams(params);
  const hasCamera = Boolean(pendingCamera);
  const layer = params.get('layer');
  if (Object.hasOwn(TITLES, layer)) S.mode = layer;
  const amount = params.get('amount');
  if (Object.hasOwn(SNOW_TITLES, amount)) S.percentile = amount;
  const step = leads().indexOf(Number(params.get('t')));
  S.timeIndex = step >= 0 ? step : indexNearLead(DEFAULT_LEAD);

  const place = US_PLACES.find((p) => p.id === params.get('p'));
  const at = params.get('at')?.match(/^(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)$/);
  const slug = params.get('r');
  if (place) {
    openPlace(place, { move: !hasCamera, focus: false });
  } else if (slug) {
    pendingResort = slug;
    loadResortForecast(slug)
      .then(({ resort: r }) => {
        if (pendingResort !== slug) return;
        pendingResort = null;
        if (!r?.slug || !Number.isFinite(r.lat) || !Number.isFinite(r.lon)) {
          syncUrl();
          return;
        }
        openPlace(
          {
            id: r.slug,
            name: r.name,
            state: r.state,
            lat: r.lat,
            lon: r.lon,
            elev_ft: r.mid_ft ?? r.base_ft,
            score_region: r.score_region,
            kind: 'resort',
          },
          { move: !hasCamera, focus: false }
        );
      })
      .catch((error) => {
        console.warn('Resort forecast failed to load:', error);
        if (pendingResort === slug) pendingResort = null;
        syncUrl();
      });
  } else if (at && Math.abs(at[1]) <= 90 && Math.abs(at[2]) <= 180) {
    // An explicit camera zoom wins over the card's regional zoom.
    openPoint({ lat: Number(at[1]), lon: Number(at[2]) }, { move: !hasCamera, focus: false });
  }
}

function showShareNote(text) {
  clearTimeout(shareTimer);
  el.shareNote.textContent = text;
  el.shareNote.hidden = false;
  announce(text);
  shareTimer = setTimeout(hideShareNote, SHARE_NOTE_MS);
}

function hideShareNote() {
  clearTimeout(shareTimer);
  el.shareNote.hidden = true;
  announce('');
}

async function share() {
  writeUrl();
  if (navigator.share && matchMedia('(pointer: coarse)').matches) {
    try {
      await navigator.share({ title: document.title, url: location.href });
      return;
    } catch (error) {
      if (error.name === 'AbortError') return;
      console.warn('Sharing failed, copying the link instead:', error);
    }
  }
  try {
    await navigator.clipboard.writeText(location.href);
    showShareNote('Link copied');
  } catch (error) {
    console.warn('Copying the link failed:', error);
    showShareNote('Copy it from the address bar');
  }
}

function setTime(index) {
  S.timeIndex = Math.min(leads().length - 1, Math.max(0, index));
  render();
}

function setPlaying(on) {
  clearInterval(playTimer);
  playTimer = on ? setInterval(() => setTime((S.timeIndex + 1) % leads().length), PLAY_INTERVAL_MS) : null;
  el.play.setAttribute('aria-pressed', String(on));
  el.play.setAttribute('aria-label', on ? 'Pause forecast' : 'Play forecast');
}

const isNarrow = () => matchMedia('(max-width: 820px)').matches;

function openMenu() {
  checkExperimental();
  if (el.menuSkiLink) el.menuSkiLink.href = skiLink('/');
  search.close();
  if (isNarrow()) closeCard();
  const top = el.header.getBoundingClientRect().bottom + 8;
  el.menu.style.top = `${top}px`;
  el.menu.style.maxHeight = `calc(100dvh - ${top}px - 10px)`;
  el.menu.showModal();
  el.layerButton.setAttribute('aria-expanded', 'true');
  el.layerOptions.querySelector('[aria-checked="true"]').focus();
}

/* -------------------------------------------------------------------------- */
/* Point card                                                                 */
/* -------------------------------------------------------------------------- */

/** One column of a totals row: the expected amount over its low to high range, in inches. */
function totalColumn(label, low, expected, high) {
  const range = fmtSnow(high) === fmtSnow(0) ? '' : `<small>${fmtSnowRange(low, high)}</small>`;
  // "213 cm" is too wide for a column at full size, so the unit is set small.
  const total = fmtSnow(expected).replace(' cm', '<span> cm</span>');
  return `<div><dt>${label}</dt><dd><b>${total}</b>${range}</dd></div>`;
}

function renderTotals() {
  const { frames } = S.selected;
  el.cardTotals.innerHTML = TOTALS.map(({ lead, label }) => {
    const f = frameAt(frames, lead);
    return totalColumn(label, f.cum_p10_in, f.cum_p50_in, f.cum_p90_in);
  }).join('');
}

/** The switch in a resort's card and, when it is on, our own model's totals. Only some resorts have them. */
function renderExperimental() {
  const selected = S.selected;
  const { place, experimental } = selected;
  const on = getExperimentalOn();
  // Until the totals have been asked for, the manifest says which resorts have them.
  const offered =
    place?.kind === 'resort' &&
    experimentalManifest !== null &&
    (experimental === undefined ? experimentalManifest.resorts.includes(place.id) : experimental !== null);
  el.cardExp.hidden = !offered;
  if (!offered) return;
  el.expSwitch.setAttribute('aria-pressed', String(on));
  el.expBlock.hidden = !on || !experimental;
  if (!on) return;
  if (experimental === undefined) {
    loadExperimentalTotals(place.id).then((totals) => {
      selected.experimental = totals;
      if (S.selected === selected) renderExperimental();
    });
    return;
  }
  el.expTotals.innerHTML = TOTALS.map(({ lead, label }) => {
    const { p10, p50, p90 } = experimental[lead];
    return totalColumn(label, p10, p50, p90);
  }).join('');
  const init = fmtWhen(new Date(experimentalManifest.init_time_utc));
  el.expNote.textContent = `Our own model, still being tested. It tends to run low in big storms. Mid-mountain, counted from ${init}, updated once a day.`;
}

/** "7:1, heavy and wet": inches of snow from each inch of water, in plain words. */
function describeRatio(value) {
  const ratio = Math.round(toNum(value) ?? 0);
  if (ratio < 2) return '—';
  return `${ratio}:1, ${ratio <= 8 ? 'heavy and wet' : ratio < 15 ? 'about average' : 'light and dry'}`;
}

/** Facts for the time chosen on the time bar. */
function renderFacts() {
  const { frames, phaseReady, elevFt, lat, lon } = S.selected;
  const f = frames[frameNearTime(frames, validDate(S.timeIndex))];
  const ptype = normalizePtype(f.ptype);
  const gust = toNum(f.gust_mph);
  const when = fmtWhen(new Date(f.valid_time_utc));
  const later = (value) => (phaseReady ? value : phaseState === 'error' ? 'Retrying…' : 'Loading…');
  const phase = f.noPhase
    ? []
    : [
        ['Falling then', later(ptype === 'unknown' ? 'Nothing' : ptype[0].toUpperCase() + ptype.slice(1))],
        ['Snow level then', later(fmtFt(f.snow_level_ft))],
        ['Snow ratio then', later(describeRatio(f.slr))],
        ['Wind gusts then', later(gust === null ? '—' : fmtSpeed(gust))],
      ];
  const facts = [
    [`Chance of ${sixInches()}+ by ${when}`, `${Math.round(prob6(f.cum_p10_in, f.cum_p50_in, f.cum_p90_in))}%`],
    ...phase,
    ['Water by then', fmtWater(f.cum_qpf_in)],
    ['Elevation here', elevFt > 0 ? fmtFt(elevFt) : '—'],
    ['Location', `${Math.abs(lat).toFixed(2)}°${lat >= 0 ? 'N' : 'S'}, ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? 'E' : 'W'}`],
  ];
  el.cardFacts.innerHTML = facts
    .map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`)
    .join('');
}

function renderCharts() {
  for (const { chart } of charts) chart.destroy();
  const { frames, phaseReady, elevFt, place } = S.selected;
  const time = validDate(S.timeIndex);
  const draw = (render, container, shown) => ({
    frames: shown,
    chart: render(container, {
      frames: shown,
      elevFt,
      name: place?.name ?? 'this point',
      activeStep: frameNearTime(shown, time),
      onSelectStep: (index) => {
        setPlaying(false);
        setTime(stepNearTime(Date.parse(shown[index].valid_time_utc)));
      },
    }),
  });
  charts = [draw(renderSnowChart, el.cardSnow, frames)];
  const phased = frames.filter((f) => !f.noPhase);
  el.cardCrossSection.hidden = !phased.length;
  if (!phased.length) return;
  if (phaseReady) charts.push(draw(renderRainSnowChart, el.cardCross, phased));
  else renderCrossWaiting();
}

function renderCrossWaiting() {
  const text = phaseState === 'error' ? 'Could not load, retrying…' : 'Loading rain and snow data…';
  el.cardCross.innerHTML = `<p class="chart-empty">${text}</p>`;
}

function covered(lat, lon) {
  const [[south, west], [north, east]] = manifest.grids.conus.bounds;
  return lat >= south && lat <= north && lon >= west && lon <= east;
}

function renderSubtitle() {
  const { lat, lon, place, elevFt, frames } = S.selected;
  const height = elevFt > 0 && `${fmtFt(elevFt)}${place?.kind === 'resort' ? ' at mid-mountain' : ''}`;
  if (S.selected.problem) {
    el.cardSub.textContent = S.selected.problem;
  } else if (frames) {
    el.cardSub.textContent = [place?.state, height, place?.kind === 'pass' && 'Mountain pass']
      .filter(Boolean)
      .join(' · ');
  } else {
    el.cardSub.textContent = covered(lat, lon) ? 'Forecast is still loading…' : 'Outside the forecast area';
  }
}

/** Read the forecast for the open point; a no-op until a grid, or a resort's own forecast, has loaded. */
function fillCard() {
  if (S.selected.place?.kind !== 'resort') {
    const sample = map?.samplePoint(S.selected.lat, S.selected.lon) ?? null;
    S.selected.frames = sample?.frames ?? null;
    S.selected.phaseReady = sample?.phaseReady ?? false;
  }
  el.cardBody.hidden = !S.selected.frames;
  renderSubtitle();
  if (!S.selected.frames) return;
  renderSince();
  renderTotals();
  renderExperimental();
  renderFacts();
  renderCharts();
}

async function loadResort(selected) {
  let forecast = null;
  try {
    forecast = await loadResortForecast(selected.place.id);
  } catch (error) {
    console.warn('Resort forecast failed to load:', error);
  }
  if (S.selected !== selected) return;
  if (!forecast) {
    selected.problem = 'The forecast could not be loaded. Close this and try again.';
  } else if (forecast.initTime !== Date.parse(normalManifest.init_time_utc)) {
    // The page was opened before this run came out; its time bar no longer fits.
    selected.problem = 'A newer forecast is out. Reload the page to see it.';
  } else {
    selected.frames = forecast.frames;
    selected.phaseReady = true;
  }
  fillCard();
  render();
}

/** Open the card for a point; `move` brings the map to it, otherwise it only slides clear of the card. */
function openPoint({ lat, lon, place = null }, { move = false, focus = true } = {}) {
  const selected = {
    lat,
    lon,
    place,
    elevFt: toNum(place?.elev_ft) ?? 0,
    frames: null,
    phaseReady: false,
    experimental: undefined,
  };
  S.selected = selected;
  pendingResort = null;
  map?.setPin({ lat, lon });
  el.cardName.textContent = place?.name ?? 'Selected spot';
  document.title = `${place ? `${[place.name, place.state].filter(Boolean).join(', ')} snow forecast` : 'Selected spot'} | ${SITE}`; // Same form as share.py's titles.
  el.cardResort.hidden = place?.kind !== 'resort';
  if (place?.kind === 'resort') {
    el.cardResort.href = skiLink(`/resort/${encodeURIComponent(place.id)}`);
  }
  hideShareNote();
  el.cardDetails.open = false;
  el.card.hidden = false;
  document.body.classList.add('has-card');
  fillCard();
  el.card.scrollTop = 0;
  if (focus) el.card.focus({ preventScroll: true });
  if (map) {
    if (move) map.showPlace(place ?? { lat, lon });
    else map.reveal(lat, lon, el.card.getBoundingClientRect());
  }
  render();

  if (place?.kind === 'resort') {
    loadResort(selected);
    checkExperimental();
  }
  if (selected.elevFt <= 0) {
    elevationFt(lat, lon)
      .then((elevFt) => {
        if (!elevFt || S.selected !== selected) return;
        selected.elevFt = elevFt;
        renderSubtitle();
        if (!selected.frames) return;
        renderFacts();
        renderCharts();
      })
      .catch(() => {});
  }
}

/* -------------------------------------------------------------------------- */
/* Experimental forecast                                                      */
/* -------------------------------------------------------------------------- */

/** Show the normal forecast on the time bar and map, or the experimental one, keeping the nearest time. */
function showForecast(next, keepLead) {
  if (next === manifest) return;
  const time = validDate(S.timeIndex);
  const lead = leads()[S.timeIndex];
  manifest = next;
  S.timeIndex = keepLead ? indexNearLead(lead) : stepNearTime(time);
  el.timeSlider.max = String(leads().length - 1);
  el.experimentalTag.hidden = manifest === normalManifest;
  map?.show(manifest);
  renderAge();
  if (S.selected) fillCard();
  render();
}

const wantedForecast = () =>
  experimentalManifest && getExperimentalOn() && SNOW_LAYERS.has(S.mode) ? experimentalManifest : normalManifest;

/** Bring the map in line with the switch and the layer. */
async function syncForecast(keepLead = false) {
  if (!map) return;
  const wanted = wantedForecast();
  if (wanted !== normalManifest && !(await map.prepare(wanted))) {
    // Its grid will not load: carry on as though there were no experimental forecast.
    experimentalManifest = null;
    renderMenuSwitch();
    if (S.selected) renderExperimental();
  }
  // The switch or the layer may have changed while the grid was on its way.
  else if (wanted === wantedForecast()) showForecast(wanted, keepLead);
}

let experimentalCheck = null;

/** Find out, once, whether there is an experimental forecast to offer. */
function checkExperimental() {
  experimentalCheck ??= loadExperimentalManifest().then((found) => {
    if (!found) return;
    experimentalManifest = found;
    renderMenuSwitch();
    if (S.selected) renderExperimental();
    // Still opening the page: the address's time is a lead hour, so keep that.
    return syncForecast(true);
  });
}

function toggleExperimental() {
  setExperimentalOn(!getExperimentalOn());
  renderMenuSwitch();
  if (S.selected) renderExperimental();
  syncForecast();
}

const openPlace = (place, options) =>
  openPoint({ lat: place.lat, lon: place.lon, place }, { move: true, ...options });

function closeCard() {
  if (!S.selected) return;
  const hadFocus = el.card.contains(document.activeElement);
  const id = S.selected.place?.id;
  S.selected = null;
  document.title = SITE;
  hideShareNote();
  map?.setPin(null);
  el.card.hidden = true;
  document.body.classList.remove('has-card');
  if (hadFocus) map?.focusPlace(id);
  render();
}

const ELEVATION_ZOOM = 12;

/** Ground elevation from the Terrarium terrain tiles, for points that are not a known place. */
async function elevationFt(lat, lon) {
  const n = 2 ** ELEVATION_ZOOM;
  const x = ((lon + 180) / 360) * n;
  const rad = (lat * Math.PI) / 180;
  const y = ((1 - Math.log(Math.tan(rad) + 1 / Math.cos(rad)) / Math.PI) / 2) * n;
  const img = new Image();
  img.crossOrigin = 'anonymous';
  img.src = `/api/dem/${ELEVATION_ZOOM}/${((Math.floor(x) % n) + n) % n}/${Math.floor(y)}`;
  await img.decode();
  const ctx = new OffscreenCanvas(1, 1).getContext('2d');
  ctx.drawImage(img, -Math.floor((x % 1) * img.width), -Math.floor((y % 1) * img.height));
  const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
  return Math.max(0, Math.round((r * 256 + g + b / 256 - 32768) * 3.28084));
}

/* -------------------------------------------------------------------------- */
/* Events and startup                                                         */
/* -------------------------------------------------------------------------- */

function hidePlaceholder() {
  el.mapPlaceholder.classList.add('is-gone');
}

function fail(text) {
  hidePlaceholder();
  el.validWindow.textContent = 'Forecast unavailable';
  el.noticeText.textContent = text;
  el.notice.hidden = false;
}

/** Click and arrow-key behavior of a radio group in the layer menu. */
function radioGroup(group, apply) {
  group.addEventListener('click', (event) => {
    const btn = event.target.closest('button');
    if (btn) apply(btn.dataset.value, true);
  });
  group.addEventListener('keydown', (event) => {
    const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const buttons = [...group.querySelectorAll('button')];
    const next = buttons[(buttons.indexOf(event.target) + step + buttons.length) % buttons.length];
    apply(next.dataset.value, false);
    next.focus();
  });
}

function bindEvents() {
  el.layerButton.addEventListener('click', openMenu);
  el.menu.addEventListener('close', () => el.layerButton.setAttribute('aria-expanded', 'false'));
  // A click on the backdrop reports the dialog itself as its target.
  el.menu.addEventListener('click', (event) => {
    if (event.target !== el.menu) return;
    const box = el.menu.getBoundingClientRect();
    const inside =
      event.clientX >= box.left && event.clientX <= box.right && event.clientY >= box.top && event.clientY <= box.bottom;
    if (!inside) el.menu.close();
  });
  radioGroup(el.layerOptions, (value, clicked) => {
    S.mode = value;
    renderLayer();
    syncForecast();
    render();
    if (clicked) el.menu.close();
  });
  radioGroup(el.amountOptions, (value) => {
    S.percentile = value;
    renderLayer();
    render();
  });
  radioGroup(el.unitOptions, setUnits);
  window.addEventListener('unitschange', () => {
    renderLayer();
    refreshResortLink();
    if (S.selected) fillCard();
    render();
  });
  el.cardResort.addEventListener('pointerdown', refreshResortLink);
  el.cardResort.addEventListener('focus', refreshResortLink);

  el.jumps.addEventListener('click', (event) => {
    const btn = event.target.closest('button');
    if (!btn) return;
    setPlaying(false);
    setTime(indexNearLead(Number(btn.dataset.value)));
  });
  el.timeSlider.addEventListener('input', () => {
    setPlaying(false);
    setTime(Number(el.timeSlider.value));
  });
  el.play.addEventListener('click', () => setPlaying(playTimer === null));
  el.cardClose.addEventListener('click', closeCard);
  el.cardShare.addEventListener('click', share);
  el.cardDetails.addEventListener('toggle', () => {
    if (el.cardDetails.open && S.selected?.frames) renderFacts();
  });
  el.expSwitch.addEventListener('click', toggleExperimental);
  el.menuExpSwitch.addEventListener('click', toggleExperimental);

  // Capture: search and the menu are still open here when their own Escape is about to close them.
  document.addEventListener(
    'keydown',
    (event) => {
      if (el.menu.open || search.isOpen() || event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.target.closest?.('input:not([type="range"]), textarea, select, [contenteditable]')) return;
      if (event.key === 'Escape') closeCard();
      else if (event.key.toLowerCase() === 'p') setPlaying(playTimer === null);
    },
    true
  );
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) setPlaying(false);
    else renderAge();
  });
}

async function load() {
  el.noticeRetry.addEventListener('click', () => location.reload());
  // In the header before the map measures it; usable once there is a forecast to show.
  search = createSearch({
    onPick: openPlace,
    onOpen: () => {
      el.menu.close();
      if (isNarrow()) closeCard();
    },
  });
  search.button.disabled = true;
  el.headerActions.prepend(search.button);
  manifest = normalManifest = await window.__manifest;
  if (!manifest?.grids?.conus) {
    fail('The forecast could not be loaded.');
    return;
  }
  warmUnpackWorker();
  // Make controls usable right away while MapLibre and basemap style finish downloading.
  el.timebar.hidden = false;
  el.timeSlider.max = String(leads().length - 1);
  el.layerButton.disabled = false;
  search.button.disabled = false;
  bindEvents();
  renderAge();
  restore();
  renderLayer();
  render();
  const [, basemapStyle] = await Promise.all([
    !window.maplibregl && window.__maplibreReady ? window.__maplibreReady : Promise.resolve(),
    window.__basemapStylePromise || Promise.resolve(null),
  ]);
  await new Promise((r) => setTimeout(r, 0));
  map = createMap({
    container: el.map,
    manifest,
    style: basemapStyle || undefined,
    ageElement: age,
    header: el.header,
    timebar: el.timebar,
    card: el.card,
    onSelect: (point) => openPoint(point),
    onFirstPaint: hidePlaceholder,
    onPhaseState: (state) => {
      phaseState = state;
      // Not fillCard: asking for the point again would cut the retry delay short.
      if (S.selected?.frames && !S.selected.phaseReady) renderCrossWaiting();
      render();
    },
    onGridReady: () => {
      // Also when a finer regional grid lands, so the card agrees with the map.
      if (S.selected) fillCard();
      render();
    },
    onError: () => fail('The forecast could not be loaded.'),
  });
  if (!map) {
    el.timebar.hidden = true;
    el.layerButton.disabled = true;
    search.button.disabled = true;
    fail('The map could not be loaded. Check your connection.');
    return;
  }
  const initialCamera = pendingCamera;
  pendingCamera = null;
  if (initialCamera) map.setCamera(initialCamera);
  if (S.selected) {
    map.setPin({ lat: S.selected.lat, lon: S.selected.lon });
    if (!initialCamera) map.showPlace(S.selected.place ?? { lat: S.selected.lat, lon: S.selected.lon });
    refreshResortLink();
    fillCard();
  }
  render();
  if (getExperimentalOn()) {
    if (typeof requestIdleCallback === 'function') requestIdleCallback(checkExperimental, { timeout: 600 });
    else setTimeout(checkExperimental, 250);
  }
}

load();

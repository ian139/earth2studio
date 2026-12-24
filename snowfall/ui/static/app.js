/**
 * Snow Forecast: application state, header, layer menu, time bar and point card.
 */

import {
  TOTALS,
  escapeHtml,
  fmtFt,
  fmtSnow,
  fmtWhen,
  frameAt,
  normalizePtype,
  renderRainSnowChart,
  renderSnowChart,
  toNum,
} from './charts.js';
import { SCALES_LEGEND, normCdf } from './conus_layer.js';
import { createMap } from './map.js';

const TITLES = {
  precip: 'Rain or snow',
  prob6: 'Chance of 6″+',
  snowlevel: 'Snow level',
  slr: 'Snow ratio',
};
const SNOW_TITLES = { p10: 'Low-end snowfall', p50: 'Expected snowfall', p90: 'High-end snowfall' };
const AMOUNT_NOTES = {
  p10: 'A cautious number: 9 in 10 chance of getting more.',
  p50: 'The middle estimate: just as likely to get more or less.',
  p90: 'If the storms over-deliver: 1 in 10 chance of getting more.',
};
const DEFAULT_LEAD = 72;
const PLAY_INTERVAL_MS = 450;
const STALE_MS = 14 * 3600e3;

const el = Object.fromEntries(
  [
    'map', 'header', 'layer-title', 'valid-window', 'layer-button', 'menu', 'layer-options',
    'amount', 'amount-options', 'amount-note',
    'card', 'card-name', 'card-sub', 'card-close', 'card-body', 'card-totals', 'card-snow',
    'card-details', 'card-facts', 'card-cross',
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
  /** `{ lat, lon, place, elevFt, frames }` for the open point card. */
  selected: null,
};

let manifest = null;
let map = null;
let charts = [];
let playTimer = null;
let frameRequest = null;

const leads = () => manifest.lead_hours;
const validDate = (index) => new Date(manifest.valid_times_utc[index]);

function indexNearLead(target) {
  let best = 0;
  leads().forEach((lead, i) => {
    if (Math.abs(lead - target) < Math.abs(leads()[best] - target)) best = i;
  });
  return best;
}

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
  el.layerTitle.textContent = TITLES[S.mode] ?? SNOW_TITLES[S.percentile];
  check(el.layerOptions, S.mode);
  check(el.amountOptions, S.percentile);
  el.amount.hidden = S.mode !== 'snowfall';
  el.amountNote.textContent = AMOUNT_NOTES[S.percentile];

  const blocks = SCALES_LEGEND[S.mode];
  el.scale.setAttribute(
    'aria-label',
    `Map colors, ${TITLES[S.mode] ?? 'snowfall in inches'}: ${blocks.filter((b) => b.label).map((b) => b.label).join(', ')}`
  );
  el.scale.innerHTML = blocks
    .map(
      (b) =>
        `<li${b.gap ? ' class="has-gap"' : ''}><i style="background:${b.color}"></i><span>${escapeHtml(b.label ?? '')}</span></li>`
    )
    .join('');
}

function renderTime() {
  const end = validDate(S.timeIndex);
  const accumulates = S.mode === 'snowfall' || S.mode === 'prob6';
  const when = fmtWhen(end);
  el.validWindow.textContent = accumulates
    ? `${end > Date.now() ? 'Now to' : 'Through'} ${when}`
    : `Around ${when}`;

  const label = fmtWhen(end, 'long');
  el.timeLabel.textContent = label;
  el.timeSlider.value = String(S.timeIndex);
  el.timeSlider.setAttribute('aria-valuetext', label);
  el.timeSlider.style.setProperty('--progress', `${(S.timeIndex / Math.max(1, leads().length - 1)) * 100}%`);
  for (const btn of el.jumps.children) {
    btn.setAttribute('aria-pressed', String(indexNearLead(Number(btn.dataset.value)) === S.timeIndex));
  }
}

function renderAge() {
  const init = new Date(manifest.init_time_utc);
  const stale = Date.now() - init > STALE_MS;
  age.textContent = `Forecast from ${fmtWhen(init, 'clock')}${stale ? ' · may be out of date' : ''}`;
  age.classList.toggle('is-stale', stale);
}

/** Redraw everything that depends on state, at most once per frame. */
function render() {
  if (frameRequest !== null) return;
  frameRequest = requestAnimationFrame(() => {
    frameRequest = null;
    renderTime();
    map.update({
      mode: S.mode,
      percentile: S.percentile,
      frame: S.timeIndex,
      selectedId: S.selected?.place?.id ?? null,
    });
    if (S.selected?.frames) {
      renderFacts();
      for (const chart of charts) chart.updateStep(S.timeIndex);
    }
  });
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

function openMenu() {
  if (matchMedia('(max-width: 820px)').matches) closeCard();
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

function prob6Pct(p10, p50, p90) {
  const sigma = Math.max(0.25, (p90 - p10) / 2.5631);
  return Math.round(100 * (1 - normCdf((6 - p50) / sigma)));
}

function renderTotals() {
  const { frames } = S.selected;
  el.cardTotals.innerHTML = TOTALS.map(({ lead, label }) => {
    const f = frameAt(frames, lead);
    const low = fmtSnow(f.cum_p10_in);
    const high = fmtSnow(f.cum_p90_in);
    const range = low === '0″' && high === '0″' ? '' : `<small>${low}–${high}</small>`;
    return `<div><dt>${label}</dt><dd><b>${fmtSnow(f.cum_p50_in)}</b>${range}</dd></div>`;
  }).join('');
}

/** Facts for the time chosen on the time bar. */
function renderFacts() {
  const { frames, elevFt, lat, lon } = S.selected;
  const f = frames[S.timeIndex];
  const ptype = normalizePtype(f.ptype);
  const slr = toNum(f.slr);
  const when = fmtWhen(validDate(S.timeIndex));
  const facts = [
    [`Chance of 6″+ by ${when}`, `${prob6Pct(f.cum_p10_in, f.cum_p50_in, f.cum_p90_in)}%`],
    ['Falling then', ptype === 'unknown' ? 'Nothing' : ptype[0].toUpperCase() + ptype.slice(1)],
    ['Snow level then', fmtFt(f.snow_level_ft)],
    ['Snow ratio then', slr !== null && slr >= 2 ? `${Math.round(slr)}:1` : '—'],
    ['Wind gusts then', `${Math.round(f.gust_mph)} mph`],
    ['Water by then', `${f.cum_qpf_in.toFixed(2)}″`],
    ['Elevation here', elevFt > 0 ? fmtFt(elevFt) : '—'],
    ['Location', `${Math.abs(lat).toFixed(2)}°${lat >= 0 ? 'N' : 'S'}, ${Math.abs(lon).toFixed(2)}°${lon >= 0 ? 'E' : 'W'}`],
  ];
  el.cardFacts.innerHTML = facts
    .map(([k, v]) => `<div><dt>${escapeHtml(k)}</dt><dd>${escapeHtml(v)}</dd></div>`)
    .join('');
}

function renderCharts() {
  for (const chart of charts) chart.destroy();
  const { frames, elevFt, place } = S.selected;
  const options = {
    frames,
    elevFt,
    name: place?.name ?? 'this point',
    activeStep: S.timeIndex,
    onSelectStep: (index) => {
      setPlaying(false);
      setTime(index);
    },
  };
  charts = [renderSnowChart(el.cardSnow, options), renderRainSnowChart(el.cardCross, options)];
}

function renderSubtitle() {
  const { place, elevFt, frames } = S.selected;
  el.cardSub.textContent = frames
    ? [place?.state, elevFt > 0 && fmtFt(elevFt), place?.kind === 'pass' && 'Mountain pass'].filter(Boolean).join(' · ')
    : 'Forecast is still loading…';
}

/** Read the forecast for the open point; a no-op until a grid has loaded. */
function fillCard() {
  const sample = map.samplePoint(S.selected.lat, S.selected.lon);
  S.selected.frames = sample?.frames ?? null;
  el.cardBody.hidden = !S.selected.frames;
  renderSubtitle();
  if (!S.selected.frames) return;
  renderTotals();
  renderFacts();
  renderCharts();
}

function openPoint({ lat, lon, place = null }) {
  const selected = { lat, lon, place, elevFt: toNum(place?.elev_ft) ?? 0, frames: null };
  S.selected = selected;
  map.setPin(place ? null : { lat, lon });
  el.cardName.textContent = place?.name ?? 'Selected spot';
  el.cardDetails.open = false;
  el.card.hidden = false;
  document.body.classList.add('has-card');
  fillCard();
  el.card.scrollTop = 0;
  el.card.focus({ preventScroll: true });
  map.reveal(lat, lon, el.card.getBoundingClientRect());
  render();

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

function closeCard() {
  if (!S.selected) return;
  const hadFocus = el.card.contains(document.activeElement);
  const id = S.selected.place?.id;
  S.selected = null;
  map.setPin(null);
  el.card.hidden = true;
  document.body.classList.remove('has-card');
  if (hadFocus) map.focusPlace(id);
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
  img.src = `https://s3.amazonaws.com/elevation-tiles-prod/terrarium/${ELEVATION_ZOOM}/${((Math.floor(x) % n) + n) % n}/${Math.floor(y)}.png`;
  await img.decode();
  const ctx = new OffscreenCanvas(1, 1).getContext('2d');
  ctx.drawImage(img, -Math.floor((x % 1) * img.width), -Math.floor((y % 1) * img.height));
  const [r, g, b] = ctx.getImageData(0, 0, 1, 1).data;
  return Math.max(0, Math.round((r * 256 + g + b / 256 - 32768) * 3.28084));
}

/* -------------------------------------------------------------------------- */
/* Events and startup                                                         */
/* -------------------------------------------------------------------------- */

function fail(text) {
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
    render();
    if (clicked) el.menu.close();
  });
  radioGroup(el.amountOptions, (value) => {
    S.percentile = value;
    renderLayer();
    render();
  });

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

  document.addEventListener('keydown', (event) => {
    if (el.menu.open || event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.key === 'Escape') closeCard();
    else if (event.key.toLowerCase() === 'p') setPlaying(playTimer === null);
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) setPlaying(false);
    else renderAge();
  });
}

async function load() {
  el.noticeRetry.addEventListener('click', () => location.reload());
  manifest = await window.__manifest;
  if (!manifest?.grids?.conus) {
    fail('The forecast could not be loaded.');
    return;
  }
  // The time bar takes its full size first: the map frames its opening view around it.
  el.timebar.hidden = false;
  renderLayer();
  map = createMap({
    container: el.map,
    manifest,
    ageElement: age,
    header: el.header,
    timebar: el.timebar,
    card: el.card,
    onSelect: openPoint,
    onGridReady: () => {
      if (S.selected && !S.selected.frames) fillCard();
    },
    onError: () => fail('The forecast could not be loaded.'),
  });
  if (!map) {
    el.timebar.hidden = true;
    fail('The map could not be loaded. Check your connection.');
    return;
  }
  S.timeIndex = indexNearLead(DEFAULT_LEAD);
  el.timeSlider.max = String(leads().length - 1);
  el.layerButton.disabled = false;
  bindEvents();
  renderAge();
  render();
}

load();

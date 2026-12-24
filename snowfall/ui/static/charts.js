/**
 * Point card charts and the forecast helpers shared with the map.
 *
 *  - renderSnowChart: cumulative snowfall, expected line inside its low-high range
 *  - renderRainSnowChart: where rain turns to snow against the point's elevation
 *
 * Both take the point's `frames` (one per forecast time step) and return
 * `{ updateStep(index), destroy() }` so the time bar can move their scrubber
 * without a re-render. Frames stay in inches, feet and mph; the formatters and
 * axes write them in the reader's units, so re-render after `unitschange`.
 */

import { getUnits } from './units.js';

const NS = 'http://www.w3.org/2000/svg';

const CHART_W = 320;
const MARGIN = { l: 40, r: 8, t: 8, b: 22 };
/** "2500 m" and "120 cm" need more room than "120″". */
const METRIC_MARGIN_L = 50;

const CM_PER_IN = 2.54;
const M_PER_FT = 0.3048;
const KMH_PER_MPH = 1.609344;
const metric = () => getUnits() === 'metric';

/** Half-width of the rain-to-snow transition around the snow level. */
export const MIX_HALF_FT = 350;

/** Totals shown on the point card, each ending at a lead hour. */
export const TOTALS = [
  { lead: 24, label: '1 day' },
  { lead: 72, label: '3 days' },
  { lead: 168, label: '7 days' },
  { lead: 264, label: '11 days' },
];

const PRECIP_COLOR = {
  snow: '#60a5fa',
  mix: '#f59e0b',
  rain: '#34d399',
  unknown: '#cbd5e1',
};

/* -------------------------------------------------------------------------- */
/* Shared helpers                                                             */
/* -------------------------------------------------------------------------- */

export function toNum(value) {
  if (value === null || value === undefined || value === '') return null;
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

export function clamp(value, lo, hi) {
  return Math.min(hi, Math.max(lo, value));
}

export function escapeHtml(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export function normalizePtype(value) {
  const s = String(value ?? '').toLowerCase();
  if (/mix|sleet|freez|ice/.test(s)) return 'mix';
  if (s.includes('snow')) return 'snow';
  if (s.includes('rain')) return 'rain';
  return 'unknown';
}

/** The last frame at or before `lead`. */
export function frameAt(frames, lead) {
  let best = frames[0];
  for (const f of frames) {
    if (f.lead_hours <= lead) best = f;
  }
  return best;
}

/**
 * Elevation where rain turns to snow, or null without a snow level.
 *
 * The payload's snow level is the models' freezing level, but snow survives
 * well below it. The line is therefore moved just far enough to agree with the
 * forecast type at the point's elevation, which the snow amounts also follow.
 */
function rainSnowLine(elevFt, frame) {
  const level = toNum(frame.snow_level_ft);
  if (level === null || elevFt <= 0) return level;
  const ptype = normalizePtype(frame.ptype);
  if (ptype === 'snow') return Math.min(level, elevFt - MIX_HALF_FT);
  if (ptype === 'rain') return Math.max(level, elevFt + MIX_HALF_FT);
  if (ptype === 'mix') return clamp(level, elevFt - MIX_HALF_FT, elevFt + MIX_HALF_FT);
  return level;
}

const WHEN_FORMAT = new Intl.DateTimeFormat('en-US', {
  weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric',
});
const LONG_DAY = new Intl.DateTimeFormat('en-US', { weekday: 'long' });

/**
 * A time in the viewer's own zone: "Sat 7 PM", or "Sun Jan 3" once the weekday
 * alone would be ambiguous. `long` spells the day out and keeps the hour;
 * `clock` drops the day when it is today.
 */
export function fmtWhen(date, style = 'short') {
  const p = Object.fromEntries(WHEN_FORMAT.formatToParts(date).map((x) => [x.type, x.value]));
  const time = `${p.hour} ${p.dayPeriod}`;
  if (style === 'clock') return date.toDateString() === new Date().toDateString() ? time : `${p.weekday} ${time}`;
  const far = date - Date.now() > 6 * 864e5;
  if (style === 'long') {
    return far ? `${p.weekday} ${p.month} ${p.day}, ${time}` : `${LONG_DAY.format(date)} ${time}`;
  }
  return far ? `${p.weekday} ${p.month} ${p.day}` : `${p.weekday} ${time}`;
}

/** Inches of snow as a forecaster writes them: 0″, <0.1″, 0.4″, 11″, or in cm. */
export function fmtSnow(value) {
  const inches = toNum(value);
  if (inches === null) return '—';
  const cm = metric();
  const unit = cm ? ' cm' : '″';
  if (inches < 0.005) return `0${unit}`;
  const n = cm ? inches * CM_PER_IN : inches;
  const trace = cm ? 0.3 : 0.1;
  if (n < trace) return `<${trace}${unit}`;
  return `${n < 0.95 ? n.toFixed(1) : Math.round(n)}${unit}`;
}

/** A low to high snow range with the metric unit written once: 4″–8″, 10–20 cm. */
export function fmtSnowRange(low, high) {
  return `${fmtSnow(low).replace(' cm', '')}–${fmtSnow(high)}`;
}

/** The 6″ threshold of the chance layer. */
export function sixInches() {
  return fmtSnow(6);
}

/** An elevation given in feet. */
export function fmtFt(value) {
  const n = toNum(value);
  if (n === null) return '—';
  const m = metric();
  return `${Math.round(m ? n * M_PER_FT : n).toLocaleString('en-US')} ${m ? 'm' : 'ft'}`;
}

export function fmtSpeed(mph) {
  const n = toNum(mph);
  if (n === null) return '—';
  return metric() ? `${Math.round(n * KMH_PER_MPH)} km/h` : `${Math.round(n)} mph`;
}

/** Water equivalent given in inches. */
export function fmtWater(inches) {
  const n = toNum(inches);
  if (n === null) return '—';
  if (!metric()) return `${n.toFixed(2)}″`;
  const mm = n * CM_PER_IN * 10;
  if (mm === 0) return '0 mm';
  if (mm < 0.05) return '<0.1 mm';
  return `${mm < 9.95 ? mm.toFixed(1) : Math.round(mm)} mm`;
}

/**
 * A map color-scale label in the reader's units. Only snow amounts ("6″") and
 * snow levels ("2k ft", "4k") change. The strip is narrow, so as with "ft" the
 * unit appears once, on the first label.
 */
export function legendLabel(mode, label) {
  if (!metric()) return label;
  if (mode === 'snowfall') {
    const inches = parseFloat(label);
    if (Number.isNaN(inches)) return label;
    const cm = inches * CM_PER_IN;
    const step = cm < 5 ? 0.5 : 5;
    return `${Math.round(cm / step) * step}${inches === 1 ? ' cm' : ''}`;
  }
  if (mode === 'snowlevel') {
    const match = /^(\d+)k( ft)?$/.exec(label);
    if (!match) return label;
    const m = Math.round((match[1] * 1000 * M_PER_FT) / 100) * 100;
    return `${m < 1000 ? m : `${m / 1000}k`}${match[2] ? ' m' : ''}`;
  }
  return label;
}

/* -------------------------------------------------------------------------- */
/* SVG utilities                                                              */
/* -------------------------------------------------------------------------- */

let uid = 0;

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    node.setAttribute(key, typeof value === 'number' ? value.toFixed(2) : value);
  }
  return node;
}

function svgText(text, attrs) {
  const node = svgEl('text', attrs);
  node.textContent = text;
  return node;
}

function niceStep(span, count) {
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const unit = [1, 2, 2.5, 5, 10].find((m) => raw / mag <= m + 1e-9);
  return unit * mag;
}

/** Monotone cubic through `pts`, so cumulative curves never dip or overshoot. */
function curveSegments(pts) {
  const n = pts.length;
  const slope = [];
  for (let i = 0; i < n - 1; i++) {
    slope.push((pts[i + 1][1] - pts[i][1]) / (pts[i + 1][0] - pts[i][0]));
  }
  const tangent = pts.map((_, i) => {
    if (i === 0) return slope[0];
    if (i === n - 1) return slope[n - 2];
    const a = slope[i - 1];
    const b = slope[i];
    return a * b <= 0 ? 0 : (2 * a * b) / (a + b);
  });
  let d = '';
  for (let i = 0; i < n - 1; i++) {
    const [x0, y0] = pts[i];
    const [x1, y1] = pts[i + 1];
    const h = (x1 - x0) / 3;
    d += ` C${(x0 + h).toFixed(2)},${(y0 + tangent[i] * h).toFixed(2)} ${(x1 - h).toFixed(2)},${(y1 - tangent[i + 1] * h).toFixed(2)} ${x1.toFixed(2)},${y1.toFixed(2)}`;
  }
  return d;
}

const point = (p) => `${p[0].toFixed(2)},${p[1].toFixed(2)}`;
const linePath = (pts) => `M${point(pts[0])}${curveSegments(pts)}`;

function ribbonPath(upper, lower) {
  const back = lower.slice().reverse();
  return `${linePath(upper)} L${point(back[0])}${curveSegments(back)} Z`;
}

function tipRow(label, value, color) {
  const dot = color ? `<i style="--c:${color}"></i>` : '';
  return `<div class="tip-row"><span>${dot}${escapeHtml(label)}</span><b>${escapeHtml(value)}</b></div>`;
}

/* -------------------------------------------------------------------------- */
/* Chart frame: plot area, x axis, scrubber, hover and click                  */
/* -------------------------------------------------------------------------- */

function createFrame(container, { frames, height, label, onSelectStep }) {
  const left = metric() ? METRIC_MARGIN_L : MARGIN.l;
  const entries = frames.map((step, index) => ({ step, index, lead: step.lead_hours }));

  container.replaceChildren();
  const wrap = document.createElement('div');
  wrap.className = 'chart-wrap';
  container.appendChild(wrap);
  if (entries.length < 2) {
    wrap.innerHTML = '<p class="chart-empty">Not enough forecast steps to draw this chart.</p>';
    return null;
  }

  const plot = {
    x: left,
    y: MARGIN.t,
    w: CHART_W - left - MARGIN.r,
    h: height - MARGIN.t - MARGIN.b,
  };
  plot.bottom = plot.y + plot.h;
  plot.right = plot.x + plot.w;
  const first = entries[0].lead;
  const last = entries[entries.length - 1].lead;
  const x = (lead) => plot.x + ((lead - first) / (last - first)) * plot.w;

  const svg = svgEl('svg', {
    viewBox: `0 0 ${CHART_W} ${height}`,
    class: 'chart-svg',
    role: 'img',
    'aria-label': label,
  });
  const clipId = `plot-clip-${++uid}`;
  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: clipId });
  clip.appendChild(svgEl('rect', { x: plot.x, y: plot.y, width: plot.w, height: plot.h, rx: 6 }));
  defs.appendChild(clip);
  svg.append(defs, svgEl('rect', { x: plot.x, y: plot.y, width: plot.w, height: plot.h, rx: 6, class: 'c-plot' }));

  const body = svgEl('g', { 'clip-path': `url(#${clipId})` });
  const overlay = svgEl('g');
  svg.append(body, overlay);

  for (const { lead } of TOTALS) {
    if (lead < first || lead > last) continue;
    body.appendChild(svgEl('line', { x1: x(lead), x2: x(lead), y1: plot.y, y2: plot.bottom, class: 'c-grid' }));
    overlay.appendChild(
      svgText(`${lead / 24}d`, {
        x: Math.min(x(lead), plot.right - 11),
        y: height - 5,
        'text-anchor': 'middle',
        class: 'c-axis',
      })
    );
  }

  const makeCursor = (cls) => {
    const group = svgEl('g', { class: cls, visibility: 'hidden' });
    const line = svgEl('line', { y1: plot.y, y2: plot.bottom });
    const dot = svgEl('circle', { r: 3 });
    group.append(line, dot);
    svg.appendChild(group);
    return (entry, dotY) => {
      if (!entry) {
        group.setAttribute('visibility', 'hidden');
        return;
      }
      const px = x(entry.lead).toFixed(2);
      line.setAttribute('x1', px);
      line.setAttribute('x2', px);
      dot.setAttribute('cx', px);
      dot.setAttribute('cy', clamp(dotY ?? 0, plot.y, plot.bottom).toFixed(2));
      dot.style.display = dotY === null ? 'none' : '';
      group.setAttribute('visibility', 'visible');
    };
  };

  function gridY(value, y, text) {
    body.appendChild(svgEl('line', { x1: plot.x, x2: plot.right, y1: y(value), y2: y(value), class: 'c-grid' }));
    overlay.appendChild(
      svgText(text, { x: plot.x - 6, y: y(value) + 4, 'text-anchor': 'end', class: 'c-axis' })
    );
  }

  /** Wire the scrubber and tooltip once the chart knows its own y values. */
  function finish({ dotY, tipHtml, activeStep }) {
    const moveScrub = makeCursor('c-scrub');
    const moveHover = makeCursor('c-hover');
    wrap.appendChild(svg);
    const tip = document.createElement('div');
    tip.className = 'chart-tip';
    tip.hidden = true;
    wrap.appendChild(tip);

    const leave = () => {
      moveHover(null);
      tip.hidden = true;
    };
    /** The forecast step under the pointer, or null outside the plot. */
    const entryAt = (event) => {
      const rect = svg.getBoundingClientRect();
      const vx = ((event.clientX - rect.left) / rect.width) * CHART_W;
      if (vx < plot.x - 4 || vx > plot.right + 4) return null;
      return entries.reduce((a, b) => (Math.abs(x(b.lead) - vx) < Math.abs(x(a.lead) - vx) ? b : a));
    };
    svg.addEventListener('pointerleave', leave);
    svg.addEventListener('pointermove', (event) => {
      const hovered = entryAt(event);
      if (!hovered) {
        leave();
        return;
      }
      const rect = svg.getBoundingClientRect();
      moveHover(hovered, dotY(hovered));
      const when = fmtWhen(new Date(hovered.step.valid_time_utc));
      tip.innerHTML = `<div class="tip-title">${escapeHtml(when)}</div>${tipHtml(hovered)}`;
      tip.hidden = false;
      const px = event.clientX - rect.left;
      const flip = px + tip.offsetWidth + 16 > rect.width;
      tip.style.left = `${Math.max(0, flip ? px - tip.offsetWidth - 12 : px + 12)}px`;
      tip.style.top = `${MARGIN.t}px`;
    });
    // Reads the click itself: a tap sends no pointermove first.
    svg.addEventListener('click', (event) => {
      const entry = entryAt(event);
      if (entry) onSelectStep(entry.index);
    });

    const updateStep = (index) => {
      const entry = entries.find((e) => e.index === index);
      moveScrub(entry, entry ? dotY(entry) : 0);
    };
    updateStep(activeStep);
    return { updateStep, destroy: () => wrap.remove() };
  }

  return { entries, plot, x, body, overlay, gridY, finish };
}

const INERT_CHART = { updateStep() {}, destroy() {} };

/* -------------------------------------------------------------------------- */
/* Rain / snow elevation cross-section                                        */
/* -------------------------------------------------------------------------- */

export function renderRainSnowChart(container, { frames, elevFt, name, activeStep, onSelectStep }) {
  // The rain and snow data arrives after the snow amounts: draw nothing until it has.
  if (frames.every((f) => f.ptype === null)) {
    container.innerHTML = '<div class="chart-wrap"><p class="chart-empty">Loading rain and snow levels…</p></div>';
    return INERT_CHART;
  }
  const m = metric();
  const frame = createFrame(container, {
    frames,
    height: 144,
    label: `Where rain turns to snow, against the elevation of ${name}, in ${m ? 'meters' : 'feet'}`,
    onSelectStep,
  });
  if (!frame) return INERT_CHART;
  const { entries, plot, x, body, overlay } = frame;

  const line = (e) => rainSnowLine(elevFt, e.step);
  const known = entries.filter((e) => line(e) !== null);
  const lines = known.map(line);
  const allVals = elevFt > 0 ? [elevFt, ...lines] : lines;
  // The axis is laid out in the reader's unit so its ticks come out round.
  const perFt = m ? M_PER_FT : 1;
  const pad = m ? 200 : 500;
  const minVal = (allVals.length ? Math.min(...allVals) : 0) * perFt;
  const maxVal = (allVals.length ? Math.max(...allVals) : 4000) * perFt;
  const lo = Math.max(0, Math.floor((minVal - pad) / pad) * pad);
  const hi = Math.max(lo + 2 * pad, Math.ceil((maxVal + pad) / pad) * pad);
  const y = (ft) => plot.y + (1 - (ft * perFt - lo) / (hi - lo)) * plot.h;

  const curveAt = (offset) => known.map((e, i) => [x(e.lead), y(lines[i] + offset)]);
  const hasCurve = known.length > 1;
  if (hasCurve) {
    const upper = curveAt(MIX_HALF_FT);
    const lower = curveAt(-MIX_HALF_FT);
    const edge = (yy) => [
      [upper[0][0], yy],
      [upper[upper.length - 1][0], yy],
    ];
    body.prepend(
      svgEl('path', { d: ribbonPath(edge(plot.y), upper), class: 'c-snow' }),
      svgEl('path', { d: ribbonPath(upper, lower), class: 'c-mix' }),
      svgEl('path', { d: ribbonPath(lower, edge(plot.bottom)), class: 'c-rain' })
    );
    overlay.append(
      svgText('SNOW', { x: plot.x + 7, y: plot.y + 15, class: 'c-zone is-snow' }),
      svgText('RAIN', { x: plot.x + 7, y: plot.bottom - 6, class: 'c-zone is-rain' })
    );
  }

  const step = niceStep(hi - lo, 4);
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    frame.gridY(v / perFt, y, m ? `${v} m` : v === 0 ? '0' : `${v / 1000}k`);
  }
  if (elevFt > 0) {
    const yy = y(elevFt);
    body.appendChild(svgEl('line', { x1: plot.x, x2: plot.right, y1: yy, y2: yy, class: 'c-ref' }));
    overlay.appendChild(
      svgText(`Ground ${fmtFt(elevFt)}`, {
        x: plot.right - 5,
        // Under the line when the ground sits too near the top to label above it.
        y: yy - 5 < plot.y + 13 ? yy + 14 : yy - 5,
        'text-anchor': 'end',
        class: 'c-ref-label',
      })
    );
  }
  if (hasCurve) body.appendChild(svgEl('path', { d: linePath(curveAt(0)), class: 'c-level' }));

  return frame.finish({
    activeStep,
    dotY: (e) => (line(e) === null ? null : y(line(e))),
    tipHtml: (e) => {
      const ptype = normalizePtype(e.step.ptype);
      return (
        tipRow('Rain below', fmtFt(line(e))) +
        tipRow('Falling', ptype === 'unknown' ? 'nothing' : ptype, PRECIP_COLOR[ptype])
      );
    },
  });
}

/* -------------------------------------------------------------------------- */
/* Snowfall                                                                   */
/* -------------------------------------------------------------------------- */

/** Running totals never fall, though independent percentile samples can dip slightly. */
function rising(frames, key) {
  let top = 0;
  return frames.map((f) => (top = Math.max(top, f[key])));
}

export function renderSnowChart(container, { frames, name, activeStep, onSelectStep }) {
  const m = metric();
  const frame = createFrame(container, {
    frames,
    height: 148,
    label: `Snow adding up over time at ${name}: expected amount with its low to high range, in ${m ? 'centimeters' : 'inches'}`,
    onSelectStep,
  });
  if (!frame) return INERT_CHART;
  const { entries, plot, x, body } = frame;

  const [low, mid, high] = ['cum_p10_in', 'cum_p50_in', 'cum_p90_in'].map((key) => rising(frames, key));

  const perInch = m ? CM_PER_IN : 1;
  const peak = Math.max(m ? 3 : 1, high[high.length - 1] * perInch, mid[mid.length - 1] * perInch);
  const step = niceStep(peak, 3);
  const top = Math.ceil(peak / step - 1e-9) * step;
  const y = (inches) => plot.y + (1 - (inches * perInch) / top) * plot.h;
  for (let v = 0; v <= top + 1e-9; v += step) {
    frame.gridY(v / perInch, y, `${Number(v.toFixed(2))}${m ? ' cm' : '″'}`);
  }

  const curve = (values) => entries.map((e) => [x(e.lead), y(values[e.index])]);
  body.append(
    svgEl('path', { d: ribbonPath(curve(high), curve(low)), class: 'c-fan' }),
    svgEl('path', { d: linePath(curve(mid)), class: 'c-median' })
  );

  return frame.finish({
    activeStep,
    dotY: (e) => y(mid[e.index]),
    tipHtml: ({ index }) =>
      tipRow('Expected', fmtSnow(mid[index]), '#1d4ed8') +
      tipRow('Range', fmtSnowRange(low[index], high[index]), '#bfdbfe'),
  });
}

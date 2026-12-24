/**
 * Snowfall Studio: resort card charts and the forecast helpers shared with the map.
 *
 *  - renderCrossSection: snow level against base / mid / summit elevation
 *  - renderPlume: cumulative P10–P50–P90 snowfall with 6 h increments
 *
 * Both charts return `{ updateStep(index), destroy() }` so the global time
 * slider can move their scrubber without a re-render.
 */

const NS = 'http://www.w3.org/2000/svg';

const CHART_W = 320;
const MARGIN = { l: 30, r: 8, t: 8, b: 20 };

/** Half-width of the rain-to-snow transition around the snow level. */
export const MIX_HALF_FT = 350;

export const BANDS = ['base', 'mid', 'summit'];
export const PERCENTILE_KEYS = { p10: 'p10_in', p50: 'p50_in', p90: 'p90_in' };

/** Forecast windows with published totals, and the lead hour at which each ends. */
export const TOTAL_WINDOWS = [
  { key: '24h', lead: 24, label: '24 h' },
  { key: '72h', lead: 72, label: '72 h' },
  { key: '7d', lead: 168, label: '7 days' },
  { key: '11d', lead: 264, label: '11 days' },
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

const cumulativeCache = new WeakMap();

/**
 * Cumulative snowfall after each timeline step, as `{p10,p50,p90}[band][step]`.
 *
 * Percentiles do not add: summing 6 h P90s overstates an 11-day P90 several
 * times over. The published window totals are computed from ensemble sums, so
 * the curve is pinned to them at 24 h / 72 h / 7 d / 11 d and the 6 h values
 * only set its shape in between.
 */
export function cumulativeSeries(resort) {
  const cached = cumulativeCache.get(resort);
  if (cached) return cached;
  const leads = resort.timeline.map((s) => s.lead_hours);
  const out = {};
  for (const [pct, key] of Object.entries(PERCENTILE_KEYS)) {
    out[pct] = {};
    for (const band of BANDS) {
      const increments = resort.timeline.map((s) => Math.max(0, toNum(s[band]?.[key]) ?? 0));
      const totals = resort.elevations?.[band]?.totals ?? {};
      const curve = new Float32Array(leads.length);
      let start = 0;
      let reached = 0;
      for (const win of TOTAL_WINDOWS) {
        let end = start;
        while (end < leads.length && leads[end] <= win.lead) end++;
        if (end === start) continue;
        let raw = 0;
        for (let i = start; i < end; i++) raw += increments[i];
        const target = Math.max(reached, toNum(totals[win.key]?.[key]) ?? reached + raw);
        const gain = target - reached;
        let run = 0;
        for (let i = start; i < end; i++) {
          run += raw > 0 ? increments[i] / raw : 1 / (end - start);
          curve[i] = reached + gain * run;
        }
        reached = target;
        start = end;
      }
      out[pct][band] = curve;
    }
  }
  // Members peak at different hours, so the pinned curves can cross mid-window.
  for (const band of BANDS) {
    const { p10, p50, p90 } = out;
    for (let i = 0; i < leads.length; i++) {
      p10[band][i] = Math.min(p10[band][i], p50[band][i]);
      p90[band][i] = Math.max(p90[band][i], p50[band][i]);
    }
  }
  cumulativeCache.set(resort, out);
  return out;
}

/** Index of the resort's own step at `lead`, or -1 beyond its forecast horizon. */
export function stepIndexAt(resort, lead) {
  return resort.timeline.findIndex((s) => s.lead_hours === lead);
}

/** Snow level in feet, or null when the models gave none. */
export function snowLevelAt(step) {
  return toNum(step?.snow_level_ft);
}

/**
 * Elevation where rain turns to snow, or null without a snow level.
 *
 * The payload's snow level is the models' freezing level, but snow survives
 * well below it. The line is therefore moved just far enough to agree with the
 * forecast type at base / mid / summit, which the snow amounts also follow.
 */
export function rainSnowLine(resort, step) {
  const level = snowLevelAt(step);
  if (level === null) return null;
  if ((resort.base_ft ?? 0) <= 0 && (resort.summit_ft ?? 0) <= 0) return level;
  let lo = -Infinity;
  let hi = Infinity;
  for (const band of BANDS) {
    const ft = resort[`${band}_ft`];
    const ptype = normalizePtype(step[band]?.precip_type);
    if (ptype === 'snow') hi = Math.min(hi, ft - MIX_HALF_FT);
    if (ptype === 'rain') lo = Math.max(lo, ft + MIX_HALF_FT);
    if (ptype === 'mix') {
      lo = Math.max(lo, ft - MIX_HALF_FT);
      hi = Math.min(hi, ft + MIX_HALF_FT);
    }
  }
  // Bands closer together than the mix zone cannot all be matched; split the difference.
  return lo > hi ? (lo + hi) / 2 : clamp(level, lo, hi);
}

export function regionTimeZone(region) {
  return region === 'wasatch' ? 'America/Denver' : 'America/New_York';
}

/** Snow amount as a forecaster writes it: 0", T, 0.4", 11". */
export function fmtSnow(value) {
  const n = toNum(value);
  if (n === null) return '—';
  if (n < 0.005) return '0"';
  if (n < 0.1) return 'T';
  if (n < 0.95) return `${n.toFixed(1)}"`;
  return `${Math.round(n)}"`;
}

export function fmtFt(value) {
  const n = toNum(value);
  return n === null ? '—' : `${Math.round(n).toLocaleString('en-US')} ft`;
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

function createFrame(container, { resort, maxLead, height, label, onSelectStep }) {
  const limit = Number.isFinite(maxLead)
    ? maxLead
    : (resort.timeline[resort.timeline.length - 1]?.lead_hours ?? 72);
  const entries = resort.timeline
    .map((step, index) => ({ step, index, lead: step.lead_hours }))
    .filter((e) => e.lead <= limit);

  container.replaceChildren();
  const wrap = document.createElement('div');
  wrap.className = 'chart-wrap';
  container.appendChild(wrap);
  if (entries.length < 2) {
    wrap.innerHTML = '<p class="chart-empty">Not enough forecast steps to draw this chart.</p>';
    return null;
  }

  const plot = {
    x: MARGIN.l,
    y: MARGIN.t,
    w: CHART_W - MARGIN.l - MARGIN.r,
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

  const span = last - first;
  const tickHours = span > 96 ? 72 : span > 48 ? 24 : 12;
  for (let lead = tickHours; lead <= last; lead += tickHours) {
    if (lead < first) continue;
    body.appendChild(svgEl('line', { x1: x(lead), x2: x(lead), y1: plot.y, y2: plot.bottom, class: 'c-grid' }));
    overlay.appendChild(
      svgText(tickHours === 72 ? `${lead / 24}d` : `+${lead}h`, {
        x: Math.min(x(lead), plot.right - 8),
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
      svgText(text, { x: plot.x - 6, y: y(value) + 3, 'text-anchor': 'end', class: 'c-axis' })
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

    let hovered = null;
    const leave = () => {
      hovered = null;
      moveHover(null);
      tip.hidden = true;
    };
    svg.addEventListener('pointerleave', leave);
    svg.addEventListener('pointermove', (event) => {
      const rect = svg.getBoundingClientRect();
      const vx = ((event.clientX - rect.left) / rect.width) * CHART_W;
      if (vx < plot.x - 4 || vx > plot.right + 4) {
        leave();
        return;
      }
      hovered = entries.reduce((a, b) => (Math.abs(x(b.lead) - vx) < Math.abs(x(a.lead) - vx) ? b : a));
      moveHover(hovered, dotY(hovered));
      const when = new Intl.DateTimeFormat('en-US', {
        weekday: 'short',
        hour: 'numeric',
        timeZone: regionTimeZone(resort.region),
        timeZoneName: 'short',
      }).format(new Date(hovered.step.valid_end_utc));
      tip.innerHTML = `<div class="tip-title">${escapeHtml(when)} · +${hovered.lead}h</div>${tipHtml(hovered)}`;
      tip.hidden = false;
      const px = event.clientX - rect.left;
      const flip = px + tip.offsetWidth + 16 > rect.width;
      tip.style.left = `${Math.max(0, flip ? px - tip.offsetWidth - 12 : px + 12)}px`;
      tip.style.top = `${MARGIN.t}px`;
    });
    svg.addEventListener('click', () => {
      if (hovered) onSelectStep(hovered.index);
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

export function renderCrossSection(container, { resort, maxLead, activeStep, onSelectStep }) {
  const frame = createFrame(container, {
    resort,
    maxLead,
    height: 156,
    label: `Rain/snow line against mountain elevation at ${resort.name}`,
    onSelectStep,
  });
  if (!frame) return INERT_CHART;
  const { entries, plot, x, body, overlay } = frame;

  const line = (e) => rainSnowLine(resort, e.step);
  const known = entries.filter((e) => line(e) !== null);
  const lines = known.map(line);
  const singleElev = Math.abs((resort.summit_ft ?? 0) - (resort.base_ft ?? 0)) < 1;
  const elevFt = resort.summit_ft ?? 0;
  const elevRefs = singleElev ? (elevFt > 0 ? [elevFt] : []) : [resort.base_ft, resort.summit_ft];
  const allVals = [...elevRefs, ...lines];
  const minVal = allVals.length ? Math.min(...allVals) : 0;
  const maxVal = allVals.length ? Math.max(...allVals) : 4000;
  const lo = Math.max(0, Math.floor((minVal - 500) / 500) * 500);
  const hi = Math.max(lo + 1000, Math.ceil((maxVal + 500) / 500) * 500);
  const y = (ft) => plot.y + (1 - (ft - lo) / (hi - lo)) * plot.h;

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
      svgText('SNOW', { x: plot.x + 7, y: plot.y + 13, class: 'c-zone is-snow' }),
      svgText('RAIN', { x: plot.x + 7, y: plot.bottom - 6, class: 'c-zone is-rain' })
    );
  }

  const step = niceStep(hi - lo, 4);
  for (let ft = Math.ceil(lo / step) * step; ft <= hi; ft += step) {
    frame.gridY(ft, y, ft === 0 ? '0' : `${ft / 1000}k`);
  }
  if (singleElev) {
    if (elevFt > 0) {
      const yy = y(elevFt);
      body.appendChild(svgEl('line', { x1: plot.x, x2: plot.right, y1: yy, y2: yy, class: 'c-ref' }));
      overlay.appendChild(
        svgText(fmtFt(elevFt), {
          x: plot.right - 5,
          y: Math.max(plot.y + 11, yy - 4),
          'text-anchor': 'end',
          class: 'c-ref-label',
        })
      );
    }
  } else {
    for (const band of BANDS) {
      const yy = y(resort[`${band}_ft`]);
      body.appendChild(svgEl('line', { x1: plot.x, x2: plot.right, y1: yy, y2: yy, class: 'c-ref' }));
      overlay.appendChild(
        svgText(band[0].toUpperCase() + band.slice(1), {
          x: plot.right - 5,
          y: Math.max(plot.y + 11, yy - 4),
          'text-anchor': 'end',
          class: 'c-ref-label',
        })
      );
    }
  }
  // Without a snow level, show the forecast type at each elevation instead.
  const missing = entries.filter((e) => line(e) === null);
  for (const e of missing) {
    for (const band of BANDS) {
      const yy = y(resort[`${band}_ft`]);
      body.appendChild(
        svgEl('line', {
          x1: x(Math.max(entries[0].lead, e.lead - 6)),
          x2: x(e.lead),
          y1: yy,
          y2: yy,
          stroke: PRECIP_COLOR[normalizePtype(e.step[band]?.precip_type)],
          'stroke-width': 4,
        })
      );
    }
  }
  if (hasCurve) body.appendChild(svgEl('path', { d: linePath(curveAt(0)), class: 'c-level' }));
  if (missing.length) {
    overlay.appendChild(
      svgText('Type only', { x: plot.right - 5, y: plot.y + 13, 'text-anchor': 'end', class: 'c-axis' })
    );
  }

  return frame.finish({
    activeStep,
    dotY: (e) => (line(e) === null ? null : y(line(e))),
    tipHtml: ({ step: s }) =>
      tipRow('Rain/snow line', fmtFt(rainSnowLine(resort, s))) +
      BANDS.slice()
        .reverse()
        .map((band) => {
          const ptype = normalizePtype(s[band]?.precip_type);
          return tipRow(band[0].toUpperCase() + band.slice(1), ptype, PRECIP_COLOR[ptype]);
        })
        .join(''),
  });
}

/* -------------------------------------------------------------------------- */
/* Snowfall plume                                                             */
/* -------------------------------------------------------------------------- */

export function renderPlume(container, { resort, band, maxLead, activeStep, onSelectStep }) {
  const frame = createFrame(container, {
    resort,
    maxLead,
    height: 146,
    label: `Cumulative P10, P50 and P90 snowfall at ${resort.name}, ${band}`,
    onSelectStep,
  });
  if (!frame) return INERT_CHART;
  const { entries, plot, x, body } = frame;

  const series = cumulativeSeries(resort);
  const at = (pct, e) => series[pct][band][e.index];
  const increment = (e) => Math.max(0, toNum(e.step[band]?.p50_in) ?? 0);

  const peak = Math.max(1, ...entries.map((e) => Math.max(at('p90', e), increment(e))));
  const step = niceStep(peak, 3);
  const top = Math.ceil(peak / step - 1e-9) * step;
  const y = (inches) => plot.y + (1 - inches / top) * plot.h;
  for (let v = 0; v <= top + 1e-9; v += step) {
    frame.gridY(v, y, `${Number(v.toFixed(2))}"`);
  }

  const barW = clamp((plot.w / entries.length) * 0.6, 1.5, 9);
  for (const e of entries) {
    const inc = increment(e);
    if (inc < 0.005) continue;
    body.appendChild(
      svgEl('rect', {
        x: x(e.lead) - barW / 2,
        y: y(inc),
        width: barW,
        height: plot.bottom - y(inc),
        rx: 1,
        fill: PRECIP_COLOR[normalizePtype(e.step[band]?.precip_type)],
        class: 'c-bar',
      })
    );
  }

  const curve = (pct) => entries.map((e) => [x(e.lead), y(at(pct, e))]);
  body.append(
    svgEl('path', { d: ribbonPath(curve('p90'), curve('p10')), class: 'c-fan' }),
    svgEl('path', { d: linePath(curve('p50')), class: 'c-median' })
  );

  return frame.finish({
    activeStep,
    dotY: (e) => y(at('p50', e)),
    tipHtml: (e) => {
      const ptype = normalizePtype(e.step[band]?.precip_type);
      return (
        tipRow('P50 total', `${at('p50', e).toFixed(1)}"`, '#1d4ed8') +
        tipRow('P10–P90', `${at('p10', e).toFixed(1)}–${at('p90', e).toFixed(1)}"`, '#bfdbfe') +
        tipRow('This 6 h', `${increment(e).toFixed(1)}"`, PRECIP_COLOR[ptype])
      );
    },
  });
}

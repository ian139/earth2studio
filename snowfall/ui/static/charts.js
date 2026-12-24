/**
 * Snowfall Studio — bespoke SVG charts
 *
 *  - renderCrossSection: mountain rain / snow line elevation cross-section
 *  - renderPlume: cumulative probabilistic snowfall plume + 6h increment bars
 *
 * Both charts return an instance with `updateStep(index)` for the map time
 * scrubber and `destroy()`.
 */

const NS = 'http://www.w3.org/2000/svg';

const CHART_W = 380;
const CHART_H = 232;
const MARGIN = { l: 38, r: 10, t: 14, b: 24 };

const PRECIP_COLOR = {
  snow: '#38bdf8',
  mix: '#f59e0b',
  rain: '#34d399',
  unknown: '#94a3b8',
};

let uidCounter = 0;

/* -------------------------------------------------------------------------- */
/* Small utilities                                                            */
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

function svgEl(tag, attrs = {}) {
  const el = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value !== null && value !== undefined) el.setAttribute(key, String(value));
  }
  return el;
}

function svgText(text, attrs = {}) {
  const el = svgEl('text', attrs);
  el.textContent = text;
  return el;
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

function precipColor(value) {
  return PRECIP_COLOR[normalizePtype(value)] || PRECIP_COLOR.unknown;
}

function fmtIn(value, digits = 1) {
  const n = toNum(value);
  if (n === null) return '—';
  return `${n.toFixed(digits)}"`;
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

function fmtElevTick(ft) {
  const n = toNum(ft);
  if (n === null) return '';
  if (n >= 1000) {
    return `${(n / 1000).toFixed(n % 1000 === 0 ? 0 : 1)}k`;
  }
  return `${Math.round(n)}`;
}

function fmtTimeShort(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  try {
    const day = new Intl.DateTimeFormat('en-US', {
      weekday: 'short',
      timeZone: 'UTC',
    }).format(d);
    const time = new Intl.DateTimeFormat('en-US', {
      hour: '2-digit',
      minute: '2-digit',
      hour12: false,
      hourCycle: 'h23',
      timeZone: 'UTC',
    }).format(d);
    return `${day} ${time} UTC`;
  } catch {
    return d.toISOString().slice(5, 16).replace('T', ' ') + ' UTC';
  }
}

function fmtLeadLabel(lead, zoom, minLead) {
  if (zoom === '15d' && lead >= 72 && lead % 72 === 0) {
    return `+${(lead / 72) * 3}d`;
  }
  if (lead === minLead && zoom === '15d' && lead % 24 !== 0) {
    return `+${Math.round(lead)}h`;
  }
  return `+${Math.round(lead)}h`;
}

function niceTicks(min, max, count = 4) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || max <= min) return [min];
  const rawStep = (max - min) / Math.max(1, count);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  let step;
  if (norm <= 1) step = 1 * mag;
  else if (norm <= 2) step = 2 * mag;
  else if (norm <= 2.5) step = 2.5 * mag;
  else if (norm <= 5) step = 5 * mag;
  else step = 10 * mag;
  const start = Math.ceil(min / step - 1e-9) * step;
  const ticks = [];
  for (let v = start; v <= max + step * 1e-6; v += step) {
    ticks.push(Number(v.toFixed(10)));
  }
  if (!ticks.length) ticks.push(min);
  return ticks;
}

function niceCeil(value) {
  if (!Number.isFinite(value) || value <= 0) return 1;
  const exp = Math.floor(Math.log10(value));
  const base = Math.pow(10, exp);
  const f = value / base;
  const steps = [1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10];
  for (const st of steps) {
    if (f <= st + 1e-9) return st * base;
  }
  return 10 * base;
}

function windowEntries(timeline, zoom) {
  const list = Array.isArray(timeline) ? timeline : [];
  const maxLead = zoom === '15d' ? 360 : 72;
  const inside = [];
  list.forEach((s, gi) => {
    if (!s || typeof s !== 'object') return;
    const lead = toNum(s.lead_hours);
    if (lead === null) return;
    if (lead <= maxLead + 1e-6) inside.push({ s, gi, lead });
  });
  if (inside.length >= 2) return inside;
  const all = [];
  list.forEach((s, gi) => {
    if (!s || typeof s !== 'object') return;
    const lead = toNum(s.lead_hours);
    all.push({ s, gi, lead: lead === null ? (gi + 1) * 6 : lead });
  });
  return all;
}

function buildXTicks(minLead, maxLead, zoom) {
  const ticks = [minLead];
  if (zoom === '15d') {
    for (const l of [72, 144, 216, 288]) {
      if (l > minLead + 24 && l < maxLead - 24) ticks.push(l);
    }
  } else {
    for (const l of [24, 48, 72]) {
      if (l > minLead + 8 && l < maxLead - 8) ticks.push(l);
    }
  }
  if (maxLead - ticks[ticks.length - 1] > 8) ticks.push(maxLead);
  return ticks;
}

function curveSegments(pts) {
  if (!pts || pts.length < 2) return '';
  let d = '';
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[i + 2] || p2;
    const c1x = p1[0] + (p2[0] - p0[0]) / 6;
    const c1y = p1[1] + (p2[1] - p0[1]) / 6;
    const c2x = p2[0] - (p3[0] - p1[0]) / 6;
    const c2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C${c1x.toFixed(2)},${c1y.toFixed(2)} ${c2x.toFixed(2)},${c2y.toFixed(2)} ${p2[0].toFixed(2)},${p2[1].toFixed(2)}`;
  }
  return d;
}

function smoothPath(pts) {
  if (!pts || !pts.length) return '';
  const head = `M${pts[0][0].toFixed(2)},${pts[0][1].toFixed(2)}`;
  if (pts.length === 1) return head;
  return head + curveSegments(pts);
}

function makeTip(wrap) {
  const tip = document.createElement('div');
  tip.className = 'chart-tip';
  wrap.appendChild(tip);
  return tip;
}

function tipRow(label, value, color) {
  const dot = color
    ? `<span class="tip-dot" style="--c:${color}"></span>`
    : '';
  return `<div class="tip-row"><span>${dot}${escapeHtml(label)}</span><span class="mono">${escapeHtml(value)}</span></div>`;
}

function placeTip(tip, svg, clientX, clientY) {
  const rect = svg.getBoundingClientRect();
  const px = clientX - rect.left;
  const py = clientY - rect.top;
  tip.classList.add('is-visible');
  const tw = tip.offsetWidth;
  const th = tip.offsetHeight;
  let left = px + 14;
  if (left + tw > rect.width - 4) left = px - tw - 14;
  left = clamp(left, 4, Math.max(4, rect.width - tw - 4));
  let top = py - th - 12;
  if (top < 4) top = py + 16;
  top = clamp(top, 4, Math.max(4, rect.height - th - 4));
  tip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
}

function hideTip(tip) {
  tip.classList.remove('is-visible');
}

function legendItem(kind, color, label) {
  const swatch =
    kind === 'line'
      ? `<span class="cl-line" style="--c:${color}"></span>`
      : kind === 'band'
        ? `<span class="cl-band" style="--c:${color}"></span>`
        : `<span class="cl-dot" style="--c:${color}"></span>`;
  return `<span class="cl-item">${swatch}${escapeHtml(label)}</span>`;
}

function placeholder(container, message) {
  container.replaceChildren();
  const wrap = document.createElement('div');
  wrap.className = 'chart-wrap';
  const empty = document.createElement('div');
  empty.className = 'chart-empty';
  empty.textContent = message;
  wrap.appendChild(empty);
  container.appendChild(wrap);
  return {
    updateStep() {},
    destroy() {
      wrap.remove();
    },
  };
}

function drawXAxis(overlay, { minLead, maxLead, zoom, x, plotBottom, W, H }) {
  const ticks = buildXTicks(minLead, maxLead, zoom);
  for (const t of ticks) {
    const xx = x(t);
    overlay.appendChild(
      svgEl('line', {
        x1: xx.toFixed(2),
        x2: xx.toFixed(2),
        y1: plotBottom,
        y2: plotBottom + 4,
        class: 'c-grid-strong',
      })
    );
    overlay.appendChild(
      svgText(fmtLeadLabel(t, zoom, minLead), {
        x: xx.toFixed(2),
        y: H - 7,
        'text-anchor': 'middle',
        class: 'c-axis-label',
      })
    );
  }
}

/* -------------------------------------------------------------------------- */
/* Cross-section chart                                                        */
/* -------------------------------------------------------------------------- */

export function renderCrossSection(container, options = {}) {
  if (!container) {
    return { updateStep() {}, destroy() {} };
  }
  const {
    resort,
    timeline,
    band = 'summit',
    zoom = '72h',
    activeStep = 0,
    onSelectStep = null,
  } = options;

  const entries = windowEntries(timeline, zoom);
  if (entries.length < 2) {
    return placeholder(
      container,
      'Snow-level cross-section needs at least two forecast steps.'
    );
  }

  container.replaceChildren();
  const wrap = document.createElement('div');
  wrap.className = 'chart-wrap';
  container.appendChild(wrap);

  const W = CHART_W;
  const H = CHART_H;
  const { l, r, t: mTop, b: mBottom } = MARGIN;
  const plotW = W - l - r;
  const plotH = H - mTop - mBottom;
  const plotBottom = mTop + plotH;
  const top = mTop;

  const minLead = entries[0].lead;
  const maxLead = entries[entries.length - 1].lead;
  const spanLead = maxLead - minLead || 1;
  const x = (lead) => l + ((lead - minLead) / spanLead) * plotW;

  const baseFt =
    toNum(resort?.elevations?.base?.elevation_ft) ?? toNum(resort?.base_ft) ?? 6500;
  const summitFt =
    toNum(resort?.elevations?.summit?.elevation_ft) ??
    toNum(resort?.summit_ft) ??
    Math.max(baseFt + 3000, 10000);
  const rawMid =
    toNum(resort?.elevations?.mid?.elevation_ft) ??
    toNum(resort?.mid_ft) ??
    (baseFt + summitFt) / 2;
  const midFt = clamp(rawMid, Math.min(baseFt, summitFt), Math.max(baseFt, summitFt));

  const levels = [
    { key: 'summit', name: 'Summit', ft: summitFt },
    { key: 'mid', name: 'Mid', ft: midFt },
    { key: 'base', name: 'Base', ft: baseFt },
  ];

  const snowPoints = [];
  for (const entry of entries) {
    const sl = toNum(entry.s?.snow_level_ft);
    if (sl !== null) {
      snowPoints.push({ lead: entry.lead, sl, gi: entry.gi });
    }
  }

  let lo = baseFt - 650;
  let hi = summitFt + 950;
  if (snowPoints.length) {
    const slValues = snowPoints.map((p) => p.sl);
    lo = Math.min(lo, Math.min(...slValues) - 450);
    hi = Math.max(hi, Math.max(...slValues) + 450);
  }
  lo = Math.max(0, lo);
  lo = Math.floor(lo / 500) * 500;
  hi = Math.ceil(hi / 500) * 500;
  if (hi - lo < 2500) hi = lo + 2500;
  const y = (ft) => mTop + (1 - (ft - lo) / (hi - lo)) * plotH;

  const chartId = `cross-${++uidCounter}`;
  const svg = svgEl('svg', {
    viewBox: `0 0 ${W} ${H}`,
    class: 'chart-svg',
    role: 'img',
    'aria-label': `Snow level versus elevation cross-section for ${resort?.name || 'resort'}, next ${zoom === '15d' ? '15 days' : '72 hours'}`,
  });

  const defs = svgEl('defs');
  const clip = svgEl('clipPath', { id: `${chartId}-clip` });
  clip.appendChild(
    svgEl('rect', {
      x: l,
      y: mTop,
      width: plotW,
      height: plotH,
      rx: 8,
      ry: 8,
    })
  );
  defs.appendChild(clip);

  const snowGrad = svgEl('linearGradient', {
    id: `${chartId}-snow`,
    x1: 0,
    y1: 0,
    x2: 0,
    y2: 1,
  });
  snowGrad.appendChild(
    svgEl('stop', { offset: '0%', 'stop-color': '#38bdf8', 'stop-opacity': 0.44 })
  );
  snowGrad.appendChild(
    svgEl('stop', { offset: '100%', 'stop-color': '#38bdf8', 'stop-opacity': 0.14 })
  );
  defs.appendChild(snowGrad);

  const rainGrad = svgEl('linearGradient', {
    id: `${chartId}-rain`,
    x1: 0,
    y1: 0,
    x2: 0,
    y2: 1,
  });
  rainGrad.appendChild(
    svgEl('stop', { offset: '0%', 'stop-color': '#34d399', 'stop-opacity': 0.12 })
  );
  rainGrad.appendChild(
    svgEl('stop', { offset: '100%', 'stop-color': '#34d399', 'stop-opacity': 0.42 })
  );
  defs.appendChild(rainGrad);
  svg.appendChild(defs);

  // Plot background
  svg.appendChild(
    svgEl('rect', {
      x: l,
      y: mTop,
      width: plotW,
      height: plotH,
      rx: 8,
      ry: 8,
      class: 'c-plot-bg',
    })
  );

  // Horizontal grid + y labels
  const yTicks = niceTicks(lo, hi, 4);
  for (const tick of yTicks) {
    const yy = y(tick);
    if (yy < mTop - 1 || yy > plotBottom + 1) continue;
    svg.appendChild(
      svgEl('line', {
        x1: l,
        x2: l + plotW,
        y1: yy.toFixed(2),
        y2: yy.toFixed(2),
        class: 'c-grid',
      })
    );
    svg.appendChild(
      svgText(fmtElevTick(tick), {
        x: l - 6,
        y: yy.toFixed(2),
        'text-anchor': 'end',
        'dominant-baseline': 'middle',
        class: 'c-axis-label',
      })
    );
  }

  const clipUrl = `url(#${chartId}-clip)`;

  /* ---- region fills, ref lines, curve, scrubber (clipped) ---- */

  const fillGroup = svgEl('g', { 'clip-path': clipUrl });
  if (snowPoints.length >= 2) {
    const slPts = snowPoints.map((p) => [x(p.lead), y(p.sl)]);
    const snowPts = snowPoints.map((p) => [x(p.lead), y(p.sl + 350)]);
    const rainPts = snowPoints.map((p) => [x(p.lead), y(p.sl - 350)]);
    const x0 = slPts[0][0];
    const x1 = slPts[slPts.length - 1][0];

    const snowPath = `M${x0.toFixed(2)},${top} L${x0.toFixed(2)},${snowPts[0][1].toFixed(2)}${curveSegments(snowPts)} L${x1.toFixed(2)},${top} Z`;
    const rainPath = `M${x0.toFixed(2)},${plotBottom} L${x0.toFixed(2)},${rainPts[0][1].toFixed(2)}${curveSegments(rainPts)} L${x1.toFixed(2)},${plotBottom} Z`;
    const rainRev = rainPts.slice().reverse();
    const mixPath = `M${snowPts[0][0].toFixed(2)},${snowPts[0][1].toFixed(2)}${curveSegments(snowPts)} L${rainPts[rainPts.length - 1][0].toFixed(2)},${rainPts[rainPts.length - 1][1].toFixed(2)}${curveSegments(rainRev)} Z`;

    fillGroup.appendChild(svgEl('path', { d: snowPath, fill: `url(#${chartId}-snow)` }));
    fillGroup.appendChild(svgEl('path', { d: rainPath, fill: `url(#${chartId}-rain)` }));
    fillGroup.appendChild(svgEl('path', { d: mixPath, class: 'c-mix-fill' }));

    // snow-level curve
    fillGroup.appendChild(
      svgEl('path', { d: smoothPath(slPts), class: 'c-curve' })
    );
  }
  svg.appendChild(fillGroup);

  // Reference elevation lines (above fills, below labels)
  const refGroup = svgEl('g', { 'clip-path': clipUrl });
  const refLinePositions = [];
  for (const level of levels) {
    if (!Number.isFinite(level.ft)) continue;
    const yy = y(level.ft);
    if (yy < mTop - 1 || yy > plotBottom + 1) continue;
    refGroup.appendChild(
      svgEl('line', {
        x1: l,
        x2: l + plotW,
        y1: yy.toFixed(2),
        y2: yy.toFixed(2),
        class: 'c-refline',
      })
    );
    refLinePositions.push({ name: level.name, ft: level.ft, yy });
  }
  svg.appendChild(refGroup);

  // Region labels + reference labels + crosshair + x axis (overlay)
  const overlay = svgEl('g');

  if (snowPoints.length >= 2) {
    overlay.appendChild(
      svgText('SNOW', {
        x: l + 9,
        y: mTop + 15,
        class: 'c-region-label c-region-snow',
      })
    );
    overlay.appendChild(
      svgText('RAIN', {
        x: l + 9,
        y: plotBottom - 8,
        class: 'c-region-label c-region-rain',
      })
    );
  } else {
    overlay.appendChild(
      svgText('Snow level unavailable', {
        x: l + plotW / 2,
        y: mTop + plotH / 2,
        'text-anchor': 'middle',
        class: 'c-axis-label',
      })
    );
  }

  refLinePositions.sort((a, b) => a.yy - b.yy);
  let lastLabelY = mTop - 100;
  for (const ref of refLinePositions) {
    let labelY = clamp(ref.yy - 4, mTop + 10, plotBottom - 3);
    if (labelY < lastLabelY + 11) labelY = lastLabelY + 11;
    if (labelY > plotBottom - 3) labelY = plotBottom - 3;
    if (labelY - lastLabelY < 10 && lastLabelY > mTop + 5) {
      // Keep labels legible; skip crowding duplicates (rare).
      continue;
    }
    lastLabelY = labelY;
    overlay.appendChild(
      svgText(`${ref.name} ${Math.round(ref.ft).toLocaleString('en-US')}'`, {
        x: l + plotW - 5,
        y: labelY.toFixed(2),
        'text-anchor': 'end',
        class: 'c-ref-label',
      })
    );
  }

  drawXAxis(overlay, {
    minLead,
    maxLead,
    zoom,
    x,
    plotBottom,
    W,
    H,
  });

  // Crosshair (hidden until hover)
  const crossGroup = svgEl('g', { style: 'display:none' });
  const crossLine = svgEl('line', {
    x1: 0,
    x2: 0,
    y1: mTop,
    y2: plotBottom,
    class: 'c-crosshair',
  });
  const crossDot = svgEl('circle', { cx: 0, cy: 0, r: 3, class: 'c-cross-dot' });
  crossGroup.append(crossLine, crossDot);
  overlay.appendChild(crossGroup);

  // Scrubber synced line (clipped)
  const scrubClipGroup = svgEl('g', { 'clip-path': clipUrl });
  const scrubGroup = svgEl('g');
  const scrubLine = svgEl('line', {
    x1: 0,
    x2: 0,
    y1: mTop,
    y2: plotBottom,
    class: 'c-scrub-line',
  });
  const scrubDot = svgEl('circle', { cx: 0, cy: 0, r: 2.6, class: 'c-scrub-dot' });
  scrubGroup.append(scrubLine, scrubDot);
  scrubClipGroup.appendChild(scrubGroup);
  svg.appendChild(scrubClipGroup);
  svg.appendChild(overlay);

  wrap.appendChild(svg);

  // Legend
  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  legend.innerHTML = [
    legendItem('band', 'rgba(56, 189, 248, 0.55)', 'Snow (above snow level)'),
    legendItem('band', 'rgba(245, 158, 11, 0.55)', 'Mix (±350 ft)'),
    legendItem('band', 'rgba(52, 211, 153, 0.55)', 'Rain (below)'),
    legendItem('line', '#f1f7ff', 'Snow level'),
  ].join('');
  wrap.appendChild(legend);

  const tip = makeTip(wrap);
  let hoverIndex = -1;

  function nearestEntryIndex(vx) {
    const rel = clamp((vx - l) / plotW, 0, 1);
    const targetLead = minLead + rel * spanLead;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < entries.length; i++) {
      const d = Math.abs(entries[i].lead - targetLead);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  }

  function handleMove(event) {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const vx = ((event.clientX - rect.left) / rect.width) * W;
    if (vx < l - 4 || vx > l + plotW + 4) {
      crossGroup.style.display = 'none';
      hideTip(tip);
      hoverIndex = -1;
      return;
    }
    const idx = nearestEntryIndex(vx);
    hoverIndex = idx;
    const entry = entries[idx];
    const xx = x(entry.lead);
    crossGroup.style.display = '';
    crossLine.setAttribute('x1', xx.toFixed(2));
    crossLine.setAttribute('x2', xx.toFixed(2));

    const sl = toNum(entry.s?.snow_level_ft);
    if (sl !== null && sl >= lo && sl <= hi) {
      crossDot.style.display = '';
      crossDot.setAttribute('cx', xx.toFixed(2));
      crossDot.setAttribute('cy', y(sl).toFixed(2));
    } else {
      crossDot.style.display = 'none';
    }

    const bandStep = entry.s?.[band] || {};
    const p50 = toNum(bandStep.p50_in ?? entry.s?.p50_in);
    const ptype = normalizePtype(bandStep.precip_type ?? entry.s?.precip_type);
    const bandLabel = band.charAt(0).toUpperCase() + band.slice(1);
    tip.innerHTML =
      `<div class="tip-title">+${Math.round(entry.lead)}h · ${escapeHtml(fmtTimeShort(entry.s?.valid_end_utc))}</div>` +
      tipRow('Snow level', sl === null ? '—' : fmtKft(sl), '#f1f7ff') +
      tipRow(`${bandLabel} precip`, ptype, precipColor(ptype)) +
      tipRow(`${bandLabel} 6h P50`, fmtIn(p50), '#38bdf8');
    placeTip(tip, svg, event.clientX, event.clientY);
  }

  function handleLeave() {
    crossGroup.style.display = 'none';
    hideTip(tip);
    hoverIndex = -1;
  }

  function handleClick() {
    if (hoverIndex < 0 || typeof onSelectStep !== 'function') return;
    onSelectStep(entries[hoverIndex].gi);
  }

  svg.addEventListener('pointermove', handleMove);
  svg.addEventListener('pointerleave', handleLeave);
  svg.addEventListener('click', handleClick);

  function updateStep(stepIndex) {
    const list = Array.isArray(timeline) ? timeline : [];
    const step = list[stepIndex];
    const lead = toNum(step?.lead_hours);
    if (lead === null || lead < minLead - 1e-6 || lead > maxLead + 1e-6) {
      scrubGroup.style.display = 'none';
      return;
    }
    const xx = x(lead);
    scrubGroup.style.display = '';
    scrubLine.setAttribute('x1', xx.toFixed(2));
    scrubLine.setAttribute('x2', xx.toFixed(2));
    const sl = toNum(step?.snow_level_ft);
    if (sl !== null) {
      scrubDot.style.display = '';
      scrubDot.setAttribute('cx', xx.toFixed(2));
      scrubDot.setAttribute('cy', y(sl).toFixed(2));
    } else {
      scrubDot.style.display = 'none';
    }
  }

  updateStep(activeStep);

  return {
    updateStep,
    destroy() {
      svg.removeEventListener('pointermove', handleMove);
      svg.removeEventListener('pointerleave', handleLeave);
      svg.removeEventListener('click', handleClick);
      wrap.remove();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Snowfall plume chart                                                       */
/* -------------------------------------------------------------------------- */

export function renderPlume(container, options = {}) {
  if (!container) {
    return { updateStep() {}, destroy() {} };
  }
  const {
    resort,
    timeline,
    band = 'summit',
    zoom = '72h',
    activeStep = 0,
    onSelectStep = null,
  } = options;

  const entries = windowEntries(timeline, zoom);
  if (entries.length < 2) {
    return placeholder(container, 'Snowfall plume needs at least two forecast steps.');
  }

  const series = [];
  let c10 = 0;
  let c50 = 0;
  let c90 = 0;
  for (const entry of entries) {
    const s = entry.s || {};
    const bandStep = s[band] && typeof s[band] === 'object' ? s[band] : {};
    const a = Math.max(0, toNum(bandStep.p10_in) ?? toNum(s.p10_in) ?? 0);
    const m = Math.max(0, toNum(bandStep.p50_in) ?? toNum(s.p50_in) ?? 0);
    const b = Math.max(0, toNum(bandStep.p90_in) ?? toNum(s.p90_in) ?? 0);
    c10 += a;
    c50 += m;
    c90 += b;
    series.push({
      lead: entry.lead,
      gi: entry.gi,
      p10: Math.min(c10, c50, c90),
      p50: c50,
      p90: Math.max(c90, c50, c10),
      inc: m,
      ptype: normalizePtype(bandStep.precip_type ?? s.precip_type),
      time: s.valid_end_utc,
    });
  }

  container.replaceChildren();
  const wrap = document.createElement('div');
  wrap.className = 'chart-wrap';
  container.appendChild(wrap);

  const W = CHART_W;
  const H = CHART_H;
  const { l, r, t: mTop, b: mBottom } = MARGIN;
  const plotW = W - l - r;
  const plotH = H - mTop - mBottom;
  const plotBottom = mTop + plotH;

  const minLead = entries[0].lead;
  const maxLead = entries[entries.length - 1].lead;
  const spanLead = maxLead - minLead || 1;
  const x = (lead) => l + ((lead - minLead) / spanLead) * plotW;

  const maxP90 = Math.max(...series.map((d) => d.p90), 0.1);
  const yMax = niceCeil(maxP90);
  const y = (v) => mTop + (1 - v / yMax) * plotH;

  const chartId = `plume-${++uidCounter}`;
  const svg = svgEl('svg', {
    viewBox: `0 0 ${W} ${H}`,
    class: 'chart-svg',
    role: 'img',
    'aria-label': `Cumulative probabilistic snowfall plume for ${resort?.name || 'resort'}, next ${zoom === '15d' ? '15 days' : '72 hours'}`,
  });

  const defs = svgEl('defs');
  const fanGrad = svgEl('linearGradient', {
    id: `${chartId}-fan`,
    x1: 0,
    y1: 0,
    x2: 0,
    y2: 1,
  });
  fanGrad.appendChild(
    svgEl('stop', { offset: '0%', 'stop-color': '#38bdf8', 'stop-opacity': 0.34 })
  );
  fanGrad.appendChild(
    svgEl('stop', { offset: '100%', 'stop-color': '#6366f1', 'stop-opacity': 0.05 })
  );
  defs.appendChild(fanGrad);
  svg.appendChild(defs);

  svg.appendChild(
    svgEl('rect', {
      x: l,
      y: mTop,
      width: plotW,
      height: plotH,
      rx: 8,
      ry: 8,
      class: 'c-plot-bg',
    })
  );

  const yTicks = niceTicks(0, yMax, 4);
  for (const tick of yTicks) {
    const yy = y(tick);
    if (yy < mTop - 1 || yy > plotBottom + 1) continue;
    svg.appendChild(
      svgEl('line', {
        x1: l,
        x2: l + plotW,
        y1: yy.toFixed(2),
        y2: yy.toFixed(2),
        class: 'c-grid',
      })
    );
    svg.appendChild(
      svgText(tick === 0 ? '0"' : fmtIn(tick, tick >= 10 ? 0 : 1), {
        x: l - 6,
        y: yy.toFixed(2),
        'text-anchor': 'end',
        'dominant-baseline': 'middle',
        class: 'c-axis-label',
      })
    );
  }

  // 6h increment bars (behind the fan)
  const barWidth = Math.max(1.4, Math.min(7, (plotW / series.length) * 0.55));
  for (const d of series) {
    if (!(d.inc > 0)) continue;
    const cx = x(d.lead);
    const yy = y(d.inc);
    svg.appendChild(
      svgEl('rect', {
        x: (cx - barWidth / 2).toFixed(2),
        y: yy.toFixed(2),
        width: barWidth.toFixed(2),
        height: Math.max(0.8, y(0) - yy).toFixed(2),
        rx: 1,
        class: 'c-bar',
        style: `--c:${precipColor(d.ptype)}`,
      })
    );
  }

  const upperPts = series.map((d) => [x(d.lead), y(d.p90)]);
  const lowerPts = series.map((d) => [x(d.lead), y(d.p10)]);
  const medPts = series.map((d) => [x(d.lead), y(d.p50)]);
  const lowerRev = lowerPts.slice().reverse();

  const fanPath = `M${upperPts[0][0].toFixed(2)},${upperPts[0][1].toFixed(2)}${curveSegments(upperPts)} L${lowerRev[0][0].toFixed(2)},${lowerRev[0][1].toFixed(2)}${curveSegments(lowerRev)} Z`;
  svg.appendChild(svgEl('path', { d: fanPath, fill: `url(#${chartId}-fan)` }));
  svg.appendChild(svgEl('path', { d: smoothPath(upperPts), class: 'c-p90' }));
  svg.appendChild(svgEl('path', { d: smoothPath(lowerPts), class: 'c-p10' }));
  svg.appendChild(svgEl('path', { d: smoothPath(medPts), class: 'c-median' }));

  // End annotation
  const last = series[series.length - 1];
  const endX = x(last.lead);
  const endY = y(last.p50);
  svg.appendChild(
    svgEl('circle', {
      cx: endX.toFixed(2),
      cy: endY.toFixed(2),
      r: 2.8,
      class: 'c-end-dot',
    })
  );
  const endLabelY = clamp(endY - 7, mTop + 10, plotBottom - 3);
  svg.appendChild(
    svgText(`P50 ${fmtIn(last.p50)}`, {
      x: clamp(endX, l + 46, l + plotW).toFixed(2),
      y: endLabelY.toFixed(2),
      'text-anchor': endX < l + 46 ? 'start' : 'end',
      class: 'c-end-label',
    })
  );

  // X axis
  drawXAxis(svg, {
    minLead,
    maxLead,
    zoom,
    x,
    plotBottom,
    W,
    H,
  });

  // Scrubber synced line
  const scrubGroup = svgEl('g');
  const scrubLine = svgEl('line', {
    x1: 0,
    x2: 0,
    y1: mTop,
    y2: plotBottom,
    class: 'c-scrub-line',
  });
  const scrubDot = svgEl('circle', { cx: 0, cy: 0, r: 2.5, class: 'c-scrub-dot' });
  scrubGroup.append(scrubLine, scrubDot);
  svg.appendChild(scrubGroup);

  // Crosshair overlay
  const crossGroup = svgEl('g', { style: 'display:none' });
  const crossLine = svgEl('line', {
    x1: 0,
    x2: 0,
    y1: mTop,
    y2: plotBottom,
    class: 'c-crosshair',
  });
  const crossDot = svgEl('circle', { cx: 0, cy: 0, r: 3, class: 'c-cross-dot' });
  crossGroup.append(crossLine, crossDot);
  svg.appendChild(crossGroup);

  wrap.appendChild(svg);

  const legend = document.createElement('div');
  legend.className = 'chart-legend';
  legend.innerHTML = [
    legendItem('band', 'rgba(56, 189, 248, 0.45)', 'P10–P90 fan'),
    legendItem('line', '#e0f2fe', 'P50 cumulative'),
    legendItem('band', 'rgba(148, 163, 184, 0.6)', '6h increment (by type)'),
    legendItem('dot', PRECIP_COLOR.snow, 'Snow'),
    legendItem('dot', PRECIP_COLOR.mix, 'Mix'),
    legendItem('dot', PRECIP_COLOR.rain, 'Rain'),
  ].join('');
  wrap.appendChild(legend);

  const tip = makeTip(wrap);
  let hoverIndex = -1;

  function nearestIndex(vx) {
    const rel = clamp((vx - l) / plotW, 0, 1);
    const targetLead = minLead + rel * spanLead;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < series.length; i++) {
      const d = Math.abs(series[i].lead - targetLead);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    return best;
  }

  function handleMove(event) {
    const rect = svg.getBoundingClientRect();
    if (!rect.width) return;
    const vx = ((event.clientX - rect.left) / rect.width) * W;
    if (vx < l - 4 || vx > l + plotW + 4) {
      crossGroup.style.display = 'none';
      hideTip(tip);
      hoverIndex = -1;
      return;
    }
    const idx = nearestIndex(vx);
    hoverIndex = idx;
    const d = series[idx];
    const xx = x(d.lead);
    crossGroup.style.display = '';
    crossLine.setAttribute('x1', xx.toFixed(2));
    crossLine.setAttribute('x2', xx.toFixed(2));
    crossDot.setAttribute('cx', xx.toFixed(2));
    crossDot.setAttribute('cy', y(d.p50).toFixed(2));

    tip.innerHTML =
      `<div class="tip-title">+${Math.round(d.lead)}h · ${escapeHtml(fmtTimeShort(d.time))}</div>` +
      tipRow('Cumulative P50', fmtIn(d.p50), '#e0f2fe') +
      tipRow('P10 – P90', `${fmtIn(d.p10)} – ${fmtIn(d.p90)}`, '#38bdf8') +
      tipRow('6h increment', `+${fmtIn(d.inc)} ${d.ptype}`, precipColor(d.ptype));
    placeTip(tip, svg, event.clientX, event.clientY);
  }

  function handleLeave() {
    crossGroup.style.display = 'none';
    hideTip(tip);
    hoverIndex = -1;
  }

  function handleClick() {
    if (hoverIndex < 0 || typeof onSelectStep !== 'function') return;
    onSelectStep(series[hoverIndex].gi);
  }

  svg.addEventListener('pointermove', handleMove);
  svg.addEventListener('pointerleave', handleLeave);
  svg.addEventListener('click', handleClick);

  function updateStep(stepIndex) {
    const list = Array.isArray(timeline) ? timeline : [];
    const step = list[stepIndex];
    const lead = toNum(step?.lead_hours);
    if (lead === null || lead < minLead - 1e-6 || lead > maxLead + 1e-6) {
      scrubGroup.style.display = 'none';
      return;
    }
    // Find the cumulative point at this lead.
    let match = null;
    for (const d of series) {
      if (Math.abs(d.lead - lead) < 1e-6) {
        match = d;
        break;
      }
    }
    const xx = x(lead);
    scrubGroup.style.display = '';
    scrubLine.setAttribute('x1', xx.toFixed(2));
    scrubLine.setAttribute('x2', xx.toFixed(2));
    if (match) {
      scrubDot.style.display = '';
      scrubDot.setAttribute('cx', xx.toFixed(2));
      scrubDot.setAttribute('cy', y(match.p50).toFixed(2));
    } else {
      scrubDot.style.display = 'none';
    }
  }

  updateStep(activeStep);

  return {
    updateStep,
    destroy() {
      svg.removeEventListener('pointermove', handleMove);
      svg.removeEventListener('pointerleave', handleLeave);
      svg.removeEventListener('click', handleClick);
      wrap.remove();
    },
  };
}

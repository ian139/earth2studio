"""Self-contained HTML scoreboard generator reading reports/scores.csv."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from snowfall.backtest.score import DIAG_JSON, REPORTS_DIR, SCORES_CSV

INDEX_HTML = REPORTS_DIR / "index.html"


def _fmt_num(val: object, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "n/a"
    try:
        return f"{float(val):{fmt}}{suffix}"
    except (TypeError, ValueError):
        return "n/a"


def generate_html_report(
    *,
    stage: str = "Stage 1: Scoreboard Built",
    next_action: str = "Step 2: Fix grid-cell elevation scaling and NBM bias",
    candidate_model: str = "prod_current",
    scores_path: Path = SCORES_CSV,
    diag_path: Path = DIAG_JSON,
    out_path: Path = INDEX_HTML,
) -> Path:
    """Generate a plain self-contained index.html from scores.csv and diagnostics.json."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(scores_path) if scores_path.exists() else pd.DataFrame()
    diag = json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else {}

    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    data_records = df.where(pd.notna(df), None).to_dict(orient="records") if not df.empty else []

    # Compute headline stats and DONE badges from scores.csv
    best_skill = None
    best_exp = "none"
    d13_skill = None
    sd_bias_abs = None
    cov80 = None
    beats_all_dev = False
    eval_split = "test" if (not df.empty and (df["split"] == "test").any()) else "dev"

    if not df.empty:
        pe_all = df[
            (df["region"] == "pilot_eq")
            & (df["lead_bucket"] == "all")
            & (df["split"] == "dev")
            & (~df["model"].isin(["nbm", "hrrr", "gfs", "ifs", "nws"]))
        ]
        if not pe_all.empty:
            idx = pe_all["crps_skill_vs_nbm"].astype(float).idxmax()
            best_skill = float(pe_all.loc[idx, "crps_skill_vs_nbm"])
            best_exp = f"{pe_all.loc[idx, 'experiment_id']} ({pe_all.loc[idx, 'model']})"

        # DONE checks on eval_split for latest candidate_model
        latest_exp = str(df["experiment_id"].iloc[-1])
        cand = df[
            (df["experiment_id"] == latest_exp)
            & (df["split"] == eval_split)
            & (df["region"] == "pilot_eq")
            & (df["model"] == candidate_model)
        ]
        if cand.empty:
            cand = df[
                (df["split"] == eval_split)
                & (df["region"] == "pilot_eq")
                & (df["model"] == candidate_model)
            ]
        d13 = cand[cand["lead_bucket"] == "d1-3"]
        all_b = cand[cand["lead_bucket"] == "all"]
        if not d13.empty:
            d13_skill = d13["crps_skill_vs_nbm"].iloc[0]
            cov80 = d13["coverage_80"].iloc[0]
        if not all_b.empty and pd.notna(all_b["snow_day_bias_in"].iloc[0]):
            sd_bias_abs = abs(float(all_b["snow_day_bias_in"].iloc[0]))

        # Beat every baseline on CRPS at every lead bucket
        buckets_ok = True
        checked = 0
        for b in ("d1-3", "d4-6", "d7-10", "d11-15"):
            cb = cand[cand["lead_bucket"] == b]
            if cb.empty or pd.isna(cb["crps_in"].iloc[0]):
                buckets_ok = False
                continue
            my_crps = float(cb["crps_in"].iloc[0])
            refs = df[
                (df["experiment_id"] == latest_exp)
                & (df["split"] == eval_split)
                & (df["region"] == "pilot_eq")
                & (df["lead_bucket"] == b)
                & (df["model"].isin(["nbm", "hrrr", "gfs", "ifs", "nws"]))
            ]
            if refs.empty:
                continue
            checked += 1
            if not (my_crps < refs["crps_in"].astype(float)).all():
                buckets_ok = False
        beats_all_dev = checked > 0 and buckets_ok

    def _badge(label: str, ok: bool, detail: str) -> str:
        cls = "pass" if ok else "fail"
        txt = "PASS" if ok else "FAIL"
        return f'<div class="badge {cls}"><strong>{label}</strong><span>{txt} ({detail})</span></div>'

    d13_ok = d13_skill is not None and pd.notna(d13_skill) and float(d13_skill) >= 0.15
    bias_ok = sd_bias_abs is not None and sd_bias_abs < 0.5
    cov_ok = cov80 is not None and pd.notna(cov80) and 0.75 <= float(cov80) <= 0.85

    badges_html = "".join(
        [
            _badge(f"Beat all baselines ({eval_split})", beats_all_dev, "CRPS all buckets"),
            _badge("Days 1-3 vs NBM >= 15%", d13_ok, _fmt_num(float(d13_skill) * 100 if d13_skill is not None and pd.notna(d13_skill) else None, "+.1f", "%")),
            _badge("Snow-day |bias| < 0.5\"", bias_ok, _fmt_num(sd_bias_abs, ".2f", "\"")),
            _badge("80% coverage 75-85%", cov_ok, _fmt_num(float(cov80) * 100 if cov80 is not None and pd.notna(cov80) else None, ".1f", "%")),
        ]
    )

    payload_json = json.dumps(
        {
            "rows": data_records,
            "diag": diag,
            "candidateModel": candidate_model,
            "evalSplit": eval_split,
        },
        separators=(",", ":"),
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Snowfall Forecast Scoreboard</title>
<style>
  :root {{
    --bg: #f6f7f9; --card: #ffffff; --ink: #17202a; --muted: #5b6776;
    --line: #dce1e7; --accent: #1d4ed8; --good: #15803d; --bad: #b91c1c;
    --good-bg: #dcfce7; --bad-bg: #fee2e2;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 20px; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.4; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  header {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 18px 20px; margin-bottom: 16px; }}
  h1 {{ margin: 0 0 6px; font-size: 20px; }}
  .meta {{ color: var(--muted); font-size: 13px; display: flex; flex-wrap: wrap; gap: 16px; margin-bottom: 12px; }}
  .headline {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin: 12px 0; }}
  .kpi {{ background: #f9fafb; border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: .04em; color: var(--muted); }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 2px; }}
  .badges {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 8px; margin-top: 10px; }}
  .badge {{ padding: 8px 10px; border-radius: 6px; font-size: 12px; display: flex; justify-content: space-between; gap: 8px; }}
  .badge.pass {{ background: var(--good-bg); color: var(--good); }}
  .badge.fail {{ background: var(--bad-bg); color: var(--bad); }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 16px; }}
  .card {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
  .card h2 {{ margin: 0 0 8px; font-size: 15px; }}
  .card .sub {{ color: var(--muted); font-size: 12px; margin-bottom: 8px; }}
  svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
  th, td {{ text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--line); }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2), th:nth-child(3), td:nth-child(3) {{ text-align: left; }}
  th {{ background: #f3f4f6; font-weight: 600; color: var(--muted); }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; margin-right: 4px; vertical-align: middle; }}
  .full {{ grid-column: 1 / -1; }}
  .controls {{ margin-bottom: 10px; font-size: 13px; color: var(--muted); }}
  select {{ padding: 4px 8px; border-radius: 6px; border: 1px solid var(--line); background: white; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Mountain Snowfall Forecast Scoreboard (Pilots: Wasatch &amp; Green Mountains)</h1>
    <div class="meta">
      <span><strong>Stage:</strong> {stage}</span>
      <span><strong>Updated:</strong> {updated_utc}</span>
      <span><strong>Next:</strong> {next_action}</span>
    </div>
    <div class="headline">
      <div class="kpi"><div class="lbl">Best Dev Pilot Skill vs NBM</div><div class="val">{_fmt_num(best_skill * 100 if best_skill is not None else None, "+.1f", "%")}</div><div class="lbl">{best_exp}</div></div>
      <div class="kpi"><div class="lbl">Eval Split Shown Below</div><div class="val">{eval_split.upper()}</div><div class="lbl">Candidate: {candidate_model}</div></div>
      <div class="kpi"><div class="lbl">Days 1-3 Skill vs NBM</div><div class="val">{_fmt_num(float(d13_skill) * 100 if d13_skill is not None and pd.notna(d13_skill) else None, "+.1f", "%")}</div><div class="lbl">Target: &ge; +15.0%</div></div>
      <div class="kpi"><div class="lbl">Snow-Day Bias |mean|</div><div class="val">{_fmt_num(sd_bias_abs, ".2f", "&quot;")}</div><div class="lbl">Target: &lt; 0.50&quot;</div></div>
    </div>
    <div class="badges">{badges_html}</div>
  </header>

  <div class="controls">
    View split:
    <select id="splitSel">
      <option value="dev">dev (WY24-25 train stations)</option>
      <option value="test" {"selected" if eval_split == "test" else ""}>test (sealed WY26 + held-out stations)</option>
    </select>
    &nbsp;&nbsp;Experiment:
    <select id="expSel"></select>
  </div>

  <div class="grid">
    <div class="card">
      <h2>1. CRPS Skill vs NBM Over Experiments (dev, pilot_eq)</h2>
      <div class="sub">Positive is better than NBM. Equal weight on Wasatch and Green Mountains.</div>
      <svg id="chartSkill" viewBox="0 0 540 240"></svg>
      <div class="legend" id="legSkill"></div>
    </div>
    <div class="card">
      <h2>2. CRPS &amp; MAE by Lead Bucket vs Baselines (pilot_eq)</h2>
      <div class="sub">Inches (lower is better). Deterministic baselines scored as MAE.</div>
      <svg id="chartLead" viewBox="0 0 540 240"></svg>
      <div class="legend" id="legLead"></div>
    </div>
    <div class="card">
      <h2>3. Snow-Day Bias by Region (obs &ge; 1.0&quot;, lead all)</h2>
      <div class="sub">Forecast minus observed inches. Dashed lines mark &plusmn;0.50&quot; target.</div>
      <svg id="chartBias" viewBox="0 0 540 240"></svg>
      <div class="legend" id="legBias"></div>
    </div>
    <div class="card">
      <h2>4. Predicted vs Observed 24h Snowfall (dev, d1-3)</h2>
      <div class="sub">1:1 diagonal shown dashed. Sampled across Wasatch (blue) and Green Mtns (orange).</div>
      <svg id="chartScatter" viewBox="0 0 540 240"></svg>
      <div class="legend" id="legScatter"></div>
    </div>
    <div class="card full">
      <h2>5. Calibration: 80% Interval Coverage &amp; PIT Histogram (dev, d1-3)</h2>
      <div class="sub">Ideal coverage is 80% (75-85% target band shaded). Ideal PIT histogram is flat.</div>
      <svg id="chartCal" viewBox="0 0 1100 220"></svg>
      <div class="legend" id="legCal"></div>
    </div>
    <div class="card full">
      <h2>Score Table (pilot_eq + regions)</h2>
      <div style="overflow-x:auto"><table id="scoreTable"></table></div>
    </div>
  </div>
</div>

<script>
const DATA = {payload_json};
const COLORS = {{
  nbm: '#111827', prod_current: '#2563eb', hrrr: '#0d9488',
  gfs: '#d97706', ifs: '#7c3aed', nws: '#dc2626',
}};
function colorFor(m) {{ return COLORS[m] || '#e11d48'; }}
function el(tag, attrs, parent) {{
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k,v] of Object.entries(attrs || {{}})) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}}
function clear(id) {{ const n = document.getElementById(id); while (n.firstChild) n.removeChild(n.firstChild); return n; }}

const exps = [...new Set(DATA.rows.map(r => r.experiment_id))];
const expSel = document.getElementById('expSel');
exps.forEach(e => {{ const o = document.createElement('option'); o.value = e; o.textContent = e; expSel.appendChild(o); }});
if (exps.length) expSel.value = exps[exps.length - 1];

function drawSkillChart() {{
  const svg = clear('chartSkill'), leg = document.getElementById('legSkill');
  leg.innerHTML = '';
  const rows = DATA.rows.filter(r => r.split === 'dev' && r.region === 'pilot_eq' && r.lead_bucket === 'd1-3' && r.model !== 'nbm' && r.model !== 'hrrr' && r.model !== 'gfs' && r.model !== 'ifs');
  const xs = [...new Set(rows.map(r => r.experiment_id))];
  const models = [...new Set(rows.map(r => r.model))];
  const W=540,H=240,PL=48,PR=16,PT=16,PB=42;
  const vals = rows.map(r => Number(r.crps_skill_vs_nbm)).filter(Number.isFinite);
  const ymin = Math.min(-0.15, ...vals, -0.05), ymax = Math.max(0.20, ...vals, 0.05);
  const sx = i => xs.length <= 1 ? PL + (W-PL-PR)/2 : PL + (i/(xs.length-1))*(W-PL-PR);
  const sy = v => PT + (1 - (v-ymin)/(ymax-ymin))*(H-PT-PB);
  el('line',{{x1:PL,x2:W-PR,y1:sy(0),y2:sy(0),stroke:'#9ca3af','stroke-dasharray':'4,3'}},svg);
  el('line',{{x1:PL,x2:W-PR,y1:sy(0.15),y2:sy(0.15),stroke:'#15803d','stroke-dasharray':'2,3'}},svg);
  [ymin,0,0.15,ymax].forEach(v => {{
    const t = el('text',{{x:PL-6,y:sy(v)+4,'text-anchor':'end','font-size':10,fill:'#5b6776'}},svg);
    t.textContent = (v*100).toFixed(0)+'%';
  }});
  xs.forEach((x,i) => {{
    const t = el('text',{{x:sx(i),y:H-PB+16,'text-anchor':'middle','font-size':9,fill:'#5b6776'}},svg);
    t.textContent = x.replace(/^exp/,'');
  }});
  models.forEach(m => {{
    const pts = xs.map((x,i) => {{
      const r = rows.find(a => a.experiment_id === x && a.model === m);
      return r && r.crps_skill_vs_nbm != null ? [sx(i), sy(Number(r.crps_skill_vs_nbm))] : null;
    }}).filter(Boolean);
    if (pts.length > 1) el('polyline',{{fill:'none',stroke:colorFor(m),'stroke-width':2,points:pts.map(p=>p.join(',')).join(' ')}},svg);
    pts.forEach(p => el('circle',{{cx:p[0],cy:p[1],r:4,fill:colorFor(m)}},svg));
    leg.innerHTML += `<span><span class="dot" style="background:${{colorFor(m)}}"></span>${{m}}</span>`;
  }});
}}

function drawLeadChart(split, exp) {{
  const svg = clear('chartLead'), leg = document.getElementById('legLead');
  leg.innerHTML = '';
  const buckets = ['d1-3','d4-6','d7-10','d11-15'];
  const rows = DATA.rows.filter(r => r.split === split && r.experiment_id === exp && r.region === 'pilot_eq' && buckets.includes(r.lead_bucket));
  const models = [...new Set(rows.map(r => r.model))];
  const W=540,H=240,PL=44,PR=16,PT=16,PB=34;
  const vals = rows.map(r => Number(r.crps_in)).filter(Number.isFinite);
  const ymax = Math.max(0.5, ...(vals.length ? vals : [1])) * 1.15;
  const gw = (W-PL-PR)/buckets.length;
  const bw = Math.min(22, (gw-14)/Math.max(1, models.length));
  const sy = v => PT + (1 - v/ymax)*(H-PT-PB);
  for (let k=0;k<=4;k++) {{
    const v = ymax*k/4;
    el('line',{{x1:PL,x2:W-PR,y1:sy(v),y2:sy(v),stroke:'#e5e7eb'}},svg);
    const t = el('text',{{x:PL-6,y:sy(v)+4,'text-anchor':'end','font-size':10,fill:'#5b6776'}},svg);
    t.textContent = v.toFixed(2)+'"';
  }}
  buckets.forEach((b,bi) => {{
    const gx = PL + bi*gw + 7;
    const t = el('text',{{x:PL+bi*gw+gw/2,y:H-12,'text-anchor':'middle','font-size':11,fill:'#374151'}},svg);
    t.textContent = b;
    models.forEach((m,mi) => {{
      const r = rows.find(a => a.lead_bucket === b && a.model === m);
      if (!r || r.crps_in == null) return;
      const v = Number(r.crps_in), h = (H-PT-PB) - (sy(v)-PT);
      el('rect',{{x:gx+mi*bw,y:sy(v),width:bw-2,height:Math.max(1,h),fill:colorFor(m),rx:2}},svg);
    }});
  }});
  models.forEach(m => leg.innerHTML += `<span><span class="dot" style="background:${{colorFor(m)}}"></span>${{m}}</span>`);
}}

function drawBiasChart(split, exp) {{
  const svg = clear('chartBias'), leg = document.getElementById('legBias');
  leg.innerHTML = '';
  const regions = ['wasatch','green_mountains'];
  const rows = DATA.rows.filter(r => r.split === split && r.experiment_id === exp && regions.includes(r.region) && r.lead_bucket === 'all');
  const models = [...new Set(rows.map(r => r.model))];
  const W=540,H=240,PL=48,PR=16,PT=16,PB=34;
  const vals = rows.map(r => Number(r.snow_day_bias_in)).filter(Number.isFinite);
  const absM = Math.max(1.0, ...vals.map(v => Math.abs(v))) * 1.15;
  const sy = v => PT + (1 - (v+absM)/(2*absM))*(H-PT-PB);
  el('line',{{x1:PL,x2:W-PR,y1:sy(0),y2:sy(0),stroke:'#9ca3af'}},svg);
  el('line',{{x1:PL,x2:W-PR,y1:sy(0.5),y2:sy(0.5),stroke:'#15803d','stroke-dasharray':'3,3'}},svg);
  el('line',{{x1:PL,x2:W-PR,y1:sy(-0.5),y2:sy(-0.5),stroke:'#15803d','stroke-dasharray':'3,3'}},svg);
  [-absM,-0.5,0,0.5,absM].forEach(v => {{
    const t = el('text',{{x:PL-6,y:sy(v)+4,'text-anchor':'end','font-size':10,fill:'#5b6776'}},svg);
    t.textContent = v.toFixed(1)+'"';
  }});
  const gw = (W-PL-PR)/regions.length;
  const bw = Math.min(28, (gw-24)/Math.max(1,models.length));
  regions.forEach((rg,ri) => {{
    const t = el('text',{{x:PL+ri*gw+gw/2,y:H-12,'text-anchor':'middle','font-size':11,fill:'#374151'}},svg);
    t.textContent = rg;
    models.forEach((m,mi) => {{
      const r = rows.find(a => a.region === rg && a.model === m);
      if (!r || r.snow_day_bias_in == null) return;
      const v = Number(r.snow_day_bias_in);
      const y0 = sy(0), y1 = sy(v);
      el('rect',{{x:PL+ri*gw+12+mi*bw,y:Math.min(y0,y1),width:bw-2,height:Math.max(1,Math.abs(y1-y0)),fill:colorFor(m),rx:2}},svg);
    }});
  }});
  models.forEach(m => leg.innerHTML += `<span><span class="dot" style="background:${{colorFor(m)}}"></span>${{m}}</span>`);
}}

function drawScatter() {{
  const svg = clear('chartScatter'), leg = document.getElementById('legScatter');
  leg.innerHTML = '';
  const sc = (DATA.diag && DATA.diag.scatter) || {{}};
  const pts = sc[DATA.candidateModel] || sc.nbm || [];
  const W=540,H=240,PL=44,PR=16,PT=16,PB=34;
  const mx = Math.max(10, ...pts.map(p => Math.max(p.obs, p.pred)));
  const sx = v => PL + (v/mx)*(W-PL-PR);
  const sy = v => PT + (1 - v/mx)*(H-PT-PB);
  el('line',{{x1:sx(0),y1:sy(0),x2:sx(mx),y2:sy(mx),stroke:'#9ca3af','stroke-dasharray':'4,3'}},svg);
  [0,mx/2,mx].forEach(v => {{
    let tx = el('text',{{x:sx(v),y:H-12,'text-anchor':'middle','font-size':10,fill:'#5b6776'}},svg); tx.textContent = v.toFixed(0)+'"';
    let ty = el('text',{{x:PL-6,y:sy(v)+4,'text-anchor':'end','font-size':10,fill:'#5b6776'}},svg); ty.textContent = v.toFixed(0)+'"';
  }});
  pts.forEach(p => {{
    el('circle',{{cx:sx(p.obs),cy:sy(p.pred),r:2.6,fill:p.reg==='w'?'#2563eb':'#d97706','fill-opacity':0.55}},svg);
  }});
  leg.innerHTML = `<span><span class="dot" style="background:#2563eb"></span>Wasatch</span><span><span class="dot" style="background:#d97706"></span>Green Mtns</span><span>model: ${{DATA.candidateModel in sc ? DATA.candidateModel : 'nbm'}}</span>`;
}}

function drawCalibration() {{
  const svg = clear('chartCal'), leg = document.getElementById('legCal');
  leg.innerHTML = '';
  const cal = (DATA.diag && DATA.diag.calibration) || {{}};
  const key = (DATA.candidateModel in cal) ? DATA.candidateModel : 'nbm';
  const entry = cal[key];
  const W=1100,H=220,PL=48,PR=24,PT=18,PB=34;
  if (!entry) {{
    const t = el('text',{{x:W/2,y:H/2,'text-anchor':'middle','font-size':13,fill:'#5b6776'}},svg);
    t.textContent = 'No probabilistic PIT histogram available yet.';
    return;
  }}
  const counts = entry.pit_counts;
  const meanC = entry.n / counts.length;
  const ymax = Math.max(meanC*1.8, ...counts) * 1.1;
  const bw = (W-PL-PR)/counts.length;
  const sy = v => PT + (1 - v/ymax)*(H-PT-PB);
  el('line',{{x1:PL,x2:W-PR,y1:sy(meanC),y2:sy(meanC),stroke:'#15803d','stroke-dasharray':'5,4'}},svg);
  counts.forEach((c,i) => {{
    el('rect',{{x:PL+i*bw+4,y:sy(c),width:bw-8,height:Math.max(1,(H-PT-PB)-(sy(c)-PT)),fill:colorFor(key),'fill-opacity':0.75,rx:2}},svg);
    const t = el('text',{{x:PL+i*bw+bw/2,y:H-12,'text-anchor':'middle','font-size':10,fill:'#5b6776'}},svg);
    t.textContent = `${{(i*0.1).toFixed(1)}}-${{((i+1)*0.1).toFixed(1)}}`;
  }});
  leg.innerHTML = `<span>PIT histogram for <strong>${{key}}</strong> (n=${{entry.n}}, uniform target dashed green)</span>`;
}}

function drawTable(split, exp) {{
  const tbl = document.getElementById('scoreTable');
  const rows = DATA.rows.filter(r => r.split === split && r.experiment_id === exp);
  const cols = ['region','lead_bucket','model','n_pairs','n_snow_days','crps_in','crps_skill_vs_nbm','mae_in','bias_in','snow_day_mae_in','snow_day_bias_in','bss_6in','coverage_80'];
  const hdr = '<thead><tr>' + cols.map(c => `<th>${{c}}</th>`).join('') + '</tr></thead>';
  const body = '<tbody>' + rows.map(r => '<tr>' + cols.map(c => {{
    const v = r[c];
    if (v == null) return '<td>-</td>';
    if (typeof v === 'number') {{
      if (c === 'crps_skill_vs_nbm') return `<td>${{(v*100).toFixed(1)}}%</td>`;
      if (c === 'coverage_80') return `<td>${{(v*100).toFixed(1)}}%</td>`;
      if (c === 'n_pairs' || c === 'n_snow_days') return `<td>${{v}}</td>`;
      return `<td>${{v.toFixed(3)}}</td>`;
    }}
    return `<td>${{v}}</td>`;
  }}).join('') + '</tr>').join('') + '</tbody>';
  tbl.innerHTML = hdr + body;
}}

function render() {{
  const sp = document.getElementById('splitSel').value;
  const ex = expSel.value;
  drawSkillChart();
  drawLeadChart(sp, ex);
  drawBiasChart(sp, ex);
  drawScatter();
  drawCalibration();
  drawTable(sp, ex);
}}
document.getElementById('splitSel').addEventListener('change', render);
expSel.addEventListener('change', render);
render();
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    return out_path

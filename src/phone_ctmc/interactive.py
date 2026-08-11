#!/usr/bin/env python3
"""
interactive.py — a self-contained offline HTML explorer with live state controls.

Embeds the fitted chain's sufficient statistics (N, T) plus cached icons.
Everything downstream -- Q, the embedded chain P, the stationary distribution,
mean holding times, the graph -- is a deterministic function of those two, so
the browser recomputes the whole model from scratch on every toggle. Nothing is
refitted, and no raw usage data is shipped.

Each state can be set to one of three modes:

  ON          included in the model and displayed
  HIDDEN      included in the model, omitted from the display
  ELIMINATED  removed from the model entirely, via the Schur complement

HIDDEN vs ELIMINATED is a real distinction, not a cosmetic one:

  * pi is IDENTICAL under both. The stationary distribution of a censored
    Markov chain is just pi restricted to the kept set and renormalised, which
    is exactly what hiding does. So sorting and time-per-day never change.
  * The DYNAMICS differ. Eliminating j re-routes every i -> j -> k path as a
    direct i -> k and folds i -> j -> i round trips back into i, which
    lengthens i's holding time. Hiding leaves the dynamics untouched and simply
    stops drawing j, so its transitions are dropped rather than re-routed.

Use HIDDEN to declutter. Use ELIMINATED to ask "what would the flow look like
if this app did not exist".
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from phone_ctmc.ctmc import fit_ctmc, slice_path, transition_counts
from phone_ctmc.diagnostics import (
    exit_to_off,
    unlock_depends_on_off_duration,
    unlock_destinations,
)
from phone_ctmc.icons import load_icons, load_store_titles
from phone_ctmc.names import short_name
from phone_ctmc.normalize import ALL_OFF_STATES, load_spans, normalize

from phone_ctmc.paths import DATA_DIR, OUT_DIR, PROJECT, guard_write_path, secure_dir, secure_file



WINDOWS = [("all", "All time", None), ("month", "Last 30 days", 30),
           ("week", "Last 7 days", 7)]

# A rolling window below this is too sparse to fit and is simply not offered.
MIN_SPANS_PER_WINDOW = 20


def _window_block(sub, states) -> dict:
    """Per-window sufficient statistics plus the empirical session analysis."""
    c = transition_counts(sub, states=states)
    chi = unlock_depends_on_off_duration(sub)
    return {
        "T": [round(float(x), 2) for x in c.T],
        "N": [[i, j, int(c.N[i, j])] for i in range(c.K) for j in range(c.K)
              if c.N[i, j]],
        "nTrans": int(c.n_transitions),
        "days": round((sub[-1].end - sub[0].start) / 86400.0, 2),
        "start": dt.datetime.fromtimestamp(sub[0].start).strftime("%d %b %Y"),
        "end": dt.datetime.fromtimestamp(sub[-1].end).strftime("%d %b %Y"),
        "session": {
            "exit": [
                {"s": r.state, "n": r.exits, "k": r.to_off, "rate": r.rate,
                 "lo": r.lo, "hi": r.hi, "kind": r.kind,
                 "dest": [[d, round(pv, 4)] for d, pv in r.top_dest]}
                for r in exit_to_off(sub)
            ],
            "unlock": unlock_destinations(sub),
            "chi2": ({"chi2": chi[0], "p": chi[1], "dof": chi[2], "apps": chi[3]}
                     if chi else None),
        },
    }


def build_payload(db: Path, *, gap_threshold: float, coverage: float | None) -> dict:
    raw, device = load_spans(db, None)
    path, stats = normalize(raw, gap_threshold=gap_threshold, coverage=coverage)

    # One state list, fixed by the all-time fit, shared across every window.
    # Windows then differ only in T and N, so labels and icons -- by far the
    # largest part of the payload -- are stored once rather than three times.
    m = fit_ctmc(path, prior_a="auto", prior_b=5.0)
    states = m.states
    t_end = path[-1].end

    icons = load_icons()          # local only; {} if icons.py was never run
    titles = load_store_titles()

    windows = {}
    total_days = (t_end - path[0].start) / 86400.0
    for key, label, days in WINDOWS:
        # Skip a window that covers everything anyway -- with under a month of
        # data "Last 30 days" and "All time" are the same fit, and two buttons
        # that do nothing different are worse than one. Reappears automatically
        # once enough history accumulates.
        if days is not None and days >= total_days:
            continue
        sub = path if days is None else slice_path(path, t_end - days * 86400, t_end)
        # "all" is never dropped: with too few spans everywhere, `windows` would
        # be empty, `D.order[0]` undefined, and the top-level `fullQ(W())` would
        # throw before any handler was registered -- blanking the entire page
        # while the generator still exited 0.
        if days is not None and len(sub) < MIN_SPANS_PER_WINDOW:
            continue
        blk = _window_block(sub, states)
        blk["label"] = label
        windows[key] = blk

    # "all" is always present, so the emptiness check alone is not enough: a
    # two-span database would sail through and render a meaningless one-state
    # page. Refuse outright instead, with an actionable message.
    if "all" not in windows or len(path) < MIN_SPANS_PER_WINDOW:
        raise ValueError(
            f"not enough data to fit: {len(path)} spans after normalisation "
            f"(need at least {MIN_SPANS_PER_WINDOW}). Run collect.py and let "
            "some usage accumulate before building the explorer."
        )

    return {
        "states": states,
        "labels": [short_name(st, 26, titles) for st in states],
        "icons": [icons.get(st, "") for st in states],
        "isOff": [st in ALL_OFF_STATES for st in states],
        "windows": windows,
        "order": [k for k, _, _ in WINDOWS if k in windows],
        "priorA": float(m.prior_a),
        "priorB": float(m.prior_b),
        "device": device[:8],
        "gapThreshold": gap_threshold,
    }


CSS = """
:root{color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:#fff;color:#1a1a1a;
font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,sans-serif}
h1{font-size:1.35rem;margin:0 0 .15rem}
h2{font-size:1rem;margin:1.6rem 0 .5rem;padding-bottom:.25rem;border-bottom:2px solid #e3e6ea}
.sub{color:#5b6472;font-size:.85rem;margin:0 0 1rem}
.wrap{display:grid;grid-template-columns:290px minmax(0,1fr);gap:1.5rem;
max-width:1400px;margin:0 auto;padding:1.5rem 1.2rem 4rem}
@media(max-width:880px){.wrap{grid-template-columns:1fr}}
aside{position:sticky;top:1rem;align-self:start;max-height:calc(100vh - 2rem);
display:flex;flex-direction:column;gap:.6rem}
.panel{border:1px solid #e3e6ea;border-radius:9px;background:#fafbfc;padding:.7rem}
.panel h3{margin:0 0 .5rem;font-size:.78rem;text-transform:uppercase;
letter-spacing:.04em;color:#5b6472}
#list{overflow-y:auto;flex:1;min-height:180px}
.row{display:flex;align-items:center;gap:.4rem;padding:.16rem 0;font-size:.79rem}
.row .nm{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.row .sw{width:9px;height:9px;border-radius:2px;flex:none}
.ic{vertical-align:middle;border-radius:4px;margin-right:.3rem;flex:none}
.ic.em{display:inline-block;line-height:1;margin-right:.3rem}
thead th .ic{margin:0 0 2px}
.seg{display:flex;border:1px solid #cfd6de;border-radius:5px;overflow:hidden;flex:none}
.seg button{border:0;background:#fff;font:inherit;font-size:.66rem;padding:.09rem .3rem;
cursor:pointer;color:#5b6472;line-height:1.35}
.seg button+button{border-left:1px solid #cfd6de}
.seg button[aria-pressed=true]{background:#2b6cb0;color:#fff;font-weight:600}
.seg button.el[aria-pressed=true]{background:#b91c1c}
.seg button.hd[aria-pressed=true]{background:#94a3b8}
.swrow{display:flex;align-items:center;justify-content:space-between;gap:.5rem;
margin:.3rem 0}
.swlab{font-size:.74rem;color:#5b6472}
.seg.big button{font-size:.71rem;padding:.2rem .5rem}
.badge{font-size:.64rem;background:#fef3c7;border:1px solid #fcd34d;color:#92400e;
border-radius:4px;padding:.05rem .3rem;margin-left:.3rem}
.ctl{display:flex;flex-wrap:wrap;gap:.35rem;margin-bottom:.4rem}
.ctl button{border:1px solid #cfd6de;background:#fff;border-radius:5px;font:inherit;
font-size:.72rem;padding:.22rem .45rem;cursor:pointer}
.ctl button:hover{background:#eef2f6}
.ctl button[aria-pressed=true]{background:#2b6cb0;color:#fff;border-color:#2b6cb0;font-weight:600}
.kv{display:flex;flex-wrap:wrap;gap:.4rem}
.kv div{background:#fafbfc;border:1px solid #e3e6ea;border-radius:7px;
padding:.3rem .55rem;font-size:.72rem;color:#5b6472}
.kv b{display:block;font-size:.98rem;color:#1a1a1a}
table{border-collapse:collapse;font-size:.75rem;font-variant-numeric:tabular-nums}
th,td{border:1px solid #e3e6ea;padding:.2rem .4rem;text-align:right;white-space:nowrap}
thead th{background:#fafbfc;font-weight:600}
td.st,tbody th{text-align:left;font-weight:500}
.scroll{overflow:auto;max-height:520px}
.bar{height:11px;background:#2b6cb0;border-radius:2px;display:inline-block;vertical-align:middle}
.bar.off{background:#94a3b8}
.note{background:#fafbfc;border-left:3px solid #2b6cb0;padding:.6rem .85rem;
margin:.7rem 0;border-radius:0 6px 6px 0;font-size:.82rem;color:#3a4250}
.note.warn{border-left-color:#b45309}
.mut{color:#5b6472;font-size:.78rem}
.info{position:relative;display:inline-block;margin-left:.3rem;cursor:help;
color:#2b6cb0;font-size:.9rem;font-weight:400}
.info .pop{display:none;position:absolute;left:-.5rem;top:1.5em;width:355px;
z-index:60;background:#fff;border:1px solid #cfd6de;border-radius:8px;
padding:.75rem .9rem;box-shadow:0 8px 24px rgba(0,0,0,.15);font-size:.76rem;
line-height:1.5;font-weight:400;text-transform:none;letter-spacing:0;
color:#3a4250}
.info:hover .pop,.info:focus .pop,.info:focus-within .pop{display:block}
.info .pop code{background:#eef1f4;padding:.05rem .25rem;border-radius:3px}
tr.gw td{background:#ecfdf5} tr.tm td{background:#fef2f2}
.unlocks{display:flex;flex-wrap:wrap;gap:1rem}
.unlock{border:1px solid #e3e6ea;border-radius:8px;padding:.6rem .7rem;background:#fafbfc}
.unlock h4{margin:0 0 .35rem;font-size:.82rem}
.unlock table{font-size:.73rem} .unlock td{border:0;padding:.12rem .35rem}
details{border:1px solid #e3e6ea;border-radius:9px;padding:.7rem 1rem;margin-top:1.6rem;
background:#fafbfc}
details summary{cursor:pointer;font-weight:600;font-size:.95rem}
details ul{margin:.5rem 0 .3rem;padding-left:1.1rem;font-size:.85rem}
.topbar{display:flex;justify-content:space-between;align-items:flex-start;
gap:1rem;flex-wrap:wrap;margin-bottom:.5rem}
.topctl{display:flex;gap:.5rem;align-items:center;flex-wrap:wrap}
.pdfbtn{border:1px solid #cfd6de;background:#fff;border-radius:6px;font:inherit;
font-size:.78rem;padding:.28rem .6rem;cursor:pointer}
.pdfbtn:hover{background:#eef2f6}
.how{border:1px solid #e3e6ea;border-radius:9px;padding:.9rem 1.1rem;background:#fafbfc}
.how p{font-size:.88rem;margin:.5rem 0} .how details{margin-top:.8rem;background:#fff}
.how code{background:#eef1f4;padding:.05rem .25rem;border-radius:3px;font-size:.85em}

@media print{
  /* Save as PDF prints exactly what is on screen, with the current toggles. */
  @page{margin:14mm}
  aside,.topctl,.seg,input[type=range]{display:none!important}
  .wrap{display:block;max-width:none;padding:0}
  body{font-size:10pt}
  .scroll{max-height:none;overflow:visible}
  details{break-inside:avoid} details[open] summary~*{display:revert}
  h2{break-after:avoid} table{break-inside:auto} tr{break-inside:avoid}
  .note,.how{background:#fff}
  a[href^="#"]{color:inherit;text-decoration:none}
}
a.big{display:inline-block;margin-top:.4rem;background:#2b6cb0;color:#fff;
text-decoration:none;padding:.4rem .8rem;border-radius:6px;font-size:.85rem;font-weight:600}
svg{max-width:100%;height:auto;background:#fff}
input[type=range]{width:100%}
"""

JS = r"""
const D = DATA_JSON;
const K = D.states.length;

// The state list is shared; each window supplies its own T and N.
let win = D.order[0];
function W(){ return D.windows[win]; }

// full generator for a window, Gamma posterior mean (a+N_ij)/(b+T_i)
function fullQ(w){
  const Nm = Array.from({length:K},()=>new Float64Array(K));
  for (const [i,j,v] of w.N) Nm[i][j] = v;
  const Q = Array.from({length:K},()=>new Float64Array(K));
  for (let i=0;i<K;i++){
    const den = w.T[i] + D.priorB; let s = 0;
    for (let j=0;j<K;j++) if (i!==j){ const v = (Nm[i][j]+D.priorA)/den; Q[i][j]=v; s+=v; }
    Q[i][i] = -s;
  }
  return Q;
}
let Q0 = fullQ(W());

// ---- linear algebra ----------------------------------------------------
// Solve A X = B by Gaussian elimination with partial pivoting. B is n x m.
function solveMulti(A, B){
  const n = A.length, m = B[0].length;
  const M = A.map((r,i)=>Array.from(r).concat(Array.from(B[i])));
  for (let c=0;c<n;c++){
    let p=c; for (let r=c+1;r<n;r++) if (Math.abs(M[r][c])>Math.abs(M[p][c])) p=r;
    if (Math.abs(M[p][c]) < 1e-14) return null;         // singular
    [M[c],M[p]]=[M[p],M[c]];
    const d = M[c][c];
    for (let k=c;k<n+m;k++) M[c][k]/=d;
    for (let r=0;r<n;r++){
      if (r===c) continue;
      const f = M[r][c]; if (!f) continue;
      for (let k=c;k<n+m;k++) M[r][k]-=f*M[c][k];
    }
  }
  return M.map(r=>r.slice(n));
}

// Censored / watched chain: Q' = A - B D^-1 C. Exact -- the process observed
// only while inside `keep` is genuinely a CTMC with this generator.
function schur(Q, keep, drop){
  if (!drop.length) return keep.map(i=>Float64Array.from(keep.map(j=>Q[i][j])));
  const A = keep.map(i=>keep.map(j=>Q[i][j]));
  const B = keep.map(i=>drop.map(j=>Q[i][j]));
  const C = drop.map(i=>keep.map(j=>Q[i][j]));
  const Dd= drop.map(i=>drop.map(j=>Q[i][j]));
  const X = solveMulti(Dd, C);                 // X = D^-1 C
  if (!X) return null;
  return A.map((row,a)=>Float64Array.from(row.map((v,b)=>{
    let s=0; for (let d=0;d<drop.length;d++) s += B[a][d]*X[d][b];
    return v - s;
  })));
}

// pi Q = 0, sum pi = 1. Replace one row of Q^T with the normalisation.
function stationary(Q){
  const n = Q.length;
  if (n===1) return [1];
  const M = Array.from({length:n},(_,i)=>Array.from({length:n},(_,j)=>Q[j][i]));
  for (let j=0;j<n;j++) M[n-1][j]=1;
  const b = Array.from({length:n},(_,i)=>[i===n-1?1:0]);
  const x = solveMulti(M,b);
  if (!x) return null;
  let pi = x.map(r=>Math.max(0,r[0]));
  const s = pi.reduce((a,c)=>a+c,0);
  return s>0 ? pi.map(v=>v/s) : null;
}

// ---- model state -------------------------------------------------------
let mode = {};                       // index -> 'on' | 'hidden' | 'elim'
let units = 'time';                  // 'time' | 'prob'
let offMode = 'elim';                // 'elim' | 'on'   -- off & sleep states
let tailMode = 'all';                // 'all'  | 'top95'-- the long tail of apps
let dirty = false;                   // true once a state has been set by hand
let edgeMin = 0.05, matN = 14;

// The two switches are orthogonal and together define the whole mode vector.
// Flipping either rebuilds it from scratch, discarding per-state overrides --
// which is why we surface a "modified" badge once any have been made.
function applyPresets(){
  const w = W();
  mode = {};
  for (let i=0;i<K;i++) mode[i] = D.isOff[i] ? offMode : 'on';
  if (tailMode === 'top95'){
    const apps = [...Array(K).keys()].filter(i=>!D.isOff[i] && w.T[i] > 0)
                  .sort((a,b)=>w.T[b]-w.T[a]);
    const tot = apps.reduce((a,i)=>a+w.T[i],0);
    let c = 0;
    // Test BEFORE accumulating, matching normalize.apps_covering, which keeps
    // the app that crosses the threshold. Adding first hid one app too many --
    // and with a single dominant app it hid every one of them, blanking the
    // view entirely.
    for (const i of apps){ if (c/tot >= 0.95) mode[i] = 'hidden'; c += w.T[i]; }
  }
  dirty = false;
}
const defaultModes = applyPresets;

function compute(){
  const w = W();
  // A state can be absent from a shorter window. Its rates would then come
  // purely from the prior, so exclude it rather than invent behaviour.
  const absent = [];
  const elim = [], keep = [];
  for (let i=0;i<K;i++){
    if (w.T[i] <= 0){ absent.push(i); elim.push(i); continue; }
    (mode[i]==='elim' ? elim : keep).push(i);
  }
  if (!keep.length) return null;

  const Q = schur(Q0, keep, elim);
  if (!Q) return null;
  const n = keep.length;

  // rows of a censored generator must still sum to zero
  let worst = 0;
  for (let i=0;i<n;i++){ let s=0; for (let j=0;j<n;j++) s+=Q[i][j]; worst=Math.max(worst,Math.abs(s)); }
  if (worst > 1e-8) console.warn('censored generator rows sum to', worst);

  const pi = stationary(Q);
  if (!pi) return null;
  const q = Q.map((r,i)=>-r[i]);
  const P = Q.map((r,i)=>Float64Array.from(r.map((v,j)=> i===j ? 0 : (q[i]>0 ? v/q[i] : 0))));

  // seconds per day actually spent inside the kept set -- the denominator for
  // every "per day" figure, so they reflect real elapsed time
  const keptSec = keep.reduce((a,i)=>a+w.T[i],0);
  const secPerDay = keptSec / w.days;

  const shown = keep.map((g,i)=>i).filter(i=>mode[keep[i]]==='on');
  return {keep, elim, Q, pi, q, P, shown, secPerDay, keptSec, absent, w};
}

// ---- formatting --------------------------------------------------------
function fmtDur(s){
  if (!isFinite(s)) return '&infin;';
  if (s < 90) return s.toFixed(0)+'s';
  if (s < 5400) return (s/60).toFixed(1)+'m';
  return (s/3600).toFixed(1)+'h';
}
function fmtTimePerDay(sec){
  if (sec < 60) return sec.toFixed(0)+' s/day';
  if (sec < 5400) return (sec/60).toFixed(1)+' min/day';
  return (sec/3600).toFixed(2)+' h/day';
}
// pi in the chosen units
function fmtPi(p, M){
  return units==='prob' ? p.toFixed(4) : fmtTimePerDay(p*M.secPerDay);
}
// a transition cell: conditional probability, or absolute frequency per day
function fmtEdge(i, j, M){
  if (units==='prob') return M.P[i][j] >= 0.005 ? M.P[i][j].toFixed(2) : null;
  const perDay = M.pi[i]*M.Q[i][j]*M.secPerDay;
  return perDay >= 0.05 ? perDay.toFixed(1) : null;
}
function icon(gi, px){
  const v = D.icons[gi];
  if (!v) return '';
  if (v.startsWith('data:')) return `<img class="ic" src="${v}" width="${px}" height="${px}" alt="">`;
  return `<span class="ic em" style="font-size:${px-2}px">${v}</span>`;
}
const COLORS = ['#2b6cb0','#dd6b20','#38a169','#805ad5','#d53f8c','#319795',
  '#b7791f','#e53e3e','#4c51bf','#2c7a7b','#97266d','#276749'];
function color(gi){ return D.isOff[gi] ? '#94a3b8' : COLORS[gi % COLORS.length]; }

// ---- rendering ---------------------------------------------------------
function renderList(){
  const el = document.getElementById('list');
  const w = W();
  const order = [...Array(K).keys()].filter(i=>w.T[i]>0)
                 .sort((a,b)=>w.T[b]-w.T[a]);
  el.innerHTML = order.map(i=>`
    <div class="row">
      <span class="sw" style="background:${color(i)}"></span>
      ${icon(i,16)}
      <span class="nm" title="${esc(D.states[i])}">${esc(D.labels[i])}</span>
      <span class="seg">
        <button data-i="${i}" data-m="on"     aria-pressed="${mode[i]==='on'}">on</button>
        <button data-i="${i}" data-m="hidden" class="hd" aria-pressed="${mode[i]==='hidden'}">hide</button>
        <button data-i="${i}" data-m="elim"   class="el" aria-pressed="${mode[i]==='elim'}">elim</button>
      </span>
    </div>`).join('');
  el.querySelectorAll('button').forEach(b=>b.onclick=()=>{
    mode[+b.dataset.i] = b.dataset.m; dirty = true; render();
  });
}

function renderSummary(M){
  const w = M.w;
  const onCount = M.shown.length, hid = M.keep.length - onCount;
  document.getElementById('kv').innerHTML = `
    <div>window<b>${w.label}</b></div>
    <div>days<b>${w.days.toFixed(1)}</b></div>
    <div>transitions<b>${w.nTrans.toLocaleString()}</b></div>
    <div>shown<b>${onCount}</b></div>
    <div>hidden<b>${hid}</b></div>
    <div>eliminated<b>${M.elim.length - M.absent.length}</b></div>
    <div>kept time<b>${fmtTimePerDay(M.secPerDay)}</b></div>`;
  document.getElementById('range').textContent =
    `${w.start} - ${w.end}  (${w.days.toFixed(1)} days, ${w.nTrans.toLocaleString()} transitions)`;
  document.getElementById('absent').textContent = M.absent.length
    ? `${M.absent.length} state${M.absent.length>1?'s':''} unused in this window and excluded.` : '';

  // The static report warns below 10 transitions per free rate; this page must
  // too. With every state on and a short window it can reach ~0.2, i.e. the
  // individual rates are almost entirely prior.
  // Derived here rather than shipped in the payload: one implementation, and
  // it tracks the kept set, so eliminating states updates it.
  const K2 = M.keep.length * (M.keep.length - 1);
  const pr = K2 ? w.nTrans / K2 : Infinity;
  document.getElementById('det').innerHTML = pr >= 10 ? '' :
    `<div class="note warn"><b>Under-determined: ${pr.toFixed(2)} observed
     transitions per free rate.</b> This window has ${w.nTrans.toLocaleString()}
     transitions against ${K2.toLocaleString()} rates, well under the ~10-per-rate
     rule of thumb, so individual rates are dominated by the Gamma prior
     (a=${D.priorA.toFixed(4)} per cell). Read &pi; and the strongest transitions;
     do not read individual weak cells. Narrowing the state set or widening the
     window both improve this.</div>`;
}

function renderPi(M){
  const rows = [...M.shown].sort((a,b)=>M.pi[b]-M.pi[a]);
  const mx = rows.length ? M.pi[rows[0]] : 1;
  const shownSec = rows.reduce((a,i)=>a+M.pi[i]*M.secPerDay,0);
  let h = `<table><thead><tr><th>state</th><th>${units==='prob'?'&pi;':'time / day'}</th>
    <th>mean hold</th><th>${units==='prob'?'&nu; (visits)':'visits / day'}</th><th></th></tr></thead><tbody>`;
  for (const i of rows){
    const gi = M.keep[i];
    const visitsPerDay = M.pi[i]*M.q[i]*M.secPerDay;
    const nu = units==='prob' ? (M.pi[i]*M.q[i]/M.pi.reduce((a,p,k)=>a+p*M.q[k],0)).toFixed(4)
                              : visitsPerDay.toFixed(1);
    h += `<tr><td class="st">${icon(gi,18)}${esc(D.labels[gi])}</td>
      <td>${fmtPi(M.pi[i],M)}</td>
      <td>${fmtDur(M.q[i]>0?1/M.q[i]:Infinity)}</td>
      <td>${nu}</td>
      <td style="width:130px;text-align:left"><span class="bar${D.isOff[gi]?' off':''}"
        style="width:${Math.max(1,120*M.pi[i]/mx)}px"></span></td></tr>`;
  }
  h += '</tbody></table>';
  document.getElementById('pi').innerHTML = h;
  document.getElementById('piNote').innerHTML = units==='time'
    ? `Displayed states account for <b>${fmtTimePerDay(shownSec)}</b> of the
       <b>${fmtTimePerDay(M.secPerDay)}</b> retained by the model.
       &ldquo;Per day&rdquo; means per real elapsed day across ${M.w.days.toFixed(1)} days.`
    : `&pi; is the fraction of <i>retained</i> time and sums to 1 over all
       kept states (shown + hidden), not over the shown ones alone.`;
}

function renderMatrix(M){
  const rows = [...M.shown].sort((a,b)=>M.pi[b]-M.pi[a]).slice(0,matN);
  let h = `<table><thead><tr><th>from \\ to</th>`;
  h += rows.map(j=>`<th title="${esc(D.states[M.keep[j]])}">${icon(M.keep[j],15)}<br>${esc(D.labels[M.keep[j]].slice(0,9))}</th>`).join('') + '</tr></thead><tbody>';
  for (const i of rows){
    h += `<tr><th>${icon(M.keep[i],16)}${esc(D.labels[M.keep[i]].slice(0,16))}</th>`;
    const vals = rows.map(j=> i===j ? -1 : (units==='prob'? M.P[i][j] : M.pi[i]*M.Q[i][j]*M.secPerDay));
    const mx = Math.max(...vals.filter(v=>v>=0), 1e-9);
    for (let c=0;c<rows.length;c++){
      const j = rows[c];
      if (i===j){ h += `<td style="background:#eef1f4"></td>`; continue; }
      const txt = fmtEdge(i,j,M);
      const a = Math.min(0.85, vals[c]/mx);
      h += txt ? `<td style="background:rgba(43,108,176,${a.toFixed(3)})">${txt}</td>`
               : `<td class="mut">&middot;</td>`;
    }
    h += '</tr>';
  }
  document.getElementById('mat').innerHTML = h + '</tbody></table>';
  document.getElementById('matNote').innerHTML = units==='prob'
    ? `P(i&rarr;j): given that I leave i, the chance the next state is j. Rows sum
       to 1 across <i>all</i> kept states, so a truncated view sums to less.
       Diagonal is zero by construction.`
    : `Expected number of i&rarr;j switches per real day.`;
}

function renderGraph(M){
  const rows = [...M.shown].sort((a,b)=>M.pi[b]-M.pi[a]).slice(0,12);
  // Wider than tall, and R leaves a generous margin: labels sit OUTSIDE the
  // ring, so the widest one must still fit inside the viewBox.
  const W=880,H=580,cx=W/2,cy=H/2,R=Math.min(W,H)/2-108;
  const ang = rows.map((_,k)=> -Math.PI/2 + 2*Math.PI*k/rows.length);
  const pos = ang.map(t=>[cx+R*Math.cos(t), cy+R*Math.sin(t)]);
  const mxPi = Math.max(...rows.map(i=>M.pi[i]));
  // radii are needed by the edge pass, so compute them before drawing anything
  const rad = rows.map(i=>9 + 22*Math.sqrt(M.pi[i]/mxPi));
  const GAP = 4;

  // markerUnits="userSpaceOnUse" keeps the arrowhead a fixed size instead of
  // scaling with stroke-width, so the trim distance below is exact for every
  // edge. refX sits on the tip, so the tip lands exactly on the path end.
  let s = `<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">
    <defs><marker id="ar" viewBox="0 0 8 8" refX="8" refY="4"
      markerUnits="userSpaceOnUse" markerWidth="9" markerHeight="9"
      orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#64748b"/></marker></defs>`;

  for (let a=0;a<rows.length;a++) for (let b=0;b<rows.length;b++){
    if (a===b) continue;
    const p = M.P[rows[a]][rows[b]];
    if (p < edgeMin) continue;
    const [x1,y1]=pos[a],[x2,y2]=pos[b];
    const mx=(x1+x2)/2, my=(y1+y2)/2;
    const qx=mx+(y2-y1)*0.13, qy=my-(x2-x1)*0.13;   // bezier control point

    // A quadratic bezier leaves P0 along (Q-P0) and arrives at P2 along (P2-Q),
    // so trimming along those tangents puts both ends on the circle rims.
    const dx=qx-x1, dy=qy-y1, dl=Math.hypot(dx,dy)||1;
    const sx=x1+dx/dl*(rad[a]+GAP), sy=y1+dy/dl*(rad[a]+GAP);
    const ux=x2-qx, uy=y2-qy, ul=Math.hypot(ux,uy)||1;
    const ex=x2-ux/ul*(rad[b]+GAP), ey=y2-uy/ul*(rad[b]+GAP);

    s += `<path d="M${sx.toFixed(1)},${sy.toFixed(1)} Q${qx.toFixed(1)},${qy.toFixed(1)} ${ex.toFixed(1)},${ey.toFixed(1)}"
      fill="none" stroke="#64748b" stroke-opacity="${(0.2+0.6*p).toFixed(2)}"
      stroke-width="${(0.6+5*p).toFixed(2)}" marker-end="url(#ar)"/>`;
  }

  rows.forEach((i,k)=>{
    const gi=M.keep[i], [x,y]=pos[k], r=rad[k];
    const lab = units==='prob' ? (M.pi[i]*100).toFixed(1)+'%'
                               : fmtTimePerDay(M.pi[i]*M.secPerDay).replace('/day','');
    const iv = D.icons[gi], ip = Math.max(13, r*1.15);
    s += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${r.toFixed(1)}"
        fill="${color(gi)}" fill-opacity="${iv?0.18:0.75}" stroke="#1a1a1a" stroke-width="1"/>`;
    if (iv && iv.startsWith('data:'))
      s += `<image href="${iv}" x="${(x-ip/2).toFixed(1)}" y="${(y-ip/2).toFixed(1)}"
             width="${ip.toFixed(1)}" height="${ip.toFixed(1)}" preserveAspectRatio="xMidYMid meet"/>`;
    else if (iv)
      s += `<text x="${x.toFixed(1)}" y="${(y+ip*0.35).toFixed(1)}" text-anchor="middle"
             font-size="${(ip*0.9).toFixed(0)}">${iv}</text>`;

    // Push the label radially outward, clear of the node and of the arrows
    // converging on it. Text stays horizontal; only its anchor rotates, so the
    // side of the label nearest the ring is the side that grows outward.
    const ux = Math.cos(ang[k]), uy = Math.sin(ang[k]);
    const lx = x + (r + 8) * ux, ly = y + (r + 8) * uy;
    const anchor = ux > 0.30 ? "start" : (ux < -0.30 ? "end" : "middle");
    let y1, y2;
    if (uy < -0.30)      { y1 = ly - 12; y2 = ly - 2;  }   // above the ring
    else if (uy > 0.30)  { y1 = ly + 11; y2 = ly + 21; }   // below it
    else                 { y1 = ly - 3;  y2 = ly + 8;  }   // level with it
    s += `<text x="${lx.toFixed(1)}" y="${y1.toFixed(1)}" text-anchor="${anchor}"
        font-size="11" font-weight="600" fill="#1a1a1a">${esc(D.labels[gi].slice(0,18))}</text>
      <text x="${lx.toFixed(1)}" y="${y2.toFixed(1)}" text-anchor="${anchor}"
        font-size="9" fill="#5b6472">${lab} &middot; ${fmtDur(1/M.q[i])}</text>`;
  });
  document.getElementById('graph').innerHTML = s + '</svg>';
}

// App Store titles are fetched over the network and controlled by whoever
// publishes the app; report.py escapes every label, this file did not.
function esc(t){
  return String(t).replace(/[&<>"']/g, c =>
    ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function labelOf(st){
  const i = D.states.indexOf(st);
  return i<0 ? esc(st) : `${icon(i,16)}${esc(D.labels[i])}`;
}

// Empirical, from raw counts -- deliberately NOT affected by the toggles.
function renderSession(){
  const S = W().session;

  const gw = S.exit.filter(r=>r.kind==='gateway');
  const tm = S.exit.filter(r=>r.kind==='terminal').reverse();
  let h = `<table><thead><tr><th>app</th><th>exits</th><th>&rarr; off</th>
    <th>rate</th><th>95% CI</th><th>then usually</th></tr></thead><tbody>`;
  const show = [...gw, ...S.exit.filter(r=>!r.kind).slice(0,6), ...tm];
  for (const r of show){
    const cls = r.kind==='gateway' ? 'gw' : (r.kind==='terminal' ? 'tm' : '');
    h += `<tr class="${cls}"><td class="st">${labelOf(r.s)}</td>
      <td>${r.n}</td><td>${r.k}</td><td><b>${(100*r.rate).toFixed(1)}%</b></td>
      <td class="mut">[${(100*r.lo).toFixed(1)}, ${(100*r.hi).toFixed(1)}]</td>
      <td class="st mut">${r.dest.map(d=>esc(D.labels[D.states.indexOf(d[0])]||d[0]))
        .slice(0,2).join(', ')}</td></tr>`;
  }
  document.getElementById('gateway').innerHTML = h+'</tbody></table>';
  document.getElementById('gwN').textContent =
    `${gw.length} gateway, ${tm.length} terminal`;

  let u = '<div class="unlocks">';
  for (const [st,d] of Object.entries(S.unlock)){
    u += `<div class="unlock"><h4>${labelOf(st)} <span class="mut">
      &mdash; ${d.n} unlocks</span></h4><table><tbody>`;
    for (const x of d.dest){
      u += `<tr><td class="st">${labelOf(x.state)}</td>
        <td>${x.n}</td><td><b>${(100*x.p).toFixed(0)}%</b></td>
        <td style="width:120px;text-align:left"><span class="bar"
          style="width:${Math.max(2,110*x.p).toFixed(0)}px"></span></td></tr>`;
    }
    u += '</tbody></table></div>';
  }
  document.getElementById('unlock').innerHTML = u+'</div>';

  const c = S.chi2;
  document.getElementById('chi').innerHTML = !c ? '' :
    `&chi;<sup>2</sup> = ${c.chi2.toFixed(1)}, dof ${c.dof}, p =
     ${c.p.toExponential(1)} across ${c.apps} apps &mdash; <b>${c.p<0.05
     ? 'what you open depends on how long the phone was off'
     : 'no detectable dependence on how long the phone was off'}</b>.`;
}

function render(){
  const M = compute();
  const err = document.getElementById('err');
  renderList();                     // always: the click must register visibly
  if (!M){
    err.textContent = 'No solution: too few states kept, or the remaining chain '
                    + 'is disconnected. Turn a state back on.';
    // Clear rather than leave the previous model's numbers under an error.
    for (const id of ['pi','piNote','mat','matNote','graph','kv','absent'])
      document.getElementById(id).innerHTML = '';
    return;
  }
  err.textContent='';
  renderSummary(M); renderPi(M); renderMatrix(M); renderGraph(M);
  renderSession();
  document.querySelectorAll('[data-u]').forEach(b=>
    b.setAttribute('aria-pressed', b.dataset.u===units));
  document.querySelectorAll('[data-off]').forEach(b=>
    b.setAttribute('aria-pressed', b.dataset.off===offMode));
  document.querySelectorAll('[data-tail]').forEach(b=>
    b.setAttribute('aria-pressed', b.dataset.tail===tailMode));
  document.querySelectorAll('[data-win]').forEach(b=>
    b.setAttribute('aria-pressed', b.dataset.win===win));
  document.getElementById('dirty').innerHTML =
    dirty ? '<span class="badge">edited</span>' : '';
}

// ---- wiring -------------------------------------------------------------
document.addEventListener('DOMContentLoaded',()=>{
  defaultModes();
  document.querySelectorAll('[data-u]').forEach(b=>
    b.onclick=()=>{ units = b.dataset.u; render(); });
  document.querySelectorAll('[data-off]').forEach(b=>
    b.onclick=()=>{ offMode = b.dataset.off; applyPresets(); render(); });
  document.querySelectorAll('[data-tail]').forEach(b=>
    b.onclick=()=>{ tailMode = b.dataset.tail; applyPresets(); render(); });
  document.querySelectorAll('[data-win]').forEach(b=>
    b.onclick=()=>{ win = b.dataset.win; Q0 = fullQ(W()); applyPresets(); render(); });
  document.getElementById('pdf').onclick = ()=>window.print();
  const es=document.getElementById('edge');
  es.oninput=()=>{ edgeMin=+es.value/100;
    document.getElementById('edgeV').textContent=edgeMin.toFixed(2); render(); };
  const ms=document.getElementById('matn');
  ms.oninput=()=>{ matN=+ms.value;
    document.getElementById('matnV').textContent=matN; render(); };
  render();
});
"""


def build_html(db: Path, *, gap_threshold: float, coverage: float | None) -> str:
    d = build_payload(db, gap_threshold=gap_threshold, coverage=coverage)
    payload = json.dumps(d, separators=(",", ":")).replace("</", "<\\/")
    win_buttons = "".join(
        f'<button data-win="{k}">{d["windows"][k]["label"]}</button>'
        for k in d["order"]
    )
    return f"""<!doctype html><meta charset="utf-8">
<title>Phone usage CTMC &mdash; explorer</title>
<style>{CSS}</style>
<div class="wrap">
<aside>
  <div class="panel">
    <h3>View</h3>
    <div class="swrow">
      <span class="swlab">Units</span>
      <span class="seg big">
        <button data-u="time">time</button>
        <button data-u="prob">probability</button>
      </span>
    </div>
    <div class="swrow">
      <span class="swlab">Off &amp; sleep</span>
      <span class="seg big">
        <button data-off="elim" class="el">eliminate</button>
        <button data-off="on">include</button>
      </span>
    </div>
    <div class="swrow">
      <span class="swlab">Long tail<span id="dirty"></span></span>
      <span class="seg big">
        <button data-tail="all">show all</button>
        <button data-tail="top95" class="hd">top 95%</button>
      </span>
    </div>
  </div>
  <div class="panel" style="display:flex;flex-direction:column;min-height:0;flex:1">
    <h3>States &mdash; on / hide / eliminate<span class="info" tabindex="0"
      role="note" aria-label="How hide and eliminate differ">&#9432;<span class="pop">
      <b>Hidden</b> states stay in the model and are only left out of the
      display. <b>Eliminated</b> states are removed from the model by the Schur
      complement <code>Q&prime; = A &minus; B D<sup>&minus;1</sup> C</code>, which
      re-routes every <i>i&nbsp;&rarr;&nbsp;removed&nbsp;&rarr;&nbsp;k</i> path as
      a direct <i>i&nbsp;&rarr;&nbsp;k</i> and folds round trips back into the
      source, so holding times lengthen. Both are exact and neither refits
      anything.<br><br>
      &pi; is identical under the two &mdash; the stationary distribution of a
      censored chain is just &pi; restricted and renormalised &mdash; so what
      changes is the <i>dynamics</i>: P and the mean holding times, not the
      ranking.<br><br>
      <b>Eliminating discards time.</b> The removed states' time leaves the
      model, so per-day figures are relative to the time actually retained
      (&ldquo;kept time&rdquo;), not to a 24-hour day. Off states are eliminated by
      default, which is why the totals come to roughly the daily screen-on
      time.</span></span></h3>
    <div id="list"></div>
  </div>
  <div class="panel">
    <h3>Display</h3>
    <label class="mut">min edge P <span id="edgeV">0.05</span></label>
    <input type="range" id="edge" min="0" max="50" value="5">
    <label class="mut">matrix size <span id="matnV">14</span></label>
    <input type="range" id="matn" min="4" max="30" value="14">
  </div>
</aside>

<main>
  <div class="topbar">
    <div>
      <h1>Phone usage &mdash; continuous-time Markov chain</h1>
      <p class="sub"><b id="range"></b><br>
        {len(d['states'])} states &middot; device {d['device']}&hellip; &middot;
        gap threshold {d['gapThreshold']:.0f}s &middot;
        <a href="#how">How it works</a></p>
    </div>
    <div class="topctl">
      <span class="seg big" id="winsel">{win_buttons}</span>
      <button id="pdf" class="pdfbtn">Save as PDF</button>
    </div>
  </div>
  <div class="kv" id="kv"></div>
  <p class="mut" id="absent"></p>
  <div id="det"></div>
  <p id="err" style="color:#b91c1c"></p>

  <h2>Flow graph</h2>
  <div id="graph"></div>
  <p class="mut">Node area &prop; &pi;, edge width &prop; P(i&rarr;j), edges below the
     threshold dropped. Node labels show &pi; and mean holding time.
     Off states are eliminated by default, which removes every off&rarr;app edge;
     switch <i>Off &amp; sleep</i> to <b>include</b> to see what you open the
     phone to.</p>

  <h2>Transitions</h2>
  <div class="scroll" id="mat"></div>
  <p class="mut" id="matNote"></p>

  <h2>Gateway and terminal apps <span class="mut" id="gwN"></span></h2>
  <p class="mut">How often leaving an app means the screen goes off.
     <b>Gateway</b> apps hand you on to another app instead of ending the
     session; <b>terminal</b> apps are the last thing before you put the phone
     down. Empirical, from raw counts &mdash; unaffected by the toggles.</p>
  <div class="scroll" id="gateway"></div>

  <h2>What you open your phone to</h2>
  <p class="mut">P(first app | the phone was off), split by how long it had
     been off.</p>
  <div id="unlock"></div>
  <p class="mut" id="chi"></p>

  <h2>Stationary distribution</h2>
  <div class="scroll" id="pi"></div>
  <p class="mut" id="piNote"></p>

  <h2 id="how">How it works</h2>
  <div class="how">
    <p><b>The data.</b> Apple Screen Time records which app is in the
    foreground and for how long. iOS syncs that to this Mac, and a scheduled
    job copies it into a local database once a day. That is the entire input:
    app identifiers and time intervals. No content, no keystrokes, no location.
    Gaps longer than the threshold (60 seconds by default) are treated as the
    screen being off; shorter ones are folded into whichever app you were last
    in, since they are usually just switching overhead.</p>

    <p><b>The states.</b> Each app is a state. Added to those are three
    screen-off states split by duration (under 90 minutes, 90 minutes to
    6 hours, and over 6 hours &mdash; sleep), and <i>Home &amp; lock screen</i>,
    which groups the iOS shell you pass through between apps.</p>

    <p><b>The model.</b> A continuous-time Markov chain says: you sit in one
    state for a random length of time, then jump to a different one. Two things
    describe it completely &mdash; how long you tend to stay in each state, and
    where you go when you leave. It suits this data because the recording is
    exactly that shape: a sequence of apps with known switch times. Because
    every jump is observed, fitting is a direct calculation, not a search.</p>

    <p><b>What it gives you.</b> The probability of each destination given that
    you leave a state ("when I put down Messages, what do I open next"), the
    long-run share of the day spent in each state, and the mean time you stay
    there. Switching apps is treated as an event, so the model describes both
    how often jumps happen and where they go.</p>

    <details>
      <summary>Longer, more technical</summary>
      <p>The chain is described by a generator matrix <code>Q</code>. Off the
      diagonal, <code>q_ij</code> is the rate of jumping from state i to state
      j; the diagonal is <code>q_ii = -&Sigma;_j q_ij</code>. Time spent in i
      before jumping is Exponential with rate <code>q_i = -q_ii</code>, so the
      mean holding time is <code>1/q_i</code>, and the destination is drawn
      independently of how long you stayed, with probability
      <code>P_ij = q_ij / q_i</code>. That <code>P</code> is the
      <b>embedded jump chain</b>.</p>

      <p><b>Fitting.</b> The path is fully observed, so the maximum likelihood
      estimate is closed form: <code>q_ij = N_ij / T_i</code>, where
      <code>N_ij</code> counts observed i&rarr;j jumps and <code>T_i</code> is
      total time in i. The first and last intervals of a window are censored;
      they contribute their duration to <code>T_i</code> but no jump to
      <code>N_ij</code>, which is the exact likelihood rather than an
      approximation. A conjugate Gamma prior regularises it, giving posterior
      mean <code>(a + N_ij)/(b + T_i)</code>; <code>a</code> is scaled as
      <code>1/(K-1)</code> so total prior mass per row stays at one
      pseudo-transition however many states there are.</p>

      <p><b>Derived quantities.</b> The stationary distribution solves
      <code>&pi;Q = 0</code> with <code>&Sigma;&pi; = 1</code>;
      <code>&pi;_i</code> is the long-run <i>fraction of time</i> in i, which
      differs from <code>&nu;</code>, the fraction of <i>visits</i>
      (<code>&pi;_i &prop; &nu;_i / q_i</code>).
      <code>P(t) = exp(Qt)</code> answers "where am I t minutes from now" and
      has a nonzero diagonal, unlike the embedded <code>P</code>. Removing a
      state uses the Schur complement
      <code>Q&prime; = A - B D<sup>-1</sup> C</code>, the generator of the
      process watched only while inside the kept states.</p>

      <p><b>Where it breaks.</b> A CTMC forces exponential holding times, and
      that assumption fails here: app sessions are heavy-tailed, while sleep is
      far too regular. The report tests this per state. Phone use is also
      strongly circadian, so a single <code>Q</code> is a time-average rather
      than a mechanism. And because only foreground apps are recorded, any
      period the phone did not sync is indistinguishable from the screen being
      off, which inflates the off states.</p>
    </details>
  </div>

  <details>
    <summary>Full statistical report &mdash; is this model trustworthy?</summary>
    <p class="mut">This page is the interactive view. The static report holds the
    things that need the raw holding times or a matrix exponential, and so are
    not recomputed live:</p>
    <ul>
      <li><b>Holding-time diagnostics</b> &mdash; per-state survival curves and a
          KS test against the fitted exponential. This is where the CTMC's core
          assumption is checked, and it largely fails.</li>
      <li><b>P(t) = expm(Qt)</b> &mdash; "where am I t minutes from now", which
          is a different question from the embedded chain above.</li>
      <li><b>Sampled 24-hour days</b> drawn beside a real one.</li>
      <li><b>Caveats</b> &mdash; lumpability, the invisible home screen, and why
          unsynced time inflates the off states.</li>
    </ul>
    <a class="big" href="report.html">Open the full report &rarr;</a>
  </details>
</main>
</div>
<script>const DATA_JSON={payload};\n{JS}</script>
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=PROJECT / "data" / "events.sqlite")
    p.add_argument("--out", type=Path, default=PROJECT / "out" / "index.html")
    p.add_argument("--gap-threshold", type=float, default=60.0)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--coverage", type=float, default=None)
    a = p.parse_args(argv)

    # Same Full Disk Access interpreter as the collector, so the same
    # constraint applies to a user-supplied --out.
    a.out = guard_write_path(a.out, (DATA_DIR, OUT_DIR))
    secure_dir(a.out.parent)
    a.out.write_text(
        build_html(a.db, gap_threshold=a.gap_threshold, coverage=a.coverage),
        encoding="utf-8",
    )
    secure_file(a.out)          # a rendered report is real usage data
    print(f"wrote {a.out}  ({a.out.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
report.py — render a self-contained offline HTML report (spec section 4).

Everything is inlined: SVG figures, CSS, no scripts, no network. The output
file can be opened directly in a browser and is safe to move around.

    python report.py                       # 95%-coverage model
    python report.py --all-states          # every observed app, no OTHER
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import io
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # no display, no window server
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from phone_ctmc.ctmc import CTMC, DegenerateChainError, fit_ctmc
from phone_ctmc.icons import load_icons
from phone_ctmc.names import short_name
from phone_ctmc.diagnostics import check_holding_times, holding_times, survival_curve
from phone_ctmc.normalize import ALL_OFF_STATES, Span, load_spans, normalize

from phone_ctmc.paths import DATA_DIR, OUT_DIR, PROJECT, guard_write_path, secure_dir, secure_file

FG, GRID = "#1a1a1a", "#d8d8d8"
ACCENT = "#2b6cb0"
OFF_COLOR = "#94a3b8"

# Deterministic SVG element ids. Without this, matplotlib randomises them per
# run and every regeneration of the committed demo is a ~3,000-line diff.
plt.rcParams["svg.hashsalt"] = "phone-ctmc"
plt.rcParams.update({
    "figure.facecolor": "none", "axes.facecolor": "none",
    "savefig.facecolor": "none", "svg.fonttype": "none",
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": FG,
    "text.color": FG, "xtick.color": FG, "ytick.color": FG,
})


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

_STORE_TITLES: dict[str, str] | None = None


def short(s: str, n: int = 26) -> str:
    """The name as it appears on the phone, truncated for display."""
    global _STORE_TITLES
    if _STORE_TITLES is None:
        try:
            from phone_ctmc.icons import load_store_titles

            _STORE_TITLES = load_store_titles()
        except Exception:
            _STORE_TITLES = {}
    return short_name(s, n, _STORE_TITLES)


def dur(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "inf"
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.1f}h"


def fig_svg(fig) -> str:
    buf = io.StringIO()
    # metadata={"Date": None} suppresses matplotlib's <dc:date> stamp, which
    # would otherwise record local wall-clock time in every committed figure.
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True,
                metadata={"Date": None})
    plt.close(fig)
    svg = buf.getvalue()
    return svg[svg.index("<svg"):]


def is_off(s: str) -> bool:
    return s in ALL_OFF_STATES


_ICONS: dict[str, str] | None = None


def ico(state: str, px: int = 16) -> str:
    """Inline icon for a state: a data-URI <img>, an emoji, or nothing.

    Reads only the local cache written by icons.py; never touches the network,
    and degrades to a bare text label when no cache exists.
    """
    global _ICONS
    if _ICONS is None:
        _ICONS = load_icons()
    v = _ICONS.get(state, "")
    if not v:
        return ""
    if v.startswith("data:"):
        return (f'<img src="{v}" width="{px}" height="{px}" alt="" '
                f'style="vertical-align:middle;border-radius:4px;margin-right:.3rem">')
    return (f'<span style="display:inline-block;line-height:1;margin-right:.3rem;'
            f'font-size:{px-2}px">{v}</span>')


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

def fig_stationary(m: CTMC, top: int = 22) -> str:
    pi = m.stationary()
    order = np.argsort(-pi)[:top]
    labels = [short(m.states[i]) for i in order]
    vals = pi[order]
    fig, ax = plt.subplots(figsize=(7.5, 0.26 * len(order) + 1))
    colors = [OFF_COLOR if is_off(m.states[i]) else ACCENT for i in order]
    ax.barh(range(len(order)), vals, color=colors)
    ax.set_yticks(range(len(order)), labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("stationary probability  (log scale)")
    for j, v in enumerate(vals):
        hrs = v * 24
        txt = f"{hrs*60:.0f} min/day" if hrs < 1 else f"{hrs:.1f} h/day"
        ax.text(v * 1.15, j, txt, va="center", fontsize=7.5)
    ax.set_xlim(vals.min() * 0.5, vals.max() * 6)
    ax.grid(axis="x", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig_svg(fig)


def fig_graph(m: CTMC, top: int = 11, edge_min: float = 0.05) -> str:
    """Directed graph: node size ~ pi, edge width ~ P_ij, weak edges dropped."""
    pi = m.stationary()
    P = m.embedded()
    mh = m.mean_holding
    keep = list(np.argsort(-pi)[:top])

    G = nx.DiGraph()
    for i in keep:
        G.add_node(i)
    for i in keep:
        for j in keep:
            if i != j and P[i, j] >= edge_min:
                G.add_edge(i, j, w=P[i, j])

    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    pos = nx.spring_layout(G, seed=3, k=1.5, iterations=250)
    sizes = [3000 * pi[i] / pi[keep].max() + 260 for i in keep]
    nx.draw_networkx_nodes(
        G, pos, nodelist=keep, node_size=sizes,
        node_color=[OFF_COLOR if is_off(m.states[i]) else "#bcd4ee" for i in keep],
        edgecolors=ACCENT, linewidths=1.1, ax=ax,
    )
    widths = [3.6 * G[u][v]["w"] for u, v in G.edges()]
    nx.draw_networkx_edges(
        G, pos, width=widths, edge_color="#6b7280", alpha=0.55,
        arrowsize=9, connectionstyle="arc3,rad=0.08",
        node_size=sizes, ax=ax,
    )
    nx.draw_networkx_labels(
        G, pos, {i: f"{short(m.states[i], 16)}\n{dur(mh[i])}" for i in keep},
        font_size=7, ax=ax,
    )
    nx.draw_networkx_edge_labels(
        G, pos, {(u, v): f"{G[u][v]['w']:.2f}" for u, v in G.edges()},
        font_size=5.6, label_pos=0.42, rotate=False, ax=ax,
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.65),
    )
    ax.set_axis_off()
    ax.set_title(
        f"Node size ~ pi, edge width ~ P(i->j), edges below {edge_min:.2f} dropped.\n"
        "Node label shows mean holding time.", fontsize=8,
    )
    return fig_svg(fig)


def fig_survival(path: Sequence[Span], n: int = 6) -> str:
    """Empirical survival on log-y. An exponential is a straight line."""
    ht = holding_times(path)
    checks = [c for c in check_holding_times(path)
              if c.n >= 20 and not c.duration_defined][:n]
    if not checks:
        # A sparse first week has no state with enough sojourns to plot.
        # plt.subplots(0, 3) raises, so say so instead of crashing.
        fig, ax = plt.subplots(figsize=(7, 1.2))
        ax.text(0.5, 0.5, "not enough data yet: no state has 20+ completed sojourns",
                ha="center", va="center", fontsize=9, color=FG)
        ax.set_axis_off()
        return fig_svg(fig)
    ncol = 3
    nrow = int(np.ceil(len(checks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9, 2.5 * nrow), squeeze=False)
    for ax, c in zip(axes.ravel(), checks):
        t, s = survival_curve(ht[c.state])
        ax.step(t, s, where="post", color=ACCENT, lw=1.4, label="empirical")
        grid = np.linspace(t.min(), t.max(), 100)
        ax.plot(grid, np.exp(-grid / c.mean), "--", color="#b91c1c", lw=1.1,
                label="fitted Exp")
        ax.set_yscale("log")
        ax.set_ylim(max(1e-3, s.min() * 0.7), 1.2)
        ax.set_title(f"{short(c.state, 20)}  CV={c.cv:.2f}", fontsize=8)
        ax.set_xlabel("holding time (s)")
        ax.grid(alpha=0.22)
        ax.legend(fontsize=6, frameon=False)
    for ax in axes.ravel()[len(checks):]:
        ax.set_axis_off()
    fig.tight_layout()
    return fig_svg(fig)


MAX_TIMELINE_SPANS = 2000


def _timeline(ax, spans: Sequence[Span], t0: float, cmap: dict, label: str):
    # One broken_barh per state rather than one barh per span. With a sparse
    # fit the mean holding time collapses toward the prior and a simulated day
    # can hold thousands of spans; the per-span version produced a 3.5 MB page
    # that rendered as a solid smear.
    spans = list(spans)[:MAX_TIMELINE_SPANS]
    by_state: dict[str, list[tuple[float, float]]] = {}
    for sp in spans:
        a = (max(sp.start, t0) - t0) / 3600
        b = (min(sp.end, t0 + 86400) - t0) / 3600
        if b > a:
            by_state.setdefault(sp.state, []).append((a, b - a))
    for state, bars in by_state.items():
        ax.broken_barh(bars, (-0.4, 0.8), facecolors=cmap.get(state, "#cbd5e1"))
    ax.set_xlim(0, 24)
    ax.set_yticks([])
    ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=7.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)


def fig_timelines(path: Sequence[Span], m: CTMC, n_sim: int = 4) -> str:
    """A real day beside simulated ones, drawn identically."""
    pi = m.stationary()
    ranked = list(np.argsort(-pi))
    palette = plt.get_cmap("tab20").colors
    cmap: dict[str, tuple] = {}
    ci = 0
    for i in ranked:
        s = m.states[i]
        if is_off(s):
            cmap[s] = {"SLEEP": "#1e293b", "OFF_LONG": "#64748b",
                       "OFF_SHORT": "#cbd5e1"}.get(s, "#94a3b8")
        else:
            cmap[s] = palette[ci % len(palette)]
            ci += 1

    # busiest complete real day
    days: dict[dt.date, float] = {}
    for sp in path:
        if not is_off(sp.state):
            days[dt.datetime.fromtimestamp(sp.start).date()] = (
                days.get(dt.datetime.fromtimestamp(sp.start).date(), 0) + sp.duration
            )
    if not days:
        fig, ax = plt.subplots(figsize=(7, 1.2))
        ax.text(0.5, 0.5, "no screen-on time recorded yet", ha="center",
                va="center", fontsize=9, color=FG)
        ax.set_axis_off()
        return fig_svg(fig)
    best = max(days, key=days.get)
    t0 = dt.datetime.combine(best, dt.time.min).timestamp()
    real = [sp for sp in path if sp.end > t0 and sp.start < t0 + 86400]

    # A chain with one state, or any state that is never left, cannot be
    # simulated -- Gillespie has nowhere to jump. Show the real day alone
    # rather than raising out of the whole report.
    try:
        m.simulate(1.0, rng=np.random.default_rng(0))
        can_simulate = True
    except DegenerateChainError:
        can_simulate = False
    if not can_simulate:
        n_sim = 0

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(n_sim + 1, 1, figsize=(9, 0.62 * (n_sim + 1) + 1.1),
                             sharex=True, squeeze=False)
    axes = axes.ravel()
    _timeline(axes[0], real, t0, cmap, f"REAL\n{best}")
    for k in range(n_sim):
        sim = m.simulate(86400, rng=rng, t0=0.0)
        _timeline(axes[k + 1], sim, 0.0, cmap, f"sim {k+1}")
    axes[-1].set_xlabel("hours  (simulated rows start at an arbitrary point; "
                        "the model has no notion of time of day)")
    axes[-1].set_xticks(range(0, 25, 3))

    if not can_simulate:
        axes[0].set_title(
            "only one state observed, so there is nothing to simulate against",
            fontsize=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap[m.states[i]]) for i in ranked[:12]]
    fig.legend(handles, [short(m.states[i], 18) for i in ranked[:12]],
               loc="lower center", ncol=6, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    return fig_svg(fig)


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

def table_embedded(m: CTMC, top: int = 14) -> str:
    """P (embedded), rows and columns ordered by pi, strongest cells highlighted."""
    pi = m.stationary()
    order = list(np.argsort(-pi)[:top])
    P = m.embedded()
    out = ["<table class='mat'><thead><tr><th>from \\ to</th>"]
    out += [f"<th>{ico(m.states[j], 15)}<br>{html.escape(short(m.states[j], 10))}</th>"
            for j in order]
    out.append("</tr></thead><tbody>")
    for i in order:
        out.append(f"<tr><th>{ico(m.states[i])}{html.escape(short(m.states[i], 16))}</th>")
        row = P[i]
        best = row[order].max() if len(order) else 0
        for j in order:
            v = row[j]
            if i == j:
                out.append("<td class='diag'>&mdash;</td>")
            else:
                cls = " class='hot'" if v >= max(0.12, 0.75 * best) else ""
                out.append(f"<td{cls}>{v:.2f}</td>" if v >= 0.005 else "<td class='z'>.</td>")
        out.append("</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def table_states(m: CTMC) -> str:
    pi, mh = m.stationary(), m.mean_holding
    nu = m.stationary_embedded()
    N = m.counts.N.sum(axis=1)
    order = np.argsort(-pi)
    rows = ["<table class='dat'><thead><tr>"
            "<th>state</th><th>&pi;</th><th>time/day</th><th>mean hold</th>"
            "<th>&nu; (visits)</th><th>exits seen</th></tr></thead><tbody>"]
    for i in order:
        hrs = pi[i] * 24
        rows.append(
            f"<tr><td class='st'>{ico(m.states[i])}{html.escape(short(m.states[i], 34))}</td>"
            f"<td>{pi[i]:.4f}</td>"
            f"<td>{f'{hrs*60:.0f} min' if hrs < 1 else f'{hrs:.2f} h'}</td>"
            f"<td>{dur(mh[i])}</td><td>{nu[i]:.4f}</td><td>{int(N[i])}</td></tr>"
        )
    return "".join(rows) + "</tbody></table>"


def table_pt(m: CTMC, minutes=(1, 10, 60)) -> str:
    """P(t) for a few horizons -- note the nonzero diagonal."""
    pi = m.stationary()
    order = list(np.argsort(-pi)[:8])
    out = []
    for mins in minutes:
        Pt = m.P_t(mins * 60)
        out.append(f"<h4>P({mins} min) &mdash; \"where am I {mins} minutes from now?\"</h4>")
        out.append("<table class='mat'><thead><tr><th>from \\ to</th>")
        out += [f"<th>{ico(m.states[j], 15)}<br>{html.escape(short(m.states[j], 10))}</th>"
                for j in order]
        out.append("</tr></thead><tbody>")
        for i in order:
            out.append(f"<tr><th>{ico(m.states[i])}{html.escape(short(m.states[i], 16))}</th>")
            for j in order:
                v = Pt[i, j]
                cls = " class='diag'" if i == j else (" class='hot'" if v >= 0.2 else "")
                out.append(f"<td{cls}>{v:.2f}</td>" if v >= 0.005 else "<td class='z'>.</td>")
            out.append("</tr>")
        out.append("</tbody></table>")
    return "".join(out)


def table_holding(path: Sequence[Span], top: int = 18) -> str:
    rows = ["<table class='dat'><thead><tr><th>state</th><th>n</th><th>mean</th>"
            "<th>median</th><th>p90</th><th>CV</th><th>KS p</th><th>verdict</th>"
            "</tr></thead><tbody>"]
    for c in check_holding_times(path)[:top]:
        bad = "bad" if c.verdict.startswith("REJECT") else (
            "warn" if c.verdict == "marginal" else "ok")
        cvcls = "bad" if np.isfinite(c.cv) and (c.cv > 1.5 or c.cv < 0.6) else ""
        rows.append(
            f"<tr><td class='st'>{ico(c.state)}{html.escape(short(c.state, 34))}</td><td>{c.n}</td>"
            f"<td>{dur(c.mean)}</td><td>{dur(c.median)}</td><td>{dur(c.p90)}</td>"
            f"<td class='{cvcls}'>{c.cv:.2f}</td>"
            f"<td>{'-' if c.ks_p is None else f'{c.ks_p:.1e}'}</td>"
            f"<td class='{bad}'>{c.verdict}</td></tr>"
        )
    return "".join(rows) + "</tbody></table>"


CSS = """
/* Pinned to light on purpose. Figures are SVG emitted by matplotlib with a
   hard-coded dark text fill, which cannot follow a CSS dark theme -- under
   prefers-color-scheme:dark the labels rendered dark-on-dark and vanished.
   color-scheme:light also stops the browser from auto-darkening form controls. */
:root{color-scheme:light;
--bg:#fff;--fg:#1a1a1a;--mut:#5b6472;--line:#e3e6ea;--accent:#2b6cb0;
--hot:#dbeafe;--bad:#b91c1c;--warn:#b45309;--ok:#15803d;--card:#fafbfc;}
*{box-sizing:border-box}
body{margin:0;padding:2rem 1.2rem 5rem;background:var(--bg);color:var(--fg);
font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,sans-serif;}
main{max-width:1080px;margin:0 auto}
h1{font-size:1.7rem;margin:0 0 .2rem} h2{font-size:1.15rem;margin:2.6rem 0 .5rem;
padding-bottom:.3rem;border-bottom:2px solid var(--line)}
h3{font-size:.98rem;margin:1.5rem 0 .4rem} h4{font-size:.86rem;margin:1.1rem 0 .3rem;color:var(--mut)}
p,li{color:var(--fg);max-width:74ch} .mut{color:var(--mut);font-size:.87rem}
.sub{color:var(--mut);margin:0 0 1.4rem;font-size:.9rem}
.fig{overflow-x:auto;margin:.7rem 0 1.2rem;background:#fff;
border:1px solid var(--line);border-radius:9px;padding:.7rem}
.fig svg{max-width:100%;height:auto;display:block;margin:0 auto}
.scroll{overflow-x:auto;margin:.6rem 0 1rem}
table{border-collapse:collapse;font-size:.79rem;font-variant-numeric:tabular-nums}
th,td{border:1px solid var(--line);padding:.24rem .46rem;text-align:right;white-space:nowrap}
thead th{background:var(--card);position:sticky;top:0;font-weight:600}
td.st,tbody th{text-align:left;font-weight:500}
.mat td.hot{background:var(--hot);font-weight:600}
.mat td.z{color:var(--mut);opacity:.35} .mat td.diag{background:var(--line);opacity:.6}
.bad{color:var(--bad);font-weight:600} .warn{color:var(--warn)} .ok{color:var(--ok)}
.note{background:var(--card);border-left:3px solid var(--accent);padding:.75rem 1rem;
margin:1rem 0;border-radius:0 7px 7px 0;font-size:.89rem}
.note.warn{border-left-color:var(--warn)}
.kv{display:flex;flex-wrap:wrap;gap:.5rem 1.6rem;margin:.6rem 0 1.2rem;font-size:.85rem}
.kv div{background:var(--card);border:1px solid var(--line);border-radius:7px;padding:.4rem .7rem}
.kv b{display:block;font-size:1.05rem;font-weight:600}
code{background:var(--card);padding:.1rem .3rem;border-radius:4px;font-size:.85em}
"""


def build_html(db: Path, *, gap_threshold: float, coverage: float | None,
               k: int | None) -> str:
    raw, device = load_spans(db, None)
    path, stats = normalize(raw, gap_threshold=gap_threshold, coverage=coverage, k=k)
    m = fit_ctmc(path, prior_a="auto", prior_b=5.0)
    c = m.counts
    span_days = (path[-1].end - path[0].start) / 86400
    fmt = lambda t: dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")
    tpr = c.transitions_per_rate()
    sel = (f"all {c.K} observed states" if coverage is None and k is None
           else (f"{coverage:.0%} time coverage" if coverage else f"top {k} apps"))

    P = []
    A = P.append
    A("<!doctype html><meta charset=\"utf-8\">")
    A(f"<title>Phone usage CTMC &mdash; {html.escape(sel)}</title>")
    A(f"<style>{CSS}</style><main>")
    A("<h1>Phone usage as a continuous-time Markov chain</h1>")
    A(f"<p class='sub'>{fmt(path[0].start)} &rarr; {fmt(path[-1].end)} "
      f"&middot; {span_days:.1f} days &middot; state set: {html.escape(sel)}</p>")

    A("<div class='kv'>"
      f"<div>states<b>{c.K}</b></div>"
      f"<div>transitions<b>{c.n_transitions:,}</b></div>"
      f"<div>free rates<b>{c.K*(c.K-1):,}</b></div>"
      f"<div>transitions / rate<b class='{'bad' if tpr < 10 else 'ok'}'>{tpr:.1f}</b></div>"
      f"<div>gap threshold<b>{gap_threshold:.0f}s</b></div>"
      f"<div>screen-on<b>{100*(1-sum(m.stationary()[i] for i,s in enumerate(m.states) if is_off(s))):.1f}%</b></div>"
      "</div>")

    if tpr < 10:
        A(f"<div class='note warn'><b>Under-determined.</b> {tpr:.1f} observed "
          f"transitions per free rate, against the ~10 rule of thumb. Individual "
          f"rates are dominated by the Gamma prior "
          f"(a={m.prior_a:.4g} per cell, scaled as 1/(K&minus;1) so total prior mass "
          f"per row stays at one pseudo-transition). Read &pi; and the strongest "
          f"transitions; do not read individual weak cells.</div>")

    A("<div class='note warn'><b>Unsynced time looks like screen-off.</b> "
      "Screen Time only records foreground app intervals. Any period the phone "
      "did not sync is indistinguishable from the screen being off, so the OFF "
      "and SLEEP states absorb missing data and are biased upward. Treat "
      "screen-on figures as a lower bound.</div>")

    A("<h2>1. Stationary distribution &pi;</h2>")
    A("<p>&pi;<sub>i</sub> is the long-run <b>fraction of time</b> in state i, so "
      "&pi;<sub>i</sub>&times;24 gives hours per day directly. This is not the same as "
      "&nu;, the fraction of <i>visits</i>, which is also tabulated below "
      "(&pi;<sub>i</sub> &prop; &nu;<sub>i</sub>/q<sub>i</sub>).</p>")
    A(f"<div class='fig'>{fig_stationary(m)}</div>")
    A(f"<div class='scroll'>{table_states(m)}</div>")

    A("<h2>2. Embedded jump chain P</h2>")
    A("<p>&ldquo;Given that I leave state i, where do I go next?&rdquo; Rows and columns are "
      "ordered by &pi;; cells within 25% of a row's strongest destination, and at "
      "least 0.12, are highlighted. The "
      "diagonal is exactly zero by construction &mdash; a CTMC has no self-transitions.</p>")
    A(f"<div class='scroll'>{table_embedded(m)}</div>")
    A(f"<div class='fig'>{fig_graph(m)}</div>")

    A("<h2>3. Transition probabilities P(t) = expm(Qt)</h2>")
    A("<div class='note'><b>P(t) and P answer different questions.</b> P(t) has a "
      "nonzero diagonal &mdash; it includes the chance of still being in the same "
      "state, or having left and come back. The embedded P has a zero diagonal and "
      "is conditional on leaving. Confusing the two is the most common error here.</div>")
    A(f"<div class='scroll'>{table_pt(m)}</div>")

    A("<h2>4. Holding times &mdash; does the CTMC assumption hold?</h2>")
    A("<p>A CTMC forces Exp(q<sub>i</sub>) holding times. On a log-y survival plot "
      "an exponential is a straight line. CV is 1 for an exponential.</p>")
    A(f"<div class='scroll'>{table_holding(path)}</div>")
    A(f"<div class='fig'>{fig_survival(path)}</div>")

    checks = [c for c in check_holding_times(path) if not c.duration_defined]
    rej = sum(1 for x in checks if x.ks_p is not None and x.ks_p < 0.01)
    tested = sum(1 for x in checks if x.ks_p is not None)
    # Branch on the evidence. This box previously asserted "app sessions are
    # heavy-tailed" as static prose regardless of the count beside it, so the
    # committed demo read "1 of 9 app states reject ... App sessions are
    # heavy-tailed", and a sparse dataset read "0 of 0 ... heavy-tailed".
    if tested == 0:
        A("<div class='note'><b>Not enough data to test yet.</b> No state has "
          "enough completed sojourns for a holding-time test. Collect for "
          "longer; the table above still shows what has been observed.</div>")
    elif rej > tested / 2:
        A(f"<div class='note warn'><b>{rej} of {tested} tested app states reject "
          "the exponential at p&lt;0.01.</b> The sessions are heavy-tailed &mdash; "
          "many quick checks and a few long ones &mdash; so the CTMC fits the mean "
          "holding time and gets the shape wrong, which distorts the sampled "
          "paths most. Per spec 3.4 this is reported as a first-order "
          "approximation; the natural next step is a semi-Markov model, which "
          "keeps P exactly as it is and replaces only the holding distribution.")
    else:
        A(f"<div class='note'><b>{rej} of {tested} tested app states reject the "
          "exponential at p&lt;0.01.</b> The assumption is not contradicted for "
          "most states here, so the CTMC's holding times are a reasonable fit "
          "on this data. That can change as more accumulates &mdash; app sessions "
          "are commonly heavy-tailed, and this test has limited power on small "
          "samples.")
    A("<br><br>The off states are <b>not</b> tested. They are defined by "
      "duration (SLEEP is a gap of at least six hours), so their samples are "
      "truncated by construction while the exponential is not, and the test "
      "would reject them however they behaved. Their CV is still shown, and a "
      "CV well below 1 does indicate a far more regular distribution than an "
      "exponential &mdash; but that is a description, not a test result.</div>")

    A("<h2>5. Sampled days vs a real day</h2>")
    A("<p>Gillespie sampling: hold in i for Exp(q<sub>i</sub>), then jump per row i "
      "of P. Simulated paths use the same <code>(state, start, end)</code> format as "
      "real data, so they are drawn by identical code. Compare the <i>texture</i>: "
      "given the holding-time result above, the simulated days should look "
      "plausible in aggregate but wrong in their session-length distribution.</p>")
    A(f"<div class='fig'>{fig_timelines(path, m)}</div>")

    A("<h2>6. Caveats</h2><ul>")
    if any(s == "OTHER" for s in m.states):
        A("<li><b>OTHER breaks the Markov property.</b> A collapsed chain is Markov "
          "only under lumpability (Kemeny &amp; Snell &sect;6.3): every state inside "
          "the group would need identical outward rates to each other group. That "
          "does not hold here. The fitted OTHER rates are a valid summary of "
          "observed behaviour, but they are not the true dynamics of a smaller chain.</li>")
    A("<li><b>The home screen is not observable.</b> <code>com.apple.springboard</code> "
      "never appears in the data, so time at the home screen is invisible and shows "
      "up as short inter-app gaps.</li>")
    A("<li><b>A single Q is a time-average.</b> Phone use is strongly circadian; see "
      "the time-of-day diagnostic. Treat Q as a summary, not a mechanism.</li>")
    A(f"<li><b>Normalizer:</b> {stats.n_overlaps} real overlaps, "
      f"{stats.n_gaps_absorbed} sub-threshold gaps absorbed "
      f"({stats.absorbed_seconds/60:.0f} min), {stats.n_off_inserted} OFF spans "
      f"inserted ({stats.off_seconds/3600:.0f} h).</li>")
    A("</ul>")

    A(f"<p class='mut'>Generated {dt.datetime.now().strftime('%Y-%m-%d %H:%M')} "
      f"&middot; device {html.escape(device[:8])}&hellip; "
      f"&middot; prior Gamma(a={m.prior_a:.4g}, b={m.prior_b:g})</p>")
    A("</main>")
    return "\n".join(P)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=PROJECT / "data" / "events.sqlite")
    p.add_argument("--out", type=Path, default=PROJECT / "out" / "report.html")
    p.add_argument("--gap-threshold", type=float, default=60.0)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--coverage", type=float, default=0.95)
    g.add_argument("-k", type=int, default=None)
    g.add_argument("--all-states", action="store_true",
                   help="every observed app; no OTHER lumping")
    a = p.parse_args(argv)

    coverage = None if (a.all_states or a.k) else a.coverage
    # Same Full Disk Access interpreter as the collector, so the same
    # constraint applies to a user-supplied --out.
    a.out = guard_write_path(a.out, (DATA_DIR, OUT_DIR))
    secure_dir(a.out.parent)
    # Timeframes live in the explorer (interactive.py), which refits per window.
    # The static report is always the whole history.
    htm = build_html(a.db, gap_threshold=a.gap_threshold, coverage=coverage, k=a.k)
    a.out.write_text(htm, encoding="utf-8")
    secure_file(a.out)          # a rendered report is real usage data
    print(f"wrote {a.out}  ({a.out.stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

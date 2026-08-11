#!/usr/bin/env python3
"""
diagnostics.py — do the CTMC's assumptions actually hold? (spec 3.4, 3.5)

Two required checks:

  holding_time_report  Are holding times exponential? A CTMC forces Exp(q_i).
                       App sessions are usually heavy-tailed, so the model
                       fits the MEAN and gets the SHAPE wrong, which distorts
                       sampled paths most. Reports CV (1.0 for an exponential)
                       and a KS test against the fitted exponential per state.

  time_of_day_report   Is a single Q defensible? Phone use is circadian; 3am
                       and 3pm do not behave alike. Fits separate generators
                       for morning/afternoon/evening and reports how far the
                       stationary distributions move.

Neither of these changes the model. They tell you how much to believe it.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
from typing import Sequence

import numpy as np
from scipy import stats

from phone_ctmc.paths import DATA_DIR

from phone_ctmc.ctmc import CTMC, DegenerateChainError, fit_ctmc, pooled_counts
from phone_ctmc.names import display_name
from phone_ctmc.normalize import ALL_OFF_STATES, Span

_OFF_SET = frozenset(ALL_OFF_STATES)

# Sessions shorter than this are dominated by switching artifacts.
MIN_SAMPLES_FOR_KS = 8

TIME_BLOCKS = {
    "morning (05-12)": (5, 12),
    "afternoon (12-18)": (12, 18),
    "evening (18-24)": (18, 24),
    "night (00-05)": (0, 5),
}


@dataclasses.dataclass
class HoldingTimeCheck:
    state: str
    n: int
    mean: float
    cv: float                  # 1.0 for an exponential; >>1 means heavy-tailed
    ks_stat: float | None
    ks_p: float | None
    median: float
    p90: float
    max: float
    duration_defined: bool = False

    @property
    def verdict(self) -> str:
        if self.duration_defined:
            return "not tested (duration-defined)"
        if self.ks_p is None:
            return "too few samples"
        if self.ks_p < 0.01:
            return "REJECT exponential"
        if self.ks_p < 0.05:
            return "marginal"
        return "not rejected"


def holding_times(path: Sequence[Span]) -> dict[str, list[float]]:
    """
    Per-state sojourn durations.

    The final span is right-censored, so its duration is a lower bound on the
    true sojourn. It is excluded here: including it would bias the empirical
    distribution downward. One dropped observation out of thousands is
    negligible, whereas treating a censored value as complete is a real bias.
    """
    out: dict[str, list[float]] = collections.defaultdict(list)
    for sp in path[:-1]:
        out[sp.state].append(sp.duration)
    return dict(out)


def check_holding_times(path: Sequence[Span]) -> list[HoldingTimeCheck]:
    """
    CV and a KS test against the fitted exponential, per state.

    The OFF family is NOT tested. Those states are defined by duration --
    SLEEP is "a gap of at least six hours", OFF_SHORT is "between the gap
    threshold and ninety minutes" -- so their samples are truncated by
    construction, while Exp has support [0, inf). Comparing them to an
    unrestricted exponential rejects with certainty regardless of behaviour:
    feeding genuinely Exp(9h) draws through the same bucketing yields
    p ~ 1e-195. Reporting that as evidence about sleep would be an artifact of
    the labelling, so the verdict is withheld rather than manufactured.

    The scale is estimated from the same sample the test uses, so the standard
    KS null does not apply -- it is roughly ten times too conservative. The
    p-values here come from a parametric bootstrap instead; see
    `_ks_exponential`.
    """
    results = []
    for state, durs in holding_times(path).items():
        a = np.asarray(durs, dtype=float)
        mean = float(a.mean())
        cv = float(a.std(ddof=1) / mean) if len(a) > 1 and mean > 0 else float("nan")
        truncated = state in _OFF_SET
        ks_stat = ks_p = None
        if not truncated and len(a) >= MIN_SAMPLES_FOR_KS and mean > 0:
            ks_stat, ks_p = _ks_exponential(a)
        results.append(
            HoldingTimeCheck(
                state=state, n=len(a), mean=mean, cv=cv,
                ks_stat=ks_stat, ks_p=ks_p,
                median=float(np.median(a)),
                p90=float(np.percentile(a, 90)),
                max=float(a.max()),
                duration_defined=truncated,
            )
        )
    return sorted(results, key=lambda r: -r.n * r.mean)


def _ks_exponential(a: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """
    KS statistic against Exp(mean), with the p-value from a parametric bootstrap.

    The scale is estimated from the same sample the test uses, so the standard
    null distribution of D does not apply -- it makes the test far too
    conservative. Measured on simulated exponential data, a nominal 5% test
    had an actual size near 0.4%, so genuine departures were being reported as
    "consistent".

    The null distribution of D is scale-free once the scale is estimated, so
    the bootstrap simulates at scale 1 and needs no per-state calibration.
    """
    mean = float(a.mean())
    d = float(stats.kstest(a, "expon", args=(0.0, mean)).statistic)

    rng = np.random.default_rng(seed)
    sims = rng.standard_exponential((n_boot, a.size))
    sim_means = sims.mean(axis=1, keepdims=True)
    u = np.sort(1.0 - np.exp(-sims / sim_means), axis=1)
    k = np.arange(1, a.size + 1) / a.size
    d0 = np.maximum(k - u, u - (k - 1.0 / a.size)).max(axis=1)

    # +1 in numerator and denominator: never report p = 0 from a finite sample.
    p = (1.0 + float((d0 >= d).sum())) / (n_boot + 1.0)
    return d, p


def survival_curve(durations: Sequence[float], n_points: int = 200):
    """
    Empirical survival function S(t) = P(T > t), for a log-y plot.
    An exponential is a straight line there; curvature means heavy tails.
    """
    a = np.sort(np.asarray(durations, dtype=float))
    if a.size == 0:
        return np.array([]), np.array([])
    surv = 1.0 - np.arange(a.size) / a.size
    if a.size > n_points:  # thin for plotting, keeping both ends
        idx = np.unique(np.linspace(0, a.size - 1, n_points).astype(int))
        return a[idx], surv[idx]
    return a, surv


def holding_time_report(path: Sequence[Span], top: int = 15) -> str:
    rows = check_holding_times(path)[:top]
    heavy = [r for r in rows if np.isfinite(r.cv) and r.cv > 1.5]
    tested = [r for r in rows if not r.duration_defined]
    rejected = [r for r in tested if r.ks_p is not None and r.ks_p < 0.01]
    lines = [
        "HOLDING TIMES vs the exponential assumption (spec 3.4)",
        "  CV = 1 for an exponential. CV >> 1 means heavy-tailed.",
        "  KS p-values come from a parametric bootstrap, because the scale is",
        "  estimated from the same sample (the standard null is ~10x too",
        "  conservative here).",
        "",
        f"  {'state':38} {'n':>5} {'mean':>9} {'median':>9} {'p90':>9} {'CV':>6} {'KS p':>8}  verdict",
    ]
    for r in rows:
        ksp = f"{r.ks_p:.2e}" if r.ks_p is not None else "-"
        lines.append(
            f"  {r.state[:38]:38} {r.n:5d} {_d(r.mean):>9} {_d(r.median):>9} "
            f"{_d(r.p90):>9} {r.cv:6.2f} {ksp:>8}  {r.verdict}"
        )
    lines += [
        "",
        f"  {len(rejected)}/{len(tested)} tested states reject the exponential "
        f"at p<0.01; {len(heavy)}/{len(rows)} have CV > 1.5.",
        "  OFF-family states are duration-defined and therefore not tested; see"
        " check_holding_times.",
    ]
    return "\n".join(lines)


def _d(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "inf"
    if seconds < 90:
        return f"{seconds:.1f}s"
    if seconds < 5400:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.2f}h"


# --------------------------------------------------------------------------
# time-of-day (spec 3.5)
# --------------------------------------------------------------------------

def split_by_time_of_day(path: Sequence[Span]) -> dict[str, list[list[Span]]]:
    """
    Cut the path into circadian blocks, as a list of SEPARATE SEGMENTS per block.

    Each block is visited once a day, so its pieces are scattered across the
    observation with hours of unobserved time between them. They must stay
    separate: returning one concatenated path per block would merge the same
    state across a day boundary into a single span covering the intervening
    hours, and invent a transition at every seam.

    That is not hypothetical -- an earlier version did exactly this and reported
    53 hours of overnight sleep where 15 had been observed, because three
    consecutive nights merged into one 53-hour span. Segments are pooled by
    `pooled_counts`, which adds N and T without joining the ends.
    """
    pieces: dict[str, list[Span]] = {k: [] for k in TIME_BLOCKS}
    for sp in path:
        t = sp.start
        while t < sp.end:
            local = dt.datetime.fromtimestamp(t)
            block = next(
                (k for k, (lo, hi) in TIME_BLOCKS.items() if lo <= local.hour < hi),
                None,
            )
            nxt_hour = (local.replace(minute=0, second=0, microsecond=0)
                        + dt.timedelta(hours=1)).timestamp()
            end = min(sp.end, nxt_hour)
            if block and end > t:
                pieces[block].append(Span(sp.state, t, end))
            t = end

    from phone_ctmc.normalize import OVERLAP_TOL, merge_adjacent

    out: dict[str, list[list[Span]]] = {}
    for block, ps in pieces.items():
        if not ps:
            continue
        # A new segment starts wherever the next piece is not contiguous with
        # the previous one -- i.e. at every day boundary.
        segments: list[list[Span]] = []
        cur: list[Span] = []
        for sp in ps:
            if cur and abs(sp.start - cur[-1].end) > OVERLAP_TOL:
                segments.append(cur)
                cur = []
            cur.append(sp)
        if cur:
            segments.append(cur)
        # merge only WITHIN a segment; across segments would be the old bug
        out[block] = [merge_adjacent(seg) for seg in segments]
    return out


def time_of_day_report(path: Sequence[Span], *, top: int = 10) -> str:
    """Fit a separate Q per block and report how much pi moves."""
    states = sorted({s.state for s in path})
    overall = fit_ctmc(path, states=states, prior_a="auto", prior_b=5.0)
    pi_all = overall.stationary()

    lines = [
        "TIME-OF-DAY STABILITY (spec 3.5)",
        "  A single Q assumes 3am and 3pm behave alike. If pi moves a lot here,",
        "  a time-varying Q(t) is the honest next step.",
        "",
    ]
    blocks = split_by_time_of_day(path)
    per_block: dict[str, np.ndarray] = {}
    for name, segments in blocks.items():
        n_spans = sum(len(seg) for seg in segments)
        if n_spans < 10:
            lines.append(f"  {name}: only {n_spans} spans, skipped")
            continue
        try:
            counts = pooled_counts(segments, states)
            m = CTMC.from_counts(counts, prior_a="auto", prior_b=5.0)
            per_block[name] = m.stationary()
        except DegenerateChainError as exc:
            lines.append(f"  {name}: not identifiable ({exc})")

    if per_block:
        tv = {
            n: 0.5 * float(np.abs(p - pi_all).sum()) for n, p in per_block.items()
        }
        lines.append("  total variation distance from the all-day pi:")
        for n, d in sorted(tv.items(), key=lambda kv: -kv[1]):
            flag = "  <-- large" if d > 0.15 else ""
            lines.append(f"    {n:20} TV = {d:.3f}{flag}")
        lines.append("")
        order = np.argsort(-pi_all)[:top]
        hdr = "  " + f"{'state':30}" + "".join(f"{n.split()[0][:9]:>10}" for n in per_block)
        lines.append(hdr + f"{'all':>10}")
        for i in order:
            row = "  " + f"{states[i][:30]:30}"
            row += "".join(f"{per_block[n][i]:10.4f}" for n in per_block)
            lines.append(row + f"{pi_all[i]:10.4f}")
        worst = max(tv.values())
        lines += [
            "",
            f"  Largest shift: TV = {worst:.3f}. "
            + ("Material -- report the CTMC as time-averaged and treat a single Q "
               "as a summary, not a mechanism." if worst > 0.15
               else "Small -- a single Q is defensible."),
        ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# session structure: what starts a session, and what ends one
# --------------------------------------------------------------------------

def _jeffreys(k: int, n: int) -> tuple[float, float]:
    """
    Jeffreys 95% interval for a binomial proportion.

    Used rather than the normal approximation because the interesting cases
    here are exactly k=0 ("never puts the phone down after this app"), where
    Wald gives a degenerate zero-width interval.
    """
    from scipy.stats import beta

    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k + 0.5, n - k + 0.5))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 0.5, n - k + 0.5))
    return lo, hi


@dataclasses.dataclass
class ExitToOff:
    state: str
    exits: int
    to_off: int
    rate: float
    lo: float
    hi: float
    top_dest: list[tuple[str, float]]

    @property
    def kind(self) -> str:
        if self.hi < 0.10:
            return "gateway"      # reliably hands you on to another app
        if self.lo > 0.45:
            return "terminal"     # reliably the last thing before screen-off
        return ""


def exit_to_off(path: Sequence[Span], *, min_exits: int = 8) -> list[ExitToOff]:
    """
    For each app, how often leaving it means the screen goes off.

    Low rate  -> a "gateway" app: it passes you to another app rather than
                 ending the session.
    High rate -> a "terminal" app: you finish and put the phone down.

    Computed from the raw transition counts, not from the fitted generator, so
    it is an empirical statement and is unaffected by which states are hidden
    or eliminated in the viewer.
    """
    from phone_ctmc.ctmc import transition_counts

    c = transition_counts(path)
    S, N = c.states, c.N
    off = [i for i, s in enumerate(S) if s in _OFF_SET]
    out = []
    for i, s in enumerate(S):
        if s in _OFF_SET:
            continue
        n = int(N[i].sum())
        if n < min_exits:
            continue
        k = int(N[i][off].sum())
        lo, hi = _jeffreys(k, n)
        dest = sorted(((int(N[i][j]), S[j]) for j in range(len(S)) if N[i][j]),
                      reverse=True)[:3]
        out.append(ExitToOff(s, n, k, k / n, lo, hi,
                             [(d, cnt / n) for cnt, d in dest]))
    return sorted(out, key=lambda r: r.rate)


def unlock_destinations(path: Sequence[Span], *, top: int = 8) -> dict:
    """
    P(first app | the phone was off) for each off state.

    "What do I open my phone to look at", split by how long it had been off.
    """
    from phone_ctmc.ctmc import transition_counts

    c = transition_counts(path)
    S, N = c.states, c.N
    out = {}
    for i, s in enumerate(S):
        if s not in _OFF_SET:
            continue
        n = int(N[i].sum())
        if not n:
            continue
        dest = sorted(((int(N[i][j]), S[j]) for j in range(len(S))
                       if N[i][j] and S[j] not in _OFF_SET), reverse=True)[:top]
        out[s] = {
            "n": n,
            "dest": [{"state": d, "n": cnt, "p": cnt / n,
                      "lo": _jeffreys(cnt, n)[0], "hi": _jeffreys(cnt, n)[1]}
                     for cnt, d in dest],
        }
    return out


def unlock_depends_on_off_duration(path: Sequence[Span], *, min_count: int = 12):
    """
    Chi-square test: does what you open depend on how long the phone was off?

    Returns (chi2, p, dof, n_apps), or None when the table is too sparse.
    """
    from scipy.stats import chi2_contingency

    from phone_ctmc.ctmc import transition_counts

    c = transition_counts(path)
    S, N = c.states, c.N
    off = [i for i, s in enumerate(S) if s in _OFF_SET]
    app = [i for i, s in enumerate(S) if s not in _OFF_SET]
    if len(off) < 2:
        return None
    tab = np.array([[N[o][j] for j in app] for o in off], dtype=float)
    tab = tab[:, tab.sum(axis=0) >= min_count]
    if tab.shape[1] < 2 or np.any(tab.sum(axis=1) == 0):
        return None
    chi2, p, dof, _ = chi2_contingency(tab)
    return float(chi2), float(p), int(dof), int(tab.shape[1])


def session_report(path: Sequence[Span], *, top: int = 18) -> str:
    lines = ["SESSION STRUCTURE", "", "  exits that end in screen-off:", ""]
    rows = exit_to_off(path)
    lines.append(f"  {'app':30} {'exits':>6} {'->off':>6} {'rate':>7} {'95% CI':>15}")
    for r in rows[:top]:
        tag = f"  <-- {r.kind}" if r.kind else ""
        lines.append(f"  {display_name(r.state)[:30]:30} {r.exits:6d} {r.to_off:6d} "
                     f"{r.rate:7.3f}  [{r.lo:.3f},{r.hi:.3f}]{tag}")
    lines += ["", "  what you open the phone to:"]
    for s, d in unlock_destinations(path).items():
        lines.append(f"\n  {s}  ({d['n']} unlocks)")
        for x in d["dest"]:
            lines.append(f"     {display_name(x['state'])[:28]:28} {x['n']:4d} "
                         f"{x['p']:6.1%}  {'#' * int(34 * x['p'])}")
    t = unlock_depends_on_off_duration(path)
    if t:
        chi2, p, dof, na = t
        lines += ["", f"  chi2={chi2:.1f} dof={dof} p={p:.2e} over {na} apps -> "
                  + ("what you open DOES depend on how long it was off"
                     if p < 0.05 else "no detectable dependence on off duration")]
    return "\n".join(lines)


def threshold_sensitivity_report(
    raw: Sequence[Span], thresholds=(30.0, 60.0, 120.0), **norm_kwargs
) -> str:
    """Spec 3.1: refit at several gap thresholds and show how much moves."""
    from phone_ctmc.normalize import normalize

    lines = [
        "GAP THRESHOLD SENSITIVITY (spec 3.1)",
        "  If the answers move a lot across these, that instability is the finding.",
        "",
        f"  {'thresh':>8} {'states':>7} {'trans':>7} {'off%':>7} {'pi(SLEEP)':>10} {'top app':>28} {'pi':>8}",
    ]
    for thr in thresholds:
        path, _ = normalize(raw, gap_threshold=thr, **norm_kwargs)
        m = fit_ctmc(path, prior_a="auto", prior_b=5.0)
        pi = m.stationary()
        offi = [i for i, s in enumerate(m.states) if s.startswith(("OFF", "SLEEP"))]
        apps = [(pi[i], s) for i, s in enumerate(m.states) if i not in offi]
        p_top, s_top = max(apps) if apps else (float("nan"), "-")
        sleep = pi[m.states.index("SLEEP")] if "SLEEP" in m.states else float("nan")
        lines.append(
            f"  {thr:8.0f} {m.K:7d} {m.counts.n_transitions:7d} "
            f"{100*sum(pi[i] for i in offi):6.2f}% {sleep:10.4f} {s_top[:28]:>28} {p_top:8.4f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from phone_ctmc.normalize import load_spans, normalize

    p = argparse.ArgumentParser(description="CTMC assumption diagnostics")
    p.add_argument("--db", type=Path, default=DATA_DIR / "events.sqlite")
    p.add_argument("--device", default=None)
    p.add_argument("--gap-threshold", type=float, default=60.0)
    p.add_argument("--coverage", type=float, default=0.95)
    a = p.parse_args()

    raw, dev = load_spans(a.db, a.device)
    path, _ = normalize(raw, gap_threshold=a.gap_threshold, coverage=a.coverage)
    print(holding_time_report(path))
    print()
    print(threshold_sensitivity_report(raw, coverage=a.coverage))
    print()
    print(time_of_day_report(path))

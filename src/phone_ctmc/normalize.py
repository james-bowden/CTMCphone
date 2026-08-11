#!/usr/bin/env python3
"""
normalize.py — raw Screen Time intervals -> a clean CTMC state path.

Section 1.2 of the spec. Order of operations matters and is enforced here:

  1. filter to one device_id
  2. sort by start
  3. resolve overlaps (truncate the earlier interval), counting how often
  4. insert OFF for gaps >= gap_threshold; absorb shorter gaps into the
     previous interval
  5. merge adjacent identical states
  6. map apps outside the top-K to OTHER, then merge AGAIN

Step 6 must be followed by another merge or you manufacture OTHER->OTHER
self-transitions, which a CTMC cannot represent.

Output invariants (asserted by `validate`): no gaps, no overlaps, no two
adjacent rows sharing a state, every duration > 0.

OVERLAP TOLERANCE
-----------------
Adjacent events from the stitcher are frequently contiguous to within float
rounding: `end_i - start_{i+1}` lands in [-1e-3, 0) for a large fraction of
adjacencies. Those are NOT overlaps. `OVERLAP_TOL` (1 ms) keeps them out of the
overlap counter; without it the diagnostic reports a phantom overlap for every
contiguous pair and falsely suggests the stitching is unreliable.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

from phone_ctmc.paths import DATA_DIR

OFF = "OFF"
OFF_SHORT = "OFF_SHORT"
OFF_LONG = "OFF_LONG"
SLEEP = "SLEEP"
OTHER = "OTHER"
SHELL = "SHELL"
SYSTEM = "SYSTEM"

# Labels used when OFF is split. n splits -> n+1 labels.
OFF_LABELS: dict[int, tuple[str, ...]] = {
    0: (OFF,),
    1: (OFF_SHORT, OFF_LONG),
    2: (OFF_SHORT, OFF_LONG, SLEEP),
}
ALL_OFF_STATES = (OFF, OFF_SHORT, OFF_LONG, SLEEP)

# Default split points:
#   90 min  -- conventional daytime-off / extended-off boundary
#   6 h     -- separates overnight sleep from daytime off-periods
# Both are defaults, not findings. Check them against your own gap histogram
# (`diagnostics.py`) -- if there is a clear empty band between daytime gaps and
# overnight ones, put the upper split in it.
DEFAULT_OFF_SPLITS = (5400.0, 21600.0)

OVERLAP_TOL = 1e-3  # seconds; below this an "overlap" is float noise
MIN_DURATION = 1e-6  # drop intervals shorter than this after truncation


@dataclasses.dataclass(frozen=True)
class Span:
    state: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclasses.dataclass
class NormalizeStats:
    n_raw: int = 0
    n_overlaps: int = 0
    overlap_seconds: float = 0.0
    n_zero_len_dropped: int = 0
    n_gaps_absorbed: int = 0
    absorbed_seconds: float = 0.0
    n_off_inserted: int = 0
    off_seconds: float = 0.0
    n_merged: int = 0
    n_other_mapped: int = 0
    n_grouped: int = 0
    n_final: int = 0

    def report(self) -> str:
        pct = 100 * self.n_overlaps / max(1, self.n_raw - 1)
        lines = [
            f"raw intervals            : {self.n_raw}",
            f"real overlaps (> {OVERLAP_TOL*1000:.0f} ms) : {self.n_overlaps} ({pct:.2f}% of adjacencies), "
            f"{self.overlap_seconds:.1f}s truncated",
            f"zero-length dropped      : {self.n_zero_len_dropped}",
            f"gaps absorbed (< thresh) : {self.n_gaps_absorbed} ({self.absorbed_seconds/60:.1f} min)",
            f"OFF spans inserted       : {self.n_off_inserted} ({self.off_seconds/3600:.1f} h)",
            f"adjacent merges          : {self.n_merged}",
            f"shell states grouped     : {self.n_grouped}",
            f"apps mapped to OTHER     : {self.n_other_mapped}",
            f"final spans              : {self.n_final}",
        ]
        return "\n".join(lines)


def load_spans(db_path: Path, device_id: str | None = None) -> tuple[list[Span], str]:
    """Read raw (app, start, end) from the collector store for ONE device."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        if device_id is None:
            row = conn.execute(
                "SELECT device_id, COUNT(*) c FROM events GROUP BY device_id "
                "ORDER BY c DESC LIMIT 1"
            ).fetchone()
            if row is None:
                raise ValueError(f"no events in {db_path}")
            device_id = row[0]
        rows = conn.execute(
            "SELECT app, start, end FROM events WHERE device_id = ? ORDER BY start",
            (device_id,),
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        raise ValueError(f"no events for device {device_id} in {db_path}")
    return [Span(a, s, e) for a, s, e in rows], device_id


def resolve_overlaps(spans: Sequence[Span], stats: NormalizeStats) -> list[Span]:
    """Truncate an interval that runs past the start of the next one."""
    ordered = sorted(spans, key=lambda s: (s.start, s.end))
    out: list[Span] = []
    for sp in ordered:
        if out:
            prev = out[-1]
            if prev.end > sp.start:
                excess = prev.end - sp.start
                if excess > OVERLAP_TOL:
                    stats.n_overlaps += 1
                    stats.overlap_seconds += excess
                if sp.start - prev.start <= MIN_DURATION:
                    # Previous interval is fully swallowed; drop it.
                    stats.n_zero_len_dropped += 1
                    out.pop()
                else:
                    out[-1] = Span(prev.state, prev.start, sp.start)
        if sp.duration > MIN_DURATION:
            out.append(sp)
        else:
            stats.n_zero_len_dropped += 1
    return out


def off_label_for(dur: float, splits: Sequence[float] | None) -> str:
    """
    Label an OFF period by its duration.

    `splits` is an ascending list of boundaries; n boundaries give n+1 labels
    (see OFF_LABELS). Splitting matters because a single OFF state mixes
    30-second locks with 8-hour nights, which is badly non-exponential and
    hurts the fit (spec 3.2).
    """
    if not splits:
        return OFF
    labels = OFF_LABELS.get(len(splits))
    if labels is None:
        raise ValueError(f"no label scheme for {len(splits)} split points")
    i = 0
    for s in splits:
        if dur < s:
            break
        i += 1
    return labels[i]


def insert_off(
    spans: Sequence[Span],
    gap_threshold: float,
    stats: NormalizeStats,
    *,
    off_splits: Sequence[float] | None = None,
) -> list[Span]:
    """
    Gaps >= gap_threshold become OFF spans. Shorter gaps are absorbed by
    extending the preceding interval, so the path stays contiguous.
    """
    if not spans:
        return []
    if off_splits is not None:
        off_splits = sorted(off_splits)

    def off_label(dur: float) -> str:
        return off_label_for(dur, off_splits)

    out = [spans[0]]
    for sp in spans[1:]:
        prev = out[-1]
        gap = sp.start - prev.end
        if gap >= gap_threshold:
            stats.n_off_inserted += 1
            stats.off_seconds += gap
            out.append(Span(off_label(gap), prev.end, sp.start))
            out.append(sp)
        elif gap > OVERLAP_TOL:
            stats.n_gaps_absorbed += 1
            stats.absorbed_seconds += gap
            out[-1] = Span(prev.state, prev.start, sp.start)  # extend previous
            out.append(sp)
        else:
            # contiguous (or float noise); snap to exactly contiguous
            out.append(Span(sp.state, prev.end, sp.end) if sp.start < prev.end else sp)
    return out


def merge_adjacent(spans: Sequence[Span], stats: NormalizeStats | None = None) -> list[Span]:
    """Collapse runs of the same state. A CTMC has no self-transitions."""
    if not spans:
        return []
    out = [spans[0]]
    for sp in spans[1:]:
        if sp.state == out[-1].state:
            out[-1] = Span(out[-1].state, out[-1].start, sp.end)
            if stats is not None:
                stats.n_merged += 1
        else:
            out.append(sp)
    return out


def app_time(spans: Iterable[Span], *, protected: Sequence[str] = ()) -> list[tuple[str, float]]:
    """(app, total_seconds) descending, excluding OFF-family states."""
    tot: dict[str, float] = collections.defaultdict(float)
    for sp in spans:
        if sp.state in protected:
            continue
        tot[sp.state] += sp.duration
    return sorted(tot.items(), key=lambda kv: -kv[1])


def group_states(spans: Sequence[Span], stats: NormalizeStats) -> list[Span]:
    """
    Collapse the iOS shell bundles into SHELL / SYSTEM (see names.STATE_GROUPS).

    Must be followed by merge_adjacent: lock-screen -> home-screen would
    otherwise become a SHELL -> SHELL self-transition.
    """
    from phone_ctmc.names import group_of

    out = []
    for sp in spans:
        g = group_of(sp.state)
        if g != sp.state:
            stats.n_grouped += 1
            out.append(Span(g, sp.start, sp.end))
        else:
            out.append(sp)
    return out


def top_k_apps(spans: Iterable[Span], k: int, *, protected: Sequence[str] = ()) -> list[str]:
    """The k app states with the most total time. OFF-family states are never lumped."""
    return [a for a, _ in app_time(spans, protected=protected)[:k]]


def apps_covering(
    spans: Iterable[Span], coverage: float, *, protected: Sequence[str] = ()
) -> list[str]:
    """
    The fewest apps whose combined time reaches `coverage` of all screen time.

    Preferable to a fixed K because it adapts to how concentrated usage is: the
    same 0.95 gives a sensible model for someone with 5 apps and for someone
    with 50.
    """
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    items = app_time(spans, protected=protected)
    total = sum(t for _, t in items)
    if total <= 0:
        return []
    keep, cum = [], 0.0
    for a, t in items:
        keep.append(a)
        cum += t
        if cum / total >= coverage:
            break
    return keep


def map_to_other(
    spans: Sequence[Span], keep: Sequence[str], stats: NormalizeStats
) -> list[Span]:
    keep_set = set(keep)
    out = []
    for sp in spans:
        if sp.state in keep_set:
            out.append(sp)
        else:
            stats.n_other_mapped += 1
            out.append(Span(OTHER, sp.start, sp.end))
    return out


def validate(spans: Sequence[Span]) -> None:
    """Assert the output invariants the estimator relies on."""
    if not spans:
        raise ValueError("empty path")
    for i, sp in enumerate(spans):
        if sp.duration <= 0:
            raise ValueError(f"span {i} has non-positive duration: {sp}")
    for i in range(len(spans) - 1):
        a, b = spans[i], spans[i + 1]
        if abs(b.start - a.end) > OVERLAP_TOL:
            raise ValueError(f"path not contiguous at {i}: {a.end} -> {b.start}")
        if a.state == b.state:
            raise ValueError(f"adjacent duplicate state at {i}: {a.state}")


def normalize(
    spans: Sequence[Span],
    *,
    gap_threshold: float = 60.0,
    k: int | None = None,
    coverage: float | None = None,
    off_splits: Sequence[float] | None = DEFAULT_OFF_SPLITS,
    group: bool = True,
) -> tuple[list[Span], NormalizeStats]:
    """
    Run the full section-1.2 pipeline. Returns (path, stats).

    State-set selection, in precedence order:
      * `k`        -- keep the k longest-used apps, lump the rest into OTHER
      * `coverage` -- keep the fewest apps reaching this share of screen time
      * neither    -- keep EVERY observed app; no OTHER state, no lumping

    `group` folds the iOS shell bundles (lock screen, home screen, Control
    Centre, ...) into SHELL and SYSTEM first, so they do not crowd out real
    apps. Pass group=False for the raw states.

    The third mode is the only one that does not break the Markov property.
    Lumping into OTHER requires lumpability (Kemeny & Snell 6.3), which does
    not hold here; see the caveat in the report.
    """
    if k is not None and coverage is not None:
        raise ValueError("pass k or coverage, not both")

    stats = NormalizeStats(n_raw=len(spans))
    s = resolve_overlaps(spans, stats)
    s = insert_off(s, gap_threshold, stats, off_splits=off_splits)
    s = merge_adjacent(s, stats)  # step 5

    if group:
        s = group_states(s, stats)
        s = merge_adjacent(s, stats)   # required after grouping

    if k is not None:
        keep = top_k_apps(s, k, protected=ALL_OFF_STATES)
    elif coverage is not None:
        keep = apps_covering(s, coverage, protected=ALL_OFF_STATES)
    else:
        keep = None  # keep everything

    if keep is not None:
        s = map_to_other(s, list(keep) + list(ALL_OFF_STATES), stats)
        s = merge_adjacent(s, stats)  # step 5 again, after step 6

    stats.n_final = len(s)
    validate(s)
    return s, stats


def state_summary(spans: Sequence[Span]) -> list[tuple[str, int, float, float]]:
    """(state, n_visits, total_seconds, mean_holding_seconds), by total time."""
    n: dict[str, int] = collections.Counter()
    t: dict[str, float] = collections.defaultdict(float)
    for sp in spans:
        n[sp.state] += 1
        t[sp.state] += sp.duration
    return sorted(
        ((s, n[s], t[s], t[s] / n[s]) for s in t), key=lambda r: -r[2]
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Normalize collected Screen Time into a state path")
    p.add_argument("--db", type=Path, default=DATA_DIR / "events.sqlite")
    p.add_argument("--device", default=None)
    p.add_argument("--gap-threshold", type=float, default=60.0)
    p.add_argument("-k", type=int, default=None, help="keep the k longest-used apps")
    p.add_argument("--coverage", type=float, default=None,
                   help="keep the fewest apps covering this share of time, e.g. 0.95")
    p.add_argument("--no-group", dest="group", action="store_false",
                   help="do not fold the iOS shell states into SHELL/SYSTEM")
    p.add_argument("--off-splits", type=float, nargs="*", default=list(DEFAULT_OFF_SPLITS),
                   help="OFF split points in seconds (empty for a single OFF state)")
    a = p.parse_args()

    raw, dev = load_spans(a.db, a.device)
    path, stats = normalize(raw, gap_threshold=a.gap_threshold, k=a.k,
                            coverage=a.coverage, off_splits=a.off_splits or None,
                            group=a.group)
    fmt = lambda t: dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M")
    sel = f"k={a.k}" if a.k else (f"coverage={a.coverage}" if a.coverage else "all states")
    print(f"device {dev}   {fmt(path[0].start)} .. {fmt(path[-1].end)}")
    print(f"gap_threshold={a.gap_threshold}s  {sel}  off_splits={a.off_splits}\n")
    print(stats.report())
    span_s = path[-1].end - path[0].start
    print(f"\n{'state':46} {'visits':>7} {'hours':>8} {'%time':>7} {'mean_hold':>10}")
    for st, nv, tot, mh in state_summary(path):
        print(f"{st[:46]:46} {nv:7d} {tot/3600:8.2f} {100*tot/span_s:6.2f}% {mh:9.1f}s")
    print(f"\ntransitions = {len(path)-1}")

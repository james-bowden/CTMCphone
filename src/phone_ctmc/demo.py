#!/usr/bin/env python3
"""
demo.py — build the example pages from SYNTHETIC data.

    python demo.py                 write docs/demo.html and docs/demo-report.html

Every number in the demo is simulated. No real usage, no real bundle
identifiers, no device identifiers, and no App Store artwork. That matters for
two reasons: the example can be committed to a public repository, and app icons
are other people's trademarks, so the demo uses emoji instead.

The data comes from the project's own Gillespie sampler running on a
hand-written generator, which doubles as an end-to-end exercise of the model:
if the demo renders, the sampler, estimator and report agree with each other.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
from pathlib import Path

import numpy as np

from phone_ctmc.paths import PROJECT



# (bundle, emoji, mean holding time in seconds, relative visit weight)
DEMO_APPS = [
    ("com.example.messages",  "💬", 45,  100),
    ("com.example.browser",   "🌐", 70,   45),
    ("com.example.social",    "📱", 150,  30),
    ("com.example.music",     "🎵", 90,   28),
    ("com.example.maps",      "🗺️", 40,   30),
    ("com.example.email",     "📧", 40,   16),
    ("com.example.camera",    "📷", 25,    8),
    ("com.example.notes",     "📝", 55,    7),
    ("com.example.calendar",  "📅", 22,   14),
    ("com.example.podcasts",  "🎧", 200,   6),
    ("com.example.banking",   "🏦", 60,    3),
    ("com.example.weather",   "🌤️", 18,    5),
]
SHELL = ("SHELL", "🏠", 5, 110)

DAYS = 45
SEED = 20260101


def build_generator():
    """
    A hand-written generator over apps + SHELL, in a plausible shape:
    most switches pass through the home screen, messages is a hub, and a few
    apps hold attention for minutes rather than seconds.
    """
    states = [a[0] for a in DEMO_APPS] + [SHELL[0]]
    holds = {a[0]: a[2] for a in DEMO_APPS} | {SHELL[0]: SHELL[2]}
    weights = {a[0]: a[3] for a in DEMO_APPS} | {SHELL[0]: SHELL[3]}
    K = len(states)

    Q = np.zeros((K, K))
    for i, si in enumerate(states):
        for j, sj in enumerate(states):
            if i == j:
                continue
            w = weights[sj]
            if si == SHELL[0] or sj == SHELL[0]:
                w *= 3.0          # the shell is the usual waypoint
            if sj == "com.example.messages":
                w *= 1.6          # and messages is the usual destination
            Q[i, j] = w
        Q[i] /= Q[i].sum()
        Q[i] /= holds[si]         # row now sums to the exit rate 1/mean_hold
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return states, Q


def simulate_days(states, Q, days: int, seed: int):
    """
    A waking session per day, then a long night. Sessions are sampled from the
    CTMC; the gaps between them become the off states downstream, exactly as a
    real recording's gaps do.
    """
    from phone_ctmc.ctmc import CTMC

    rng = np.random.default_rng(seed)
    model = CTMC(states=list(states), Q=Q)

    start = dt.datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    start -= dt.timedelta(days=days)
    rows: list[tuple[str, float, float]] = []

    for d in range(days):
        midnight = (start + dt.timedelta(days=d)).timestamp()
        # 8-16 bursts of phone use spread across the waking day
        for _ in range(int(rng.integers(8, 17))):
            hour = float(np.clip(rng.normal(15.0, 4.2), 7.2, 23.4))
            t0 = midnight + hour * 3600
            burst = float(rng.gamma(2.0, 90.0)) + 20.0     # seconds
            for sp in model.simulate(burst, rng=rng, t0=t0):
                rows.append((sp.state, sp.start, sp.end))

    rows.sort(key=lambda r: r[1])
    # drop any overlap created by two bursts landing on top of each other
    out: list[tuple[str, float, float]] = []
    for st, s, e in rows:
        if out and s < out[-1][2]:
            continue
        out.append((st, s, e))
    return out


def write_db(rows, db: Path) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    db.unlink(missing_ok=True)
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE events (
            id INTEGER PRIMARY KEY, app TEXT NOT NULL, start REAL NOT NULL,
            end REAL NOT NULL, device_id TEXT NOT NULL,
            source TEXT NOT NULL DEFAULT 'demo', title TEXT, ingested REAL NOT NULL
        );
        CREATE UNIQUE INDEX ux_events ON events (device_id, app, start, end);
        """
    )
    conn.executemany(
        "INSERT OR IGNORE INTO events (app,start,end,device_id,source,ingested)"
        " VALUES (?,?,?,'DEMO-DEVICE','demo',0)",
        rows,
    )
    conn.commit()
    conn.close()


def write_emoji_icons(icon_dir: Path) -> None:
    """Emoji only. Real App Store artwork is trademarked and is never committed."""
    icon_dir.mkdir(parents=True, exist_ok=True)
    manifest = {b: e for b, e, _, _ in DEMO_APPS}
    manifest.update({
        "SHELL": SHELL[1], "SYSTEM": "⚙️", "OTHER": "📦",
        "SLEEP": "🌙", "OFF_LONG": "🌑", "OFF_SHORT": "⏸️", "OFF": "⏸️",
    })
    (icon_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False)
    )
    (icon_dir / "titles.json").write_text("{}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=PROJECT / "docs")
    ap.add_argument("--days", type=int, default=DAYS)
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)

    work = PROJECT / "demo-out"
    work.mkdir(exist_ok=True)
    db = work / "demo.sqlite"

    states, Q = build_generator()
    rows = simulate_days(states, Q, a.days, a.seed)
    write_db(rows, db)
    print(f"simulated {len(rows)} intervals over {a.days} days")

    # Redirect BOTH private caches before importing the renderers, so nothing
    # personal can reach a page that gets committed.
    from phone_ctmc import icons
    from phone_ctmc import names

    write_emoji_icons(work / "icons")
    icons.ICON_DIR = work / "icons"
    icons.MANIFEST = work / "icons" / "manifest.json"
    icons.TITLES = work / "icons" / "titles.json"

    # names.display_name consults the private overlay FIRST, ahead of even the
    # synthetic states -- so an overlay keyed on SLEEP, SHELL or any
    # com.example.* would render a personal string straight into docs/.
    names.LOCAL_NAMES_PATH = work / "names_local.json"
    names._LOCAL = {}

    from phone_ctmc import interactive
    from phone_ctmc import report

    a.out.mkdir(parents=True, exist_ok=True)
    # The explorer links to "report.html"; in docs/ the file is demo-report.html.
    html = interactive.build_html(db, gap_threshold=60.0, coverage=None)
    html = html.replace('href="report.html"', 'href="demo-report.html"')
    (a.out / "demo.html").write_text(html, encoding="utf-8")
    (a.out / "demo-report.html").write_text(
        report.build_html(db, gap_threshold=60.0, coverage=0.95, k=None),
        encoding="utf-8",
    )
    for f in ("demo.html", "demo-report.html"):
        print(f"wrote {a.out / f}  ({(a.out / f).stat().st_size/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

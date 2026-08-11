#!/usr/bin/env python3
"""
collect.py — append new Screen Time App.InFocus intervals to a SQLite store.

Section 1.1 of the spec. Designed to be run repeatedly (launchd, or by hand);
runs overlap deliberately, so every write is idempotent.

Key properties:
  * Dedup is enforced by a UNIQUE index on (device_id, app, start, end), and all
    inserts go through INSERT OR IGNORE. Running twice adds no rows (test §5).
  * A watermark per device records the newest ingested `end`. The next run
    re-scans from (watermark - OVERLAP_SECONDS) because Biome delivers events
    late and out of order over iCloud; the UNIQUE index absorbs the re-reads.
  * Timestamps are stored as Unix seconds (float, UTC). Never local time.

Why in-process rather than shelling out to the aw-import-screentime CLI:
macOS grants Full Disk Access per-executable. A launchd job that spawns
`uv run ...` gives TCC a confusing chain of responsible processes. Importing
the decoder directly means exactly one binary (this project's .venv python)
needs the FDA grant.

SAFETY
------
This process runs with Full Disk Access, so it is deliberately constrained:

  * READ-ONLY everywhere except this project's data/ and out/ directories.
    Every write of collected data or rendered output goes through
    `_guard_write_path`, which resolves symlinks and refuses any target
    outside them, and lands owner-only (0700/0600) rather than at whatever
    the umask happens to be. Biome is only ever read: sync.db is opened with
    `mode=ro&immutable=1`, and SEGB streams are opened read-only by ccl_segb.
  * NO DELETES. This module contains no unlink/rmtree/remove of any kind, and
    neither does the vendored decoder.
  * NO NETWORK. The upstream helper `build_stitched_events_for_files` calls the
    iTunes Search API to resolve app titles, which would send your bundle IDs
    to Apple on every scheduled run. We deliberately do not use it; we call
    decode -> stitch -> clip directly. App titles are not needed to fit the
    model, since bundle IDs are the states.
  * The LaunchAgent invokes python with `-E -s` so PYTHONPATH, PYTHONSTARTUP
    and the user site-packages directory cannot inject code into an
    FDA-privileged interpreter.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import sqlite3
import sys
from pathlib import Path

from aw_import_screentime.__main__ import (
    SYNC_DB_PATH,
    get_device_ids,
    iter_app_in_focus_events,
    stitch_intervals,
    tail_device_files,
)

from phone_ctmc.paths import (
    DATA_DIR,
    OUT_DIR,
    PROJECT,
    guard_write_path,
    secure_dir,
    secure_file,
)

DB_PATH = DATA_DIR / "events.sqlite"
LOG_PATH = DATA_DIR / "collect.log"


def _guard_write_path(p: Path, *, roots: tuple[Path, ...] | None = None) -> Path:
    """Project-scoped wrapper; roots default to this module's DATA_DIR."""
    return guard_write_path(p, roots or (DATA_DIR,))


def decode_device_events(files, *, since: dt.datetime):
    """
    Decode -> stitch -> clip. No title enrichment, therefore no network access.

    Deliberately replaces aw_import_screentime.build_stitched_events_for_files,
    whose final step performs live iTunes Search API lookups.
    """
    raw = (ev for fp in files for ev in iter_app_in_focus_events(fp))
    events = list(stitch_intervals(raw, tzinfo=dt.timezone.utc))
    if since is None:
        return events
    # Filter WHOLE events; do not use clip_events_since. That helper rewrites a
    # straddling event's start to `since`, and since `since` moves every run,
    # the same session lands in the table under a different start each time and
    # the UNIQUE index never fires. Dropping the event instead keeps the store
    # genuinely idempotent -- the overlap window re-reads it in full next run.
    return [ev for ev in events if ev.timestamp >= since]

# Re-scan this far behind the watermark on every run. Biome/iCloud can deliver
# events well after the wall-clock time they describe.
OVERLAP_SECONDS = 3 * 86400

# Tolerance for clock skew before an event is treated as bogus.
FUTURE_SLACK_SECONDS = 3600

# Warn loudly if the newest stored event stops advancing.
STALE_WARN_DAYS = 4.0

# First-ever run reaches back this far. Biome retention on App.InFocus is on the
# order of three weeks, so this is generous; anything older is already gone.
COLD_START_SECONDS = 45 * 86400

logger = logging.getLogger("collect")

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY,
    app        TEXT    NOT NULL,
    start      REAL    NOT NULL,
    end        REAL    NOT NULL,
    device_id  TEXT    NOT NULL,
    source     TEXT    NOT NULL DEFAULT 'biome',
    title      TEXT,
    ingested   REAL    NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_events
    ON events (device_id, app, start, end);
CREATE INDEX IF NOT EXISTS ix_events_start ON events (device_id, start);

CREATE TABLE IF NOT EXISTS watermark (
    device_id  TEXT PRIMARY KEY,
    last_end   REAL NOT NULL,
    updated    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY,
    started    REAL NOT NULL,
    finished   REAL,
    device_id  TEXT,
    scanned    INTEGER,
    inserted   INTEGER,
    status     TEXT,
    detail     TEXT
);
"""


def connect(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path = _guard_write_path(db_path)
    secure_dir(db_path.parent)
    conn = sqlite3.connect(db_path, timeout=30.0)
    # The DB and its WAL/shm siblings hold the raw usage record; owner-only.
    for suffix in ("", "-wal", "-shm"):
        secure_file(Path(str(db_path) + suffix))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(SCHEMA)
    return conn


def hours_since_last_success(conn: sqlite3.Connection) -> float | None:
    """
    Hours since the last run that actually read something.

    Deliberately excludes 'empty' and 'error' runs. A run that decoded nothing
    must not throttle the next attempt: the usual cause is a lost Full Disk
    Access grant, and backing off for 20h at a time against a three-week
    retention window is how you lose data permanently.
    """
    row = conn.execute(
        "SELECT MAX(finished) FROM runs "
        "WHERE status = 'ok' AND scanned > 0 AND finished IS NOT NULL"
    ).fetchone()
    if not row or row[0] is None:
        return None
    return (dt.datetime.now(dt.timezone.utc).timestamp() - row[0]) / 3600.0


def get_watermark(conn: sqlite3.Connection, device_id: str) -> float | None:
    row = conn.execute(
        "SELECT last_end FROM watermark WHERE device_id = ?", (device_id,)
    ).fetchone()
    return row[0] if row else None


def set_watermark(conn: sqlite3.Connection, device_id: str, last_end: float) -> None:
    conn.execute(
        """INSERT INTO watermark (device_id, last_end, updated) VALUES (?, ?, ?)
           ON CONFLICT(device_id) DO UPDATE SET
             last_end = MAX(last_end, excluded.last_end),
             updated  = excluded.updated""",
        (device_id, last_end, dt.datetime.now(dt.timezone.utc).timestamp()),
    )


def collect_device(
    conn: sqlite3.Connection,
    device_id: str,
    *,
    since_override: float | None = None,
    file_limit: int = 0,
) -> tuple[int, int]:
    """Decode this device's stream and upsert. Returns (scanned, inserted)."""
    now = dt.datetime.now(dt.timezone.utc).timestamp()
    wm = get_watermark(conn, device_id)
    if since_override is not None:
        since_ts = since_override
    elif wm is None:
        since_ts = now - COLD_START_SECONDS
    else:
        since_ts = wm - OVERLAP_SECONDS
    since = dt.datetime.fromtimestamp(since_ts, dt.timezone.utc)

    run = conn.execute(
        "INSERT INTO runs (started, device_id, status) VALUES (?, ?, 'running')",
        (now, device_id),
    ).lastrowid
    conn.commit()

    try:
        files = tail_device_files(device_id, limit=file_limit)
        events = decode_device_events(files, since=since)
    except Exception as exc:  # noqa: BLE001 - record and re-raise
        conn.execute(
            "UPDATE runs SET finished=?, status='error', detail=? WHERE id=?",
            (dt.datetime.now(dt.timezone.utc).timestamp(), repr(exc)[:500], run),
        )
        conn.commit()
        raise

    rows = []
    n_future = 0
    for ev in events:
        start = ev.timestamp.timestamp()
        if start > now + FUTURE_SLACK_SECONDS:
            n_future += 1
            continue
        dur = ev.duration.total_seconds() if hasattr(ev.duration, "total_seconds") else float(ev.duration)
        app = ev.data.get("app")
        if not app:
            continue
        rows.append((app, start, start + dur, device_id, "biome", ev.data.get("title"), now))

    if n_future:
        logger.warning("device %s: dropped %d event(s) dated in the future",
                       device_id[:8], n_future)

    before = conn.execute("SELECT COUNT(*) FROM events WHERE device_id=?", (device_id,)).fetchone()[0]
    conn.executemany(
        """INSERT OR IGNORE INTO events (app, start, end, device_id, source, title, ingested)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        rows,
    )
    after = conn.execute("SELECT COUNT(*) FROM events WHERE device_id=?", (device_id,)).fetchone()[0]
    inserted = after - before

    if rows:
        # Clamp to now. The watermark only ever advances, so a single corrupt
        # record or a skewed device clock dated in the future would push it
        # past every real event and silently stop collection for good -- with
        # the run still reporting status='ok', scanned=0.
        newest = max(r[2] for r in rows)
        if newest > now + FUTURE_SLACK_SECONDS:
            logger.warning(
                "device %s: newest event is %.1f days in the future; clamping "
                "the watermark to now", device_id[:8], (newest - now) / 86400,
            )
        set_watermark(conn, device_id, min(newest, now))

    # 'empty' is not 'ok'. The vendored file walker swallows PermissionError and
    # returns no files, so a lost Full Disk Access grant or a disabled "Share
    # Across Devices" looks exactly like a quiet successful run -- and an 'ok'
    # row would then satisfy the throttle and suppress retries for ~20h, while
    # Apple expires the unread data after about three weeks.
    status = "ok" if rows else "empty"
    conn.execute(
        "UPDATE runs SET finished=?, scanned=?, inserted=?, status=? WHERE id=?",
        (dt.datetime.now(dt.timezone.utc).timestamp(), len(rows), inserted,
         status, run),
    )
    conn.commit()
    logger.info(
        "device %s: scanned=%d inserted=%d (since=%s, files=%d)",
        device_id[:8], len(rows), inserted, since.isoformat(timespec="seconds"), len(files),
    )
    return len(rows), inserted


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", "-d", action="append", help="restrict to device id(s)")
    p.add_argument("--since-days", type=float, help="override lookback window, in days")
    p.add_argument("--file-limit", type=int, default=0, help="SEGB files per device (0=all)")
    p.add_argument("--db", type=Path, default=DB_PATH)
    p.add_argument("--quiet", action="store_true")
    p.add_argument(
        "--min-interval-hours", type=float, default=20.0,
        help="skip if a run succeeded more recently than this (0 disables). "
             "launchd fires RunAtLoad on every login, so this is what actually "
             "enforces 'at most once a day'.",
    )
    p.add_argument("--force", action="store_true", help="ignore --min-interval-hours")
    p.add_argument(
        "--report", action="store_true",
        help="regenerate the HTML report after collecting, so the daily job is "
             "collect-then-analyse in a single scheduled task",
    )
    args = p.parse_args(argv)

    secure_dir(LOG_PATH.parent)
    handlers: list[logging.Handler] = [logging.FileHandler(LOG_PATH)]
    secure_file(LOG_PATH)
    stream = logging.StreamHandler(sys.stderr)
    # --quiet suppresses progress, never problems. Removing the stream handler
    # entirely (the previous behaviour) left launchd's stderr log empty on
    # failure, which is precisely when someone goes looking at it.
    stream.setLevel(logging.WARNING if args.quiet else logging.INFO)
    handlers.append(stream)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    # The importer chatters at INFO on every device lookup.
    logging.getLogger("aw_import_screentime").setLevel(logging.WARNING)
    logging.getLogger("__main__").setLevel(logging.WARNING)

    since_override = None
    if args.since_days is not None:
        since_override = dt.datetime.now(dt.timezone.utc).timestamp() - args.since_days * 86400

    conn = connect(args.db)

    if not args.force and args.min_interval_hours > 0:
        age = hours_since_last_success(conn)
        if age is not None and age < args.min_interval_hours:
            logger.info(
                "skipping: last successful run was %.1fh ago (< %.1fh). Use --force to override.",
                age, args.min_interval_hours,
            )
            conn.close()
            return 0

    devices = args.device or get_device_ids(SYNC_DB_PATH, platform=2)
    if not devices:
        logger.error(
            "No iOS devices found in %s. Is 'Share Across Devices' on, and does "
            "this binary have Full Disk Access?", SYNC_DB_PATH,
        )
        return 2

    total_new = 0
    failures = 0
    for dev in devices:
        try:
            _, ins = collect_device(
                conn, dev, since_override=since_override, file_limit=args.file_limit
            )
            total_new += ins
        except Exception:
            logger.exception("device %s failed", dev[:8])
            failures += 1

    n, lo, hi = conn.execute(
        "SELECT COUNT(*), MIN(start), MAX(end) FROM events"
    ).fetchone()
    fmt = lambda t: dt.datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M") if t else "-"
    logger.info("store: %d rows, %s .. %s  (+%d new this run)", n, fmt(lo), fmt(hi), total_new)

    if hi is not None:
        stale_days = (dt.datetime.now(dt.timezone.utc).timestamp() - hi) / 86400
        if stale_days > STALE_WARN_DAYS:
            logger.error(
                "no new Screen Time data for %.1f days. Check that Full Disk "
                "Access is still granted to %s and that 'Share Across Devices' "
                "is on. Apple expires this data after about three weeks.",
                stale_days, sys.executable,
            )
            failures += 1
    conn.close()

    if args.report and n:
        # Imported lazily: matplotlib/networkx are only needed for reporting,
        # so a collection-only run stays fast and dependency-light.
        secure_dir(OUT_DIR)

        # Imported here rather than at module scope: matplotlib and networkx
        # are only needed for rendering, so a collection-only run stays fast.
        # By name, not via __import__ -- a string import let a stale module
        # name survive a refactor as a runtime-only failure.
        from phone_ctmc import interactive, report

        # index.html is the landing page and links to report.html, so both are
        # regenerated together -- otherwise the explorer silently goes stale
        # while the report keeps updating.
        for name, build in (
            ("index.html", lambda: interactive.build_html(
                args.db, gap_threshold=60.0, coverage=None)),
            ("report.html", lambda: report.build_html(
                args.db, gap_threshold=60.0, coverage=0.95, k=None)),
        ):
            try:
                out = _guard_write_path(OUT_DIR / name, roots=(DATA_DIR, OUT_DIR))
                out.write_text(build(), encoding="utf-8")
                secure_file(out)      # a rendered report is real usage data
                logger.info("wrote %s", out)
            except Exception:
                # Count it. Leaving exit 0 here reinstates exactly the silent
                # staleness the paired regeneration exists to prevent.
                failures += 1
                logger.exception("%s failed (collection still succeeded)", name)

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

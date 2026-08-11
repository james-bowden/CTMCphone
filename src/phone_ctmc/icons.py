#!/usr/bin/env python3
"""
icons.py — fetch and cache an icon per app, once, on demand.

    python icons.py            fetch anything missing
    python icons.py --refresh  re-fetch everything
    python icons.py --offline  build the manifest from cache only, no network

THIS IS THE ONE PART OF THE PROJECT THAT USES THE NETWORK, and it is never run
by the scheduled collector. Run it by hand.

What it discloses, precisely, so you can decide:

  * Every bundle id in your database is sent to itunes.apple.com. That includes
    banking and health apps.
  * Artwork is then downloaded from *.mzstatic.com, a second Apple host.
  * Requests go out in a SHUFFLED order, so the sequence does not reveal which
    apps you use most.
  * Results, including definitive "no such app" answers, are cached under
    data/icons/. A second run re-requests only what is still unresolved; a
    transient network failure stays retryable rather than being cached.

Anything without an icon -- the OFF states, OTHER, and any app Apple does not
return -- gets an emoji instead, so every state always has a glyph.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from phone_ctmc.paths import DATA_DIR, PROJECT, guard_write_path, secure_dir, secure_file

ICON_DIR = DATA_DIR / "icons"
MANIFEST = ICON_DIR / "manifest.json"
TITLES = ICON_DIR / "titles.json"
MISSES = ICON_DIR / "misses.json"

SIZE = 48
TIMEOUT = 6.0
DELAY = 0.25  # be polite to a free API

# States that have no App Store entry by construction.
EMOJI: dict[str, str] = {
    "SLEEP": "🌙",
    "OFF_LONG": "🌑",
    "OFF_SHORT": "⏸️",
    "OFF": "⏸️",
    "OTHER": "📦",
    "SHELL": "🏠",
    "SYSTEM": "⚙️",
}
FALLBACK = "📱"

# A few Apple system bundles the Search API does not index.
SYSTEM_EMOJI: dict[str, str] = {
    "com.apple.springboard.home-screen-open-folder": "📂",
    "com.apple.springboard.today-view": "📋",
    "com.apple.SleepLockScreen": "🔒",
    "com.apple.InCallService": "📞",
    "com.apple.mobilephone": "☎️",
    "com.apple.PassbookUIService": "🎫",
    "com.apple.Passbook": "🎫",
    "com.apple.ScreenshotServicesService": "📸",
    "com.apple.LocalAuthenticationUIService": "🔑",
    "com.apple.CoreServicesUIAgent": "⚙️",
    "com.apple.susuiservice": "⚙️",
    "com.apple.WebSheet": "🌐",
    "com.apple.Bridge": "⌚",
    "com.apple.SOSBuddy": "🆘",
    "com.apple.ContinuityCaptureShieldUI": "🎥",
    "com.apple.SharingViewService": "🔗",
    "com.apple.ClockAngel": "⏰",
}


def safe_name(bundle: str) -> str:
    """A filesystem-safe stem. Bundle ids come from decoded device data."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", bundle)[:120]


def bundles_in_db(db: Path) -> list[str]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT app, SUM(end-start) s FROM events GROUP BY app ORDER BY s DESC"
        ).fetchall()
    finally:
        conn.close()
    return [a for a, _ in rows]


def lookup(bundle: str, country: str = "us"):
    """
    Return (artwork_url, app_store_title, answered).

    `answered` is True only when Apple actually replied. A network failure must
    stay retryable; only a definitive "no such bundle" is worth caching, or one
    flaky run would permanently suppress an icon.
    """
    q = urllib.parse.urlencode({"bundleId": bundle, "country": country})
    req = urllib.request.Request(
        f"https://itunes.apple.com/lookup?{q}",
        # A neutral agent string. A project-specific one would let successive
        # runs be linked together at the far end.
        headers={"User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            payload = json.loads(r.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None, None, False
    results = payload.get("results") or []
    if not results:
        return None, None, True          # answered, and Apple has no such app
    first = results[0]
    art = (first.get("artworkUrl100") or first.get("artworkUrl60")
           or first.get("artworkUrl512"))
    return art, (first.get("trackName") or first.get("trackCensoredName")), True


def fetch_png(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT) as r:
            raw = r.read()
    except (urllib.error.URLError, TimeoutError, OSError):
        return None
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(raw)).convert("RGBA")
        im.thumbnail((SIZE, SIZE), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "PNG", optimize=True)
        return buf.getvalue()
    except Exception:
        return raw  # store the original rather than nothing


def build(db: Path, *, refresh: bool = False, offline: bool = False) -> dict:
    secure_dir(guard_write_path(ICON_DIR, (DATA_DIR,)))
    manifest: dict[str, str] = {}
    if MANIFEST.exists() and not refresh:
        manifest = json.loads(MANIFEST.read_text())

    titles: dict[str, str] = {}
    if TITLES.exists() and not refresh:
        titles = json.loads(TITLES.read_text())

    # Bundles Apple has already told us it does not know. Without this, every
    # run re-sends exactly the ids that produced no icon -- Apple system
    # bundles, delisted apps, and anything that failed transiently.
    misses: dict[str, str] = {}
    if MISSES.exists() and not refresh:
        try:
            misses = json.loads(MISSES.read_text())
        except (OSError, json.JSONDecodeError):
            misses = {}

    wanted = bundles_in_db(db) + list(EMOJI)
    # bundles_in_db is ordered by total screen time. Sending them in that order
    # would disclose the user's app RANKING on top of the app list itself.
    rng = random.Random(0)
    rng.shuffle(wanted)
    fetched = skipped = failed = 0

    for b in wanted:
        if b in EMOJI:
            manifest[b] = EMOJI[b]
            continue
        if b in SYSTEM_EMOJI:
            manifest[b] = SYSTEM_EMOJI[b]
            continue

        # A bundle id is interpolated into a filename; keep it inside data/.
        png = guard_write_path(ICON_DIR / f"{safe_name(b)}.png", (DATA_DIR,))
        if png.exists() and not refresh:
            manifest[b] = png.name
            skipped += 1
            continue
        if misses.get(b) == "absent" and not refresh:
            manifest.setdefault(b, FALLBACK)
            skipped += 1
            continue
        if offline:
            manifest.setdefault(b, FALLBACK)
            continue

        url, title, answered = lookup(b)
        if title:
            titles[b] = title
        data = fetch_png(url) if url else None
        if data:
            png.write_bytes(data)
            manifest[b] = png.name
            fetched += 1
            print(f"  fetched {b}")
        else:
            # Only remember a definitive "Apple has no such bundle". A network
            # failure must stay retryable, or one flaky run poisons the cache.
            if answered:
                misses[b] = "absent"
            manifest[b] = FALLBACK
            failed += 1
            print(f"  no icon {b}")
        time.sleep(DELAY)

    MANIFEST.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    TITLES.write_text(json.dumps(titles, indent=1, ensure_ascii=False))
    MISSES.write_text(json.dumps(misses, indent=1, ensure_ascii=False))
    for f in (MANIFEST, TITLES, MISSES):
        secure_file(f)
    print(f"\n{len(manifest)} states: {fetched} fetched, {skipped} cached, "
          f"{failed} using an emoji fallback")
    print(f"manifest: {MANIFEST}")
    return manifest


def load_store_titles() -> dict[str, str]:
    """
    App Store titles cached by a previous run. Local only.

    A fallback for apps missing from names.DISPLAY_NAMES; the curated table
    still wins, because App Store titles are often marketing strings
    ("Slack - Where Work Happens") rather than the home-screen label.
    """
    if not TITLES.exists():
        return {}
    try:
        return json.loads(TITLES.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def load_icons() -> dict[str, str]:
    """
    bundle -> either an emoji, or a `data:image/png;base64,...` URI.

    Returns {} when no manifest exists, so callers degrade to text labels
    rather than failing. Purely local; never touches the network.
    """
    if not MANIFEST.exists():
        return {}
    out: dict[str, str] = {}
    for bundle, val in json.loads(MANIFEST.read_text()).items():
        if val.endswith(".png"):
            p = ICON_DIR / val
            if p.exists():
                out[bundle] = ("data:image/png;base64,"
                               + base64.b64encode(p.read_bytes()).decode())
                continue
            out[bundle] = FALLBACK
        else:
            out[bundle] = val
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=PROJECT / "data" / "events.sqlite")
    p.add_argument("--refresh", action="store_true", help="re-fetch even if cached")
    p.add_argument("--offline", action="store_true", help="no network; cache only")
    a = p.parse_args(argv)

    if not a.offline:
        print("Contacting itunes.apple.com to resolve app icons.")
        print("This discloses your app bundle IDs to Apple. Ctrl-C to abort.\n")
    build(a.db, refresh=a.refresh, offline=a.offline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

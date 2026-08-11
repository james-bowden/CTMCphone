#!/usr/bin/env python3
"""
names.py — bundle identifier -> the name you actually see on your phone.

Shipped with the code, not with the data. This file contains no usage history:
it is a static lookup table of public bundle identifiers, so it is safe to
commit and share, and it makes every report readable for anyone who installs
the project. Extend it freely.

Resolution order, best first:

  1. data/names_local.json -- your own overrides, gitignored. Put anything
     revealing here rather than in the table below: a curated list of the exact
     apps someone uses is itself personal data. A handful of regional, banking
     or health apps is enough to narrow down where they live and bank, so those
     belong in the private overlay even though a name table looks harmless.
  2. DISPLAY_NAMES below -- curated and shipped, and the only place that can
     turn opaque internal services like `com.apple.ClockAngel` into "Alarm".
  3. The App Store title cached by icons.py, when it has been run.
  4. `prettify()` -- a last-resort heuristic on the bundle id.

Apple's system bundles are the reason this file has to exist. They are not in
the App Store, so no lookup can name them, and their internal names bear little
relation to the UI: the alarm is "ClockAngel", Photos is "mobileslideshow", the
phone/FaceTime UI is "InCallService".
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from phone_ctmc.paths import DATA_DIR

# States created by the normalizer, not by any app.
SYNTHETIC = {
    "OFF": "Screen off",
    "OFF_SHORT": "Off (short)",
    "OFF_LONG": "Off (long)",
    "SLEEP": "Asleep",
    "OTHER": "Other apps",
    "SHELL": "Home & lock screen",
    "SYSTEM": "System sheets",
}

# ---------------------------------------------------------------------------
# State grouping
# ---------------------------------------------------------------------------
# Some bundles are not destinations at all -- they are the iOS shell you pass
# THROUGH on the way somewhere. Left ungrouped they can dominate the transition
# counts -- the home-screen folder is often the single most-visited state --
# while carrying almost no time, which crowds out the apps you care about.
#
# Grouping happens in the normalizer, before state selection, and is followed
# by another adjacency merge -- otherwise lock-screen -> home-screen becomes a
# SHELL -> SHELL self-transition, which a CTMC cannot represent.
#
# Set gap_threshold's sibling flag --no-group (or group=False) to switch this
# off and see the raw states.
STATE_GROUPS: dict[str, str] = {
    # the navigation shell: unlocking, the home screen, widgets, Control Centre
    "com.apple.SleepLockScreen": "SHELL",
    "com.apple.springboard.home-screen-open-folder": "SHELL",
    "com.apple.springboard.today-view": "SHELL",
    "com.apple.control-center": "SHELL",
    "com.apple.LocalAuthenticationUIService": "SHELL",

    # modal system UI that interrupts whatever you were doing
    "com.apple.CoreServicesUIAgent": "SYSTEM",
    "com.apple.susuiservice": "SYSTEM",
    "com.apple.WebSheet": "SYSTEM",
    "com.apple.SharingViewService": "SYSTEM",
    "com.apple.ContinuityCaptureShieldUI": "SYSTEM",
}


def group_of(bundle: str) -> str:
    """The grouped state id for a bundle, or the bundle itself."""
    return STATE_GROUPS.get(bundle, bundle)

DISPLAY_NAMES: dict[str, str] = {
    # ---- Apple system services (the ones no lookup can resolve) ----------
    "com.apple.ClockAngel": "Alarm",
    "com.apple.mobiletimer": "Clock",
    "com.apple.InCallService": "Call / FaceTime",
    "com.apple.mobilephone": "Phone",
    "com.apple.MobileSMS": "Messages",
    "com.apple.mobileslideshow": "Photos",
    "com.apple.mobilesafari": "Safari",
    "com.apple.mobilemail": "Mail",
    "com.apple.mobilenotes": "Notes",
    "com.apple.camera": "Camera",
    "com.apple.calculator": "Calculator",
    "com.apple.weather": "Weather",
    "com.apple.Health": "Health",
    "com.apple.VoiceMemos": "Voice Memos",
    "com.apple.iBooks": "Books",
    "com.apple.AppStore": "App Store",
    "com.apple.Preferences": "Settings",
    "com.apple.shortcuts": "Shortcuts",
    "com.apple.Passbook": "Wallet",
    "com.apple.PassbookUIService": "Apple Pay",
    "com.apple.control-center": "Control Centre",
    "com.apple.SleepLockScreen": "Lock screen",
    "com.apple.springboard.home-screen-open-folder": "Home screen folder",
    "com.apple.springboard.today-view": "Today view",
    "com.apple.ScreenshotServicesService": "Screenshot",
    "com.apple.SharingViewService": "Share sheet",
    "com.apple.WebSheet": "Web sign-in",
    "com.apple.LocalAuthenticationUIService": "Face ID prompt",
    "com.apple.SOSBuddy": "Emergency SOS",
    "com.apple.Bridge": "Watch",
    "com.apple.ContinuityCaptureShieldUI": "Continuity Camera",
    "com.apple.CoreServicesUIAgent": "System dialog",
    "com.apple.susuiservice": "Software Update",

    # ---- Google ----------------------------------------------------------
    "com.google.Maps": "Google Maps",
    "com.google.Gmail": "Gmail",
    "com.google.calendar": "Google Calendar",
    "com.google.Drive": "Google Drive",
    "com.google.photos": "Google Photos",
    "com.google.Translate": "Translate",
    "com.google.ios.youtube": "YouTube",
    "com.google.ios.youtubemusic": "YouTube Music",
    "com.google.chrome.ios": "Chrome",

    # ---- messaging and social -------------------------------------------
    "com.facebook.Facebook": "Facebook",
    "com.facebook.Messenger": "Messenger",
    "com.burbn.instagram": "Instagram",
    "com.tinyspeck.chatlyio": "Slack",
    "org.whispersystems.signal": "Signal",
    "net.whatsapp.WhatsApp": "WhatsApp",
    "ph.telegra.Telegraph": "Telegram",
    "com.hammerandchisel.discord": "Discord",
    "com.atebits.Tweetie2": "X / Twitter",
    "com.zhiliaoapp.musically": "TikTok",
    "com.reddit.Reddit": "Reddit",
    "com.linkedin.LinkedIn": "LinkedIn",
    "com.toyopagroup.picaboo": "Snapchat",

    # ---- tools and AI ----------------------------------------------------
    "com.anthropic.claude": "Claude",
    "com.openai.chat": "ChatGPT",
    "com.duckduckgo.mobile.ios": "DuckDuckGo",
    "com.github.stormbreaker.prod": "GitHub",
    "com.microsoft.Office.Outlook": "Outlook",
    "com.spotify.client": "Spotify",
    "com.netflix.Netflix": "Netflix",

    # ---- transport, food, money, health ---------------------------------
    "com.ubercab.UberClient": "Uber",
    "com.ubercab.UberEats": "Uber Eats",
    "com.zimride.instant": "Lyft",
    "doordash.DoorDashConsumer": "DoorDash",
    "com.yelp.yelpiphone": "Yelp",
    "com.amazon.Amazon": "Amazon",
    "com.ebay.iphone": "eBay",
    "net.kortina.labs.Venmo": "Venmo",

    # ---- outdoors and fitness -------------------------------------------
    "com.strava.stravaride": "Strava",
    "com.alltrails.AllTrails": "AllTrails",
}

# Your own additions, gitignored. Regional shops, transit agencies, banks and
# health portals belong here rather than above: a dozen such entries under a
# real name narrows down where someone lives, banks and gets treated, even
# though no timings are involved.
LOCAL_NAMES_PATH = DATA_DIR / "names_local.json"


def load_local_names() -> dict[str, str]:
    """Private overrides from data/names_local.json. Missing file is fine."""
    try:
        data = json.loads(LOCAL_NAMES_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str)}


_LOCAL: dict[str, str] | None = None

# Applied to whatever survives, longest prefix first.
_VENDOR_PREFIXES = (
    "com.apple.", "com.google.ios.", "com.google.", "com.facebook.",
    "com.microsoft.", "com.amazon.", "com.ubercab.", "org.", "com.", "net.",
)


# Segments that describe a platform rather than the app.
_NOISE_SEGMENTS = frozenset(
    {"ios", "iphone", "ipad", "mobile", "app", "apps", "prod", "client", "native"}
)


def prettify(bundle: str) -> str:
    """
    Heuristic fallback for an unknown bundle id.

    Noise segments are dropped BEFORE picking the significant one. Taking the
    last segment first and then stripping noise from it left nothing for ids
    ending in a platform word -- `com.acmecorp.ios` rendered as the raw
    reverse-DNS string, which is exactly what this function exists to avoid.

    Deliberately conservative; the curated table above is the real answer.
    """
    s = bundle
    for pre in _VENDOR_PREFIXES:
        if s.startswith(pre):
            s = s[len(pre):]
            break

    segments = [x for x in s.split(".") if x and x.lower() not in _NOISE_SEGMENTS]
    core = segments[-1] if segments else s.replace(".", " ").strip()

    core = re.sub(r"[-_]+", " ", core)
    core = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", core)   # camelCase -> camel Case
    core = " ".join(core.split())
    if not core:
        return bundle
    return core.title() if core.islower() else core


def display_name(bundle: str, store_titles: dict[str, str] | None = None) -> str:
    """Local override, else curated name, else App Store title, else heuristic."""
    global _LOCAL
    if _LOCAL is None:
        _LOCAL = load_local_names()
    if bundle in _LOCAL:
        return _LOCAL[bundle]
    if bundle in SYNTHETIC:
        return SYNTHETIC[bundle]
    if bundle in DISPLAY_NAMES:
        return DISPLAY_NAMES[bundle]
    if store_titles and bundle in store_titles and store_titles[bundle]:
        return store_titles[bundle]
    return prettify(bundle)


def short_name(bundle: str, n: int = 26,
               store_titles: dict[str, str] | None = None) -> str:
    """display_name truncated for table cells and graph labels."""
    s = display_name(bundle, store_titles)
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def coverage(bundles) -> tuple[int, int, list[str]]:
    """(named, total, unnamed). Materialised once, so a generator works."""
    items = list(bundles)
    unknown = [b for b in items
               if b not in DISPLAY_NAMES and b not in SYNTHETIC]
    return len(items) - len(unknown), len(items), unknown


if __name__ == "__main__":
    import argparse
    import sqlite3
    from pathlib import Path

    ap = argparse.ArgumentParser(
        description="Show how each bundle id in the store will be labelled.")
    ap.add_argument("--db", type=Path,
                    default=DATA_DIR / "events.sqlite")
    a = ap.parse_args()

    conn = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    rows = conn.execute(
        "SELECT app, SUM(end-start) s FROM events GROUP BY app ORDER BY s DESC"
    ).fetchall()
    conn.close()

    try:
        from phone_ctmc.icons import load_store_titles

        titles = load_store_titles()
    except Exception:
        titles = {}

    named, total, unknown = coverage([b for b, _ in rows])
    print(f"{named}/{total} bundles have a curated name\n")
    print(f"{'bundle':52} {'displayed as':28} source")
    for b, _ in rows:
        src = ("curated" if b in DISPLAY_NAMES else
               "app store" if b in titles else "heuristic")
        print(f"{b[:52]:52} {display_name(b, titles)[:28]:28} {src}")
    if unknown:
        print(f"\n{len(unknown)} without a curated name:")
        for b in unknown:
            print(f"  \"{b}\": \"{display_name(b, titles)}\",")

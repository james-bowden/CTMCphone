"""
Tests for the bundle-id -> display-name table.

No real usage data here: names.py is a static table of public identifiers, and
these tests only exercise the lookup logic and the fallback chain.
"""

import pytest

from phone_ctmc.names import (
    DISPLAY_NAMES,
    SYNTHETIC,
    coverage,
    display_name,
    prettify,
    short_name,
)


# --------------------------------------------------------------------------
# resolution order
# --------------------------------------------------------------------------

def test_curated_name_wins_over_everything():
    assert display_name("com.apple.ClockAngel") == "Alarm"
    assert display_name("com.apple.ClockAngel", {"com.apple.ClockAngel": "X"}) == "Alarm"


def test_synthetic_states_are_named():
    for k in ("OFF", "OFF_SHORT", "OFF_LONG", "SLEEP", "OTHER"):
        assert display_name(k) == SYNTHETIC[k]
        assert not display_name(k).startswith("com.")


def test_store_title_used_when_not_curated():
    assert display_name("com.acme.widget", {"com.acme.widget": "Widget Pro"}) == "Widget Pro"


def test_heuristic_used_when_nothing_else():
    assert display_name("com.acme.widget") == "Widget"


def test_empty_store_title_falls_through_to_heuristic():
    assert display_name("com.acme.widget", {"com.acme.widget": ""}) == "Widget"


# --------------------------------------------------------------------------
# the opaque Apple services this table exists for
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bundle,expected", [
    ("com.apple.ClockAngel", "Alarm"),
    ("com.apple.InCallService", "Call / FaceTime"),
    ("com.apple.mobileslideshow", "Photos"),
    ("com.apple.MobileSMS", "Messages"),
    ("com.tinyspeck.chatlyio", "Slack"),
    ("com.apple.SleepLockScreen", "Lock screen"),
    ("com.apple.ScreenshotServicesService", "Screenshot"),
    ("com.apple.control-center", "Control Centre"),
    ("com.google.ios.youtubemusic", "YouTube Music"),
    ("com.zimride.instant", "Lyft"),
    ("com.burbn.instagram", "Instagram"),
])
def test_opaque_bundles_map_to_the_name_you_would_recognise(bundle, expected):
    assert display_name(bundle) == expected


def test_no_curated_name_still_looks_like_a_bundle_id():
    for bundle, name in DISPLAY_NAMES.items():
        assert not name.startswith("com."), f"{bundle} -> {name}"
        assert name.strip() == name and name


# --------------------------------------------------------------------------
# heuristic fallback
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bundle,expected", [
    ("com.acme.CoolThing", "Cool Thing"),
    ("com.acme.cool-thing", "Cool Thing"),
    ("com.acme.cool_thing", "Cool Thing"),
    ("org.example.Tracker", "Tracker"),
])
def test_prettify_splits_and_titlecases(bundle, expected):
    assert prettify(bundle) == expected


@pytest.mark.parametrize("bundle,expected", [
    # Regression: these all ended in a platform segment, so stripping noise
    # AFTER picking the last segment left nothing and returned the raw id.
    ("com.acmecorp.ios", "Acmecorp"),
    ("com.foo.app", "Foo"),
    ("com.acme.ios", "Acme"),
    ("com.b.prod", "B"),
    ("com.zzz.mobile", "Zzz"),
])
def test_platform_segments_never_swallow_the_name(bundle, expected):
    got = prettify(bundle)
    assert got == expected
    assert not got.startswith("com."), "fell through to the raw bundle id"


def test_prettify_never_returns_empty():
    for b in ("com.", "x", "com.apple.", "..."):
        assert prettify(b)


# --------------------------------------------------------------------------
# truncation
# --------------------------------------------------------------------------

def test_short_name_truncates_with_ellipsis():
    out = short_name("com.example.AVeryLongApplicationName", 8)
    assert len(out) <= 8 and out.endswith("…")


def test_short_name_leaves_short_names_alone():
    assert short_name("com.apple.MobileSMS", 26) == "Messages"


# --------------------------------------------------------------------------
# coverage helper
# --------------------------------------------------------------------------

def test_coverage_reports_unnamed_bundles():
    named, total, unknown = coverage(
        ["com.apple.MobileSMS", "SLEEP", "com.nobody.knows"]
    )
    assert (named, total) == (2, 3)
    assert unknown == ["com.nobody.knows"]


# --------------------------------------------------------------------------
# private overlay
# --------------------------------------------------------------------------
# Regional shops, transit agencies, banks and health portals are kept out of
# the shipped table: a dozen such entries under a real name narrows down where
# someone lives and banks, even with no timings attached.

def test_local_overlay_beats_the_shipped_table(tmp_path, monkeypatch):
    import json

    from phone_ctmc import names as n

    f = tmp_path / "names_local.json"
    f.write_text(json.dumps({"com.apple.MobileSMS": "Texts",
                             "com.local.shop": "Corner Shop"}))
    monkeypatch.setattr(n, "LOCAL_NAMES_PATH", f)
    monkeypatch.setattr(n, "_LOCAL", None)

    assert n.display_name("com.apple.MobileSMS") == "Texts"
    assert n.display_name("com.local.shop") == "Corner Shop"


def test_missing_overlay_is_not_an_error(tmp_path, monkeypatch):
    from phone_ctmc import names as n

    monkeypatch.setattr(n, "LOCAL_NAMES_PATH", tmp_path / "absent.json")
    monkeypatch.setattr(n, "_LOCAL", None)
    assert n.load_local_names() == {}
    assert n.display_name("com.apple.MobileSMS") == "Messages"


def test_corrupt_overlay_is_not_an_error(tmp_path, monkeypatch):
    from phone_ctmc import names as n

    f = tmp_path / "names_local.json"
    f.write_text("{ not json")
    monkeypatch.setattr(n, "LOCAL_NAMES_PATH", f)
    monkeypatch.setattr(n, "_LOCAL", None)
    assert n.load_local_names() == {}


def test_private_overlay_does_not_leak_into_the_shipped_table():
    """
    Anything a user put in their private overlay must not also appear in the
    committed table, or moving it there achieved nothing.

    Deliberately checks the overlap rather than listing bundles: an earlier
    version of this test enumerated the very identifiers it was meant to keep
    out of the repository, which re-leaked them into a public file.
    """
    from phone_ctmc.names import load_local_names

    local = load_local_names()
    if not local:
        pytest.skip("no private overlay on this machine")
    overlap = set(local) & set(DISPLAY_NAMES)
    assert not overlap, (
        f"{sorted(overlap)} is in both the private overlay and the shipped "
        "table; remove it from names.DISPLAY_NAMES"
    )

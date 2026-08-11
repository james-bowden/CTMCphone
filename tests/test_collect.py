"""
Tests for the collector: dedup/idempotency (spec section 5) and the safety
constraints that matter because this code runs with Full Disk Access.
"""

import datetime as dt
import socket

import pytest

from phone_ctmc import collect


# --------------------------------------------------------------------------
# safety: writes are confined to the project's data/ directory
# --------------------------------------------------------------------------

def test_guard_allows_paths_inside_data_dir():
    p = collect._guard_write_path(collect.DATA_DIR / "events.sqlite")
    assert p.parent == collect.DATA_DIR.resolve()


def test_guard_allows_the_data_dir_itself():
    assert collect._guard_write_path(collect.DATA_DIR) == collect.DATA_DIR.resolve()


@pytest.mark.parametrize(
    "bad",
    [
        "~/Documents/thesis.docx",
        "/tmp/elsewhere.sqlite",
        str(collect.PROJECT / "collect.py"),        # inside project, outside data/
        str(collect.DATA_DIR / ".." / ".." / "x"),  # traversal out of data/
    ],
)
def test_guard_refuses_paths_outside_data_dir(bad):
    with pytest.raises(PermissionError, match="refusing to write outside"):
        collect._guard_write_path(collect.Path(bad))


def test_connect_refuses_out_of_scope_db(tmp_path):
    with pytest.raises(PermissionError):
        collect.connect(tmp_path / "rogue.sqlite")


# --------------------------------------------------------------------------
# safety: the scheduled job must not touch the network
# --------------------------------------------------------------------------

def test_collector_module_does_not_import_the_enriching_helper():
    """
    build_stitched_events_for_files performs live iTunes Search API lookups.
    We must be using the decode->stitch->clip path instead.
    """
    assert not hasattr(collect, "build_stitched_events_for_files")
    assert hasattr(collect, "decode_device_events")


def _block_network(monkeypatch):
    """
    Make any outbound attempt raise.

    Patches getaddrinfo as well as the socket constructors: a DNS lookup is the
    first thing an HTTP client does, and an earlier version of this test patched
    only `socket.socket`, which several code paths bypass.
    """

    # Inherits BaseException, not Exception, on purpose: the upstream helper
    # wraps its lookups in `except RuntimeError` / `except RequestException`,
    # so an Exception subclass would be silently swallowed and the test would
    # pass while the network was in fact reachable.
    class Blocked(BaseException):
        pass

    def boom(*a, **k):
        raise Blocked("network access attempted in an offline code path")

    for name in ("socket", "create_connection", "getaddrinfo", "gethostbyname"):
        monkeypatch.setattr(socket, name, boom, raising=False)
    return Blocked


def test_decode_path_makes_no_network_calls(monkeypatch, tmp_path):
    """
    Decode a real SEGB fixture with the network blocked.

    An earlier version passed `files=[]`, so the per-file decoder never ran and
    the test would have passed even if it dialled out on every file. It must
    exercise iter_app_in_focus_events and clip_events_since for real.
    """
    _block_network(monkeypatch)

    seen = {"decoded": False}
    real_decode = collect.iter_app_in_focus_events

    def spy_decode(path):
        seen["decoded"] = True
        return real_decode(path)

    monkeypatch.setattr(collect, "iter_app_in_focus_events", spy_decode)

    # A SEGB file the decoder will open and fail to parse: enough to prove the
    # per-file path executes offline, without shipping real Screen Time data.
    f = tmp_path / "00000000000001"
    f.write_bytes(b"SEGB" + b"\x00" * 1024)

    out = collect.decode_device_events(
        [f], since=dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc)
    )
    assert seen["decoded"], "the per-file decoder never ran; the test proves nothing"
    assert out == []


def test_decode_never_calls_the_title_enricher(monkeypatch, tmp_path):
    """
    The concrete reason collect.py hand-rolls decode -> stitch -> clip instead
    of calling build_stitched_events_for_files: that helper's last step is
    enrich_events_with_titles, which resolves every bundle id through Apple's
    iTunes Search API. Spy on it and assert our path never reaches it.
    """
    from aw_import_screentime import __main__ as up

    called = []
    monkeypatch.setattr(up, "enrich_events_with_titles",
                        lambda *a, **k: called.append(True))
    _block_network(monkeypatch)

    # Upstream only enriches when there ARE events, so a fixture that decodes to
    # nothing makes the spy unfirable and the test vacuous. Force real events
    # through: verified by mutation -- routing decode_device_events through
    # build_stitched_events_for_files now fails here.
    monkeypatch.setattr(collect, "iter_app_in_focus_events", lambda p: iter([object()]))
    monkeypatch.setattr(collect, "stitch_intervals",
                        lambda raw, tzinfo: iter([_FakeEvent()]))

    out = collect.decode_device_events([tmp_path / "x"], since=None)
    assert out, "the fixture must produce events, or the spy cannot fire"
    assert not called, "the offline path must never enrich titles"


def test_the_upstream_helper_really_does_enrich(monkeypatch, tmp_path):
    """
    The mirror of the test above: if upstream ever stopped enriching, the
    avoidance would be pointless and this comment misleading. Pin the premise.
    """
    from aw_import_screentime import __main__ as up

    called = []
    monkeypatch.setattr(up, "enrich_events_with_titles",
                        lambda *a, **k: called.append(True))
    monkeypatch.setattr(up, "stitch_intervals",
                        lambda *a, **k: iter([_FakeEvent()]))

    up.build_stitched_events_for_files(
        [], tzinfo=dt.timezone.utc, since=None, storefronts=["us"]
    )
    assert called, "upstream no longer enriches; revisit collect.decode_device_events"


class _FakeEvent:
    """Minimal stand-in with the attributes the collector reads."""

    def __init__(self, timestamp=None, seconds=1):
        self.timestamp = timestamp or dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        self.duration = dt.timedelta(seconds=seconds)
        self.data = {"app": "com.example.app"}


# --------------------------------------------------------------------------
# dedup / idempotency
# --------------------------------------------------------------------------

@pytest.fixture()
def db(tmp_path, monkeypatch):
    """A scratch store, with the guard pointed at tmp_path for the duration."""
    monkeypatch.setattr(collect, "DATA_DIR", tmp_path)
    return collect.connect(tmp_path / "t.sqlite")


ROW = ("com.apple.MobileSMS", 1000.0, 1060.0, "DEV", "biome", None, 0.0)


def _insert(conn, rows):
    before = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    conn.executemany(
        "INSERT OR IGNORE INTO events (app,start,end,device_id,source,title,ingested)"
        " VALUES (?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    return conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] - before


def test_reinserting_identical_rows_adds_nothing(db):
    assert _insert(db, [ROW]) == 1
    assert _insert(db, [ROW]) == 0
    assert _insert(db, [ROW, ROW]) == 0
    assert db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1


def test_rows_differing_in_any_key_field_are_distinct(db):
    _insert(db, [ROW])
    variants = [
        ("com.apple.mobilesafari", 1000.0, 1060.0, "DEV", "biome", None, 0.0),
        ("com.apple.MobileSMS", 1001.0, 1060.0, "DEV", "biome", None, 0.0),
        ("com.apple.MobileSMS", 1000.0, 1061.0, "DEV", "biome", None, 0.0),
        ("com.apple.MobileSMS", 1000.0, 1060.0, "OTHERDEV", "biome", None, 0.0),
    ]
    assert _insert(db, variants) == 4


def test_watermark_only_advances(db):
    collect.set_watermark(db, "DEV", 500.0)
    collect.set_watermark(db, "DEV", 900.0)
    assert collect.get_watermark(db, "DEV") == 900.0
    collect.set_watermark(db, "DEV", 100.0)  # a late, older batch must not rewind it
    assert collect.get_watermark(db, "DEV") == 900.0


def test_watermark_absent_for_unknown_device(db):
    assert collect.get_watermark(db, "NOPE") is None


# --------------------------------------------------------------------------
# once-per-day throttle
# --------------------------------------------------------------------------

def test_no_successful_run_yet_means_no_throttle(db):
    assert collect.hours_since_last_success(db) is None


def test_throttle_measures_from_last_success(db):
    import datetime as dt

    now = dt.datetime.now(dt.timezone.utc).timestamp()
    db.execute(
        "INSERT INTO runs (started, finished, status, scanned) VALUES (?,?,'ok',10)",
        (now - 7200, now - 3600),
    )
    db.commit()
    assert collect.hours_since_last_success(db) == pytest.approx(1.0, abs=0.05)


def test_failed_runs_do_not_satisfy_the_throttle(db):
    import datetime as dt

    now = dt.datetime.now(dt.timezone.utc).timestamp()
    db.execute(
        "INSERT INTO runs (started, finished, status) VALUES (?,?,'error')", (now, now)
    )
    db.commit()
    assert collect.hours_since_last_success(db) is None, (
        "a failed run must not block the next attempt"
    )


# --------------------------------------------------------------------------
# a run that read nothing is not a success
# --------------------------------------------------------------------------
# The vendored file walker swallows PermissionError and returns no files, so a
# lost Full Disk Access grant produced status='ok', scanned=0 -- which then
# satisfied the throttle and suppressed retries for ~20h against a three-week
# retention window.

def test_a_run_that_scanned_nothing_does_not_satisfy_the_throttle(db):
    import datetime as dt

    now = dt.datetime.now(dt.timezone.utc).timestamp()
    db.execute("INSERT INTO runs (started, finished, status, scanned) "
               "VALUES (?,?,'empty',0)", (now, now))
    db.commit()
    assert collect.hours_since_last_success(db) is None


def test_an_ok_run_with_zero_scanned_does_not_satisfy_the_throttle(db):
    """Belt and braces: even mislabelled 'ok', zero scanned must not throttle."""
    import datetime as dt

    now = dt.datetime.now(dt.timezone.utc).timestamp()
    db.execute("INSERT INTO runs (started, finished, status, scanned) "
               "VALUES (?,?,'ok',0)", (now, now))
    db.commit()
    assert collect.hours_since_last_success(db) is None


def test_decode_filters_whole_events_rather_than_truncating(monkeypatch, tmp_path):
    """
    clip_events_since rewrites a straddling event's start to `since`. Since
    `since` moves every run, that made the same session hash differently each
    time and defeated the UNIQUE index. We must drop such events instead.
    """
    import datetime as dt

    since = dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc)
    before = _FakeEvent(dt.datetime(2026, 1, 1, 23, 0, tzinfo=dt.timezone.utc), 7200)
    after = _FakeEvent(dt.datetime(2026, 1, 2, 1, 0, tzinfo=dt.timezone.utc), 60)

    monkeypatch.setattr(collect, "iter_app_in_focus_events", lambda p: iter([object()]))
    monkeypatch.setattr(collect, "stitch_intervals",
                        lambda raw, tzinfo: iter([before, after]))

    out = collect.decode_device_events([tmp_path / "x"], since=since)
    assert out == [after], "the straddling event must be dropped, not truncated"
    assert out[0].timestamp == after.timestamp

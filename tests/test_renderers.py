"""
Renderer tests that need no JavaScript runtime.

These used to live in test_interactive_js.py, whose module-level
`skipif(NODE is None)` gated ALL of its tests -- so on any machine without node
(CI, a contributor's laptop) the only coverage of build_payload/build_html
silently skipped and the suite still reported success. That is precisely the
regression class those tests exist to catch: deleting a module-level constant
once left interactive.py raising NameError with the whole suite green.

report.py had no tests at all; the rest of this file is that.
"""

import sqlite3

import pytest

from phone_ctmc import collect
from phone_ctmc import interactive
from phone_ctmc import report


def make_db(tmp_path, spans):
    db = tmp_path / "e.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript(collect.SCHEMA)
    conn.executemany(
        "INSERT INTO events (app,start,end,device_id,source,ingested)"
        " VALUES (?,?,?,'DEV','test',0)", spans)
    conn.commit()
    conn.close()
    return db


def realistic(tmp_path, n=120):
    rows, t = [], 1_700_000_000.0
    for i in range(n):
        rows.append((f"com.example.a{i % 5}", t, t + 40 + (i % 7) * 10))
        t += 60 + (900 if i % 6 == 0 else 4)
    return make_db(tmp_path, rows)


# --------------------------------------------------------------------------
# interactive.py
# --------------------------------------------------------------------------

def test_build_payload_produces_a_usable_payload(tmp_path):
    d = interactive.build_payload(realistic(tmp_path), gap_threshold=60.0,
                                  coverage=None)
    for key in ("states", "labels", "icons", "isOff", "windows", "order",
                "priorA", "priorB", "device", "gapThreshold"):
        assert key in d, f"missing {key}"
    assert d["order"] and "all" in d["windows"]
    w = d["windows"]["all"]
    assert len(w["T"]) == len(d["states"]) and w["days"] > 0


def test_interactive_build_html_is_self_contained(tmp_path):
    import re

    htm = interactive.build_html(realistic(tmp_path), gap_threshold=60.0,
                                 coverage=None)
    assert htm.startswith("<!doctype html>")
    assert 'charset="utf-8"' in htm
    assert "const DATA_JSON=" in htm
    assert not re.findall(r'(?:src|href)\s*=\s*["\']https?://[^"\']+', htm)


def test_build_payload_refuses_data_too_sparse_to_fit(tmp_path):
    with pytest.raises(ValueError, match="not enough data"):
        interactive.build_payload(realistic(tmp_path, n=3), gap_threshold=60.0,
                                  coverage=None)


# --------------------------------------------------------------------------
# report.py -- previously untested entirely
# --------------------------------------------------------------------------

def test_report_build_html_runs(tmp_path):
    htm = report.build_html(realistic(tmp_path), gap_threshold=60.0,
                            coverage=0.95, k=None)
    assert htm.startswith("<!doctype html>") and 'charset="utf-8"' in htm
    for heading in ("Stationary distribution", "Embedded jump chain",
                    "Holding times", "Sampled days", "Caveats"):
        assert heading in htm


@pytest.mark.parametrize("spans", [
    [("com.a", 0.0, 10.0), ("com.b", 20.0, 40.0), ("com.a", 50.0, 70.0)],
    [("com.a", 0.0, 30 * 86400.0)],
    [("com.a", float(i) * 100, float(i) * 100 + 50) for i in range(40)],
])
def test_report_survives_degenerate_data(tmp_path, spans):
    """Sparse, single-span and single-app inputs must render, not crash."""
    htm = report.build_html(make_db(tmp_path, spans), gap_threshold=60.0,
                            coverage=0.95, k=None)
    assert "<h2>" in htm


def test_report_does_not_claim_heavy_tails_without_evidence(tmp_path):
    """
    The warning box used to assert "app sessions are heavy-tailed" as static
    prose regardless of the count beside it, so the committed demo read
    "1 of 9 app states reject ... App sessions are heavy-tailed", and a sparse
    dataset read "0 of 0 ... heavy-tailed".
    """
    import re

    htm = report.build_html(
        make_db(tmp_path, [("com.a", 0.0, 10.0), ("com.b", 20.0, 40.0),
                           ("com.a", 50.0, 70.0)]),
        gap_threshold=60.0, coverage=0.95, k=None)

    m = re.search(r"<b>(\d+) of (\d+) tested app states reject", htm)
    if m and int(m.group(1)) <= int(m.group(2)) / 2:
        assert "sessions are heavy-tailed" not in htm, (
            "asserts heavy tails while its own count says most did not reject"
        )
    if m and int(m.group(2)) == 0:
        assert "Not enough data" in htm


def test_report_escapes_hostile_state_names(tmp_path):
    """State names originate in decoded device data and App Store titles."""
    hostile = '<script>alert(1)</script>'
    db = make_db(tmp_path, [(hostile, float(i) * 100, float(i) * 100 + 50)
                            for i in range(30)]
                 + [("com.b", float(i) * 100 + 60, float(i) * 100 + 70)
                    for i in range(30)])
    htm = report.build_html(db, gap_threshold=60.0, coverage=0.95, k=None)
    assert "<script>" not in htm.lower().replace("<script>const data_json", "")
    # prettify title-cases, so the escaped form is &lt;Script&gt;
    assert "&lt;" in htm and "&gt;" in htm


def test_report_output_is_deterministic(tmp_path):
    """
    matplotlib randomises SVG element ids per run unless hashsalt is pinned,
    which made every regeneration of the committed demo a ~3,000-line diff.
    """
    db = realistic(tmp_path)
    a = report.build_html(db, gap_threshold=60.0, coverage=0.95, k=None)
    b = report.build_html(db, gap_threshold=60.0, coverage=0.95, k=None)
    import re

    strip = lambda h: re.sub(r"Generated \d{4}-\d\d-\d\d \d\d:\d\d", "", h)
    assert strip(a) == strip(b), "report is not reproducible run to run"

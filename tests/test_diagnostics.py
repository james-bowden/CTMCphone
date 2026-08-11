"""
Tests for diagnostics.py -- the module that produces every published
statistical claim, and which previously had no tests at all.
"""

import numpy as np
import pytest

from phone_ctmc.diagnostics import (
    _ks_exponential,
    check_holding_times,
    exit_to_off,
    holding_times,
    split_by_time_of_day,
    survival_curve,
    unlock_destinations,
)
from phone_ctmc.normalize import Span


def spans(*triples):
    return [Span(a, s, e) for a, s, e in triples]


# --------------------------------------------------------------------------
# KS calibration
# --------------------------------------------------------------------------
# The scale is estimated from the same sample, so the standard null is far too
# conservative: measured actual size was 0.33% for a nominal 5% test, meaning
# real departures were reported as "consistent".

def test_ks_test_is_calibrated_on_truly_exponential_data():
    rng = np.random.default_rng(1)
    hits = sum(_ks_exponential(rng.exponential(120.0, size=80), n_boot=400)[1] < 0.05
               for _ in range(300))
    size = hits / 300
    assert 0.02 < size < 0.10, f"nominal 5% test has actual size {size:.1%}"


def test_ks_test_still_rejects_a_heavy_tail():
    rng = np.random.default_rng(2)
    hits = sum(_ks_exponential(rng.lognormal(4.0, 1.2, size=80), n_boot=400)[1] < 0.01
               for _ in range(40))
    assert hits > 20, f"only {hits}/40 rejections on log-normal data"


def test_ks_p_value_is_never_exactly_zero():
    """A finite bootstrap cannot justify p = 0."""
    rng = np.random.default_rng(3)
    _, p = _ks_exponential(rng.lognormal(5.0, 2.0, size=200), n_boot=200)
    assert p > 0


# --------------------------------------------------------------------------
# holding times
# --------------------------------------------------------------------------

def test_final_span_is_excluded_as_right_censored():
    ht = holding_times(spans(("A", 0, 10), ("B", 10, 30), ("A", 30, 999)))
    assert ht["A"] == [10] and ht["B"] == [20]


def test_cv_is_about_one_for_exponential_data():
    rng = np.random.default_rng(4)
    t, path = 0.0, []
    for d in rng.exponential(50.0, size=400):
        path += [Span("A", t, t + d), Span("B", t + d, t + d + 1)]
        t += d + 1
    cv = {c.state: c.cv for c in check_holding_times(path)}["A"]
    assert 0.8 < cv < 1.2, cv


def test_survival_curve_is_monotone_and_starts_at_one():
    t, s = survival_curve([1.0, 2.0, 3.0, 4.0])
    assert s[0] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(s, s[1:]))
    assert len(t) == len(s)


def test_survival_curve_handles_empty():
    t, s = survival_curve([])
    assert len(t) == 0 and len(s) == 0


# --------------------------------------------------------------------------
# session structure
# --------------------------------------------------------------------------

def test_exit_to_off_rate_and_interval():
    path = []
    t = 0.0
    for i in range(20):                      # 10 exits to off, 10 to another app
        path += [Span("A", t, t + 10),
                 Span("OFF_SHORT" if i % 2 else "B", t + 10, t + 70)]
        t += 70
    r = {x.state: x for x in exit_to_off(path)}["A"]
    assert r.exits == 20 and r.to_off == 10
    assert r.rate == pytest.approx(0.5)
    assert r.lo < 0.5 < r.hi


def test_zero_exits_to_off_gives_a_bounded_interval_not_a_point():
    """k=0 is the interesting case; Wald would give a degenerate [0,0]."""
    path = []
    t = 0.0
    for _ in range(30):
        path += [Span("A", t, t + 10), Span("B", t + 10, t + 20)]
        t += 20
    r = {x.state: x for x in exit_to_off(path)}["A"]
    assert r.to_off == 0 and r.lo == 0.0 and 0.0 < r.hi < 0.25
    assert r.kind == "gateway"


def test_unlock_destinations_are_probabilities_over_apps():
    path = []
    t = 0.0
    for i in range(10):
        path += [Span("OFF_SHORT", t, t + 100),
                 Span("A" if i < 7 else "B", t + 100, t + 160)]
        t += 160
    d = unlock_destinations(path)["OFF_SHORT"]
    got = {x["state"]: x["p"] for x in d["dest"]}
    assert got["A"] == pytest.approx(0.7) and got["B"] == pytest.approx(0.3)
    assert sum(got.values()) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# time-of-day segmentation
# --------------------------------------------------------------------------

def test_blocks_are_returned_as_separate_segments():
    import datetime as dt

    base = dt.datetime(2026, 3, 10).timestamp()
    path = []
    for d in range(3):
        day = base + d * 86400
        path += [Span("SLEEP", day, day + 4 * 3600),
                 Span("APP", day + 4 * 3600, day + 86400)]
    segs = split_by_time_of_day(path)["night (00-05)"]
    assert len(segs) == 3, "each night must stay its own segment"
    for seg in segs:
        # the block is 00:00-05:00, so it holds 4h SLEEP + the first hour of APP
        assert sum(sp.duration for sp in seg) == pytest.approx(5 * 3600)
        sleep = sum(sp.duration for sp in seg if sp.state == "SLEEP")
        assert sleep == pytest.approx(4 * 3600)
    # and the pooled total is the truth, not the span from first to last night
    total = sum(sp.duration for seg in segs for sp in seg if sp.state == "SLEEP")
    assert total == pytest.approx(12 * 3600)

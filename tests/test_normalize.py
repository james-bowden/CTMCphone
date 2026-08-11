"""Tests for the normalizer (spec section 5)."""

import pytest

from phone_ctmc.normalize import (
    DEFAULT_OFF_SPLITS,
    SLEEP,
    apps_covering,
    off_label_for,
    OFF,
    OFF_LONG,
    OFF_SHORT,
    OTHER,
    NormalizeStats,
    Span,
    insert_off,
    map_to_other,
    merge_adjacent,
    normalize,
    resolve_overlaps,
    state_summary,
    top_k_apps,
    validate,
    SHELL,
    SYSTEM,
)


def spans(*triples):
    return [Span(a, s, e) for a, s, e in triples]


# --------------------------------------------------------------------------
# merging
# --------------------------------------------------------------------------

def test_adjacent_identical_states_merge():
    out = merge_adjacent(spans(("A", 0, 10), ("A", 10, 25), ("B", 25, 30)))
    assert [(s.state, s.start, s.end) for s in out] == [("A", 0, 25), ("B", 25, 30)]


def test_merge_is_transitive_over_long_runs():
    out = merge_adjacent(spans(("A", 0, 1), ("A", 1, 2), ("A", 2, 3), ("A", 3, 4)))
    assert len(out) == 1 and out[0].start == 0 and out[0].end == 4


def test_merge_empty():
    assert merge_adjacent([]) == []


# --------------------------------------------------------------------------
# gaps -> OFF
# --------------------------------------------------------------------------

def test_gap_above_threshold_becomes_off():
    st = NormalizeStats()
    out = insert_off(spans(("A", 0, 10), ("B", 100, 110)), 60.0, st)
    assert [s.state for s in out] == ["A", OFF, "B"]
    assert (out[1].start, out[1].end) == (10, 100)
    assert st.n_off_inserted == 1 and st.off_seconds == 90


def test_gap_below_threshold_is_absorbed_not_off():
    st = NormalizeStats()
    out = insert_off(spans(("A", 0, 10), ("B", 40, 50)), 60.0, st)
    assert [s.state for s in out] == ["A", "B"]
    assert out[0].end == 40, "previous interval must be extended to close the gap"
    assert st.n_off_inserted == 0 and st.n_gaps_absorbed == 1


def test_gap_exactly_at_threshold_becomes_off():
    st = NormalizeStats()
    out = insert_off(spans(("A", 0, 10), ("B", 70, 80)), 60.0, st)
    assert [s.state for s in out] == ["A", OFF, "B"]


def test_float_noise_contiguity_is_not_a_gap():
    st = NormalizeStats()
    out = insert_off(spans(("A", 0, 10.0), ("B", 9.9999995, 20)), 60.0, st)
    assert [s.state for s in out] == ["A", "B"]
    assert st.n_gaps_absorbed == 0
    assert out[1].start == pytest.approx(10.0)


def test_off_split_short_and_long():
    st = NormalizeStats()
    out = insert_off(
        spans(("A", 0, 10), ("B", 3600, 3610), ("C", 3600 + 10 + 7200, 3600 + 20 + 7200)),
        60.0, st, off_splits=[5400.0],
    )
    assert [s.state for s in out] == ["A", OFF_SHORT, "B", OFF_LONG, "C"]


# --------------------------------------------------------------------------
# overlaps
# --------------------------------------------------------------------------

def test_real_overlap_truncates_earlier_interval():
    st = NormalizeStats()
    out = resolve_overlaps(spans(("A", 0, 100), ("B", 60, 120)), st)
    assert [(s.state, s.start, s.end) for s in out] == [("A", 0, 60), ("B", 60, 120)]
    assert st.n_overlaps == 1 and st.overlap_seconds == pytest.approx(40)


def test_subtolerance_overlap_is_not_counted():
    """29% of real adjacencies are contiguous to within float noise."""
    st = NormalizeStats()
    out = resolve_overlaps(spans(("A", 0, 10.0), ("B", 9.9999, 20)), st)
    assert st.n_overlaps == 0, "float noise must not be reported as an overlap"
    assert len(out) == 2


def test_identical_start_keeps_longer_interval():
    """Two intervals sharing a start: the longer one wins, deterministically."""
    st = NormalizeStats()
    out = resolve_overlaps(spans(("A", 0, 100), ("B", 0, 50)), st)
    assert [(s.state, s.start, s.end) for s in out] == [("A", 0, 100)]
    assert st.n_zero_len_dropped == 1
    assert st.n_overlaps == 1


def test_strict_containment_truncates_container_and_logs():
    """
    A fully contains B. Per spec 1.2.3 the earlier interval is truncated, so the
    tail of A (50..100) is lost and reappears later as a gap. That is the
    specified behaviour, and the overlap counter records it.
    """
    st = NormalizeStats()
    out = resolve_overlaps(spans(("A", 0, 100), ("B", 20, 50)), st)
    assert [(s.state, s.start, s.end) for s in out] == [("A", 0, 20), ("B", 20, 50)]
    assert st.n_overlaps == 1 and st.overlap_seconds == pytest.approx(80)


# --------------------------------------------------------------------------
# OTHER mapping
# --------------------------------------------------------------------------

def test_top_k_excludes_protected_off_states():
    s = spans(("OFF", 0, 10_000), ("A", 10_000, 10_100), ("B", 10_100, 10_110))
    assert top_k_apps(s, 2, protected=("OFF",)) == ["A", "B"]


def test_other_mapping_then_merge_removes_self_transitions():
    """Step 6 must be followed by step 5 or OTHER->OTHER appears."""
    st = NormalizeStats()
    s = spans(("A", 0, 10), ("X", 10, 20), ("Y", 20, 30), ("A", 30, 40))
    mapped = map_to_other(s, ["A"], st)
    assert [x.state for x in mapped] == ["A", OTHER, OTHER, "A"]
    merged = merge_adjacent(mapped)
    assert [x.state for x in merged] == ["A", OTHER, "A"]
    assert merged[1].start == 10 and merged[1].end == 30


# --------------------------------------------------------------------------
# end-to-end invariants
# --------------------------------------------------------------------------

def test_normalize_output_invariants():
    raw = spans(
        ("A", 0, 30), ("A", 30, 60), ("B", 62, 90), ("C", 400, 460),
        ("X", 460, 470), ("Y", 470, 480), ("A", 10_000, 10_060),
    )
    path, st = normalize(raw, gap_threshold=60.0, k=3, )
    validate(path)
    assert all(p.duration > 0 for p in path)
    for a, b in zip(path, path[1:]):
        assert a.state != b.state
        assert a.end == pytest.approx(b.start)


def test_validate_rejects_adjacent_duplicates():
    with pytest.raises(ValueError, match="adjacent duplicate"):
        validate(spans(("A", 0, 10), ("A", 10, 20)))


def test_validate_rejects_discontiguity():
    with pytest.raises(ValueError, match="not contiguous"):
        validate(spans(("A", 0, 10), ("B", 50, 60)))


def test_validate_rejects_empty():
    with pytest.raises(ValueError, match="empty"):
        validate([])


def test_three_way_off_split_labels():
    """<90m OFF_SHORT, 90m-6h OFF_LONG, >6h SLEEP."""
    splits = [5400.0, 21600.0]
    assert off_label_for(60, splits) == OFF_SHORT
    assert off_label_for(5399, splits) == OFF_SHORT
    assert off_label_for(5400, splits) == OFF_LONG      # boundary is inclusive-below
    assert off_label_for(21599, splits) == OFF_LONG
    assert off_label_for(21600, splits) == SLEEP
    assert off_label_for(9 * 3600, splits) == SLEEP


def test_no_splits_gives_a_single_off_state():
    assert off_label_for(9 * 3600, None) == OFF
    assert off_label_for(30, []) == OFF


def test_three_way_split_end_to_end():
    st = NormalizeStats()
    out = insert_off(
        spans(("A", 0, 10), ("B", 3600, 3610), ("C", 3610 + 10800, 3620 + 10800),
              ("D", 3620 + 10800 + 30000, 3630 + 10800 + 30000)),
        60.0, st, off_splits=[5400.0, 21600.0],
    )
    assert [s.state for s in out] == ["A", OFF_SHORT, "B", OFF_LONG, "C", SLEEP, "D"]


def test_apps_covering_picks_the_fewest_apps():
    s = spans(("A", 0, 80), ("B", 80, 95), ("C", 95, 100))  # 80% / 15% / 5%
    assert apps_covering(s, 0.80) == ["A"]
    assert apps_covering(s, 0.90) == ["A", "B"]
    assert apps_covering(s, 0.99) == ["A", "B", "C"]
    assert apps_covering(s, 1.0) == ["A", "B", "C"]


def test_apps_covering_ignores_off_states():
    s = spans(("SLEEP", 0, 100_000), ("A", 100_000, 100_080), ("B", 100_080, 100_100))
    assert apps_covering(s, 0.95, protected=("SLEEP",)) == ["A", "B"]


def test_apps_covering_rejects_bad_coverage():
    with pytest.raises(ValueError):
        apps_covering(spans(("A", 0, 10)), 0.0)
    with pytest.raises(ValueError):
        apps_covering(spans(("A", 0, 10)), 1.5)


def test_keep_all_states_creates_no_other():
    """Default mode keeps every app; this is the only Markov-honest option."""
    raw = spans(("A", 0, 30), ("X", 30, 40), ("Y", 40, 50), ("Z", 50, 60))
    path, st = normalize(raw, gap_threshold=60.0, off_splits=None)
    assert OTHER not in {p.state for p in path}
    assert st.n_other_mapped == 0
    assert {p.state for p in path} == {"A", "X", "Y", "Z"}


def test_k_and_coverage_are_mutually_exclusive():
    with pytest.raises(ValueError, match="not both"):
        normalize(spans(("A", 0, 10)), k=3, coverage=0.95)


def test_state_summary_totals():
    s = spans(("A", 0, 10), ("B", 10, 30), ("A", 30, 50))
    out = dict((r[0], (r[1], r[2], r[3])) for r in state_summary(s))
    assert out["A"] == (2, 30, 15)
    assert out["B"] == (1, 20, 20)


# --------------------------------------------------------------------------
# shell grouping
# --------------------------------------------------------------------------

def test_grouping_folds_shell_bundles():
    raw = spans(
        ("com.apple.SleepLockScreen", 0, 5),
        ("com.apple.MobileSMS", 5, 60),
        ("com.apple.control-center", 60, 65),
    )
    path, st = normalize(raw, gap_threshold=60.0, off_splits=None, group=True)
    assert [p.state for p in path] == ["SHELL", "com.apple.MobileSMS", "SHELL"]
    assert st.n_grouped == 2


def test_grouping_merges_adjacent_shell_members():
    """lock screen -> home screen would be a SHELL->SHELL self-transition."""
    raw = spans(
        ("com.apple.SleepLockScreen", 0, 5),
        ("com.apple.springboard.home-screen-open-folder", 5, 9),
        ("com.apple.control-center", 9, 12),
        ("com.apple.MobileSMS", 12, 40),
    )
    path, _ = normalize(raw, gap_threshold=60.0, off_splits=None, group=True)
    assert [p.state for p in path] == ["SHELL", "com.apple.MobileSMS"]
    assert path[0].start == 0 and path[0].end == 12, "the three must merge into one"


def test_grouping_can_be_disabled():
    raw = spans(("com.apple.SleepLockScreen", 0, 5), ("com.apple.MobileSMS", 5, 60))
    path, st = normalize(raw, gap_threshold=60.0, off_splits=None, group=False)
    assert path[0].state == "com.apple.SleepLockScreen"
    assert st.n_grouped == 0


def test_grouping_leaves_real_apps_alone():
    raw = spans(("com.facebook.Facebook", 0, 30), ("com.apple.MobileSMS", 30, 60))
    path, st = normalize(raw, gap_threshold=60.0, off_splits=None, group=True)
    assert [p.state for p in path] == ["com.facebook.Facebook", "com.apple.MobileSMS"]
    assert st.n_grouped == 0


def test_system_group_is_separate_from_shell():
    raw = spans(
        ("com.apple.SleepLockScreen", 0, 5),
        ("com.apple.WebSheet", 5, 20),
        ("com.apple.MobileSMS", 20, 60),
    )
    path, _ = normalize(raw, gap_threshold=60.0, off_splits=None, group=True)
    assert [p.state for p in path] == ["SHELL", "SYSTEM", "com.apple.MobileSMS"]


def test_grouped_path_still_satisfies_invariants():
    raw = spans(
        ("com.apple.SleepLockScreen", 0, 4),
        ("com.apple.springboard.today-view", 4, 8),
        ("com.facebook.Facebook", 8, 90),
        ("com.apple.control-center", 90, 95),
        ("com.apple.LocalAuthenticationUIService", 95, 97),
        ("com.apple.MobileSMS", 400, 460),
    )
    path, _ = normalize(raw, gap_threshold=60.0, group=True)
    validate(path)


def test_time_of_day_blocks_do_not_inflate_occupancy():
    """
    Three nights of five-hour sleep is 15 observed hours in the night block.
    Concatenating the pieces reported 53 -- the span from the first night's
    start to the last night's end.
    """
    import datetime as dt

    from phone_ctmc.ctmc import pooled_counts
    from phone_ctmc.diagnostics import split_by_time_of_day

    base = dt.datetime(2026, 3, 10).timestamp()
    path = []
    for d in range(3):
        day = base + d * 86400
        path += [Span("SLEEP", day, day + 5 * 3600),
                 Span("APP", day + 5 * 3600, day + 86400)]

    segments = split_by_time_of_day(path)["night (00-05)"]
    assert len(segments) == 3, "each night must stay its own segment"

    c = pooled_counts(segments, ["APP", "SLEEP"])
    assert c.T[c.states.index("SLEEP")] == pytest.approx(15 * 3600, rel=1e-6)
    assert c.n_transitions == 0, "no transition exists inside a night here"


def test_duration_defined_states_are_not_tested_against_an_exponential():
    """
    Bucketing GENUINELY exponential gaps by duration and testing them against
    an unrestricted exponential rejects with certainty -- the truncation, not
    the behaviour, drives the result. Those states must return no verdict.
    """
    import numpy as np

    from phone_ctmc.diagnostics import check_holding_times

    rng = np.random.default_rng(0)
    gaps = rng.exponential(9 * 3600, size=400)
    t, path = 0.0, []
    for g in gaps:
        path.append(Span("APP", t, t + 60))
        t += 60
        path.append(Span(off_label_for(g, list(DEFAULT_OFF_SPLITS)), t, t + g))
        t += g

    by_state = {c.state: c for c in check_holding_times(path)}
    # Unconditional: `if st in by_state` made the whole assertion vanish if the
    # states stopped being reported at all, which is the failure it should catch.
    present = [st for st in ("SLEEP", "OFF_LONG", "OFF_SHORT") if st in by_state]
    assert present, "no off states were produced; the fixture is not exercising this"
    for st in present:
        assert by_state[st].ks_p is None
        assert by_state[st].verdict == "not tested (duration-defined)"

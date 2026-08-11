"""
Tests for the estimator, stationary distribution, P(t) and sampler (spec 5).

test_estimator_recovers_known_generator is the important one: it validates the
estimator and the Gillespie sampler against each other. If it passes, the
statistics are right.
"""

import numpy as np
import pytest

from phone_ctmc.ctmc import (
    CTMC,
    DegenerateChainError,
    fit_ctmc,
    iter_windows,
    resolve_prior_a,
    slice_path,
    transition_counts,
)
from phone_ctmc.normalize import Span


def known_Q(K=5, seed=0):
    """A dense, irreducible 5-state generator with rates spanning a decade."""
    rng = np.random.default_rng(seed)
    Q = rng.uniform(0.02, 0.4, size=(K, K))
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q


def spans(*triples):
    return [Span(a, s, e) for a, s, e in triples]


# ==========================================================================
# THE CRITICAL TEST
# ==========================================================================

def test_estimator_recovers_known_generator():
    """Simulate from a known Q, fit it back, assert convergence."""
    Q = known_Q()
    truth = CTMC(states=[f"s{i}" for i in range(5)], Q=Q)
    rng = np.random.default_rng(42)

    path = truth.simulate(2_000_000, start=0, rng=rng)
    fit = fit_ctmc(path, states=truth.states, prior_a=0.0, prior_b=0.0)

    off = ~np.eye(5, dtype=bool)
    rel = np.abs(fit.Q[off] - Q[off]) / Q[off]
    assert rel.max() < 0.05, f"worst off-diagonal rate off by {rel.max():.1%}"
    assert np.allclose(fit.Q.sum(axis=1), 0, atol=1e-9)


def test_estimator_error_shrinks_as_simulated_time_grows():
    """The estimate must actually converge, not merely land close once."""
    Q = known_Q()
    truth = CTMC(states=[f"s{i}" for i in range(5)], Q=Q)
    off = ~np.eye(5, dtype=bool)

    errors = []
    for T in (20_000, 200_000, 2_000_000):
        rng = np.random.default_rng(7)
        path = truth.simulate(T, start=0, rng=rng)
        fit = fit_ctmc(path, states=truth.states, prior_a=0.0, prior_b=0.0)
        errors.append(float(np.abs(fit.Q[off] - Q[off]).mean()))

    assert errors[1] < errors[0], f"no improvement 20k->200k: {errors}"
    assert errors[2] < errors[1], f"no improvement 200k->2M: {errors}"
    # roughly 1/sqrt(T): a 100x longer run should cut error by well over 3x
    assert errors[2] < errors[0] / 3, f"convergence too slow: {errors}"


def test_stationary_matches_empirical_time_fraction():
    Q = known_Q()
    truth = CTMC(states=[f"s{i}" for i in range(5)], Q=Q)
    rng = np.random.default_rng(11)
    path = truth.simulate(2_000_000, start=0, rng=rng)

    total = sum(p.duration for p in path)
    emp = np.array([
        sum(p.duration for p in path if p.state == s) / total for s in truth.states
    ])
    assert np.allclose(emp, truth.stationary(), atol=0.01)


# ==========================================================================
# counts and censoring
# ==========================================================================

def test_hand_computed_counts_with_censored_final_interval():
    """
    Three intervals A(0-10) B(10-30) A(30-45).
    By hand: T_A = 10 + 15 = 25, T_B = 20.
    Transitions: A->B, B->A. The final A contributes to T_A but no jump.
    """
    c = transition_counts(spans(("A", 0, 10), ("B", 10, 30), ("A", 30, 45)))
    assert c.states == ["A", "B"]
    ia, ib = 0, 1
    assert c.T[ia] == 25 and c.T[ib] == 20
    assert c.N[ia, ib] == 1 and c.N[ib, ia] == 1
    assert c.N[ia, ia] == 0 and c.N[ib, ib] == 0
    assert c.n_transitions == 2
    assert c.N.sum() == c.n_transitions


def test_final_interval_adds_time_but_not_a_transition():
    short = transition_counts(spans(("A", 0, 10), ("B", 10, 30)))
    long_ = transition_counts(spans(("A", 0, 10), ("B", 10, 90)))
    assert (short.N == long_.N).all(), "extending the last span must not add jumps"
    assert long_.T[1] == short.T[1] + 60


def test_mle_is_counts_over_time():
    c = transition_counts(spans(("A", 0, 10), ("B", 10, 30), ("A", 30, 45)))
    m = CTMC.from_counts(c, prior_a=0.0, prior_b=0.0)
    assert m.Q[0, 1] == pytest.approx(1 / 25)   # N_AB=1, T_A=25
    assert m.Q[1, 0] == pytest.approx(1 / 20)   # N_BA=1, T_B=20


def test_self_transition_in_path_is_rejected():
    with pytest.raises(DegenerateChainError, match="self-transition"):
        transition_counts(spans(("A", 0, 10), ("A", 10, 20)))


def test_empty_window_raises_not_nan():
    with pytest.raises(DegenerateChainError, match="empty path"):
        transition_counts([])


# ==========================================================================
# structural invariants
# ==========================================================================

@pytest.fixture()
def model():
    return CTMC(states=[f"s{i}" for i in range(5)], Q=known_Q())


def test_generator_rows_sum_to_zero(model):
    assert np.allclose(model.Q.sum(axis=1), 0)


def test_embedded_rows_sum_to_one_with_zero_diagonal(model):
    P = model.embedded()
    assert np.allclose(P.sum(axis=1), 1)
    assert np.allclose(np.diag(P), 0)


def test_stationary_is_a_valid_distribution(model):
    pi = model.stationary()
    assert np.all(pi >= 0)
    assert pi.sum() == pytest.approx(1.0)
    assert np.allclose(pi @ model.Q, 0, atol=1e-10)


def test_Pt_rows_sum_to_one(model):
    for t in (0.5, 10.0, 3600.0):
        assert np.allclose(model.P_t(t).sum(axis=1), 1)


def test_Pt_at_zero_is_identity(model):
    assert np.allclose(model.P_t(0.0), np.eye(5))


def test_Pt_converges_to_stationary(model):
    P = model.P_t(1e6)
    pi = model.stationary()
    for row in P:
        assert np.allclose(row, pi, atol=1e-6)


def test_Pt_has_nonzero_diagonal_unlike_embedded(model):
    """The classic confusion: P(t) and the embedded chain answer different questions."""
    assert np.all(np.diag(model.P_t(1.0)) > 0)
    assert np.allclose(np.diag(model.embedded()), 0)


def test_negative_time_rejected(model):
    with pytest.raises(ValueError):
        model.P_t(-1.0)


def test_stationary_vs_embedded_relation(model):
    """pi_i proportional to nu_i / q_i."""
    pi, nu, q = model.stationary(), model.stationary_embedded(), model.exit_rates
    implied = (nu / q) / (nu / q).sum()
    assert np.allclose(pi, implied, atol=1e-8)


# ==========================================================================
# priors
# ==========================================================================

def test_auto_prior_scales_with_state_count():
    assert resolve_prior_a("auto", 2) == pytest.approx(1.0)
    assert resolve_prior_a("auto", 11) == pytest.approx(0.1)
    assert resolve_prior_a("auto", 72) == pytest.approx(1 / 71)
    assert resolve_prior_a(0.5, 72) == 0.5


def test_auto_prior_keeps_row_mass_constant():
    """Total pseudo-transitions per row must not grow with K."""
    for K in (5, 20, 72):
        assert resolve_prior_a("auto", K) * (K - 1) == pytest.approx(1.0)


def test_unknown_prior_string_rejected():
    with pytest.raises(ValueError, match="unknown prior_a"):
        resolve_prior_a("flat", 10)


def test_prior_makes_unseen_transitions_positive_and_finite():
    c = transition_counts(spans(("A", 0, 10), ("B", 10, 30), ("A", 30, 45)))
    m = CTMC.from_counts(c, prior_a=1.0, prior_b=5.0)
    assert np.all(m.Q[~np.eye(2, dtype=bool)] > 0)
    assert np.all(np.isfinite(m.Q))


def test_prior_barely_moves_a_well_observed_rate():
    Q = known_Q()
    truth = CTMC(states=[f"s{i}" for i in range(5)], Q=Q)
    path = truth.simulate(500_000, start=0, rng=np.random.default_rng(3))
    a = fit_ctmc(path, states=truth.states, prior_a=0.0, prior_b=0.0)
    b = fit_ctmc(path, states=truth.states, prior_a="auto", prior_b=5.0)
    off = ~np.eye(5, dtype=bool)
    assert np.abs(a.Q[off] - b.Q[off]).max() / Q[off].max() < 0.01


def test_credible_interval_brackets_the_point_estimate():
    c = transition_counts(spans(("A", 0, 10), ("B", 10, 30), ("A", 30, 45)))
    m = CTMC.from_counts(c, prior_a=1.0, prior_b=5.0)
    lo, hi = m.credible_interval()
    off = ~np.eye(2, dtype=bool)
    assert np.all(lo[off] < m.Q[off]) and np.all(m.Q[off] < hi[off])


def test_credible_interval_requires_a_prior():
    c = transition_counts(spans(("A", 0, 10), ("B", 10, 30), ("A", 30, 45)))
    m = CTMC.from_counts(c, prior_a=0.0, prior_b=0.0)
    with pytest.raises(ValueError, match="prior_a > 0"):
        m.credible_interval()


# ==========================================================================
# degenerate cases: clear errors, never NaN
# ==========================================================================

def test_state_never_left_is_flagged_not_nan():
    """A -> B with B never left. Without a prior B is absorbing."""
    c = transition_counts(spans(("A", 0, 10), ("B", 10, 30)))
    m = CTMC.from_counts(c, prior_a=0.0, prior_b=0.0)
    assert m.absorbing_states() == ["B"]
    assert np.all(np.isfinite(m.Q))
    assert np.allclose(m.embedded()[1], 0), "documented sentinel: zero row, not NaN"
    with pytest.raises(DegenerateChainError, match="never left"):
        m.stationary()


def test_prior_rescues_an_absorbing_state():
    c = transition_counts(spans(("A", 0, 10), ("B", 10, 30)))
    m = CTMC.from_counts(c, prior_a=1.0, prior_b=5.0)
    assert m.absorbing_states() == []
    pi = m.stationary()
    assert np.all(pi > 0) and pi.sum() == pytest.approx(1.0)


def test_single_visit_state_still_yields_finite_rates():
    path = spans(("A", 0, 100), ("B", 100, 101), ("A", 101, 200))
    m = fit_ctmc(path, prior_a="auto", prior_b=5.0)
    assert np.all(np.isfinite(m.Q))
    assert np.all(np.isfinite(m.stationary()))


def test_simulate_refuses_an_absorbing_chain():
    c = transition_counts(spans(("A", 0, 10), ("B", 10, 30)))
    m = CTMC.from_counts(c, prior_a=0.0, prior_b=0.0)
    with pytest.raises(DegenerateChainError, match="never left"):
        m.simulate(100)


def test_unknown_state_in_path_is_rejected():
    with pytest.raises(ValueError, match="missing from"):
        transition_counts(spans(("A", 0, 10), ("B", 10, 20)), states=["A"])


# ==========================================================================
# elimination (censored / watched chain)
# ==========================================================================

def test_eliminate_preserves_generator_structure(model):
    e = model.eliminate(["s3"])
    assert e.states == ["s0", "s1", "s2", "s4"]
    assert np.allclose(e.Q.sum(axis=1), 0, atol=1e-10)
    off = ~np.eye(4, dtype=bool)
    assert np.all(e.Q[off] >= -1e-12), "off-diagonal rates must stay non-negative"
    assert np.all(np.diag(e.Q) <= 0)


def test_eliminate_leaves_pi_unchanged_up_to_renormalisation(model):
    """
    The stationary distribution of a censored chain is pi restricted to the
    kept set and rescaled. This is the key fact behind hide-vs-eliminate:
    ranking and time-per-day do not move, only the dynamics do.
    """
    pi = model.stationary()
    keep = [0, 1, 2, 4]
    expected = pi[keep] / pi[keep].sum()
    assert np.allclose(model.eliminate(["s3"]).stationary(), expected, atol=1e-10)


def test_eliminate_lengthens_holding_times(model):
    """i -> removed -> i round trips fold back into i, so sojourns get longer."""
    e = model.eliminate(["s3"])
    keep = [0, 1, 2, 4]
    assert np.all(e.exit_rates <= model.exit_rates[keep] + 1e-12)
    assert np.any(e.exit_rates < model.exit_rates[keep] - 1e-9)


def test_eliminate_reroutes_through_removed_state(model):
    """
    Removing d re-routes i -> d -> j as a direct i -> j. For a single removed
    state the identity is exact ON THE GENERATOR:

        Q'_ij = Q_ij + q_id * P_dj      (i, j != d,  i != j)

    Asserting it on the embedded chain instead would be wrong, since P also
    renormalises by the changed exit rate -- and comparing against P0's
    restricted row (which sums to <1) is satisfied by ANY row-stochastic
    matrix, so the previous version of this test proved nothing.
    """
    d, keep = 3, [0, 1, 2, 4]
    Q0 = model.Q
    P0 = model.embedded()
    Q1 = model.eliminate(["s3"]).Q

    for a, i in enumerate(keep):
        for b, j in enumerate(keep):
            if i == j:
                continue
            expected = Q0[i, j] + Q0[i, d] * P0[d, j]
            assert Q1[a, b] == pytest.approx(expected, rel=1e-9), (i, j)

    # and the re-routed rate is strictly larger wherever d actually led to j
    assert np.any(Q1[np.ix_(range(4), range(4))][~np.eye(4, dtype=bool)]
                  > Q0[np.ix_(keep, keep)][~np.eye(4, dtype=bool)] + 1e-12)


def test_eliminate_matches_a_two_step_elimination(model):
    """Eliminating {a,b} at once equals eliminating a, then b."""
    one = model.eliminate(["s3", "s4"])
    two = model.eliminate(["s3"]).eliminate(["s4"])
    assert one.states == two.states
    assert np.allclose(one.Q, two.Q, atol=1e-9)


def test_eliminate_nothing_is_identity(model):
    assert np.allclose(model.eliminate([]).Q, model.Q)


def test_eliminate_accepts_indices_and_names(model):
    assert np.allclose(model.eliminate([3]).Q, model.eliminate(["s3"]).Q)


def test_eliminate_everything_raises(model):
    with pytest.raises(DegenerateChainError, match="every state"):
        model.eliminate(list(model.states))


def test_eliminated_chain_is_still_simulable(model):
    e = model.eliminate(["s3"])
    path = e.simulate(20_000, rng=np.random.default_rng(2))
    assert all(p.duration > 0 for p in path)
    assert "s3" not in {p.state for p in path}


# ==========================================================================
# sampler output shape and windowing
# ==========================================================================

def test_simulated_path_is_contiguous_and_bounded(model):
    path = model.simulate(5000, start=0, rng=np.random.default_rng(5), t0=100.0)
    assert path[0].start == 100.0
    assert path[-1].end == pytest.approx(5100.0)
    for a, b in zip(path, path[1:]):
        assert a.end == pytest.approx(b.start)
        assert a.state != b.state
        assert a.duration > 0


def test_simulation_is_reproducible(model):
    a = model.simulate(5000, start=0, rng=np.random.default_rng(1))
    b = model.simulate(5000, start=0, rng=np.random.default_rng(1))
    assert [(s.state, s.start) for s in a] == [(s.state, s.start) for s in b]


def test_slice_path_truncates_at_boundaries():
    out = slice_path(spans(("A", 0, 100), ("B", 100, 200)), 50, 150)
    assert [(s.state, s.start, s.end) for s in out] == [("A", 50, 100), ("B", 100, 150)]


def test_slice_path_drops_spans_outside_window():
    assert slice_path(spans(("A", 0, 10), ("B", 500, 600)), 400, 700) == [
        Span("B", 500, 600)
    ]


def test_iter_windows_daily_partitions_without_overlap():
    """
    Asserts the partition property itself. The previous version only checked
    that labels were unique, which strftime guarantees by construction -- it
    passed unchanged when every window was made to overlap the next by a day.
    """
    day = 86400
    base = 1_700_000_000 - (1_700_000_000 % day)
    total = day * 2.5
    path = spans(("A", base, base + total))
    windows = list(iter_windows(path, "day"))
    assert len(windows) >= 3

    # durations sum to the whole span, and no two windows share any time
    assert sum(sp.duration for _, sub in windows for sp in sub) == pytest.approx(total)
    bounds = sorted((sub[0].start, sub[-1].end) for _, sub in windows)
    for (_, end), (nxt, _) in zip(bounds, bounds[1:]):
        assert nxt >= end - 1e-9, "windows overlap in time"


def test_iter_windows_all_returns_everything():
    p = spans(("A", 0, 10), ("B", 10, 20))
    out = list(iter_windows(p, "all"))
    assert len(out) == 1 and out[0][0] == "all" and out[0][1] == p


def test_iter_windows_rejects_unknown_window():
    with pytest.raises(ValueError, match="unknown window"):
        list(iter_windows(spans(("A", 0, 10)), "fortnight"))


# ==========================================================================
# pooling across disjoint observation segments
# ==========================================================================
# Regression: an earlier time-of-day diagnostic concatenated each block's
# pieces into ONE path, so the same state on consecutive days merged into a
# single span covering the intervening hours -- 53 reported hours against 15
# observed. Segments must be pooled, never joined.

def test_transition_counts_rejects_a_non_contiguous_path():
    with pytest.raises(DegenerateChainError, match="not contiguous"):
        transition_counts(spans(("A", 0, 10), ("B", 1000, 1010)))


def test_pooled_counts_adds_without_joining_the_seams():
    from phone_ctmc.ctmc import pooled_counts

    seg1 = spans(("A", 0, 10), ("B", 10, 30))
    seg2 = spans(("A", 1000, 1005), ("B", 1005, 1015))
    c = pooled_counts([seg1, seg2], ["A", "B"])
    assert c.T[0] == 15 and c.T[1] == 30
    assert c.N[0, 1] == 2 and c.N[1, 0] == 0, "no jump invented across the seam"
    assert c.n_transitions == 2


def test_pooled_counts_never_merges_a_state_across_a_seam():
    """The exact shape of the 53h bug: same state either side of a long gap."""
    from phone_ctmc.ctmc import pooled_counts

    day = 86400
    segs = [spans(("SLEEP", d * day, d * day + 5 * 3600),
                  ("APP", d * day + 5 * 3600, d * day + 6 * 3600))
            for d in range(3)]
    c = pooled_counts(segs, ["APP", "SLEEP"])
    assert c.T[c.states.index("SLEEP")] == pytest.approx(15 * 3600)


def test_pooled_counts_rejects_all_empty():
    from phone_ctmc.ctmc import pooled_counts

    with pytest.raises(DegenerateChainError, match="no non-empty"):
        pooled_counts([[], []])


def test_windowed_refit_recovers_the_generator():
    """
    Slice a long path into many short windows, pool, refit. Windows shorter
    than a mean holding time make almost every span doubly censored, so this
    fails loudly if the censoring rule is wrong in either direction.
    """
    from phone_ctmc.ctmc import pooled_counts

    Q = known_Q()
    truth = CTMC(states=[f"s{i}" for i in range(5)], Q=Q)
    path = truth.simulate(400_000, start=0, rng=np.random.default_rng(17))

    # Single pass. Calling slice_path once per window is O(len(path)) each and
    # turns this into an O(n^2) ten-minute test.
    w = 20.0
    t0 = path[0].start
    segments, cur, edge = [], [], t0 + w
    for sp in path:
        s_, e_ = sp.start, sp.end
        while e_ > edge:
            if s_ < edge:
                cur.append(Span(sp.state, s_, edge))
                s_ = edge
            if len(cur) >= 2:
                segments.append(cur)
            cur, edge = [], edge + w
        if e_ > s_:
            cur.append(Span(sp.state, s_, e_))
    if len(cur) >= 2:
        segments.append(cur)

    fit = CTMC.from_counts(pooled_counts(segments, truth.states),
                           prior_a=0.0, prior_b=0.0)
    off = ~np.eye(5, dtype=bool)
    rel = np.abs(fit.Q[off] - Q[off]) / Q[off]
    assert rel.max() < 0.10, f"windowed refit is biased: worst {rel.max():.1%}"


def test_reducible_chain_raises_instead_of_inventing_a_pi():
    """
    Two closed classes: pi is a whole family. lstsq would return the
    minimum-norm member, which satisfies piQ=0 and sums to 1 and so passes
    every downstream check while being an arbitrary point in that family.
    """
    Q = np.zeros((4, 4))
    Q[0, 1] = Q[1, 0] = 1.0            # class {0,1}
    Q[2, 3] = 3.0
    Q[3, 2] = 1.0                      # class {2,3}, no path between them
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    m = CTMC(states=list("abcd"), Q=Q)
    assert m.absorbing_states() == [], "no state is absorbing; the old guard missed this"
    with pytest.raises(DegenerateChainError, match="reducible"):
        m.stationary()


def test_eliminate_rejects_out_of_range_indices(model):
    with pytest.raises(IndexError):
        model.eliminate([-1])
    with pytest.raises(IndexError):
        model.eliminate([99])

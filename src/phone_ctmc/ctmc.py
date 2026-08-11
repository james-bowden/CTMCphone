#!/usr/bin/env python3
"""
ctmc.py — estimator, stationary distribution, P(t), and Gillespie sampler.

Section 2 of the spec.

THE ESTIMATOR
-------------
The path is fully observed: every jump time is known. The MLE is closed form,

    q_ij = N_ij / T_i        (i != j)

with N_ij the number of observed i->j jumps and T_i the total time spent in i.
No EM, no optimiser. (Albert 1962, Ann. Math. Statist. 33(2); Guttorp ch. 4.)

CENSORING. For a path observed on a window, the exact log-likelihood is

    sum_{i!=j} N_ij log q_ij  -  sum_i q_i T_i

and this already handles both ends correctly, provided you compute T_i and N_ij
the obvious way: EVERY span's duration counts toward T_i, and only ACTUALLY
OBSERVED jumps count toward N_ij. The final span of a window is right-censored,
so it adds to T_i and contributes no jump. The first span is left-truncated, so
only its observed portion adds to T_i -- but its exit jump IS observed and does
count. There is no correction term beyond this; it is exact, not approximate.

REGULARISATION. Gamma is conjugate to the exponential likelihood:

    prior  q_ij ~ Gamma(a, b)
    post   q_ij ~ Gamma(a + N_ij, b + T_i)      posterior mean (a+N_ij)/(b+T_i)

a=0, b=0 recovers the plain MLE. Any a>0 makes every off-diagonal rate strictly
positive, hence the chain irreducible and pi unique -- which is why short
windows need it.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import Sequence

import numpy as np
from scipy.linalg import expm
from scipy.stats import gamma as gamma_dist

from phone_ctmc.normalize import Span

__all__ = [
    "TransitionCounts",
    "CTMC",
    "transition_counts",
    "fit_ctmc",
    "pooled_counts",
    "slice_path",
    "iter_windows",
]


# Spans closer than this are treated as adjacent. Matches normalize.OVERLAP_TOL:
# stitched intervals are routinely contiguous only to within float rounding.
CONTIGUITY_TOL = 1e-3


class DegenerateChainError(ValueError):
    """Raised when a chain cannot yield a well-defined answer (spec section 5)."""


def resolve_prior_a(prior_a: float | str, K: int) -> float:
    """
    Resolve the Gamma shape parameter, supporting "auto" = 1/(K-1).

    A FLAT prior does not survive a large state space. With a = 1 the prior
    injects one pseudo-transition into every off-diagonal cell, so each row
    gains K-1 of them. Once K reaches a few dozen that is comparable to the
    entire observed transition count, and every mean holding time collapses
    toward the prior.

    "auto" instead spreads a total of ONE pseudo-transition across each row, so
    prior mass stays constant as K grows. Use it for large state spaces; a
    fixed small value is fine for K around 10.
    """
    if isinstance(prior_a, str):
        if prior_a != "auto":
            raise ValueError(f"unknown prior_a {prior_a!r}; use a number or 'auto'")
        return 1.0 / max(1, K - 1)
    return float(prior_a)


@dataclasses.dataclass
class TransitionCounts:
    """Sufficient statistics for the CTMC likelihood."""

    states: list[str]
    N: np.ndarray  # (K, K) integer jump counts, zero diagonal
    T: np.ndarray  # (K,) total seconds in each state
    n_spans: int
    n_transitions: int
    t_start: float
    t_end: float

    @property
    def K(self) -> int:
        return len(self.states)

    def transitions_per_rate(self) -> float:
        """Spec 3.3 rule of thumb: want >= ~10 observed transitions per free rate."""
        n_rates = self.K * (self.K - 1)
        return self.n_transitions / n_rates if n_rates else float("inf")


def transition_counts(
    path: Sequence[Span], states: Sequence[str] | None = None
) -> TransitionCounts:
    """
    Reduce a normalized state path to (N, T).

    `path` must satisfy the normalizer's invariants: contiguous, no adjacent
    duplicates. A self-transition here means the normalizer failed, so we raise
    rather than silently absorbing it into the diagonal.
    """
    if not path:
        raise DegenerateChainError("empty path: no events in this window")

    labels = list(states) if states is not None else sorted({s.state for s in path})
    idx = {s: i for i, s in enumerate(labels)}
    unknown = {s.state for s in path} - set(labels)
    if unknown:
        raise ValueError(f"path contains states missing from `states`: {sorted(unknown)}")

    K = len(labels)
    N = np.zeros((K, K), dtype=np.int64)
    T = np.zeros(K, dtype=float)

    for sp in path:
        if sp.duration <= 0:
            raise DegenerateChainError(f"non-positive duration in path: {sp}")
        T[idx[sp.state]] += sp.duration

    for a, b in zip(path, path[1:]):
        if a.state == b.state:
            raise DegenerateChainError(
                f"self-transition {a.state}->{b.state} at t={a.end}; "
                "the normalizer must merge adjacent identical states"
            )
        # A gap here means the two spans are not adjacent in time, so the jump
        # between them was never observed. Counting it fabricates a transition
        # across unobserved time and inflates T_i for whatever preceded it.
        if abs(b.start - a.end) > CONTIGUITY_TOL:
            raise DegenerateChainError(
                f"path is not contiguous at t={a.end}: {a.state} ends {a.end}, "
                f"{b.state} starts {b.start} (gap {b.start - a.end:.3f}s). "
                "Fit each observed segment separately and pool the counts with "
                "pooled_counts(); do not concatenate disjoint segments."
            )
        N[idx[a.state], idx[b.state]] += 1

    if np.any(np.diag(N) != 0):        # not an assert: must survive python -O
        raise DegenerateChainError("self-transitions leaked into the diagonal")
    return TransitionCounts(
        states=labels,
        N=N,
        T=T,
        n_spans=len(path),
        n_transitions=len(path) - 1,
        t_start=path[0].start,
        t_end=path[-1].end,
    )


def pooled_counts(
    segments: Sequence[Sequence[Span]], states: Sequence[str] | None = None
) -> TransitionCounts:
    """
    Sufficient statistics pooled over several DISJOINT observation segments.

    Use this whenever the observation is broken into pieces -- separate days,
    time-of-day blocks, any window scheme. Each segment contributes its own
    censored endpoints, which is exactly what the likelihood expects: N and T
    are additive across segments, and no transition is invented between the end
    of one segment and the start of the next.

    Concatenating segments into one path instead would fabricate a jump at every
    seam and, if the seam joins two spans of the same state, silently merge them
    into one span covering the unobserved time in between.
    """
    segs = [s for s in segments if s]
    if not segs:
        raise DegenerateChainError("no non-empty segments")
    labels = list(states) if states is not None else sorted(
        {sp.state for seg in segs for sp in seg}
    )
    K = len(labels)
    N = np.zeros((K, K), dtype=np.int64)
    T = np.zeros(K, dtype=float)
    n_spans = n_trans = 0
    for seg in segs:
        c = transition_counts(seg, labels)
        N += c.N
        T += c.T
        n_spans += c.n_spans
        n_trans += c.n_transitions
    return TransitionCounts(
        states=labels, N=N, T=T, n_spans=n_spans, n_transitions=n_trans,
        t_start=min(s[0].start for s in segs),
        t_end=max(s[-1].end for s in segs),
    )


@dataclasses.dataclass
class CTMC:
    """A fitted generator, plus everything derived from it."""

    states: list[str]
    Q: np.ndarray
    counts: TransitionCounts | None = None
    prior_a: float = 0.0
    prior_b: float = 0.0

    # ---------------------------------------------------------------- basics
    @property
    def K(self) -> int:
        return len(self.states)

    @property
    def exit_rates(self) -> np.ndarray:
        """q_i = -q_ii, the total rate of leaving state i."""
        return -np.diag(self.Q)

    @property
    def mean_holding(self) -> np.ndarray:
        """1/q_i in seconds. inf for a state that is never left."""
        q = self.exit_rates
        with np.errstate(divide="ignore"):
            return np.where(q > 0, 1.0 / np.where(q > 0, q, 1.0), np.inf)

    @classmethod
    def from_counts(
        cls,
        counts: TransitionCounts,
        *,
        prior_a: float | str = 0.0,
        prior_b: float = 0.0,
    ) -> "CTMC":
        K = counts.K
        prior_a = resolve_prior_a(prior_a, K)
        if prior_a < 0 or prior_b < 0:
            raise ValueError("Gamma prior parameters must be non-negative")
        T = counts.T

        if prior_a == 0 and np.any(T <= 0):
            bad = [counts.states[i] for i in np.where(T <= 0)[0]]
            raise DegenerateChainError(f"states with zero occupancy and no prior: {bad}")

        denom = T + prior_b
        if np.any(denom <= 0):
            bad = [counts.states[i] for i in np.where(denom <= 0)[0]]
            raise DegenerateChainError(f"zero total time in states {bad}; use prior_b > 0")

        Q = (counts.N + prior_a) / denom[:, None]
        np.fill_diagonal(Q, 0.0)
        np.fill_diagonal(Q, -Q.sum(axis=1))
        return cls(states=list(counts.states), Q=Q, counts=counts,
                   prior_a=prior_a, prior_b=prior_b)

    # ------------------------------------------------------- embedded chain
    def embedded(self) -> np.ndarray:
        """
        P_ij = q_ij / q_i, the jump chain. "Given that I leave i, where do I go?"

        Diagonal is exactly zero. Distinct from P(t) = expm(Qt), whose diagonal
        is nonzero -- confusing the two is the classic error here.

        A row for a state that is never left (q_i == 0, only possible with no
        prior) is returned as all zeros, a documented sentinel rather than NaN.
        """
        q = self.exit_rates
        P = np.array(self.Q, dtype=float)
        np.fill_diagonal(P, 0.0)
        out = np.zeros_like(P)
        nz = q > 0
        out[nz] = P[nz] / q[nz, None]
        return out

    def absorbing_states(self) -> list[str]:
        return [s for s, q in zip(self.states, self.exit_rates) if q <= 0]

    # ------------------------------------------------------------ stationary
    def stationary(self, *, tol: float = 1e-8) -> np.ndarray:
        """
        Solve pi Q = 0 with sum(pi) = 1, via the augmented linear system
        (better conditioned than an eigen-decomposition).

        pi_i is the long-run FRACTION OF TIME in state i, so pi_i * 24 is hours
        per day. This differs from the embedded chain's stationary vector nu
        (fraction of VISITS); see `stationary_embedded`.
        """
        if self.K == 1:
            return np.ones(1)
        absorbing = self.absorbing_states()
        if absorbing:
            raise DegenerateChainError(
                f"states are never left, so pi is not unique: {absorbing}. "
                "Refit with prior_a > 0, or drop these states."
            )
        A = np.vstack([self.Q.T, np.ones(self.K)])
        b = np.zeros(self.K + 1)
        b[-1] = 1.0
        # With two closed communicating classes the system is rank-deficient and
        # pi is a whole family of solutions. lstsq would quietly return the
        # minimum-norm member, which satisfies piQ=0 and sums to 1 and so passes
        # every check below while being an arbitrary point in that family.
        if np.linalg.matrix_rank(A) < self.K:
            raise DegenerateChainError(
                "the chain is reducible: pi is not unique. Refit with "
                "prior_a > 0, or restrict to one communicating class."
            )
        pi, *_ = np.linalg.lstsq(A, b, rcond=None)

        resid = float(np.max(np.abs(pi @ self.Q)))
        if resid > tol * max(1.0, float(np.max(np.abs(self.Q)))):
            raise DegenerateChainError(
                f"pi Q = 0 residual {resid:.3e} exceeds tolerance; chain is likely reducible"
            )
        if np.any(pi < -1e-9):
            raise DegenerateChainError(
                "stationary distribution has negative entries; chain is reducible"
            )
        return np.clip(pi, 0.0, None) / pi.sum()

    def stationary_embedded(self) -> np.ndarray:
        """
        nu: long-run fraction of VISITS. Related by pi_i proportional to nu_i/q_i.

        Carries the same reducibility guard as `stationary()`. Without it, a
        chain with two closed classes returned a plausible-looking uniform
        vector -- lstsq's minimum-norm pick from an infinite family -- while
        `stationary()` on the same chain correctly raised.
        """
        if self.K == 1:
            return np.ones(1)
        P = self.embedded()
        A = np.vstack([P.T - np.eye(self.K), np.ones(self.K)])
        b = np.zeros(self.K + 1)
        b[-1] = 1.0
        if np.linalg.matrix_rank(A) < self.K:
            raise DegenerateChainError(
                "the chain is reducible: nu is not unique. Refit with "
                "prior_a > 0, or restrict to one communicating class."
            )
        nu, *_ = np.linalg.lstsq(A, b, rcond=None)
        total = nu.sum()
        if not np.isfinite(total) or total <= 0:
            raise DegenerateChainError("embedded chain has no stationary vector")
        return np.clip(nu, 0.0, None) / total

    # ------------------------------------------------------------- P(t)
    def P_t(self, t: float) -> np.ndarray:
        """expm(Q t): "where am I t seconds from now?" Nonzero diagonal."""
        if t < 0:
            raise ValueError("t must be non-negative")
        return expm(self.Q * t)

    # ------------------------------------------------- posterior uncertainty
    def credible_interval(self, lo: float = 0.025, hi: float = 0.975):
        """
        Elementwise Gamma(a + N_ij, b + T_i) posterior quantiles for the
        off-diagonal rates. Requires a prior (spec 3.6: never present a daily
        matrix without uncertainty).
        """
        if self.counts is None:
            raise ValueError("credible intervals need the fitted counts")
        if self.prior_a <= 0:
            raise ValueError("credible intervals require prior_a > 0")
        shape = self.counts.N + self.prior_a
        scale = 1.0 / (self.counts.T + self.prior_b)[:, None]
        lo_m = gamma_dist.ppf(lo, shape, scale=scale)
        hi_m = gamma_dist.ppf(hi, shape, scale=scale)
        for m in (lo_m, hi_m):
            np.fill_diagonal(m, 0.0)
        return lo_m, hi_m

    # ---------------------------------------------------------- elimination
    def eliminate(self, remove: Sequence[str | int]) -> "CTMC":
        """
        Remove states from the model exactly, via the Schur complement.

        Returns the generator of the CENSORED (or "watched") process: the chain
        observed only while it is inside the kept set. Partitioning Q with the
        removed states last,

            Q = [[A, B],
                 [C, D]]           ->      Q' = A - B D^-1 C

        Every i -> removed -> k path becomes a direct i -> k, and every
        i -> removed -> i round trip folds back into i, which LENGTHENS i's
        holding time. Time spent in the removed states is discarded.

        This is exact: the watched process is genuinely a CTMC with generator
        Q'. It is not an approximation and it does not refit anything.

        Note pi is unchanged up to renormalisation -- the stationary
        distribution of a censored chain equals pi restricted to the kept set
        and rescaled. What actually changes is the dynamics: the embedded chain
        and the holding times.
        """
        idx = [self.states.index(s) if isinstance(s, str) else int(s) for s in remove]
        if any(i < 0 or i >= self.K for i in idx):
            raise IndexError(f"state index out of range for K={self.K}: {sorted(idx)}")
        drop = sorted(set(idx))
        if not drop:
            return CTMC(list(self.states), self.Q.copy(), self.counts,
                        self.prior_a, self.prior_b)
        keep = [i for i in range(self.K) if i not in set(drop)]
        if not keep:
            raise DegenerateChainError("cannot eliminate every state")

        A = self.Q[np.ix_(keep, keep)]
        B = self.Q[np.ix_(keep, drop)]
        C = self.Q[np.ix_(drop, keep)]
        D = self.Q[np.ix_(drop, drop)]
        try:
            X = np.linalg.solve(D, C)
        except np.linalg.LinAlgError as exc:
            raise DegenerateChainError(
                f"cannot eliminate {[self.states[i] for i in drop]}: "
                f"the removed block is singular ({exc})"
            ) from None
        Qc = A - B @ X
        np.fill_diagonal(Qc, 0.0)
        np.fill_diagonal(Qc, -Qc.sum(axis=1))  # enforce the exact row-sum identity
        return CTMC(states=[self.states[i] for i in keep], Q=Qc,
                    counts=None, prior_a=self.prior_a, prior_b=self.prior_b)

    # ------------------------------------------------------------- sampling
    def simulate(
        self,
        duration: float,
        *,
        start: str | int | None = None,
        rng: np.random.Generator | None = None,
        t0: float = 0.0,
    ) -> list[Span]:
        """
        Gillespie: hold in i for Exp(q_i), then jump per row i of the embedded
        chain. Emits (state, start, end) so plotting code works unchanged on
        simulated and real data alike.

        The final span is truncated at `duration`, exactly like a real
        right-censored observation window.
        """
        rng = rng or np.random.default_rng()
        if self.absorbing_states():
            raise DegenerateChainError(
                f"cannot simulate: states are never left: {self.absorbing_states()}"
            )
        if isinstance(start, str):
            i = self.states.index(start)
        elif isinstance(start, (int, np.integer)):
            i = int(start)
        else:
            i = int(rng.choice(self.K, p=self.stationary()))

        P = self.embedded()
        q = self.exit_rates
        out: list[Span] = []
        t = t0
        end = t0 + duration
        while t < end:
            hold = rng.exponential(1.0 / q[i])
            nxt = min(t + hold, end)
            out.append(Span(self.states[i], t, nxt))
            t = nxt
            if t >= end:
                break
            i = int(rng.choice(self.K, p=P[i]))
        return out

    # ---------------------------------------------------------------- pretty
    def summary(self, top: int = 3) -> str:
        pi = self.stationary()
        mh = self.mean_holding
        order = np.argsort(-pi)
        P = self.embedded()
        lines = [
            f"{'state':28} {'pi':>7} {'h/day':>7} {'mean_hold':>11} {'top transitions'}",
        ]
        for i in order:
            tops = np.argsort(-P[i])[:top]
            tt = ", ".join(
                f"{self.states[j]}={P[i, j]:.2f}" for j in tops if P[i, j] > 0.005
            )
            lines.append(
                f"{self.states[i][:28]:28} {pi[i]:7.4f} {pi[i]*24:7.2f} "
                f"{_dur(mh[i]):>11} {tt}"
            )
        return "\n".join(lines)


def _dur(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "inf"
    if seconds < 90:
        return f"{seconds:.1f}s"
    if seconds < 5400:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.2f}h"


def fit_ctmc(
    path: Sequence[Span],
    *,
    states: Sequence[str] | None = None,
    prior_a: float | str = "auto",
    prior_b: float = 5.0,
) -> CTMC:
    """Fit a generator to a normalized path. Defaults include the weak Gamma prior."""
    return CTMC.from_counts(
        transition_counts(path, states), prior_a=prior_a, prior_b=prior_b
    )


# --------------------------------------------------------------------------
# windowing (spec 3.6)
# --------------------------------------------------------------------------

def slice_path(path: Sequence[Span], t0: float, t1: float) -> list[Span]:
    """
    Clip a path to [t0, t1). Spans straddling a boundary are truncated, which
    creates new censored endpoints -- handled correctly by the estimator, since
    truncated durations still count toward T_i and no jump is invented.
    """
    out = []
    for sp in path:
        s, e = max(sp.start, t0), min(sp.end, t1)
        if e - s > 0:
            out.append(Span(sp.state, s, e))
    return out


def iter_windows(path: Sequence[Span], window: str):
    """
    Yield (label, subpath) for window in {"all", "month", "week", "day"}.
    Boundaries are local-time calendar boundaries.
    """
    if not path:
        return
    if window == "all":
        yield "all", list(path)
        return

    t0, t1 = path[0].start, path[-1].end
    d0 = dt.datetime.fromtimestamp(t0).replace(hour=0, minute=0, second=0, microsecond=0)
    cur = d0
    if window == "week":
        cur -= dt.timedelta(days=cur.weekday())
    elif window == "month":
        cur = cur.replace(day=1)
    elif window != "day":
        raise ValueError(f"unknown window {window!r}")

    while cur.timestamp() < t1:
        if window == "day":
            nxt = cur + dt.timedelta(days=1)
            label = cur.strftime("%Y-%m-%d")
        elif window == "week":
            nxt = cur + dt.timedelta(days=7)
            label = cur.strftime("week-%Y-%m-%d")
        else:
            nxt = (cur.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
            label = cur.strftime("%Y-%m")
        sub = slice_path(path, cur.timestamp(), nxt.timestamp())
        if sub:
            yield label, sub
        cur = nxt

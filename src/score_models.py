"""Score models — the swappable scoreline sampler.

THE CONTRACT
------------
A score model is any object with::

    sample(lam_a, lam_b, rng) -> tuple[goals_a, goals_b]

where ``lam_a`` / ``lam_b`` are the per-side expected-goal arrays produced by the
match function (``engine.expected_goals``) and the return is a pair of integer goal
arrays of the same shape. That's the whole interface. The engine computes lambdas
from Elo and hands them to the active score model; it never cares which model turns
those lambdas into an actual scoreline.

WHY THIS LAYER EXISTS
---------------------
Plain independent Poisson gets the *mean* right but the *shape* of real football
scores wrong in two systematic ways:

  * Too few 0-0 / 1-1 draws. Goals in a match are not independent — a cagey game
    stays cagey for both sides. Independent Poisson treats each side's goals as
    unrelated, so it under-produces the correlated low-score draws.
  * Too-thin tails. Real goal counts are *overdispersed* relative to Poisson:
    once a game opens up (a side chases from behind, defensive shape collapses)
    both 0-x and 5-x results show up more than a fixed-rate Poisson allows.

The models here address those independently and composably:

  * :class:`PoissonScoreModel`     — the baseline / calibration anchor. Unchanged
                                      behaviour from v1.
  * :class:`DixonColesScoreModel`  — Poisson scoreline draw, then a low-score
                                      correction (the classic Dixon-Coles ``rho``)
                                      that reweights ONLY the 0-0, 1-0, 0-1, 1-1
                                      cells. Fixes the draw deficit; leaves every
                                      other scoreline as Poisson.
  * :class:`NegBinomScoreModel`    — replaces the per-side Poisson with a Negative
                                      Binomial of the SAME mean but higher variance,
                                      fattening both tails (more 0s and more 5s)
                                      without shifting the average scoreline.

They can be combined (Dixon-Coles low-score correction on top of a Negative
Binomial base) via :class:`DixonColesNegBinomScoreModel`.

THE MEAN IS PRESERVED
---------------------
Every model here keeps ``E[goals] == lam`` per side. That is deliberate: the match
function's constants (``config.BASE_GOALS`` / ``config.GAP_TO_GOALS``) are the
calibration anchor, tuned against the Poisson baseline. A score model is allowed to
reshape the *distribution* around that mean, but must not move the mean — otherwise
it would silently re-tune the anchor. Swapping models changes the spread and the
draw/tail frequencies, not the expected scoreline.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

import config


class ScoreModel(Protocol):
    """Structural type every score model conforms to."""

    def sample(
        self, lam_a: np.ndarray, lam_b: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample (goals_a, goals_b) integer arrays from the per-side means."""
        ...


# --------------------------------------------------------------------------- #
# Dixon-Coles low-score correction
# --------------------------------------------------------------------------- #
# The Dixon-Coles (1997) tau function multiplies the independent-Poisson joint
# probability on the four low-score cells; everywhere else tau == 1. With rho < 0
# (the empirically usual sign for football, ~ -0.1 to -0.15) it lifts 0-0 and 1-1
# and trims 1-0 and 0-1, net-increasing the share of low-scoring draws.
#
#   tau(0,0) = 1 - lam_a * lam_b * rho
#   tau(0,1) = 1 + lam_a * rho
#   tau(1,0) = 1 + lam_b * rho
#   tau(1,1) = 1 - rho
#   tau(x,y) = 1                              otherwise
#
# We apply it by *rejection reweighting*: draw an independent-Poisson scoreline,
# then accept/resample only the low-score cells with probability tau/tau_max so the
# accepted distribution matches the corrected joint. Because tau is bounded and
# touches only four cells, a single corrective pass converges essentially exactly
# while staying fully vectorised. See :func:`_dixon_coles_resample`.


def _tau(
    ga: np.ndarray, gb: np.ndarray, lam_a: np.ndarray, lam_b: np.ndarray, rho: float
) -> np.ndarray:
    """Dixon-Coles correction factor for each (ga, gb) cell; 1.0 outside the corner."""
    tau = np.ones_like(lam_a, dtype=np.float64)

    m00 = (ga == 0) & (gb == 0)
    m01 = (ga == 0) & (gb == 1)
    m10 = (ga == 1) & (gb == 0)
    m11 = (ga == 1) & (gb == 1)

    tau[m00] = 1.0 - lam_a[m00] * lam_b[m00] * rho
    tau[m01] = 1.0 + lam_a[m01] * rho
    tau[m10] = 1.0 + lam_b[m10] * rho
    tau[m11] = 1.0 - rho
    # tau must stay a valid (non-negative) reweight; clip guards against extreme
    # rho * lambda products on lopsided games.
    return np.clip(tau, 0.0, None)


def _scatter(full: np.ndarray, partial: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Place ``partial`` (values for the masked positions, in mask order) back into a
    full-shaped array, leaving unmasked positions untouched."""
    out = full.copy()
    out[mask] = partial
    return out


def _dixon_coles_resample(
    goals_a: np.ndarray,
    goals_b: np.ndarray,
    lam_a: np.ndarray,
    lam_b: np.ndarray,
    rho: float,
    rng: np.random.Generator,
    draw_pair,
) -> tuple[np.ndarray, np.ndarray]:
    """Reweight a base scoreline draw onto the Dixon-Coles joint, vectorised.

    ``draw_pair(mask)`` must return a fresh ``(goals_a, goals_b)`` draw from the
    *base* model for the entries selected by ``mask`` — this keeps the correction
    base-agnostic (works on Poisson or Negative Binomial draws alike).

    Acceptance-rejection: a cell is accepted with probability ``tau / tau_max``.
    ``tau`` only departs from 1 on the four low-score cells, so for rho in the
    sane range almost everything is accepted on the first pass and the loop runs a
    handful of times at most. A pass cap guards against pathological rho.
    """
    if rho == 0.0:
        return goals_a, goals_b

    ga = goals_a.copy()
    gb = goals_b.copy()

    # tau_max bounds the four corrected cells and the tau == 1 plateau, so the
    # accept probability tau/tau_max is always in (0, 1].
    z = np.zeros_like(ga)
    o = np.ones_like(ga)
    tau_candidates = np.stack(
        [
            _tau(z, z, lam_a, lam_b, rho),
            _tau(z, o, lam_a, lam_b, rho),
            _tau(o, z, lam_a, lam_b, rho),
            _tau(o, o, lam_a, lam_b, rho),
            np.ones_like(lam_a),
        ]
    )
    tau_max = tau_candidates.max(axis=0)

    pending = np.ones(ga.shape, dtype=bool)
    for _ in range(32):  # generous cap; converges in ~1-3 passes for sane rho
        if not pending.any():
            break
        accept_p = _tau(ga, gb, lam_a, lam_b, rho) / tau_max
        u = rng.random(ga.shape)
        newly_accepted = pending & (u < accept_p)
        pending &= ~newly_accepted
        if pending.any():
            new_a, new_b = draw_pair(pending)
            ga = _scatter(ga, new_a, pending)
            gb = _scatter(gb, new_b, pending)
    return ga, gb


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
class PoissonScoreModel:
    """Independent Poisson per side — the v1 baseline and calibration anchor.

    ``goals ~ Poisson(lam)`` for each team, drawn independently. This is the model
    the match-function constants were tuned against; it is the reference every other
    model is judged against.
    """

    def sample(
        self, lam_a: np.ndarray, lam_b: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        return rng.poisson(lam_a), rng.poisson(lam_b)


class DixonColesScoreModel:
    """Poisson base with the Dixon-Coles low-score correction.

    Identical to :class:`PoissonScoreModel` except the four low-score cells
    (0-0, 1-0, 0-1, 1-1) are reweighted by the Dixon-Coles ``tau`` so correlated
    low-scoring draws appear at realistic frequency. ``rho`` comes from
    ``config.DIXON_COLES_RHO`` (negative => more 0-0 / 1-1). The mean is preserved.
    """

    def __init__(self, rho: float | None = None) -> None:
        self._rho = config.DIXON_COLES_RHO if rho is None else rho

    def sample(
        self, lam_a: np.ndarray, lam_b: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        goals_a = rng.poisson(lam_a)
        goals_b = rng.poisson(lam_b)

        def draw_pair(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return rng.poisson(lam_a[mask]), rng.poisson(lam_b[mask])

        return _dixon_coles_resample(
            goals_a, goals_b, lam_a, lam_b, self._rho, rng, draw_pair
        )


class NegBinomScoreModel:
    """Negative Binomial per side — same mean as Poisson, fatter tails.

    Football goals are overdispersed relative to Poisson (variance > mean), so a
    Negative Binomial with mean ``lam`` and a dispersion knob produces more 0-goal
    AND more high-goal games — the blow-out tail you see when a match opens up —
    while keeping the average scoreline (and hence the calibration anchor) intact.

    Parameterisation: the NB is drawn as a Gamma-Poisson mixture. Draw a per-game
    rate ``Lambda ~ Gamma(shape=r, scale=lam/r)`` (so ``E[Lambda] == lam``), then
    ``goals ~ Poisson(Lambda)``. The resulting NB has::

        mean     = lam
        variance = lam + lam**2 / r

    ``r = config.NB_DISPERSION_R`` controls the excess spread: large r -> Poisson
    (no overdispersion); small r -> heavier tails. The Gamma-Poisson form keeps the
    mean *exactly* ``lam`` for any r, which is what protects the anchor.
    """

    def __init__(self, r: float | None = None) -> None:
        self._r = config.NB_DISPERSION_R if r is None else r

    def sample(
        self, lam_a: np.ndarray, lam_b: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._draw(lam_a, rng), self._draw(lam_b, rng)

    def _draw(self, lam: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        # Gamma-Poisson mixture: shape r, scale lam/r => E[rate] = lam exactly.
        rate = rng.gamma(shape=self._r, scale=lam / self._r)
        return rng.poisson(rate)


class DixonColesNegBinomScoreModel:
    """Negative Binomial base + Dixon-Coles low-score correction.

    The two corrections target different failure modes (tail fatness vs. low-score
    draw deficit) and are independent, so stacking them is well-defined: draw an
    overdispersed Negative Binomial scoreline, then apply the Dixon-Coles ``tau``
    reweight on the four low-score cells. Mean preserved by both layers.
    """

    def __init__(self, r: float | None = None, rho: float | None = None) -> None:
        self._rho = config.DIXON_COLES_RHO if rho is None else rho
        self._nb = NegBinomScoreModel(r)

    def sample(
        self, lam_a: np.ndarray, lam_b: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        goals_a, goals_b = self._nb.sample(lam_a, lam_b, rng)

        def draw_pair(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (
                self._nb._draw(lam_a[mask], rng),
                self._nb._draw(lam_b[mask], rng),
            )

        return _dixon_coles_resample(
            goals_a, goals_b, lam_a, lam_b, self._rho, rng, draw_pair
        )


_REGISTRY = {
    "poisson": PoissonScoreModel,
    "dixon_coles": DixonColesScoreModel,
    "neg_binom": NegBinomScoreModel,
    "dixon_coles_neg_binom": DixonColesNegBinomScoreModel,
}


def get_score_model(name: str) -> ScoreModel:
    """Instantiate the score model selected by ``config.ACTIVE_SCORE_MODEL``."""
    try:
        cls = _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown score model {name!r}; choose one of {sorted(_REGISTRY)}"
        ) from exc
    return cls()

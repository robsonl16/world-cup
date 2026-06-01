"""Rating sources — the one swappable part of the system.

THE CONTRACT
------------
A source is any object with a ``ratings() -> dict[str, float]`` method returning a
team-name -> rating mapping **on the shared Elo scale**. That's the whole interface.
The engine, the match function, the host bonus, and the Poisson sampling are fixed
plumbing written once (see ``engine.py``); they consume ratings and never care where
they came from.

THE CALIBRATION ANCHOR
----------------------
The match function's constants (``config.BASE_GOALS`` / ``config.GAP_TO_GOALS``) are
tuned ONCE against the Elo source. That tuning is THE anchor for the whole system.
Any future source MUST emit ratings on the same Elo scale so that an "Elo gap of
N" means the same thing — same expected scoreline — regardless of source. A source
that produced, say, raw squad-value dollars or raw win probabilities would silently
break the match function. So every source's job is: *map its native signal onto the
anchored Elo scale.* See ``MarketValueSource`` / ``MarketImpliedSource`` below.

v1 implements only ``EloSource``. The other two are interface-conforming stubs.
"""

from __future__ import annotations

from typing import Protocol

import pandas as pd

import config
from canonical import canon


class Source(Protocol):
    """Structural type every source conforms to."""

    def ratings(self) -> dict[str, float]:
        """Return {canonical_team_name: elo_rating}."""
        ...


class EloSource:
    """Reads team Elo ratings from a two-column CSV (``team,rating``).

    Names are normalised through :func:`canonical.canon` so they line up with
    ``config.GROUPS``. This is the calibration anchor source — the match-function
    constants are tuned to it.
    """

    def __init__(self, csv_path=config.ELO_CSV) -> None:
        self._csv_path = csv_path

    def ratings(self) -> dict[str, float]:
        df = pd.read_csv(self._csv_path)
        missing = {"team", "rating"} - set(df.columns)
        if missing:
            raise ValueError(
                f"{self._csv_path} must have columns 'team' and 'rating'; "
                f"missing {sorted(missing)}"
            )

        out: dict[str, float] = {}
        for raw_team, raw_rating in zip(df["team"], df["rating"]):
            team = canon(str(raw_team))
            try:
                rating = float(raw_rating)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Non-numeric rating {raw_rating!r} for team {raw_team!r} "
                    f"in {self._csv_path}"
                ) from exc
            if team in out:
                raise ValueError(
                    f"Duplicate team {team!r} in {self._csv_path} "
                    f"(after name canonicalisation)"
                )
            out[team] = rating
        return out


class MarketImpliedSource:
    """STUB — not implemented in v1.

    Planned behaviour: take bookmaker group-stage outright/match lines, strip the
    vig (overround) to recover fair win/draw/loss probabilities, then solve — by
    least squares, using scipy — for the set of team ratings that best reproduces
    those probabilities **under the anchored match function**. That last clause is
    the point: the solve must target ratings on the SAME Elo scale the match
    function expects, so the output drops into the engine unchanged.

    TODO(v2):
      * Ingest de-vigged group betting lines (data/lines.csv, schema TBD).
      * Build residuals between line-implied outcome probs and match-function
        outcome probs as a function of candidate ratings.
      * scipy.optimize.least_squares over the rating vector; pin one anchor team
        (e.g. a mid-table side at its Elo) to fix the additive gauge freedom.
      * Return {team: elo_rating} on the anchored scale.
    """

    def ratings(self) -> dict[str, float]:
        raise NotImplementedError(
            "MarketImpliedSource is a v1 stub. It must, when built, output ratings "
            "on the anchored Elo scale (see module docstring)."
        )


class MarketValueSource:
    """STUB — not implemented in v1.

    Planned behaviour: map each squad's aggregate transfer-market value onto the
    anchored Elo scale. Squad value is roughly log-linear in team strength, so the
    plan is to regress known Elo on log(squad value) across teams we have both for,
    then apply that fit to every team. The output must again land on the SAME Elo
    scale so the match function stays valid.

    TODO(v2):
      * Ingest squad values (data/squad_values.csv, schema TBD).
      * Fit elo ≈ a + b * log(value) against EloSource on the overlap.
      * Apply fit to all teams; return {team: elo_rating} on the anchored scale.
    """

    def ratings(self) -> dict[str, float]:
        raise NotImplementedError(
            "MarketValueSource is a v1 stub. It must, when built, map log squad "
            "value onto the anchored Elo scale (see module docstring)."
        )


_REGISTRY = {
    "elo": EloSource,
    "market_implied": MarketImpliedSource,
    "market_value": MarketValueSource,
}


def get_source(name: str) -> Source:
    """Instantiate the source selected by ``config.ACTIVE_SOURCE``."""
    try:
        cls = _REGISTRY[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown source {name!r}; choose one of {sorted(_REGISTRY)}"
        ) from exc
    return cls()

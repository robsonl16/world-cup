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

v1 implements ``EloSource`` (CSV) and ``LiveEloSource`` (live scrape from
eloratings.net). The other two are interface-conforming stubs.
"""

from __future__ import annotations

import io
from typing import NamedTuple, Protocol

import pandas as pd
import requests

import config
from canonical import canon

# ISO 3166-1 alpha-2 → canonical team name, for the eloratings.net TSV feed.
# Only covers teams that appear in config.ALL_TEAMS; extend as needed.
_ISO2_TO_TEAM: dict[str, str] = {
    "AR": "Argentina",
    "AL": "Algeria",
    "AT": "Austria",
    "AU": "Australia",
    "BE": "Belgium",
    "BA": "Bosnia and Herzegovina",
    "BR": "Brazil",
    "CA": "Canada",
    "CL": "Chile",
    "CO": "Colombia",
    "HR": "Croatia",
    "CZ": "Czechia",
    "CD": "DR Congo",
    "EC": "Ecuador",
    "EG": "Egypt",
    "EN": "England",
    "FR": "France",
    "DE": "Germany",
    "GH": "Ghana",
    "HT": "Haiti",
    "IR": "Iran",
    "IQ": "Iraq",
    "JP": "Japan",
    "JO": "Jordan",
    "MX": "Mexico",
    "MA": "Morocco",
    "NL": "Netherlands",
    "NZ": "New Zealand",
    "NO": "Norway",
    "PA": "Panama",
    "PY": "Paraguay",
    "PT": "Portugal",
    "QA": "Qatar",
    "SA": "Saudi Arabia",
    "SN": "Senegal",
    "ZA": "South Africa",
    "ES": "Spain",
    "SE": "Sweden",
    "CH": "Switzerland",
    "TN": "Tunisia",
    "TR": "Türkiye",
    "US": "USA",
    "UY": "Uruguay",
    "UZ": "Uzbekistan",
    "CI": "Côte d'Ivoire",
    "CV": "Cabo Verde",
    "CW": "Curaçao",
    "KR": "Korea Republic",
    "SQ": "Scotland",
}


class Source(Protocol):
    """Structural type every source conforms to."""

    def ratings(self) -> dict[str, float]:
        """Return {canonical_team_name: elo_rating}."""
        ...


class FormRow(NamedTuple):
    """One team's aggregated recent-form totals (see :class:`FormAdjustedSource`).

    All fields are *totals* across ``n_games`` fixtures, not per-game averages —
    that preserves the sample size so the adjustment can be shrunk toward zero
    when only a few games are available.
    """

    xg_for: float
    xg_against: float
    goals_for: float
    goals_against: float
    n_games: int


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


class LiveEloSource:
    """Fetches live team Elo ratings from eloratings.net/World.tsv.

    Falls back to ``EloSource`` (the local CSV) if the request fails, so the
    simulator still runs offline or when the site is unreachable.

    The TSV has no header row. Column layout (0-indexed):
        0  rank (overall)
        1  rank (within confederation)
        2  ISO 3166-1 alpha-2 country code
        3  current Elo rating
        … (historical ratings, games played, changes — not used)
    """

    _URL = "https://www.eloratings.net/World.tsv"

    def __init__(self, timeout: int = 10, fallback_csv=config.ELO_CSV) -> None:
        self._timeout = timeout
        self._fallback_csv = fallback_csv

    def ratings(self) -> dict[str, float]:
        try:
            resp = requests.get(self._URL, timeout=self._timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"[LiveEloSource] fetch failed ({exc}); falling back to CSV.")
            return EloSource(self._fallback_csv).ratings()

        out: dict[str, float] = {}

        for line in resp.text.splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 4:
                continue
            iso2 = parts[2].strip().upper()
            try:
                rating = float(parts[3].strip())
            except ValueError:
                continue

            team_raw = _ISO2_TO_TEAM.get(iso2)
            if team_raw is None:
                continue
            team = canon(team_raw)
            out[team] = rating

        return out


class FormAdjustedSource:
    """Base Elo, nudged by recent xG-vs-actual form.

    Starts from a base source (default :class:`EloSource`) and adds a small,
    capped Elo delta per team based on how much they over- or under-perform
    their expected goals in their last ~10 fixtures. The output stays on the
    anchored Elo scale, so the match function is unchanged.

    Form data comes from ``data/form.csv`` (populated by
    ``scripts/fetch_form.py``). A team missing from that file — or with
    ``n_games == 0`` — falls back to its base rating with no adjustment, so the
    source degrades gracefully when form data is partial or absent.

    The delta formula and its constants live in ``config`` (``FORM_SHRINK_K``,
    ``FORM_SCALE``, ``FORM_MAX_DELTA``); see that section for the derivation.
    """

    _REQUIRED_COLUMNS = {
        "team",
        "xg_for",
        "xg_against",
        "goals_for",
        "goals_against",
        "n_games",
    }

    def __init__(self, form_csv=config.FORM_CSV, base_source: Source | None = None) -> None:
        self._form_csv = form_csv
        # Default base is the local CSV Elo (the calibration anchor). Injectable
        # for testing or to layer form on top of live ratings instead.
        self._base: Source = base_source if base_source is not None else EloSource()

    def ratings(self) -> dict[str, float]:
        base = self._base.ratings()
        form = self._load_form()
        out: dict[str, float] = {}
        for team, rating in base.items():
            row = form.get(team)
            delta = self._compute_delta(row) if row is not None else 0.0
            out[team] = rating + delta
        return out

    def _load_form(self) -> dict[str, FormRow]:
        """Read ``form.csv`` into ``{canonical_team: FormRow}``.

        Missing file → empty dict (every team falls back to base Elo). Rows with
        ``n_games == 0`` are skipped so they contribute no signal.
        """
        try:
            df = pd.read_csv(self._form_csv)
        except FileNotFoundError:
            print(
                f"[FormAdjustedSource] {self._form_csv} not found; "
                f"using base ratings unchanged."
            )
            return {}

        missing = self._REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"{self._form_csv} must have columns {sorted(self._REQUIRED_COLUMNS)}; "
                f"missing {sorted(missing)}"
            )

        out: dict[str, FormRow] = {}
        for record in df.to_dict("records"):
            team = canon(str(record["team"]))
            try:
                row = FormRow(
                    xg_for=float(record["xg_for"]),
                    xg_against=float(record["xg_against"]),
                    goals_for=float(record["goals_for"]),
                    goals_against=float(record["goals_against"]),
                    n_games=int(record["n_games"]),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Non-numeric form value for team {record['team']!r} "
                    f"in {self._form_csv}"
                ) from exc
            if row.n_games <= 0:
                continue
            if team in out:
                raise ValueError(
                    f"Duplicate team {team!r} in {self._form_csv} "
                    f"(after name canonicalisation)"
                )
            out[team] = row
        return out

    @staticmethod
    def _compute_delta(row: FormRow) -> float:
        """Map one team's form totals to a capped Elo delta. See module docstring."""
        # Ratios centred at 1.0; small denominators floored to avoid blow-ups.
        off_ratio = row.goals_for / max(row.xg_for, 0.01)
        def_ratio = row.xg_against / max(row.goals_against, 0.01)
        signal = 0.5 * (off_ratio - 1.0) + 0.5 * (def_ratio - 1.0)

        credibility = row.n_games / (row.n_games + config.FORM_SHRINK_K)
        raw_delta = signal * credibility * config.FORM_SCALE

        cap = config.FORM_MAX_DELTA
        return max(-cap, min(cap, raw_delta))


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
    "live_elo": LiveEloSource,
    "form_adjusted": FormAdjustedSource,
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

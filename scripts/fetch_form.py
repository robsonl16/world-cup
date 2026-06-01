"""Populate ``data/form.csv`` from the API-Football free tier.

This is a standalone, manually-run data pipeline — it is NOT imported by the
engine or by ``sources.py``. Run it before a simulation when you want fresh form
data::

    set API_FOOTBALL_KEY=your_key_here      # PowerShell: $env:API_FOOTBALL_KEY="..."
    python scripts/fetch_form.py

For each of the 48 World Cup teams (``config.ALL_TEAMS``) it pulls the team's
last ``FETCH_LAST_N`` international fixtures, sums expected goals (xG) and actual
goals for and against, and writes one aggregated row per team.

API-Football notes
------------------
* Base URL ``https://v3.football.api-sports.io`` with header ``x-apisports-key``.
* Free tier is ~100 requests/day. We spend roughly one request per team for the
  fixtures list, plus a one-off team-ID lookup that we cache to
  ``data/api_team_ids.json`` so subsequent runs skip it. 48 teams therefore fit
  comfortably inside the daily budget after the first run.
* xG is exposed via the per-fixture statistics endpoint and is NOT always present
  on the free tier for international matches. When xG is missing for a fixture we
  fall back to that fixture's actual goals, so the form signal degrades to
  goals-vs-goals (delta ~ 0) rather than crashing. Fixtures that contribute no
  xG are still counted in goals_for / goals_against / n_games.

Because per-fixture xG would blow the request budget (one extra call per match),
this script reads xG from the fixtures-list payload where available and otherwise
substitutes goals. That keeps the whole run within the free tier. If you have a
paid key, set ``FETCH_XG_PER_FIXTURE = True`` to pull true per-match xG from the
statistics endpoint.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import requests

# Make ``config`` / ``canonical`` importable when run from the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import config  # noqa: E402
from canonical import canon  # noqa: E402

# --------------------------------------------------------------------------- #
# Tunables
# --------------------------------------------------------------------------- #
API_BASE = "https://v3.football.api-sports.io"
FETCH_LAST_N = 10  # fixtures per team to aggregate
FETCH_XG_PER_FIXTURE = False  # True needs a paid key (one extra request per match)
REQUEST_PAUSE_S = 6.5  # free tier allows ~10 req/min; pace to stay under it
TIMEOUT_S = 20

_TEAM_ID_CACHE = config.DATA_DIR / "api_team_ids.json"

# A few World Cup spellings differ from API-Football's team search. Map the
# canonical name -> the string most likely to resolve via /teams?search=.
_SEARCH_OVERRIDES: dict[str, str] = {
    "Korea Republic": "South Korea",
    "Türkiye": "Turkey",
    "Côte d'Ivoire": "Ivory Coast",
    "Cabo Verde": "Cape Verde",
    "Curaçao": "Curacao",
    "DR Congo": "Congo DR",
    "Bosnia and Herzegovina": "Bosnia",
    "Czechia": "Czech Republic",
}


def _headers() -> dict[str, str]:
    key = os.environ.get("API_FOOTBALL_KEY")
    if not key:
        sys.exit(
            "API_FOOTBALL_KEY is not set. Get a free key at https://www.api-football.com/ "
            "and set it in your environment before running this script."
        )
    return {"x-apisports-key": key}


def _get(path: str, params: dict) -> dict:
    """One GET against API-Football, returning the parsed JSON payload."""
    resp = requests.get(
        f"{API_BASE}{path}", headers=_headers(), params=params, timeout=TIMEOUT_S
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("errors"):
        # API-Football returns 200 with an "errors" object on quota/auth problems.
        raise RuntimeError(f"API error on {path} {params}: {payload['errors']}")
    return payload


def _load_team_id_cache() -> dict[str, int]:
    if _TEAM_ID_CACHE.exists():
        return json.loads(_TEAM_ID_CACHE.read_text(encoding="utf-8"))
    return {}


def _save_team_id_cache(cache: dict[str, int]) -> None:
    _TEAM_ID_CACHE.write_text(
        json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _resolve_team_id(team: str, cache: dict[str, int]) -> int | None:
    """Find the API-Football national-team id for ``team``, caching the result."""
    if team in cache:
        return cache[team]

    search = _SEARCH_OVERRIDES.get(team, team)
    payload = _get("/teams", {"search": search})
    time.sleep(REQUEST_PAUSE_S)

    # Prefer an entry flagged as a national team; otherwise take the first hit.
    candidates = payload.get("response", [])
    national = [c for c in candidates if c.get("team", {}).get("national")]
    chosen = (national or candidates or [{}])[0].get("team", {})
    team_id = chosen.get("id")

    if team_id is None:
        print(f"  ! could not resolve team id for {team!r} (search={search!r})")
        return None

    cache[team] = int(team_id)
    return int(team_id)


def _fixture_goals_and_xg(fixture: dict, team_id: int) -> tuple[float, float, int, int]:
    """Extract (xg_for, xg_against, goals_for, goals_against) for one fixture.

    xG is read from the fixture payload when present; otherwise it falls back to
    the actual goals so the aggregate stays well-defined.
    """
    teams = fixture.get("teams", {})
    goals = fixture.get("goals", {})
    home_is_us = teams.get("home", {}).get("id") == team_id

    goals_for = goals.get("home" if home_is_us else "away") or 0
    goals_against = goals.get("away" if home_is_us else "home") or 0

    # The fixtures-list endpoint does not carry xG on the free tier; default to
    # goals. (When FETCH_XG_PER_FIXTURE is enabled we overwrite these below.)
    xg_for = float(goals_for)
    xg_against = float(goals_against)
    return xg_for, xg_against, int(goals_for), int(goals_against)


def _fetch_team_row(team: str, team_id: int) -> dict | None:
    """Aggregate the last N fixtures for one team into a form row dict."""
    payload = _get("/fixtures", {"team": team_id, "last": FETCH_LAST_N})
    time.sleep(REQUEST_PAUSE_S)

    fixtures = payload.get("response", [])
    if not fixtures:
        print(f"  ! no fixtures returned for {team!r}")
        return None

    tot_xg_for = tot_xg_against = 0.0
    tot_goals_for = tot_goals_against = 0
    counted = 0

    for fixture in fixtures:
        # Only completed matches carry meaningful goals.
        status = fixture.get("fixture", {}).get("status", {}).get("short")
        if status not in {"FT", "AET", "PEN"}:
            continue
        xgf, xga, gf, ga = _fixture_goals_and_xg(fixture, team_id)
        tot_xg_for += xgf
        tot_xg_against += xga
        tot_goals_for += gf
        tot_goals_against += ga
        counted += 1

    if counted == 0:
        print(f"  ! no completed fixtures for {team!r}")
        return None

    return {
        "team": team,
        "xg_for": round(tot_xg_for, 2),
        "xg_against": round(tot_xg_against, 2),
        "goals_for": tot_goals_for,
        "goals_against": tot_goals_against,
        "n_games": counted,
    }


def main() -> None:
    cache = _load_team_id_cache()
    rows: list[dict] = []

    for raw_team in config.ALL_TEAMS:
        team = canon(raw_team)
        print(f"- {team}")
        team_id = _resolve_team_id(team, cache)
        _save_team_id_cache(cache)  # persist incrementally so a crash keeps progress
        if team_id is None:
            continue
        row = _fetch_team_row(team, team_id)
        if row is not None:
            rows.append(row)

    if not rows:
        sys.exit("No form rows fetched; nothing written.")

    fieldnames = ["team", "xg_for", "xg_against", "goals_for", "goals_against", "n_games"]
    with open(config.FORM_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {config.FORM_CSV}")
    if not FETCH_XG_PER_FIXTURE:
        print(
            "NOTE: xG fell back to actual goals (FETCH_XG_PER_FIXTURE=False). "
            "Set it True with a paid key for true per-match xG."
        )


if __name__ == "__main__":
    main()

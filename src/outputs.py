"""Turn the engine's per-team point distributions into the two deliverables:

  (A) Pre-auction valuation — per team: expected pool points, downside (p10) and
      ceiling (p90), standard deviation, and a "fair price". Fair price allocates the
      total pool money across teams in proportion to expected points, so prices sum
      to the pool by construction.

  (B) Live pool odds (only when ownership is provided) — per player: P(finish 1st),
      P(top-3), and expected payout. Plus a leverage view for the focal entry.

Each builder returns a pandas DataFrame; ``print_*`` renders a console table and
``write_workbook`` collects whatever sheets are available into one .xlsx.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


# --------------------------------------------------------------------------- #
# (A) Valuation
# --------------------------------------------------------------------------- #
def build_valuation(points: dict[str, np.ndarray]) -> pd.DataFrame:
    """Per-team valuation table, sorted by expected pool points (desc)."""
    pool_money = config.N_PLAYERS * config.BUDGET_EACH
    teams = list(points)
    means = np.array([points[t].mean() for t in teams])
    total_mean = means.sum()

    rows = []
    for t, mean in zip(teams, means):
        arr = points[t]
        fair_price = pool_money * mean / total_mean if total_mean > 0 else 0.0
        rows.append(
            {
                "team": t,
                "exp_points": round(float(mean), 2),
                "p10_downside": int(np.percentile(arr, 10)),
                "p90_ceiling": int(np.percentile(arr, 90)),
                "std": round(float(arr.std()), 2),
                "fair_price": round(float(fair_price), 2),
            }
        )
    df = pd.DataFrame(rows).sort_values("exp_points", ascending=False).reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- #
# Player scores from ownership (shared by pool-odds and leverage)
# --------------------------------------------------------------------------- #
def _player_scores(
    points: dict[str, np.ndarray], ownership: dict[str, dict[str, int]]
) -> dict[str, np.ndarray]:
    """Per-sim total pool points for each player, from the teams they own."""
    n = len(next(iter(points.values())))
    scores: dict[str, np.ndarray] = {}
    for player, teams in ownership.items():
        total = np.zeros(n, dtype=np.int64)
        for team in teams:
            if team not in points:
                raise ValueError(f"Owned team {team!r} (player {player!r}) not in ratings")
            total += points[team]
        scores[player] = total
    return scores


def _finish_probabilities(scores: dict[str, np.ndarray]) -> dict[str, dict[int, float]]:
    """For each player, P(finishing in place p) for p in 1..len(players).

    Ties are split evenly: if k players share a score block spanning places
    i+1..i+k, each gets 1/k credit at each of those places.
    """
    players = list(scores)
    n = len(next(iter(scores.values())))
    mat = np.stack([scores[p] for p in players])  # (P, n)
    P = len(players)
    place_counts = {p: np.zeros(P + 1) for p in players}  # place_counts[player][place]

    for sim in range(n):
        col = mat[:, sim]
        order = np.argsort(-col)  # players sorted by score desc
        sorted_scores = col[order]
        i = 0
        while i < P:
            j = i
            while j + 1 < P and sorted_scores[j + 1] == sorted_scores[i]:
                j += 1
            block = order[i : j + 1]
            size = j - i + 1
            for place in range(i + 1, j + 2):
                for pl_idx in block:
                    place_counts[players[pl_idx]][place] += 1.0 / size
            i = j + 1

    return {p: {place: place_counts[p][place] / n for place in range(1, P + 1)} for p in players}


# --------------------------------------------------------------------------- #
# (B) Pool odds
# --------------------------------------------------------------------------- #
def build_pool_odds(
    points: dict[str, np.ndarray], ownership: dict[str, dict[str, int]]
) -> pd.DataFrame:
    """Per-player finishing odds and expected payout, sorted by expected payout."""
    pool_money = config.N_PLAYERS * config.BUDGET_EACH
    scores = _player_scores(points, ownership)
    finish = _finish_probabilities(scores)

    rows = []
    for player in ownership:
        fp = finish[player]
        p_first = fp.get(1, 0.0)
        p_top3 = fp.get(1, 0.0) + fp.get(2, 0.0) + fp.get(3, 0.0)
        exp_payout = sum(
            fp.get(place, 0.0) * frac * pool_money for place, frac in config.PAYOUTS.items()
        )
        rows.append(
            {
                "player": player,
                "exp_points": round(float(scores[player].mean()), 2),
                "p_first": round(p_first, 4),
                "p_top3": round(p_top3, 4),
                "exp_payout": round(exp_payout, 2),
            }
        )
    return pd.DataFrame(rows).sort_values("exp_payout", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Leverage view for the focal entry
# --------------------------------------------------------------------------- #
def build_leverage(
    points: dict[str, np.ndarray],
    ownership: dict[str, dict[str, int]],
    focal_player: str,
) -> pd.DataFrame:
    """How much each focal-owned team drives the focal entry's finish.

    For each owned team we report its expected points, its share of the focal
    entry's expected points, and the *leverage*: the correlation between that team's
    points and the focal player's margin over the best rival. A high-leverage team is
    one whose good tournaments line up with the focal entry actually winning.
    """
    if focal_player not in ownership:
        raise ValueError(f"Focal player {focal_player!r} not in ownership map")

    scores = _player_scores(points, ownership)
    focal = scores[focal_player].astype(float)
    rivals = [p for p in ownership if p != focal_player]
    if rivals:
        best_rival = np.max(np.stack([scores[r] for r in rivals]), axis=0).astype(float)
    else:
        best_rival = np.zeros_like(focal)
    margin = focal - best_rival  # >0 means focal currently winning that sim

    focal_mean = focal.mean()
    rows = []
    for team, price in ownership[focal_player].items():
        arr = points[team].astype(float)
        if arr.std() > 0 and margin.std() > 0:
            leverage = float(np.corrcoef(arr, margin)[0, 1])
        else:
            leverage = 0.0
        rows.append(
            {
                "team": team,
                "price_paid": price,
                "exp_points": round(float(arr.mean()), 2),
                "share_of_entry": round(float(arr.mean() / focal_mean), 3) if focal_mean else 0.0,
                "leverage_corr": round(leverage, 3),
            }
        )
    return pd.DataFrame(rows).sort_values("leverage_corr", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Console rendering
# --------------------------------------------------------------------------- #
def print_table(title: str, df: pd.DataFrame, head: int | None = None) -> None:
    print(f"\n=== {title} ===")
    shown = df.head(head) if head else df
    print(shown.to_string(index=False))


# --------------------------------------------------------------------------- #
# Excel workbook
# --------------------------------------------------------------------------- #
def write_workbook(
    path,
    valuation: pd.DataFrame,
    pool_odds: pd.DataFrame | None = None,
    leverage: pd.DataFrame | None = None,
) -> None:
    """Write the available tables to a single .xlsx (one sheet each)."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        valuation.to_excel(writer, sheet_name="Valuation", index=False)
        if pool_odds is not None:
            pool_odds.to_excel(writer, sheet_name="PoolOdds", index=False)
        if leverage is not None:
            leverage.to_excel(writer, sheet_name="Leverage", index=False)

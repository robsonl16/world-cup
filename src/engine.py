"""The fixed plumbing: match function, scoreline sampling, and the full-tournament
Monte Carlo. Written once; never changes when you swap rating sources.

Pipeline per simulated tournament
----------------------------------
1. Group stage: each group plays a 6-game round robin. Sample Poisson scorelines
   from the match function. Award group points (win 3 / draw 1 / loss 0).
2. Rank within each group by (points, goal difference, goals for, random). Top 2
   advance directly; collect the 12 third-placed teams.
3. Best thirds: rank the 12 thirds by the same keys; the top 8 advance.
4. Seed the 32 qualifiers into a Round of 32 (explicit pairing list if provided,
   else by rating into a fixed bracket — the one documented pre-draw simplification).
5. Knockout: R32 -> R16 -> QF -> SF -> Final. Each tie is a single sampled game;
   an equal scoreline is broken by an Elo-weighted coin flip (ET/penalties stand-in).
   The advancing team scores 3 pool points per knockout win; eliminated scores 0.
6. Sum each team's pool points across all stages.

Vectorisation: everything is run for all ``n_sims`` tournaments at once with numpy,
so a "team's group games" is an array of shape (n_sims,). This keeps 20k sims to a
few seconds.

Locked results override sampling for exact matchups (order-insensitive), letting the
same engine serve pre-tournament valuation and live, partially-played pool odds.
"""

from __future__ import annotations

import numpy as np

import bracket
import config
import score_models

# Pool-point awards (fixed by the spec — do not re-derive).
_GROUP_WIN, _GROUP_DRAW, _GROUP_LOSS = 3, 1, 0
_KO_ADVANCE, _KO_OUT = 3, 0

# Round-robin pairings within a 4-team group (indices into the group's 4 teams).
_GROUP_PAIRINGS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


# --------------------------------------------------------------------------- #
# Match function (THE shared scoring primitive)
# --------------------------------------------------------------------------- #
def expected_goals(elo_a: np.ndarray, elo_b: np.ndarray, stage: str) -> tuple[np.ndarray, np.ndarray]:
    """Expected goals for each side given their (host-adjusted) Elo ratings.

    Symmetric around the gap: the favourite's rate is scaled up by exp(+k*gap/400)
    and the underdog's down by exp(-k*gap/400), where k = config.GAP_TO_GOALS. A
    stage factor makes knockout football a touch lower-scoring. These constants are
    the calibration anchor (see sources.py).
    """
    stage_factor = config.STAGE_GOAL_FACTOR[stage]
    base = config.BASE_GOALS * stage_factor
    gap = (elo_a - elo_b) / 400.0
    lam_a = base * np.exp(config.GAP_TO_GOALS * gap)
    lam_b = base * np.exp(-config.GAP_TO_GOALS * gap)
    return lam_a, lam_b


def _host_adjusted(team: str, elo: float) -> float:
    """Elo with the host bonus folded in if the team is a 2026 host."""
    return elo + (config.HOST_BONUS if team in config.HOSTS else 0.0)


class Engine:
    """Holds the ratings + RNG and runs the Monte Carlo.

    Construct once with a ``{team: rating}`` mapping (from any source) and call
    :meth:`run` to get each team's pool-point distribution across ``n_sims``.
    """

    def __init__(
        self,
        ratings: dict[str, float],
        *,
        n_sims: int,
        seed: int | None,
        score_model: score_models.ScoreModel | None = None,
    ) -> None:
        missing = [t for t in config.ALL_TEAMS if t not in ratings]
        if missing:
            raise ValueError(f"Ratings missing for teams: {missing}")
        self.n_sims = n_sims
        self.rng = np.random.default_rng(seed)
        # The scoreline sampler. Defaults to the config-selected model; injectable
        # for testing or A/B comparison. It only reshapes the distribution around
        # the match-function mean — it never moves the mean (see score_models.py).
        self.score_model = (
            score_models.get_score_model(config.ACTIVE_SCORE_MODEL)
            if score_model is None
            else score_model
        )
        # Host-adjusted ratings used everywhere downstream.
        self.elo = {t: _host_adjusted(t, float(ratings[t])) for t in config.ALL_TEAMS}
        # Locked results, keyed by frozenset of the two team names.
        self._locked = {
            frozenset((a, b)): (ga, gb, a, b)
            for (a, b, ga, gb) in config.LOCKED_RESULTS
        }

    # ----------------------------- sampling -------------------------------- #
    def _sample_game(self, team_a: str, team_b: str, stage: str) -> tuple[np.ndarray, np.ndarray]:
        """Sample (goals_a, goals_b) arrays of shape (n_sims,) for one matchup.

        If the matchup is locked, every sim returns the locked scoreline.
        """
        locked = self._locked.get(frozenset((team_a, team_b)))
        if locked is not None:
            ga, gb, la, lb = locked
            # Orient the locked score to (team_a, team_b).
            if (la, lb) == (team_a, team_b):
                goals_a, goals_b = ga, gb
            else:
                goals_a, goals_b = gb, ga
            return (
                np.full(self.n_sims, goals_a, dtype=np.int64),
                np.full(self.n_sims, goals_b, dtype=np.int64),
            )
        # Broadcast the scalar lambdas to (n_sims,) so the score model — which is
        # shape-driven — produces one scoreline per simulated tournament.
        lam_a, lam_b = expected_goals(
            np.float64(self.elo[team_a]), np.float64(self.elo[team_b]), stage
        )
        lam_a = np.full(self.n_sims, lam_a, dtype=np.float64)
        lam_b = np.full(self.n_sims, lam_b, dtype=np.float64)
        return self.score_model.sample(lam_a, lam_b, self.rng)

    # ------------------------------ group ---------------------------------- #
    def _simulate_groups(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Run all 12 groups.

        Returns:
          slot_team: {f"{rank}{group}": (n_sims,) object array of team names}, with
            rank in {1, 2} for direct qualifiers and keys f"3best{0..7}" for the
            eight best third-placed teams.
          points: {team: group-stage pool-points array (n_sims,)}.
        """
        n = self.n_sims
        points: dict[str, np.ndarray] = {t: np.zeros(n, dtype=np.int64) for t in config.ALL_TEAMS}
        slot_team: dict[str, np.ndarray] = {}
        # Third-place bookkeeping for best-thirds selection (one entry per group).
        thirds_team: list[np.ndarray] = []
        thirds_pts: list[np.ndarray] = []
        thirds_gd: list[np.ndarray] = []
        thirds_gf: list[np.ndarray] = []

        for group, teams in config.GROUPS.items():
            gpts = np.zeros((4, n), dtype=np.int64)
            gf = np.zeros((4, n), dtype=np.int64)
            ga = np.zeros((4, n), dtype=np.int64)

            for i, j in _GROUP_PAIRINGS:
                goals_i, goals_j = self._sample_game(teams[i], teams[j], "group")
                gf[i] += goals_i; ga[i] += goals_j
                gf[j] += goals_j; ga[j] += goals_i
                win_i = goals_i > goals_j
                win_j = goals_j > goals_i
                draw = goals_i == goals_j
                gpts[i] += win_i * _GROUP_WIN + draw * _GROUP_DRAW
                gpts[j] += win_j * _GROUP_WIN + draw * _GROUP_DRAW

            gd = gf - ga
            for k, team in enumerate(teams):
                points[team] += gpts[k]

            # Rank the 4 teams per sim by (pts, gd, gf, random). lexsort's last key
            # is primary; negate for descending so index 0 is the group winner.
            rand = self.rng.random((4, n))
            order = np.lexsort((rand, -gf, -gd, -gpts), axis=0)  # (4, n), best first
            team_arr = np.array(teams, dtype=object)
            rows = np.arange(n)

            slot_team[f"1{group}"] = team_arr[order[0]]
            slot_team[f"2{group}"] = team_arr[order[1]]

            third_idx = order[2]
            thirds_team.append(team_arr[third_idx])
            thirds_pts.append(gpts[third_idx, rows])
            thirds_gd.append(gd[third_idx, rows])
            thirds_gf.append(gf[third_idx, rows])

        # ---- best thirds: top 8 of the 12 third-place teams, same keys ---- #
        t_team = np.stack(thirds_team)      # (12, n) object
        t_pts = np.stack(thirds_pts)
        t_gd = np.stack(thirds_gd)
        t_gf = np.stack(thirds_gf)
        t_rand = self.rng.random((12, n))
        thirds_order = np.lexsort((t_rand, -t_gf, -t_gd, -t_pts), axis=0)  # (12, n)
        rows = np.arange(n)
        for slot in range(8):
            idx = thirds_order[slot]
            slot_team[f"3best{slot}"] = t_team[idx, rows]

        return slot_team, points

    # ---------------------------- knockout --------------------------------- #
    def _elo_lookup(self, team_names: np.ndarray) -> np.ndarray:
        """Vectorised host-adjusted Elo lookup for an object array of team names."""
        flat = np.array([self.elo[t] for t in team_names.ravel()], dtype=np.float64)
        return flat.reshape(team_names.shape)

    def _knockout_round(
        self, side_a: np.ndarray, side_b: np.ndarray, points: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Play one knockout round for paired team-name arrays of shape (n_sims,).

        Awards _KO_ADVANCE pool points to the advancing team in each sim, and
        returns the array of advancing team names. Ties (equal sampled score) are
        resolved by an Elo-weighted coin flip standing in for ET/penalties.
        """
        n = self.n_sims
        elo_a = self._elo_lookup(side_a)
        elo_b = self._elo_lookup(side_b)
        lam_a, lam_b = expected_goals(elo_a, elo_b, "knockout")
        goals_a, goals_b = self.score_model.sample(lam_a, lam_b, self.rng)

        a_wins = goals_a > goals_b
        tie = goals_a == goals_b
        p_a = 1.0 / (1.0 + np.power(10.0, (elo_b - elo_a) / 400.0))  # logistic from gap
        coin_a = self.rng.random(n) < p_a
        a_advances = a_wins | (tie & coin_a)

        winners = np.where(a_advances, side_a, side_b)
        for team in np.unique(winners):
            points[team] += (winners == team) * _KO_ADVANCE
        return winners

    # ----------------------------- bracket --------------------------------- #
    def _seed_r32(self, slot_team: dict[str, np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
        """Build the 16 Round-of-32 pairings as (side_a, side_b) name-array tuples.

        If config.BRACKET_R32 is provided, use those slot labels verbatim (manual
        override). Otherwise use the official Annex C bracket: eight fixed
        winner-vs-runner-up matchups plus the eight dynamic third-place slots
        resolved per sim from the 495-scenario lookup table in bracket.py.
        """
        if config.BRACKET_R32 is not None:
            return [(slot_team[a], slot_team[b]) for a, b in config.BRACKET_R32]

        return bracket.r32_bracket(slot_team)

    # ------------------------------- run ----------------------------------- #
    def run(self) -> dict[str, np.ndarray]:
        """Run the full Monte Carlo; return {team: pool_points_array (n_sims,)}."""
        slot_team, points = self._simulate_groups()
        pairings = self._seed_r32(slot_team)

        winners = [self._knockout_round(a, b, points) for (a, b) in pairings]  # R32 -> 16 arrays
        while len(winners) > 1:  # R16 -> QF -> SF -> Final
            winners = [
                self._knockout_round(winners[k], winners[k + 1], points)
                for k in range(0, len(winners), 2)
            ]
        # The final win is already scored inside the last _knockout_round.
        return points


def run_tournament_sims(
    ratings: dict[str, float],
    *,
    n_sims: int = config.N_SIMS,
    seed: int | None = config.RANDOM_SEED,
    score_model: score_models.ScoreModel | None = None,
) -> dict[str, np.ndarray]:
    """Convenience wrapper: build an Engine and run it.

    ``score_model`` defaults to the one named by ``config.ACTIVE_SCORE_MODEL``;
    pass an instance to override (e.g. to A/B two models on the same seed).
    """
    return Engine(ratings, n_sims=n_sims, seed=seed, score_model=score_model).run()

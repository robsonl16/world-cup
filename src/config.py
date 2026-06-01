"""Central knob panel for the simulator.

Everything that a human would plausibly want to tweak between runs lives here:
simulation size, the match-function constants (the *calibration anchor* — see
``sources.py``), the host bonus, the confirmed 2026 groups, and the pool economics
(players, budgets, payouts, ownership, locked results).

Nothing here is baked into the engine; the engine takes these as inputs. Editing a
value and re-running is the intended workflow.
"""

from __future__ import annotations

from pathlib import Path

from canonical import canon

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
_REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = _REPO_ROOT / "data"
ELO_CSV = DATA_DIR / "elo.csv"
FORM_CSV = DATA_DIR / "form.csv"
OUTPUT_XLSX = _REPO_ROOT / "world_cup_pool.xlsx"

# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
N_SIMS = 40_000  # configurable; 20k gives stable percentiles in a few seconds
RANDOM_SEED = None  # set to None for a fresh draw each run

# --------------------------------------------------------------------------- #
# Source selection
# --------------------------------------------------------------------------- #
# Which rating source the engine consumes. v1 implements only "elo".
# "market_implied" and "market_value" are stubbed (see sources.py) and must, when
# built, output ratings on the SAME anchored Elo scale.
ACTIVE_SOURCE = "elo"

# --------------------------------------------------------------------------- #
# Score model selection  (how a pair of expected-goal rates becomes a scoreline)
# --------------------------------------------------------------------------- #
# The match function turns an Elo gap into per-side expected goals (lambdas); the
# score model turns those lambdas into an actual (goals_a, goals_b) draw. Plain
# Poisson gets the mean right but the *shape* of real football scores wrong — too
# few 0-0/1-1 draws and tails too thin for the occasional blow-out. The non-Poisson
# models correct that shape WITHOUT moving the mean, so the calibration anchor below
# is untouched whichever you pick. See score_models.py.
#
#   "poisson"               independent Poisson per side (v1 baseline / anchor)
#   "dixon_coles"           Poisson + low-score correction (lifts 0-0, 1-1)
#   "neg_binom"             overdispersed per side (fatter tails: more 0s and 5+s)
#   "dixon_coles_neg_binom" both corrections stacked
ACTIVE_SCORE_MODEL = "dixon_coles_neg_binom"

# Dixon-Coles low-score correlation. Negative => more 0-0 and 1-1 draws (and a
# touch more 1-0/0-1), reshaping only those four cells. Empirically ~ -0.1 to -0.15
# for men's international football; 0.0 disables the correction entirely.
DIXON_COLES_RHO = -0.13

# Negative Binomial dispersion (the Gamma shape r). Goals variance = lam + lam**2/r,
# so SMALLER r => heavier tails (more blow-outs and more goalless games); LARGE r
# collapses back to Poisson. ~8-12 is a mild, realistic overdispersion for football.
NB_DISPERSION_R = 10.0

# --------------------------------------------------------------------------- #
# Form adjustment  (FormAdjustedSource)
# --------------------------------------------------------------------------- #
# FormAdjustedSource starts from a base Elo source and nudges each team up or down
# by how much they over/under-perform their expected goals (xG) in their last
# ~10 fixtures (see data/form.csv, populated by scripts/fetch_form.py). The
# adjustment lands on the SAME anchored Elo scale, so the match function is unchanged.
#
#   off_ratio   = goals_for  / xg_for          (>1 = scoring above xG)
#   def_ratio   = xg_against / goals_against    (>1 = conceding below opponent xG)
#   signal      = 0.5*(off_ratio-1) + 0.5*(def_ratio-1)
#   credibility = n_games / (n_games + FORM_SHRINK_K)
#   delta       = clip(signal * credibility * FORM_SCALE, ±FORM_MAX_DELTA)
#
# FORM_SHRINK_K: Bayesian shrinkage constant. Larger => small samples count less.
FORM_SHRINK_K = 5
# FORM_SCALE: raw form signal -> Elo points, before the cap.
FORM_SCALE = 150.0
# FORM_MAX_DELTA: hard cap on the adjustment in either direction (Elo points),
# keeping form a secondary signal rather than overriding the base rating.
FORM_MAX_DELTA = 100.0

# --------------------------------------------------------------------------- #
# Host advantage
# --------------------------------------------------------------------------- #
# A fixed Elo bump added to a host nation's rating *in matches it plays*. 2026 is
# co-hosted by USA / Mexico / Canada.
HOSTS = {"USA", "Mexico", "Canada"}
HOST_BONUS = 25.0

# --------------------------------------------------------------------------- #
# Match-function constants  (THE CALIBRATION ANCHOR)
# --------------------------------------------------------------------------- #
# These turn an Elo gap into expected goals for each side. They are tuned ONCE,
# against the Elo source, and every future source must produce ratings consistent
# with this mapping. Do not retune per-source. See sources.py for the rationale.
#
#   expected_goals(side) = BASE_GOALS * exp( ± GAP_TO_GOALS * elo_gap / 400 )
#
# BASE_GOALS ~ average goals a side scores in an even men's international
# (~1.35). GAP_TO_GOALS scales how strongly an Elo edge converts to goals; 0.40
# means a 400-Elo favourite scores ~exp(0.40)=1.49x and concedes ~0.67x the base
# rate, i.e. roughly a 2.0 vs 0.9 expected scoreline — a sane spread.
BASE_GOALS = 1.35
GAP_TO_GOALS = 0.50
STAGE_GOAL_FACTOR = {  # knockout football is tighter/lower-scoring than groups
    "group": 1.00,
    "knockout": 0.92,
}

# --------------------------------------------------------------------------- #
# Confirmed 2026 groups (canonicalised on load)
# --------------------------------------------------------------------------- #
_RAW_GROUPS: dict[str, list[str]] = {
    "A": ["Mexico", "South Africa", "Korea Republic", "Czechia"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["USA", "Paraguay", "Australia", "Türkiye"],
    "E": ["Germany", "Curaçao", "Côte d'Ivoire", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cabo Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}
GROUPS: dict[str, list[str]] = {
    g: [canon(t) for t in teams] for g, teams in _RAW_GROUPS.items()
}

# Flat list of all 48 canonical team names, for convenience.
ALL_TEAMS: list[str] = [t for teams in GROUPS.values() for t in teams]

# --------------------------------------------------------------------------- #
# Pool economics  (PLACEHOLDERS — edit to match your actual pool)
# --------------------------------------------------------------------------- #
# Typical setup is 10 people with $1000 each, but nothing here is fixed; change
# freely. "Fair price" in the valuation output is computed so that prices across
# all 48 teams sum to the total pool money (N_PLAYERS * BUDGET_EACH).
N_PLAYERS = 10
BUDGET_EACH = 1000

# Prize split by finishing place, as fractions of the total pool. Must sum to 1.0.
PAYOUTS = {1: 0.60, 2: 0.30, 3: 0.10}

# Ownership: player -> {team: price_paid}. Empty until the auction happens; when
# populated, the engine can produce pool-odds and leverage outputs. Team names are
# canonicalised at load time in main.py.
OWNERSHIP: dict[str, dict[str, int]] = {}

# Your own entry, for the leverage view. Must be a key in OWNERSHIP once filled.
FOCAL_PLAYER: str | None = None

# --------------------------------------------------------------------------- #
# Completed results & bracket overrides
# --------------------------------------------------------------------------- #
# Locked results override sampling for those exact matchups, so the same engine
# serves both pre-tournament valuation and live, partially-played pool odds.
# Each entry: (team_a, team_b, goals_a, goals_b). Order-insensitive on lookup.
LOCKED_RESULTS: list[tuple[str, str, int, int]] = []

# Optional explicit Round-of-32 pairing list. If None, the 32 qualifiers are seeded
# by rating into a fixed bracket (the one documented pre-draw simplification).
# When provided: a list of 16 (slot_a, slot_b) tuples describing R32 matchups, where
# each slot is e.g. "1A" (winner of group A) / "2A" (runner-up) / "3CDF" (a best-third).
BRACKET_R32: list[tuple[str, str]] | None = None

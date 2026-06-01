# World Cup 2026 Auction-Pool Simulator

A Monte Carlo simulator for an **auction-style World Cup pool**. Each player has a
budget and bids on national teams; a player's score is the total tournament points
earned by the teams they own.

One engine serves two deliverables:

- **(A) Pre-auction valuation** — for every team: expected pool points, downside (p10)
  and ceiling (p90), variance, and a **fair price** (prices across all 48 teams sum to
  the total pool money).
- **(B) Live pool odds** — once ownership (and any completed results) are filled in,
  each player's chance of finishing 1st / top-3, expected payout, and a **leverage
  view** for your own entry.

## Scoring (fixed)

- **Group game:** win = 3, draw = 1, loss = 0.
- **Knockout game:** advancing team = 3, eliminated = 0. Extra-time / penalty wins
  count as a normal win (3) for whoever advances.

## Tournament format (2026)

48 teams · 12 groups of 4 · single round robin. Top 2 per group + the 8 best
third-placed teams advance to a Round of 32, then R32 → R16 → QF → SF → Final.
Group tiebreakers: points, goal difference, goals scored, then random. Best-thirds use
the same keys among the 12 third-place teams.

## Quick start

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python src/main.py
```

This prints the valuation table and writes `world_cup_pool.xlsx`. With 20,000 sims it
runs in a few seconds.

## Configuration

Everything tunable lives in [`src/config.py`](src/config.py): `N_SIMS`, `RANDOM_SEED`,
the host set + bonus, the match-function constants, the confirmed 2026 groups, and the
pool economics (`N_PLAYERS`, `BUDGET_EACH`, `PAYOUTS`, `OWNERSHIP`, `FOCAL_PLAYER`,
`LOCKED_RESULTS`, `BRACKET_R32`). Edit a value and re-run — nothing is baked into the
engine.

- **Before the auction:** leave `OWNERSHIP` empty → you get the valuation only.
- **After the auction:** fill in `OWNERSHIP` (`player -> {team: price}`) and set
  `FOCAL_PLAYER` to your name → you also get pool odds and the leverage view.
- **As games are played:** add `(team_a, team_b, goals_a, goals_b)` rows to
  `LOCKED_RESULTS`. The engine replays those exact scorelines and samples everything
  else, so live odds use the same code path as the pre-tournament valuation.

## Architecture

The design goal is that **the data source is swappable without touching the engine.**

```
sources.py  →  {team: rating}  →  engine.py  →  {team: points[n_sims]}  →  outputs.py
 (swappable)    (Elo scale)        (fixed)        (fixed)                    (fixed)
```

- **Common currency.** Every source returns `dict[team -> rating]` on one shared scale
  (the Elo scale).
- **One shared match function** (`engine.expected_goals`): given two ratings (+ host
  bonus + stage) it returns each side's expected goals, and the engine samples a Poisson
  scoreline. Goals are required because group tiebreakers need goal difference.
- **Host advantage:** a fixed Elo bump (~75, configurable) is added to USA / Mexico /
  Canada in their matches.
- **Knockout ties** (equal simulated score) are broken by an Elo-weighted coin flip,
  standing in for extra time / penalties.
- **Completed results:** `LOCKED_RESULTS` overrides sampling for those exact matchups.
- **Bracket:** supply an explicit Round-of-32 pairing list (`BRACKET_R32`), or leave it
  `None` to seed the 32 qualifiers by rating into a fixed bracket. Seeding-by-rating is
  the one deliberate pre-draw simplification (the real R32 mapping isn't known until the
  draw).

### The calibration anchor (read this before adding a source)

The match function's constants — `BASE_GOALS` and `GAP_TO_GOALS` in `config.py` — are
tuned **once**, against the Elo source. That tuning is **THE anchor** for the whole
system: it fixes what "an Elo gap of N" means in expected goals.

Because of that, **every source must output ratings on the same Elo scale.** A source
that emitted raw squad-value dollars, or raw win probabilities, would silently feed the
match function numbers it was never calibrated for. So a new source's real job is always
*"map my native signal onto the anchored Elo scale,"* not *"invent my own scale and
retune the match function."* Do not retune the match function per source.

### How to add a source

1. Write a class with a single method `ratings(self) -> dict[str, float]` returning
   `{canonical_team_name: elo_rating}`. Pipe every raw team name through
   `canonical.canon()` so spellings line up with `config.GROUPS`.
2. Make sure the ratings land on the **anchored Elo scale** (see above) — calibrate your
   mapping against `EloSource`, don't touch the match-function constants.
3. Register it in `sources._REGISTRY` under a short key.
4. Point `config.ACTIVE_SOURCE` at that key and re-run.

Two stubs already conform to the interface and document their intended Elo-scale
mapping, but are **not implemented in v1**:

- `MarketImpliedSource` — will solve team ratings from de-vigged group betting lines by
  least squares (uses `scipy`).
- `MarketValueSource` — will map log squad value onto the Elo scale.

## Name normalization

`src/canonical.py` is the single name-normalization mapping every loader pipes through
(e.g. *South Korea → Korea Republic*, *Turkey → Türkiye*, *Ivory Coast → Côte d'Ivoire*,
*Cape Verde → Cabo Verde*). If two sources spell a nation differently, add the alias
there rather than special-casing it downstream.

## Data

Slow-moving data lives in hand-made CSVs under [`data/`](data/):

- `data/elo.csv` — `team,rating` on the Elo scale. Refresh from
  [eloratings.net](https://www.eloratings.net/). Extra teams beyond the 48 in the groups
  are harmless; only teams in `config.GROUPS` are simulated.

## Layout

```
src/
  config.py     all tunable knobs (the only file you normally edit)
  canonical.py  team-name normalization
  sources.py    rating sources — EloSource + two stubs (the swappable seam)
  engine.py     match function, Poisson sampling, full-tournament Monte Carlo (fixed)
  outputs.py    valuation / pool-odds / leverage tables + Excel writer
  main.py       entry point: source → engine → outputs
data/
  elo.csv       team ratings on the Elo scale
requirements.txt
```

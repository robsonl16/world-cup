"""Entry point: source -> engine -> outputs.

Run from the repo root:

    python src/main.py

What it does:
  1. Loads ratings from the source selected by ``config.ACTIVE_SOURCE``.
  2. Runs ``config.N_SIMS`` Monte Carlo tournaments.
  3. Always prints + writes the valuation table (deliverable A).
  4. If ``config.OWNERSHIP`` is populated, also produces pool odds and (if a focal
     player is set) the leverage view (deliverable B).
  5. Writes everything to ``config.OUTPUT_XLSX``.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python src/main.py` from the repo root by putting src/ on the path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
import outputs
from canonical import canon
from engine import run_tournament_sims
from sources import get_source


def _canonicalise_ownership(
    ownership: dict[str, dict[str, int]],
) -> dict[str, dict[str, int]]:
    """Normalise team names in the ownership map through canon()."""
    return {
        player: {canon(team): price for team, price in teams.items()}
        for player, teams in ownership.items()
    }


def main() -> None:
    pool_money = config.N_PLAYERS * config.BUDGET_EACH
    print(f"Source: {config.ACTIVE_SOURCE} | sims: {config.N_SIMS:,} | "
          f"pool: {config.N_PLAYERS} x ${config.BUDGET_EACH} = ${pool_money:,}")

    ratings = get_source(config.ACTIVE_SOURCE).ratings()
    points = run_tournament_sims(ratings)

    # ---- (A) Valuation: always produced ---- #
    valuation = outputs.build_valuation(points)
    outputs.print_table("Valuation (top 20 by expected pool points)", valuation, head=20)
    fair_sum = valuation["fair_price"].sum()
    print(f"\n  fair_price column sums to ${fair_sum:,.2f} "
          f"(target = pool money ${pool_money:,})")

    # ---- (B) Pool odds + leverage: only with ownership ---- #
    pool_odds = None
    leverage = None
    ownership = _canonicalise_ownership(config.OWNERSHIP)
    if ownership:
        pool_odds = outputs.build_pool_odds(points, ownership)
        outputs.print_table("Pool odds (by expected payout)", pool_odds)

        if config.FOCAL_PLAYER:
            leverage = outputs.build_leverage(points, ownership, config.FOCAL_PLAYER)
            outputs.print_table(f"Leverage — {config.FOCAL_PLAYER}", leverage)
    else:
        print("\n(No ownership configured — skipping pool odds & leverage. "
              "Populate config.OWNERSHIP after the auction.)")

    outputs.write_workbook(config.OUTPUT_XLSX, valuation, pool_odds, leverage)
    print(f"\nWorkbook written to {config.OUTPUT_XLSX}")


if __name__ == "__main__":
    main()

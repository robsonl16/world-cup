"""Single source of truth for team-name spelling.

Every data loader (Elo CSV today; betting lines and squad values tomorrow) pipes
its raw team names through ``canon()`` so the engine only ever sees one spelling
per nation. If two sources disagree (e.g. "South Korea" vs "Korea Republic"),
add the variant here rather than special-casing it downstream.

The canonical spellings below are the ones used in config.GROUPS and data/elo.csv;
keep all three in agreement.
"""

from __future__ import annotations

# Map of {raw spelling seen in some data source -> canonical spelling}.
# Canonical spellings (the values, and any name not listed) are returned as-is.
_ALIASES: dict[str, str] = {
    # Koreas
    "South Korea": "Korea Republic",
    "Republic of Korea": "Korea Republic",
    "Korea, South": "Korea Republic",
    "S. Korea": "Korea Republic",
    "North Korea": "Korea DPR",
    # Diacritics / transliteration
    "Turkey": "Türkiye",
    "Turkiye": "Türkiye",
    "Ivory Coast": "Côte d'Ivoire",
    "Cote d'Ivoire": "Côte d'Ivoire",
    "Cape Verde": "Cabo Verde",
    "Curacao": "Curaçao",
    # Congos
    "Congo DR": "DR Congo",
    "Democratic Republic of the Congo": "DR Congo",
    "Congo": "Congo",  # Republic of the Congo — distinct from DR Congo
    # USA spellings
    "United States": "USA",
    "United States of America": "USA",
    "US": "USA",
    # Bosnia
    "Bosnia": "Bosnia and Herzegovina",
    "Bosnia & Herzegovina": "Bosnia and Herzegovina",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    # Czech
    "Czech Republic": "Czechia",
    # Misc common variants
    "UAE": "United Arab Emirates",
    "Republic of Ireland": "Ireland",
}


def canon(name: str) -> str:
    """Return the canonical spelling for a (possibly stripped) team name.

    Unknown names are returned trimmed but otherwise unchanged, so a brand-new
    team simply flows through; add an alias here only when two sources spell the
    same nation differently.
    """
    cleaned = name.strip()
    return _ALIASES.get(cleaned, cleaned)

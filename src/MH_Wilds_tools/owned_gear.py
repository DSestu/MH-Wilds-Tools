"""Owned talismans and jewels, exported from the save by tools/wilds_save_export.

If data/owned_gear.json exists, the solver only uses the talismans listed there, and
can optionally limit jewels to the owned counts. Otherwise it uses all the game data.
"""

import json
from pathlib import Path

import polars as pl

OWNED_GEAR_PATH = Path("data/owned_gear.json")
SLOT_COLUMNS = [f"{kind}_lvl{i}" for kind in ("armor", "weapon") for i in range(1, 4)]


def _slot_counts(slots: list[dict]) -> dict[str, int]:
    counts = dict.fromkeys(SLOT_COLUMNS, 0)
    for slot in slots:
        counts[f"{slot['type']}_lvl{slot['level']}"] += 1
    return counts


def _slot_label(slots: list[dict]) -> str:
    return " ".join(f"{s['type'][0].upper()}{s['level']}" for s in slots)


def load_charms(all_charms: pl.DataFrame, owned: dict) -> pl.DataFrame:
    """One row per (charm, talent), with the charm's slot counts repeated on each row.

    Random talismans share names ("Talisman inconnu"), so each distinct one gets a
    name built from its skills and slots. Identical talismans collapse into one row set.
    """
    rows = {}
    for talisman in owned["talismans"]:
        if talisman["random"]:
            skills = ", ".join(f"{s['name']} {s['level']}" for s in talisman["skills"])
            name = f"{talisman['name']} ({skills}) [{_slot_label(talisman['slots'])}]"
            talents = [(s["name"], s["level"]) for s in talisman["skills"]]
        else:
            name = talisman["name"]
            known = all_charms.filter(pl.col("name") == name)
            if known.is_empty():
                print(f"Owned talisman not in data/charms.parquet, ignored: {name}")
                continue
            talents = list(known.select("talent_name", "talent_lvl").iter_rows())
        slots = _slot_counts(talisman.get("slots", []))
        rows[name] = [
            {"name": name, "talent_name": t, "talent_lvl": lvl, **slots}
            for t, lvl in talents
        ]
    schema = {"name": pl.String, "talent_name": pl.String, "talent_lvl": pl.Int64}
    schema |= dict.fromkeys(SLOT_COLUMNS, pl.Int64)
    return pl.DataFrame(
        [row for charm_rows in rows.values() for row in charm_rows], schema=schema
    )


def load_jewel_stock(owned: dict) -> dict[str, int]:
    stock: dict[str, int] = {}
    for jewel in owned["jewels"]:
        stock[jewel["name"]] = stock.get(jewel["name"], 0) + jewel["count"]
    return stock


def load(all_charms: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, int] | None]:
    """Charms table (with slot columns) and jewel stock (None = no limit)."""
    if not OWNED_GEAR_PATH.exists():
        return all_charms.with_columns(pl.lit(0).alias(c) for c in SLOT_COLUMNS), None
    # shortcut: uses the first hunter that has gear, add a selector if several hunters are used
    owned = json.loads(OWNED_GEAR_PATH.read_text(encoding="utf-8"))["hunters"][0]
    return load_charms(all_charms, owned), load_jewel_stock(owned)

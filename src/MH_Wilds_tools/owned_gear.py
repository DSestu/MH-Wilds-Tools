"""Owned talismans and jewels, exported from the save by tools/wilds_save_export."""

import polars as pl

SLOT_COLUMNS = [f"{kind}_lvl{i}" for kind in ("armor", "weapon") for i in range(1, 4)]


def _slot_counts(slots: list[dict]) -> dict[str, int]:
    counts = dict.fromkeys(SLOT_COLUMNS, 0)
    for slot in slots:
        counts[f"{slot['type']}_lvl{slot['level']}"] += 1
    return counts


def _slot_label(slots: list[dict]) -> str:
    return " ".join(f"{s['type'][0].upper()}{s['level']}" for s in slots)


def load_charms(
    all_charms: pl.DataFrame, owned: dict
) -> tuple[pl.DataFrame, list[str]]:
    """Charms table, and the names of owned talismans missing from the game data.

    One row per (charm, talent), with the charm's slot counts repeated on each row.
    Random talismans share names ("Talisman inconnu"), so each distinct one gets a
    name built from its skills and slots. Identical talismans collapse into one row set.
    """
    rows = {}
    unknown = []
    for talisman in owned["talismans"]:
        if talisman["random"]:
            skills = ", ".join(f"{s['name']} {s['level']}" for s in talisman["skills"])
            name = f"{talisman['name']} ({skills}) [{_slot_label(talisman['slots'])}]"
            talents = [(s["name"], s["level"]) for s in talisman["skills"]]
        else:
            name = talisman["name"]
            known = all_charms.filter(pl.col("name") == name)
            if known.is_empty():
                unknown.append(name)
                continue
            talents = list(known.select("talent_name", "talent_lvl").iter_rows())
        slots = _slot_counts(talisman.get("slots", []))
        rows[name] = [
            {"name": name, "talent_name": t, "talent_lvl": lvl, **slots}
            for t, lvl in talents
        ]
    schema = {"name": pl.String, "talent_name": pl.String, "talent_lvl": pl.Int64}
    schema |= dict.fromkeys(SLOT_COLUMNS, pl.Int64)
    charms = pl.DataFrame(
        [row for charm_rows in rows.values() for row in charm_rows], schema=schema
    )
    return charms, list(dict.fromkeys(unknown))


def load_jewel_stock(owned: dict) -> dict[str, int]:
    stock: dict[str, int] = {}
    for jewel in owned["jewels"]:
        stock[jewel["name"]] = stock.get(jewel["name"], 0) + jewel["count"]
    return stock


def without_slots(all_charms: pl.DataFrame) -> pl.DataFrame:
    """The game's own charms, which bring no jewel slot."""
    return all_charms.with_columns(pl.lit(0).alias(c) for c in SLOT_COLUMNS)

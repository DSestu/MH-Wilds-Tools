"""Turn a solver result into what the interface shows: pieces, filled slots, skill totals."""

from collections import Counter

import polars as pl

from .owned_gear import SLOT_COLUMNS
from .solver import armor, jewels, talents

ARMOR_PIECES = ["Tête", "Torse", "Bras", "Taille", "Jambes"]
TALENTS = {t["name"]: t for t in talents.to_dicts()}
JEWELS = {j["name"]: j for j in jewels.to_dicts()}


def _slots(counts: dict[tuple[str, int], int]) -> list[dict]:
    return [
        {"kind": kind, "level": level, "jewel": None}
        for (kind, level), count in sorted(counts.items(), key=lambda c: -c[0][1])
        for _ in range(count)
    ]


def _weapon_piece(weapon: dict) -> dict:
    return {
        "slot": "Arme",
        "name": weapon["name"],
        "skills": [{"name": t["name"], "level": t["lvl"]} for t in weapon["talents"]],
        "slots": _slots({("weapon", i): weapon["jewels"][str(i)] for i in (1, 2, 3)}),
    }


def _armor_piece(piece: str, name: str) -> dict:
    rows = armor.filter(pl.col("piece") == piece, pl.col("name") == name).to_dicts()
    return {
        "slot": piece,
        "name": name,
        "skills": [
            {"name": r["talent_name"], "level": r["talent_level"]} for r in rows
        ],
        "slots": _slots({("armor", i): rows[0][f"jewel_{i}"] for i in (1, 2, 3)}),
    }


def _charm_piece(name: str, charms: pl.DataFrame) -> dict:
    rows = charms.filter(pl.col("name") == name).to_dicts()
    counts = {}
    for column in SLOT_COLUMNS:
        kind, level = column.split("_lvl")
        counts[kind, int(level)] = rows[0][column]
    return {
        "slot": "Talisman",
        # Random talismans get their skills and slots appended to their name
        "name": name.split(" (")[0],
        "skills": [{"name": r["talent_name"], "level": r["talent_lvl"]} for r in rows],
        "slots": _slots(counts),
    }


def _place_jewels(pieces: list[dict], jewel_counts: dict[str, int]) -> None:
    """Put each jewel in the smallest free slot that fits, biggest jewels first."""
    free = sorted(
        (slot for piece in pieces for slot in piece["slots"]), key=lambda s: s["level"]
    )
    names = Counter(jewel_counts).elements()
    for name in sorted(names, key=lambda n: -JEWELS[n]["jewel_lvl"]):
        jewel = JEWELS[name]
        skills = [
            {"name": t["name"], "level": t["lvl"]} for t in jewel["jewel_talent_list"]
        ]
        group = TALENTS[skills[0]["name"]]["group"]
        kind = "weapon" if group == "Weapon" else "armor"
        slot = next(
            s
            for s in free
            if s["jewel"] is None
            and s["kind"] == kind
            and s["level"] >= jewel["jewel_lvl"]
        )
        slot["jewel"] = {"name": name, "skills": skills}


def _totals(pieces: list[dict]) -> list[dict]:
    points = Counter()
    for piece in pieces:
        jewels_in = [s["jewel"] for s in piece["slots"] if s["jewel"]]
        for source in [piece, *jewels_in]:
            for skill in source["skills"]:
                points[skill["name"]] += skill["level"]
    return [
        {
            "name": name,
            "points": total,
            # Series and group skills only activate at some point counts
            "level": max(
                (x["lvl"] for x in TALENTS[name]["levels"] if x["lvl"] <= total),
                default=0,
            ),
        }
        for name, total in points.most_common()
    ]


def build_view(solution: dict, weapon: dict, charms: pl.DataFrame) -> dict:
    pieces = [_weapon_piece(weapon)]
    pieces += [_armor_piece(p, solution[p]) for p in ARMOR_PIECES if p in solution]
    if "charm" in solution:
        pieces.append(_charm_piece(solution["charm"], charms))
    _place_jewels(pieces, solution["jewels"])
    return {
        "optimal": solution["optimal"],
        "pieces": pieces,
        "totals": _totals(pieces),
    }

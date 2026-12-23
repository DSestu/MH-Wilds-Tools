"""Turn a solver result into what the interface shows: pieces, filled slots, skill totals."""

from collections import Counter

import polars as pl

from .owned_gear import SLOT_COLUMNS, load_charms
from .solver import all_charms, armor, jewels, talents

ARMOR_PIECES = ["Tête", "Torse", "Bras", "Taille", "Jambes"]
TALENTS = {t["name"]: t for t in talents.to_dicts()}
JEWELS = {j["name"]: j for j in jewels.to_dicts()}
ARMOR_NAMES = set(armor.select("piece", "name").iter_rows())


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


def _place_jewels(pieces: list[dict], jewel_counts: dict[str, int]) -> list[str]:
    """Put each jewel in the smallest free slot that fits, biggest jewels first.

    Returns the jewels left without a slot.
    """
    unplaced = []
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
            (
                s
                for s in free
                if s["jewel"] is None
                and s["kind"] == kind
                and s["level"] >= jewel["jewel_lvl"]
            ),
            None,
        )
        if slot is None:
            unplaced.append(name)
        else:
            slot["jewel"] = {"name": name, "skills": skills}
    return unplaced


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


def build_view(solution: dict, charms: pl.DataFrame) -> dict:
    pieces = [_weapon_piece(solution["weapon"])]
    pieces += [_armor_piece(p, solution[p]) for p in ARMOR_PIECES if p in solution]
    if "charm" in solution:
        pieces.append(_charm_piece(solution["charm"], charms))
    _place_jewels(pieces, solution["jewels"])
    return {
        "optimal": solution["optimal"],
        "pieces": pieces,
        "totals": _totals(pieces),
    }


def _saved_talisman(talisman: dict) -> dict | None:
    if not all(s["name"] in TALENTS for s in talisman["skills"]):
        return None
    charms, unknown = load_charms(all_charms, {"talismans": [talisman]})
    return (
        None
        if unknown or charms.is_empty()
        else _charm_piece(charms["name"][0], charms)
    )


def build_saved_set(saved: dict, weapon: dict | None) -> dict:
    """View of a set saved in the game, with its jewels in the piece that holds them.

    `unknown` names what the game data lacks, which the view leaves out.
    """
    pieces, unknown = [], []

    def add(piece: dict | None, source: dict) -> None:
        if piece is None:
            unknown.append(source["name"])
            return
        known = [name for name in source["jewels"] if name in JEWELS]
        unknown.extend(name for name in source["jewels"] if name not in JEWELS)
        unknown.extend(_place_jewels([piece], Counter(known)))
        pieces.append(piece)

    if saved["weapon"]:
        add(weapon and _weapon_piece(weapon), saved["weapon"])
    for item in saved["armor"]:
        # Only some rarities gain slots, the others have no separate transcended version
        names = [item["name"]]
        if item["transcended"]:
            names.insert(0, f"{item['name']} (Transcendé)")
        name = next((n for n in names if (item["piece"], n) in ARMOR_NAMES), None)
        add(name and _armor_piece(item["piece"], name), item)
    if saved["talisman"]:
        add(_saved_talisman(saved["talisman"]), saved["talisman"])
    return {
        "optimal": True,
        "pieces": pieces,
        "totals": _totals(pieces),
        "unknown": unknown,
        "ignored_talismans": [],
    }

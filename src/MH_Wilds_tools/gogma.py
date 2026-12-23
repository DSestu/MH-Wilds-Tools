"""Gogma Artian weapons: every possible one, or the owned ones from the save export.

Each has three level 3 slots, one series skill and one group skill, each counting as one
piece. data/gogma.json comes from the game (tools/reframework/make_gogma_json.py).
"""

import json
from pathlib import Path

_DATA = json.loads(Path("data/gogma.json").read_text(encoding="utf-8"))
WEAPONS = _DATA["weapons"]
SKILLS = _DATA["skills"]


def _weapon(weapon_class: str, name: str, skills: list[str]) -> dict:
    return {
        "class": weapon_class,
        "name": name,
        "jewels": {"0": 0, "1": 0, "2": 0, "3": 3},
        "talents": [{"name": skill, "lvl": 1} for skill in skills],
    }


def possible(weapon_class: str) -> list[dict]:
    name = WEAPONS[weapon_class]["name"]
    return [_weapon(weapon_class, name, skills) for skills in SKILLS.values()]


def owned(weapon_class: str, gear: list[dict]) -> tuple[list[dict], int]:
    """Owned weapons of this class, and how many could not be recognised."""
    found, unknown = [], 0
    for item in gear:
        if item["weapon_class"] != weapon_class:
            continue
        weapon = WEAPONS[weapon_class]
        focus = weapon["focus"].get(str(item["weapon_id"]))
        skills = SKILLS.get(str(item["skill_type"]))
        if focus and skills:
            name = f"{weapon['name']} (focus {focus})"
            found.append(_weapon(weapon_class, name, skills))
        else:
            unknown += 1
    return found, unknown

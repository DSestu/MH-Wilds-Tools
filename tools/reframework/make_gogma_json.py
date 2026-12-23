"""Build data/gogma.json from the game dump written by mhwt_transcend_dump.lua.

Usage: uv run python tools/reframework/make_gogma_json.py <mhwt_transcend_dump.json>
Skill names come from wilds.mhdb.io, which uses the game's own skill ids.
"""

import json
import re
import sys
from pathlib import Path

import httpx

FOCUS = {-10: "attaque", 15: "affinité", 0: "élément"}  # Told apart by base affinity
RARITY_8 = 11  # The game counts rarity backwards

dump = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["gogma"]
armor = httpx.get("https://wilds.mhdb.io/fr/armor", timeout=60).raise_for_status()
names = {
    s["skill"]["gameId"]: (s["skill"]["kind"], s["skill"]["name"])
    for piece in armor.json()
    for s in piece["skills"]
}

weapons = {}
for w in dump["weapons"]:
    if w["rare"] == RARITY_8 and w["critical"] in FOCUS:
        # LongSword -> LONG_SWORD, as in data/weapons.parquet
        weapon_class = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", w["class"]).upper()
        weapon = weapons.setdefault(weapon_class, {"name": w["name_fr"], "focus": {}})
        assert weapon["name"] == w["name_fr"] and w["slots"] == [3, 3, 3]
        # Saves count weapons from 0, the game table from 1
        weapon["focus"][str(w["id"] - 1)] = FOCUS[w["critical"]]

skills = {}
for pair in dump["pairs"]:
    kinds = dict(names[pair[key]] for key in ("series", "group"))
    skills[str(pair["type"])] = [kinds["set"], kinds["group"]]

Path("data/gogma.json").write_text(
    json.dumps({"weapons": weapons, "skills": skills}, ensure_ascii=False, indent=1)
    + "\n",
    encoding="utf-8",
)

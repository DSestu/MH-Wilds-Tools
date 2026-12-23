"""Build names.json: the French names the save reader needs, taken from the game's text files.

Usage: python make_names.py <assets/mhwilds dir>
The dir comes from the ree-save-editor release zip. Run it again after a game update.
artian_skills.json is ArtianSkillGroupData.user.3 from github.com/dzxrly/MHWS-in-json, reduced to
{ArtianSkillType: [series skill, group skill]}.
"""

import json
import sys
from pathlib import Path

FRENCH = 2
HERE = Path(__file__).parent
assets = Path(sys.argv[1])


def load(name: str) -> dict:
    return json.loads((assets / name).read_text(encoding="utf-8"))


enums = load("enumsmhwilds.json")
mappings = load("enums_mappings_mhwilds.json")
msgs = load("combined_msgs.json")["msgs"]
by_msg_name = {m["name"]: m["content"] for m in msgs.values()}


def members(kind: str) -> dict[str, str]:
    """Value to name. The enum files hold both directions."""
    return {k: v for k, v in enums[kind].items() if k.lstrip("-").isdigit()}


def clean(content: list[str] | None) -> str | None:
    text = content[FRENCH] if content and len(content) > FRENCH else None
    return text if text and "#Rejected#" not in text else None


def text(kind: str, name: str) -> str | None:
    guid = mappings[kind].get(name)
    return clean(msgs[guid]["content"]) if guid in msgs else None


def names(kind: str) -> dict[str, str]:
    found = {value: text(kind, name) for value, name in members(kind).items()}
    return {value: name for value, name in found.items() if name}


def jewels() -> dict[str, str]:
    # Jewels have no guid mapping: their text is named Accessory_ACC_<fixed id>, "m" for negatives
    found = {}
    for value, name in members("app.EquipDef.ACCESSORY_ID").items():
        fixed = enums["app.EquipDef.ACCESSORY_ID_Fixed"].get(name, "").replace("-", "m")
        found[value] = clean(by_msg_name.get(f"Accessory_ACC_{fixed}"))
    return {value: name for value, name in found.items() if name}


def weapons() -> dict[str, dict]:
    found = {}
    for value, weapon_class in members("app.WeaponDef.TYPE").items():
        pascal = "".join(part.title() for part in weapon_class.split("_"))
        kind = f"app.WeaponDef.{pascal}Id"
        if kind not in enums:
            continue
        ids = {
            index: int(enums[f"{kind}_Fixed"][name])
            for index, name in members(kind).items()
        }
        items = {index: [ids[index], name] for index, name in names(kind).items()}
        found[value] = {"class": weapon_class, "items": items}
    return found


def armor() -> dict[str, dict[str, str]]:
    kind = "app.ArmorDef.SpecificPiece"
    parts = members("app.ArmorDef.ARMOR_PARTS")
    found = {}
    for value, series in members("app.ArmorDef.SERIES").items():
        pieces = {part: text(kind, series + name) for part, name in parts.items()}
        pieces = {part: name for part, name in pieces.items() if name}
        if pieces:
            found[value] = pieces
    return found


artian = json.loads((HERE / "artian_skills.json").read_text())
tables = {
    "skills": names("app.HunterDef.Skill"),
    "talismans": names("app.ArmorDef.AmuletType"),
    "jewels": jewels(),
    "weapons": weapons(),
    "armor": armor(),
    "artian": {
        k: [text("app.HunterDef.Skill", s) for s in pair] for k, pair in artian.items()
    },
}
print({key: len(table) for key, table in tables.items()})
(HERE / "names.json").write_text(
    json.dumps(tables, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
    encoding="utf-8",
)

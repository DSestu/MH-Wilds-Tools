"""Web server: game data, solver and static interface."""

import asyncio
import json
from pathlib import Path
from typing import Annotated, Literal

import polars as pl
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from . import gogma
from .build_view import TALENTS, build_saved_set, build_view
from .owned_gear import load_charms, load_jewel_stock, without_slots
from .solver import NoBuildFound, all_charms, solve, weapons

OWNED_GEAR_PATH = Path("data/owned_gear.json")
MAX_BODY_BYTES = 1_000_000
WEAPONS = {(w["class"], w["name"]): w for w in weapons.to_dicts()}
WEAPONS_BY_ID = {(w["class"], w["id"]): w for w in WEAPONS.values()}

GAME_DATA = {
    "talents": [
        {k: t[k] for k in ("name", "group", "description", "levels")}
        for t in sorted(TALENTS.values(), key=lambda t: t["name"])
    ],
    "weapons": [
        {
            "class": w["class"],
            "name": w["name"],
            "raw": w["raw"],
            "affinity": w["affinity"],
            "slots": [i for i in (3, 2, 1) for _ in range(w["jewels"][str(i)])],
            "skills": [{"name": t["name"], "level": t["lvl"]} for t in w["talents"]],
        }
        for w in WEAPONS.values()
    ],
    "quests": pl.read_parquet("data/quests.parquet")
    .unique()
    .sort("item", "quantity", "name", descending=[False, True, False])
    .to_dicts(),
}

Name = Annotated[str, Field(min_length=1, max_length=100)]


class Skill(BaseModel):
    name: Name
    level: int = Field(ge=1, le=10)


class Slot(BaseModel):
    type: Literal["armor", "weapon"]
    level: int = Field(ge=1, le=3)


class Talisman(BaseModel):
    name: Name
    random: bool
    skills: list[Skill] = Field(default=[], max_length=5)
    slots: list[Slot] = Field(default=[], max_length=5)


class Jewel(BaseModel):
    name: Name
    count: int = Field(ge=0, le=9999)


class GogmaWeapon(BaseModel):
    weapon_class: Name
    weapon_id: int
    skill_type: int


class WantedTalent(BaseModel):
    name: Name
    # -1 = as high as possible
    target_level: int = Field(ge=-1, le=10)
    weight: int = Field(ge=1, le=3)


class WeaponChoice(BaseModel):
    weapon_class: Name
    name: Name
    # Rolled on this very weapon, on top of the skills all its copies have
    skills: list[Skill] = Field(default=[], max_length=5)


class SolveRequest(BaseModel):
    weapon: WeaponChoice
    talents: list[WantedTalent] = Field(min_length=1, max_length=30)
    # None = everything in the game
    talismans: list[Talisman] | None = Field(default=None, max_length=5000)
    jewels: list[Jewel] | None = Field(default=None, max_length=2000)
    # Gogma weapons to compare with the chosen weapon: owned ones, or every possible one
    gogma: Literal["all"] | Annotated[list[GogmaWeapon], Field(max_length=5000)] = []


JewelNames = Annotated[list[Name], Field(max_length=3)]


class SavedWeapon(WeaponChoice):
    id: int
    jewels: JewelNames


class SavedArmor(BaseModel):
    piece: Literal["Tête", "Torse", "Bras", "Taille", "Jambes"]
    name: Name
    transcended: bool
    jewels: JewelNames


class SavedTalisman(Talisman):
    jewels: JewelNames


class SavedSet(BaseModel):
    name: str = Field(max_length=100)
    weapon: SavedWeapon | None
    armor: list[SavedArmor] = Field(max_length=5)
    talisman: SavedTalisman | None


class SetsRequest(BaseModel):
    # The game holds 140 per hunter
    sets: list[SavedSet] = Field(max_length=200)


app = FastAPI(title="MH Wilds Tools", docs_url=None, redoc_url=None, openapi_url=None)
_one_solve_at_a_time = asyncio.Lock()


@app.get("/api/data")
def get_data() -> dict:
    return GAME_DATA


@app.get("/api/gear")
def get_local_gear() -> dict | None:
    """Gear exported on this computer. The file never ships with the public app."""
    if not OWNED_GEAR_PATH.exists():
        return None
    return json.loads(OWNED_GEAR_PATH.read_text(encoding="utf-8"))


async def _read_request[Body: BaseModel](request: Request, model: type[Body]) -> Body:
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY_BYTES:
            raise HTTPException(413, "Le fichier d’équipement dépasse 1 Mo.")
    try:
        return model.model_validate_json(body)
    except ValidationError as error:
        where = ".".join(str(part) for part in error.errors()[0]["loc"])
        raise HTTPException(
            422, f"Demande refusée : valeur incorrecte dans « {where or 'JSON'} »."
        ) from None


def _with_rolled_skills(weapon: dict, skills: list[Skill]) -> dict:
    rolled = [{"name": s.name, "lvl": s.level} for s in skills]
    return weapon | {"talents": weapon["talents"] + rolled}


@app.post("/api/sets")
async def post_sets(request: Request) -> list[dict]:
    """What each set saved in the game gives, and the weapon choice that matches it."""
    wanted = await _read_request(request, SetsRequest)
    return await run_in_threadpool(lambda: [_saved_set(s) for s in wanted.sets])


def _saved_set(saved: SavedSet) -> dict:
    weapon, choice = None, None
    if saved.weapon:
        weapon = WEAPONS_BY_ID.get((saved.weapon.weapon_class, saved.weapon.id))
    if weapon:
        skills = [s for s in saved.weapon.skills if s.name in TALENTS]
        choice = {
            "weapon_class": weapon["class"],
            "name": weapon["name"],
            "skills": [s.model_dump() for s in skills],
        }
        weapon = _with_rolled_skills(weapon, skills)
    build = build_saved_set(saved.model_dump(), weapon)
    return {"name": saved.name, "weapon": choice, "build": build}


@app.post("/api/solve")
async def post_solve(request: Request) -> dict:
    wanted = await _read_request(request, SolveRequest)
    weapon = WEAPONS.get((wanted.weapon.weapon_class, wanted.weapon.name))
    if weapon is None:
        raise HTTPException(422, f"Arme inconnue : {wanted.weapon.name}.")
    for talent in [*wanted.talents, *wanted.weapon.skills]:
        if talent.name not in TALENTS:
            raise HTTPException(422, f"Talent inconnu : {talent.name}.")
    weapon = _with_rolled_skills(weapon, wanted.weapon.skills)
    async with _one_solve_at_a_time:
        try:
            return await run_in_threadpool(_solve, wanted, weapon)
        except NoBuildFound:
            raise HTTPException(
                504,
                "Aucun équipement trouvé à temps. Retirez un talent, puis réessayez.",
            ) from None


def _solve(wanted: SolveRequest, weapon: dict) -> dict:
    charms, ignored = without_slots(all_charms), []
    if wanted.talismans is not None:
        usable = []
        for talisman in wanted.talismans:
            if all(s.name in TALENTS for s in talisman.skills):
                usable.append(talisman.model_dump())
            else:
                ignored.append(talisman.name)
        charms, unknown = load_charms(all_charms, {"talismans": usable})
        ignored += unknown
    stock = None
    if wanted.jewels is not None:
        stock = load_jewel_stock({"jewels": [j.model_dump() for j in wanted.jewels]})
    if wanted.gogma == "all":
        gogma_weapons = gogma.possible(weapon["class"])
    else:
        gogma_weapons, unknown_count = gogma.owned(
            weapon["class"], [g.model_dump() for g in wanted.gogma]
        )
        ignored += ["Arme Gogma"] * unknown_count
    solution = solve(
        [weapon, *gogma_weapons],
        [talent.model_dump() for talent in wanted.talents],
        charms=charms,
        jewel_stock=stock,
    )
    return build_view(solution, charms) | {"ignored_talismans": ignored}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))


def main() -> None:
    print("MH Wilds Tools : http://localhost:7860")
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")


if __name__ == "__main__":
    main()

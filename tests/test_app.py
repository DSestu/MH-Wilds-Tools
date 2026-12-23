import pytest
from fastapi.testclient import TestClient

from MH_Wilds_tools import app as server
from MH_Wilds_tools import gogma
from MH_Wilds_tools.build_view import JEWELS, TALENTS

GREAT_SWORD = {"weapon_class": "LONG_SWORD", "name": "Tranchesombre Urgeom"}
SIX = [
    ("Maître d'armes", -1, 3),
    ("Contre-attaque", -1, 3),
    ("Mise à mort", -1, 2),
    ("Performance optimale", -1, 1),
    ("Tyrannie du Gore Magala", 2, 2),
    ("Maîtrise des écailles", -1, 1),
]
TALISMANS = [
    {
        "name": "Talisman inconnu",
        "random": True,
        "skills": [
            {"name": "Performance optimale", "level": 2},
            {"name": "Mort-aux-rats", "level": 1},
        ],
        "slots": [{"type": "armor", "level": 3}],
    },
    {
        "name": "Talisman inconnu",
        "random": True,
        "skills": [{"name": "Contre-attaque", "level": 2}],
        "slots": [{"type": "weapon", "level": 1}, {"type": "armor", "level": 1}],
    },
]
OWNED_JEWELS = [
    {"name": "Joyau supplice [3]", "count": 1},
    {"name": "Joyau contre-attaque [2]", "count": 2},
    {"name": "Joyau maître [1]", "count": 3},
]


def body(talents=SIX, weapon=GREAT_SWORD, **gear):
    wanted = [{"name": n, "target_level": t, "weight": w} for n, t, w in talents]
    return {"weapon": weapon, "talents": wanted} | gear


@pytest.fixture
def client():
    return TestClient(server.app)


@pytest.fixture
def scores(monkeypatch):
    """Objective scores reached by the solver, in call order."""
    seen = []

    def spy(*args, **kwargs):
        solution = solve(*args, **kwargs)
        seen.append(solution["score"])
        return solution

    solve = server.solve
    monkeypatch.setattr(server, "solve", spy)
    return seen


def check_slots(build):
    for piece in build["pieces"]:
        for slot in piece["slots"]:
            if slot["jewel"]:
                assert JEWELS[slot["jewel"]["name"]]["jewel_lvl"] <= slot["level"]


# Best scores with the same gear, measured when transcended armor was added
@pytest.mark.parametrize(
    ("jewels", "expected"),
    [(None, 8_780_003_630_034), (OWNED_JEWELS, 6_750_003_020_030)],
)
def test_best_score(client, scores, jewels, expected):
    answer = client.post(
        "/api/solve", json=body(talismans=TALISMANS, jewels=jewels)
    ).json()
    assert answer["optimal"]
    assert scores == [expected]
    check_slots(answer)
    placed = [
        s["jewel"]["name"] for p in answer["pieces"] for s in p["slots"] if s["jewel"]
    ]
    for jewel in jewels or []:
        assert placed.count(jewel["name"]) <= jewel["count"]
    if jewels:
        assert set(placed) <= {j["name"] for j in jewels}


def test_gear_is_not_shared_between_requests(client):
    talents = [("Bastion", -1, 1)]
    mine = client.post("/api/solve", json=body(talents, talismans=TALISMANS)).json()
    everyone = client.post("/api/solve", json=body(talents)).json()
    assert mine["pieces"][-1]["name"] == "Talisman inconnu"
    assert everyone["pieces"][-1]["name"].startswith("Talisman de ")


def test_unknown_talismans_are_reported_and_no_talisman_is_fine(client):
    odd = {"name": "Futur", "random": False}
    odd_skill = {
        "name": "Étrange",
        "random": True,
        "skills": [{"name": "Inexistant", "level": 1}],
    }
    answer = client.post(
        "/api/solve", json=body([("Bastion", 1, 1)], talismans=[odd, odd_skill])
    ).json()
    assert sorted(answer["ignored_talismans"]) == ["Futur", "Étrange"]
    assert "Talisman" not in [p["slot"] for p in answer["pieces"]]


GOGMA_HORN = {
    "weapon_class": "WHISTLE",
    "skills": [
        {"name": "Écailles superposées", "level": 1},
        {"name": "Furie du Léviathan", "level": 1},
    ],
}


def test_rolled_weapon_skills_count_in_the_search(client):
    wanted = [("Furie du Léviathan", 2, 1)]
    weapon = GOGMA_HORN | {"name": "Choros onyx (élément)"}
    build = client.post("/api/solve", json=body(wanted, weapon)).json()
    total = next(t for t in build["totals"] if t["name"] == "Furie du Léviathan")
    from_armor = sum(
        s["level"]
        for p in build["pieces"][1:]
        for s in p["skills"]
        if s["name"] == "Furie du Léviathan"
    )
    assert total["level"] == 2
    assert total["points"] == from_armor + 1


SAVED_SET = {
    "name": "Horn blessure",
    "weapon": GOGMA_HORN
    | {"id": 88, "name": "Choros onyx", "jewels": ["Joyau berserk [1]"]},
    "armor": [
        {
            "piece": "Taille",
            "name": "Ceinture Suja α",
            "transcended": True,
            "jewels": [
                "Joyau flash [1]",
                "Joyau mycologue [2]",
                "Joyau adaptation [1]",
            ],
        }
    ],
    "talisman": {
        "name": "Talisman inconnu",
        "random": True,
        "skills": [{"name": "Contre-attaque", "level": 2}],
        "slots": [{"type": "weapon", "level": 1}],
        "jewels": ["Joyau berserk [1]"],
    },
}


def test_saved_set_keeps_each_jewel_in_its_piece(client):
    [saved] = client.post("/api/sets", json={"sets": [SAVED_SET]}).json()
    assert saved["weapon"] == GOGMA_HORN | {"name": "Choros onyx (élément)"}
    assert saved["build"]["unknown"] == []
    weapon, waist, talisman = saved["build"]["pieces"]
    assert waist["name"] == "Ceinture Suja α (Transcendé)"
    for piece, source in [
        (weapon, SAVED_SET["weapon"]),
        (waist, SAVED_SET["armor"][0]),
        (talisman, SAVED_SET["talisman"]),
    ]:
        placed = [s["jewel"]["name"] for s in piece["slots"] if s["jewel"]]
        assert sorted(placed) == sorted(source["jewels"])
    check_slots(saved["build"])
    # The weapon the set gives back is accepted as is by the search
    request = body([("Bastion", 1, 1)], saved["weapon"])
    assert client.post("/api/solve", json=request).status_code == 200


def test_saved_set_names_what_the_game_data_lacks(client):
    odd = {
        "name": "",
        "weapon": SAVED_SET["weapon"] | {"id": -1, "name": "Arme future"},
        "armor": [SAVED_SET["armor"][0] | {"name": "Casque futur"}],
        "talisman": SAVED_SET["talisman"] | {"jewels": ["Joyau futur [1]"]},
    }
    [saved] = client.post("/api/sets", json={"sets": [odd]}).json()
    assert saved["weapon"] is None
    assert saved["build"]["unknown"] == [
        "Arme future",
        "Casque futur",
        "Joyau futur [1]",
    ]
    assert client.post("/api/sets", json={"sets": "texte"}).status_code == 422


@pytest.mark.parametrize(
    "bad",
    [
        {
            "talismans": [
                {"name": "x", "random": True, "slots": [{"type": "armor", "level": 9}]}
            ]
        },
        {"talismans": "texte"},
        {"jewels": [{"name": "x", "count": -1}]},
        {"weapon": {"weapon_class": "BOW", "name": "Inconnue"}},
        {"gogma": "texte"},
        {"gogma": [{"weapon_class": "BOW"}]},
        {"weapon": GREAT_SWORD | {"skills": [{"name": "Inexistant", "level": 1}]}},
        {"talents": []},
        {"talents": [{"name": "Inexistant", "target_level": 1, "weight": 1}]},
    ],
)
def test_bad_requests_are_refused(client, bad):
    answer = client.post("/api/solve", json=body() | bad)
    assert answer.status_code == 422
    assert isinstance(answer.json()["detail"], str)


def test_oversized_and_malformed_bodies_are_refused(client):
    assert client.post("/api/solve", content=b"x" * 1_000_001).status_code == 413
    assert client.post("/api/solve", content=b"{").status_code == 422


def test_save_reader_is_served(client):
    answer = client.get("/save_reader/save_reader_bg.wasm")
    assert answer.headers["content-type"] == "application/wasm"
    # A Git LFS pointer would start with "version"
    assert answer.content.startswith(b"\0asm")


def test_local_gear_is_optional(client, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OWNED_GEAR_PATH", tmp_path / "gear.json")
    assert client.get("/api/gear").json() is None
    (tmp_path / "gear.json").write_text('{"hunters": []}')
    assert client.get("/api/gear").json() == {"hunters": []}


# Read from the game: a great sword rolled with Ténacité du Seregios and Âme du seigneur
MY_GOGMA = {"weapon_class": "LONG_SWORD", "weapon_id": 86, "skill_type": 271}


def weapon_of(answer):
    return answer["pieces"][0]


def test_gogma_weapons_improve_the_build_or_leave_it_alone(client, scores):
    talents = [("Ténacité du Seregios", 4, 3), ("Âme du seigneur", 3, 3), *SIX[:3]]
    none, mine, every = (
        client.post("/api/solve", json=body(talents, gogma=gogma)).json()
        for gogma in ([], [MY_GOGMA], "all")
    )
    assert weapon_of(none)["name"] == GREAT_SWORD["name"]
    assert weapon_of(mine)["name"] == "Ostrak oublié (focus attaque)"
    assert [s["name"] for s in weapon_of(mine)["skills"]] == [
        "Ténacité du Seregios",
        "Âme du seigneur",
    ]
    assert [s["level"] for s in weapon_of(mine)["slots"]] == [3, 3, 3]
    assert weapon_of(every)["name"] == "Ostrak oublié"
    assert scores[0] < scores[1] <= scores[2]
    check_slots(every)


def test_chosen_weapon_is_kept_when_a_gogma_brings_nothing(client):
    talents = [("Bastion", 1, 1)]
    answer = client.post("/api/solve", json=body(talents, gogma=[MY_GOGMA])).json()
    assert weapon_of(answer)["name"] == GREAT_SWORD["name"]


def test_only_known_gogma_weapons_of_the_chosen_class_are_used():
    bow = MY_GOGMA | {"weapon_class": "BOW"}
    future = MY_GOGMA | {"skill_type": 999}
    found, unknown = gogma.owned("LONG_SWORD", [MY_GOGMA, bow, future])
    assert len(found) == 1
    assert unknown == 1


def test_every_gogma_skill_is_known():
    assert all(name in TALENTS for pair in gogma.SKILLS.values() for name in pair)
    assert len({tuple(pair) for pair in gogma.SKILLS.values()}) == 21 * 14


def test_target_level_that_no_gear_reaches_still_gives_a_build(client):
    talents = [("Ténacité du Seregios", 4, 3), ("Âme du seigneur", 3, 3)]
    assert client.post("/api/solve", json=body(talents)).status_code == 200


def test_talismans_with_a_slot_level_the_weapon_lacks(client):
    weapon = next(w for w in server.weapons.to_dicts() if not any(w["jewels"].values()))
    talisman = {
        "name": "Talisman de prospérité",
        "random": True,
        "skills": [{"name": "Concentration", "level": 1}],
        "slots": [{"level": 1, "type": "weapon"}],
    }
    other = talisman | {"skills": [{"name": "Concentration", "level": 2}]}
    request = body([("Concentration", 1, 1)], talismans=[talisman, other]) | {
        "weapon": {"weapon_class": weapon["class"], "name": weapon["name"]}
    }
    assert client.post("/api/solve", json=request).status_code == 200

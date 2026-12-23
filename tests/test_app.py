import pytest
from fastapi.testclient import TestClient

from MH_Wilds_tools import app as server
from MH_Wilds_tools.build_view import JEWELS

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


# Scores measured on the Gradio version (commit c43f8c2), with the same gear
@pytest.mark.parametrize(
    ("jewels", "expected"),
    [(None, 8_780_000_720_035), (OWNED_JEWELS, 6_750_002_830_030)],
)
def test_same_score_as_before(client, scores, jewels, expected):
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


def test_weapon_name_shared_by_two_classes(client):
    for weapon_class in ("LONG_SWORD", "SHORT_SWORD"):
        weapon = {"weapon_class": weapon_class, "name": "Épée Esperanza"}
        answer = client.post("/api/solve", json=body([("Bastion", 1, 1)], weapon))
        assert answer.status_code == 200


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


def test_local_gear_is_optional(client, tmp_path, monkeypatch):
    monkeypatch.setattr(server, "OWNED_GEAR_PATH", tmp_path / "gear.json")
    assert client.get("/api/gear").json() is None
    (tmp_path / "gear.json").write_text('{"hunters": []}')
    assert client.get("/api/gear").json() == {"hunters": []}

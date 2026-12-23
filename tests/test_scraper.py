import polars as pl
import pytest

from MH_Wilds_tools.scraper import levels_from_description, transcended_slots


# Transcended pieces read from the game with tools/reframework/mhwt_transcend_dump.lua
@pytest.mark.parametrize(
    ("rarity", "base", "transcended"),
    [
        (5, [1, 0, 0], [2, 1, 1]),  # Gourmand's Earring α
        (5, [2, 1, 0], [3, 2, 1]),  # Guild Cross Suit α
        (5, [2, 0, 0], [3, 1, 1]),  # Guild Cross Coil α
        (6, [1, 1, 0], [2, 2, 0]),  # Azuz Apron α
        (6, [2, 1, 1], [3, 2, 1]),  # Suja Sash α, Blango Helm β
        (6, [2, 0, 0], [3, 1, 0]),  # G. Ebony Helm β
        (6, [2, 1, 0], [3, 2, 0]),  # G. Ebony Braces β, Xu Wu Helm β
        (6, [3, 0, 0], [3, 1, 0]),  # Mizutsune Braces β, Mizutsune Greaves β
        (6, [3, 2, 1], [3, 3, 1]),  # Mizutsune Coil β
        (7, [3, 1, 1], [3, 1, 1]),  # Duna Wildbraces β
        (7, [2, 2, 0], [2, 2, 0]),  # Dober Greaves α
    ],
)
def test_transcended_slots_match_the_game(rarity, base, transcended):
    assert transcended_slots(rarity, base) == transcended


def test_series_and_group_levels_are_read_from_the_description():
    talents = pl.read_parquet("data/talents.parquet")
    for talent in talents.filter(pl.col("group").is_in(["Series", "Group"])).to_dicts():
        assert levels_from_description(talent["description"]) == talent["levels"]


def test_every_armor_and_weapon_skill_is_known():
    talents = set(pl.read_parquet("data/talents.parquet")["name"])
    armor = pl.read_parquet("data/armor_pieces.parquet")
    assert set(armor["talent_name"]) <= talents
    weapons = pl.read_parquet("data/weapons.parquet")
    assert {t["name"] for row in weapons["talents"] for t in row} <= talents


def test_weapons_have_distinct_names_and_ids():
    weapons = pl.read_parquet("data/weapons.parquet")
    for key in ("name", "id"):
        assert not weapons.select("class", key).is_duplicated().any()

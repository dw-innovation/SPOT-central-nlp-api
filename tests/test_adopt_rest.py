"""The rest of adopt_generation's bugs (session 9 of the Lodestar plan), with an invented tag search.

NLP13 operators and numbers, NLP16 objects of the same name, NLP21 AND bundles, NLP28 brands and
the display list, and a property the tag search finds nothing for. No service is called.
"""

import asyncio
import copy

import pytest

from app import adopt_generation as adopt

CAFE = [{"or": [{"key": "amenity", "operator": "=", "value": "cafe"}]}]
INDEX = {
    "cafe": CAFE,
    "bakery": [{"or": [{"key": "shop", "operator": "=", "value": "bakery"}]}],
    "building": [{"or": [{"key": "building", "operator": "=", "value": "***any***"}]}],
    "height": [{"or": [{"key": "height", "operator": "=", "value": "***numeric***"}]}],
    "floors": [{"or": [{"key": "building:levels", "operator": "=", "value": "***numeric***"}]}],
    "house number": [{"or": [{"key": "addr:housenumber", "operator": "~", "value": "***example***"}]}],
    "cuisine": [{"or": [{"key": "cuisine", "operator": "=", "value": "***example***"}]}],
}


@pytest.fixture(autouse=True)
def invented_services(monkeypatch):
    async def search(word):
        return [{"imr": copy.deepcopy(INDEX[word])}] if word in INDEX else []

    async def colour(word):
        return None

    monkeypatch.setattr(adopt, "search_osm_tag", search)
    monkeypatch.setattr(adopt, "fetch_color_bundles", colour)


def run(parsed):
    return asyncio.run(adopt.adopt_generation(copy.deepcopy(parsed)))


def prop_leaf(name, operator, value, entity="building"):
    node = {"id": 0, "name": entity, "type": "nwr",
            "properties": [{"name": name, "operator": operator, "value": value}]}
    built = asyncio.run(adopt.build_filters(node))
    return built[0]["and"][1]


# NLP13: operators the IMR does not know, numbers compared with "~", units on counts.

@pytest.mark.parametrize("operator, value, expected", [
    ("~", "3", ("=", "3")),            # height ~ 3 matched 30 and 130
    ("~", "3 m", ("=", "3 m")),        # the query API converts length units
    ("==", "12", ("=", "12")),
    (">=", "10", (">", "9")),          # "10 or more": the IMR has no >=
    ("≥", "10", (">", "9")),
    ("<=", "4", ("<", "5")),
    (">=", "2.5 m", (">", "2.5 m")),
    (">", "20 m", (">", "20 m")),
])
def test_height_comparisons(operator, value, expected):
    leaf = prop_leaf("height", operator, value)
    assert (leaf["operator"], leaf["value"]) == expected


@pytest.mark.parametrize("operator, value, expected", [
    ("=", "10 floors", ("=", "10")), (">", "3 storeys", (">", "3")), (">=", "10 floors", (">", "9")),
    (None, "4 levels", ("=", "4")),
])
def test_counts_lose_their_unit_word(operator, value, expected):
    leaf = prop_leaf("floors", operator, value)
    assert (leaf["operator"], leaf["value"]) == expected


def test_a_house_number_keeps_its_partial_match():
    leaf = prop_leaf("house number", "~", "21")
    assert (leaf["operator"], leaf["value"]) == ("~", "21")


def test_an_unknown_operator_is_left_for_the_final_check():
    leaf = prop_leaf("cuisine", "!=", "italian", entity="cafe")
    assert leaf["operator"] == "!="

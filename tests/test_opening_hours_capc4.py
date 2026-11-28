"""CAP-c4: a property "opening hours" with the value "open now" or "open sunday 14:30" reaches the filter as that
value (the query API reads it), a plain "opening hours" stays "has opening hours". No service is called."""

import asyncio
import copy

import pytest

from app import adopt_generation as adopt

INDEX = {"pharmacy": [{"or": [{"key": "amenity", "operator": "=", "value": "pharmacy"}]}],
         "opening hours": [{"or": [{"key": "opening_hours", "operator": "=", "value": "***any***"}]}]}


@pytest.fixture(autouse=True)
def invented_services(monkeypatch):
    async def search(word):
        return [{"imr": copy.deepcopy(INDEX[word])}] if word in INDEX else []

    monkeypatch.setattr(adopt, "search_osm_tag", search)


def built(properties):
    node = {"id": 0, "name": "pharmacy", "type": "nwr", "properties": properties}
    return asyncio.run(adopt.build_filters(node))[0]["and"][1]


@pytest.mark.parametrize("value", ["open now", "open sunday 14:30", "open 22:00"])
def test_a_need_is_the_value_of_the_opening_hours_test(value):
    assert built([{"name": "opening hours", "operator": "=", "value": value}]) == \
        {"key": "opening_hours", "operator": "=", "value": value}


def test_without_a_value_it_is_the_tag_is_present():
    assert built([{"name": "opening hours"}]) == {"or": [{"key": "opening_hours", "operator": "=", "value": "***any***"}]}


def test_the_prompt_teaches_the_need_and_no_longer_refuses_open_right_now():
    from pathlib import Path
    prompt = (Path(adopt.__file__).resolve().parent.parent / "data" / "prompt.txt").read_text()
    assert '"opening hours" with operator "="' in prompt
    assert "open right now" not in prompt

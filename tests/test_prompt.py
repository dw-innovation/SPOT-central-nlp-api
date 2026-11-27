"""The system prompt (data/prompt.txt) against its own rules (session 9 of the Lodestar plan).

The examples teach the model more than the rules do, so every example is read with the NLP's own
parser and checked against the sentence it answers. No service is called.
"""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from yaml_parser import parse_model_output  # noqa: E402

PROMPT = (ROOT / "data" / "prompt.txt").read_text(encoding="utf-8")
EXAMPLE = re.compile(r"EXAMPLE (\d+):\s*\n\s*SENTENCE: (.+?)\n\s*OUTPUT:\n(.*?)(?=\n\s*EXAMPLE \d+:|\n\s*Now extract)",
                     re.DOTALL)


def examples():
    found = [(int(n), sentence.strip(), parse_model_output(output)) for n, sentence, output in EXAMPLE.findall(PROMPT)]
    assert len(found) >= 11
    return found


def test_every_example_reads():
    for number, sentence, output in examples():
        assert output["area"]["type"] in ("area", "bbox"), number
        assert isinstance(output.get("entities"), list), number


# NLP29: the sentence is sent in the user message; the prompt had an unfilled placeholder and
# rules that contradict each other.

def test_no_unfilled_placeholder():
    assert "<INPUT_SENTENCE>" not in PROMPT
    assert "SENTENCE above" not in PROMPT
    assert "user message" in PROMPT


def test_outdoor_seating_is_a_property_not_a_name():
    # The names list said "outdoor seating" (NOT "seating area") is a name, the property list
    # that it is a boolean property.
    assert '"outdoor seating" (NOT' not in PROMPT
    assert '"outdoor seating", "wi-fi zone"' in PROMPT


def test_material_rule_matches_its_example():
    # "cement transit shelter" → building material, but the rule said "not building material
    # unless it's a building".
    assert "cement transit shelter\" → name: \"transit shelter\", property: building material" in PROMPT
    assert "unless it's a building" not in PROMPT


# NLP18: the "standard keys" the prompt lists are descriptors the tag index knows. 31 of the 67
# were not, so a property under such a key matched whatever the tag search found nearest.

REMOVED_KEYS = {"width", "capacity", "seats", "drive-through", "takeaway", "delivery", "covered", "lit",
                "heated", "air conditioning", "wheelchair accessible", "tactile paving", "organic",
                "gluten-free", "speed limit", "one-way", "paved", "unpaved", "lockable", "surveillance",
                "gated", "in a cutting", "through a cutting", "fee", "free", "24 hours", "seasonal",
                "smoking", "non-smoking", "dog-friendly", "family-friendly"}


def standard_keys():
    block = PROMPT[PROMPT.index("      Identity:"):PROMPT.index("If none of the standard keys")]
    return re.findall(r'"([^"]+)"', block)


def test_no_key_the_tag_index_lacks():
    keys = standard_keys()
    assert len(keys) >= 30
    assert not REMOVED_KEYS & set(keys)


def tag_index_descriptors():
    """Descriptors of the tag index file named by TAG_INDEX_FILE (JSONL with `key` and
    `descriptors`, as the tag search indexes it), else None."""
    import json
    import os
    path = os.environ.get("TAG_INDEX_FILE")
    if not path or not Path(path).exists():
        return None
    names = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            names.add(str(row.get("key", "")).strip().lower())
            names.update(str(d).strip().lower() for d in row.get("descriptors") or [])
    return names


def test_every_key_is_in_the_tag_index():
    names = tag_index_descriptors()
    if names is None:
        pytest.skip("TAG_INDEX_FILE not set")
    assert [key for key in standard_keys() if key.lower() not in names] == []


# NLP13: numbers compare with "=" (the prompt said "~" for exact heights), and the four operators.

def test_numbers_use_equals_and_the_four_operators():
    assert 'use "~" for exact values' not in PROMPT
    assert 'use "=" for exact values (never "~")' in PROMPT
    assert "10 floors or more\" → > 9" in PROMPT
    numeric = re.compile(r"^\d+(\.\d+)?(\s*[a-z]+)?$")
    for number, sentence, output in examples():
        for entity in output["entities"]:
            for prop in entity.get("properties") or []:
                if prop["name"] in ("house number", "building number"):
                    continue
                if numeric.match(str(prop.get("value", ""))):
                    assert prop.get("operator") in ("=", ">", "<"), (number, prop)


# NLP17: rules for vague counts, "or", negation, other languages and what cannot be searched.

def test_vague_counts_have_a_number():
    assert '"a few" / "several" = 3' in PROMPT
    assert '"a couple of" / "a pair of" = 2' in PROMPT


def test_rules_for_or_negation_and_other_scripts():
    assert 'Alternatives with "or"' in PROMPT
    assert "NEVER turn it into a positive filter" in PROMPT
    assert "not more than 100 m" in PROMPT  # a limit is not a negation
    assert "Never translate or transliterate a name" in PROMPT


def test_a_request_map_data_cannot_answer_has_no_entities():
    assert "WHAT CANNOT BE SEARCHED" in PROMPT
    refusals = [(n, s, o) for n, s, o in examples() if o["entities"] == []]
    assert refusals, "an example of a request that cannot be searched"
    for number, sentence, output in refusals:
        assert "minute walk" in sentence and not output.get("relations")

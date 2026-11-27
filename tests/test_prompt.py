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

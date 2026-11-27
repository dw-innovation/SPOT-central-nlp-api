"""Reading the model's answer (NLP7, NLP12).

The model answers with the YAML the prompt shows (`data/prompt.txt`); a JSON object is read as
well. The answer is read once, with one repair, and never guessed at:

- Code fences, a leading ``yaml``/``json`` word, ``</s>``, control characters and text before the first
  key are removed.
- Every YAML scalar is read as text: the YAML 1.1 type guessing of `yaml.safe_load` turned
  ``on`` into True, ``NO`` into False, ``010`` into 8 and ``24:7`` into 1447. Only the fields
  that are numbers in the IMR become numbers: ``id``, ``source``, ``target`` and ``minPoints``
  when they are whole numbers. ``null`` and an empty value are None. Quoted values stay as
  written, and an unquoted ``~`` is the operator "~" (it used to become None).
- Values of ``name``, ``value``, ``spatial_term``, ``operator`` and ``type`` that hold ``: `` or
  `` #``, or start with a YAML sign (``&``, ``*``, ``@``, ``%``, ``!``, ``|``, ``>``, a
  backtick or a lone quote), are quoted before reading: plain, "Bar # 1" was read as "Bar",
  "&Co" as nothing, "Café: Bar" not at all, and ``operator: >`` as a folded text block. When
  the quoted text does not read, the text as written is tried. The old repair called itself
  about 970 times on a check that was always true and could cut values at ``:`` or ``#``.

A text that still does not read raises ModelOutputError (a ValueError) with the reason.
"""

import json
import re

import yaml

INT_FIELDS = {"id", "source", "target", "minPoints", "minpoints"}
QUOTED_FIELDS = ("name", "value", "spatial_term", "operator", "type")
NULL_WORDS = {"", "null", "Null", "NULL"}
_INT = re.compile(r"^[+-]?\d+$")
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*$")
_FIELD_LINE = re.compile(r"^(\s*(?:-\s+)?)(" + "|".join(QUOTED_FIELDS) + r")(\s*:\s+)(.+?)\s*$")
_FIRST_KEY = re.compile(r"^\s*(area|entities|relations|filter)\s*:", re.MULTILINE)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")  # YAML refuses them; seen: a trailing NUL
_YAML_SIGNS = ("&", "*", "@", "%", "!", "|", ">", "`", "'", '"', "{", "[")


class ModelOutputError(ValueError):
    """The model's answer could not be read as YAML or JSON."""


def strip_wrapping(text: str) -> str:
    """The answer without code fences, end tokens and text before the YAML or JSON."""
    text = _CONTROL.sub("", text.replace("</s>", ""))
    lines = [line for line in text.splitlines() if not _FENCE.match(line)]
    text = "\n".join(lines).strip()
    if text.lower().startswith(("yaml\n", "json\n")):
        text = text[5:]
    if text.lstrip().startswith("{"):
        return text.strip()
    match = _FIRST_KEY.search(text)
    if match and match.start() > 0:
        text = text[match.start():]
    return text.strip("\n")


def _typed(value, key=None):
    """YAML read as text, with the IMR's whole numbers and nulls restored."""
    if isinstance(value, dict):
        return {k: _typed(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_typed(v) for v in value]
    if isinstance(value, str):
        if value in NULL_WORDS and key != "operator":
            return None
        if key in INT_FIELDS and _INT.match(value.strip()):
            return int(value)
    return value


class _TextLoader(yaml.SafeLoader):
    """A safe loader that reads every plain scalar as text (no YAML 1.1 type guessing)."""


_TextLoader.yaml_implicit_resolvers = {}


def _quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def quote_risky_values(text: str) -> str:
    """Quote the values of name/value/spatial_term/operator/type lines YAML cannot read plain."""
    fixed = []
    for line in text.splitlines():
        match = _FIELD_LINE.match(line)
        if match:
            head, key, colon, value = match.groups()
            already = len(value) >= 2 and value[0] == value[-1] and value[0] in "'\""
            if not already and (": " in value or " #" in value or value.startswith(_YAML_SIGNS)
                                or value.endswith(":")):
                line = f"{head}{key}{colon}{_quote(value)}"
        fixed.append(line)
    return "\n".join(fixed)


def _load_yaml(text: str):
    return _typed(yaml.load(text, Loader=_TextLoader))


def parse_model_output(text):
    """The model's answer as a dict (YAML or a JSON object); ModelOutputError when it does not read."""
    if text is None or not str(text).strip():
        raise ModelOutputError("the model gave an empty answer")
    text = strip_wrapping(str(text))
    if text.startswith("{"):
        try:
            result = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ModelOutputError(f"the model's JSON does not read: {exc}") from exc
    else:
        try:
            result = _load_yaml(quote_risky_values(text))
        except yaml.YAMLError as first:
            try:
                result = _load_yaml(text)
            except yaml.YAMLError:
                raise ModelOutputError(f"the model's YAML does not read: {first}") from first
    if not isinstance(result, dict):
        raise ModelOutputError(f"the model's answer is not a mapping but {type(result).__name__}")
    return result


def validate_and_fix_yaml(yaml_text):
    """The name the inference modules use; see parse_model_output."""
    return parse_model_output(yaml_text)

"""Session 27a, point 6 of the M7 review: the debug log stays under its disk limit (it could reach
1.25 times the limit) and LOG_ROTATION no longer turns the size rule off. Invented data."""

import importlib
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"


def load(monkeypatch, tmp_path, **env):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("invented prompt")
    values = {"PROMPT_FILE": str(prompt), "LLMHUB_MODEL": "m", "LLMHUB_ENDPOINT": "http://127.0.0.1:9/v1",
              "LLMHUB_KEY": "k", "LOG_FILE": str(tmp_path / "debug.log"), "LOG_ROTATION": "", "LOG_RETENTION": "",
              **env}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    monkeypatch.syspath_prepend(str(APP))
    sys.modules.pop("llmhub_inference", None)
    return importlib.import_module("llmhub_inference")


def close(module=None):
    from loguru import logger
    logger.remove()
    sys.modules.pop("llmhub_inference", None)


def write_until_rotated(logger, tmp_path, limit, lines=400):
    worst = 0
    for i in range(lines):
        logger.info(f"line {i:04d} " + "x" * 90)
        total = sum(p.stat().st_size for p in tmp_path.glob("debug*.log*"))
        worst = max(worst, total)
    return worst


def test_the_files_together_never_pass_the_limit(monkeypatch, tmp_path):
    module = load(monkeypatch, tmp_path, LOG_DISK_LIMIT="8000")
    try:
        from loguru import logger
        worst = write_until_rotated(logger, tmp_path, 8000)
        assert len(list(tmp_path.glob("debug*.log*"))) > 1       # it did rotate and delete
        assert worst <= 8000, worst                                # was up to 1.25 times
    finally:
        close(module)


def test_log_rotation_set_keeps_the_size_rule(monkeypatch, tmp_path):
    module = load(monkeypatch, tmp_path, LOG_DISK_LIMIT="8000", LOG_ROTATION="1 day")
    try:
        from loguru import logger
        worst = write_until_rotated(logger, tmp_path, 8000)
        assert len(list(tmp_path.glob("debug*.log*"))) > 1       # a day-long file would be one file of 40 kB
        assert worst <= 8000, worst
    finally:
        close(module)


@pytest.mark.parametrize("text,expected", [("", (None, None)), ("500 MB", (500_000_000, None)), ("2 kb", (2000, None)),
                                           ("1 day", (None, 86400)), ("12 hours", (None, 43200)), ("1 week", (None, 604800))])
def test_log_rotation_is_a_size_or_an_age(monkeypatch, tmp_path, text, expected):
    module = load(monkeypatch, tmp_path, LOG_FILE="")
    try:
        assert module.parse_rotation(text) == expected
    finally:
        close(module)


@pytest.mark.parametrize("text", ["junk", "0 MB", "0 days", "00:00", "-1 day", "5 parsecs"])
def test_a_junk_log_rotation_stops_the_start(monkeypatch, tmp_path, text):
    with pytest.raises(ValueError, match="LOG_ROTATION"):
        load(monkeypatch, tmp_path, LOG_ROTATION=text)
    close()
    with pytest.raises(ValueError, match="LOG_ROTATION"):
        load(monkeypatch, tmp_path, LOG_ROTATION=text, LOG_FILE="")
    close()

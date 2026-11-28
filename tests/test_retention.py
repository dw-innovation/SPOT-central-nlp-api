"""NLP24: the debug log is cut daily and kept 14 days; request records can expire (a setting)."""

import importlib
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"


def test_the_debug_log_has_a_size_limit_and_no_default_age():
    # session 23 (decision I): no expiry by default, a disk limit instead (tests/test_disk_limit_23.py)
    text = (APP / "llmhub_inference.py").read_text()
    assert "log_retention(" in text and 'or "14 days"' not in text and 'rotation="500 MB"' not in text


class FakeCollection:
    def __init__(self, fail=False):
        self.indexes, self.fail = [], fail

    def create_index(self, key, **options):
        if self.fail:
            raise RuntimeError("mongo down")
        self.indexes.append((key, options))


def load_main(monkeypatch, tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("invented prompt")
    for name, value in {"PROMPT_FILE": str(prompt), "LLMHUB_MODEL": "m", "LLMHUB_ENDPOINT": "http://127.0.0.1:9/v1",
                        "LLMHUB_KEY": "k", "MONGO_URI": "mongodb://127.0.0.1:9/?serverSelectionTimeoutMS=100",
                        "MONGO_DB_NAME": "invented", "MONGO_COLLECTION_NAME": "invented", "LOG_FILE": ""}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.syspath_prepend(str(APP))
    for name in ("main", "llmhub_inference", "imr_check"):
        sys.modules.pop(name, None)
    return importlib.import_module("main")


def test_records_expire_only_when_set(monkeypatch, tmp_path):
    main = load_main(monkeypatch, tmp_path)
    collection = FakeCollection()
    assert main.ensure_record_ttl(collection, "") is False and collection.indexes == []
    assert main.ensure_record_ttl(collection, "30") is True
    assert collection.indexes == [("createdAt", {"expireAfterSeconds": 30 * 86400, "name": "createdAt_ttl"})]
    assert main.ensure_record_ttl(FakeCollection(fail=True), "30") is False  # never raises
    for name in ("main", "llmhub_inference", "imr_check"):
        sys.modules.pop(name, None)


def test_empty_log_settings_keep_the_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("LOG_ROTATION", "")
    monkeypatch.setenv("LOG_RETENTION", "")
    monkeypatch.setenv("LOG_FILE", str(tmp_path / "debug.log"))
    monkeypatch.syspath_prepend(str(APP))
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("invented prompt")
    monkeypatch.setenv("PROMPT_FILE", str(prompt))
    for name, value in {"LLMHUB_MODEL": "m", "LLMHUB_ENDPOINT": "http://127.0.0.1:9/v1", "LLMHUB_KEY": "k"}.items():
        monkeypatch.setenv(name, value)
    sys.modules.pop("llmhub_inference", None)
    module = importlib.import_module("llmhub_inference")  # loguru raised on '' at import
    assert (module.LOG_ROTATION, module.LOG_RETENTION) == ("", "")  # empty: the defaults (a size limit, no age)
    from loguru import logger
    logger.remove()
    sys.modules.pop("llmhub_inference", None)


def test_records_never_expire_at_once(monkeypatch, tmp_path):
    main = load_main(monkeypatch, tmp_path)
    for days in ("0", "-3"):
        collection = FakeCollection()
        assert main.ensure_record_ttl(collection, days) is False and collection.indexes == []
    for name in ("main", "llmhub_inference", "imr_check"):
        sys.modules.pop(name, None)

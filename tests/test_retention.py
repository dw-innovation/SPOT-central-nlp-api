"""NLP24: the debug log is cut daily and kept 14 days; request records can expire (a setting)."""

import importlib
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app"


def test_the_debug_log_has_a_retention():
    text = (APP / "llmhub_inference.py").read_text()
    assert 'os.getenv("LOG_RETENTION", "14 days")' in text and 'rotation="500 MB"' not in text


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

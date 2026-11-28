"""Session 27a, points 1 and 2 of the M7 review: the prune's sort has an index whatever the TTL
setting, and an unset TTL setting leaves no expiry index behind. Invented data. The tests on a
real MongoDB run with NLP_TEST_MONGO=mongodb://127.0.0.1:27018 (the stack's; a throw-away database)."""

import os
import sys
import threading
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_retention import load_main  # noqa: E402

MONGO = os.getenv("NLP_TEST_MONGO")


class IndexedCollection:
    """Keeps its indexes as MongoDB lists them."""

    name = "nlpRequests"

    def __init__(self, indexes=()):
        self.indexes = [{"name": "_id_", "key": {"_id": 1}}] + list(indexes)

    def list_indexes(self):
        return iter(list(self.indexes))

    def drop_index(self, name):
        self.indexes = [i for i in self.indexes if i["name"] != name]

    def create_index(self, key, **options):
        name = options.get("name", f"{key}_1")
        self.indexes = [i for i in self.indexes if i["name"] != name]
        self.indexes.append({"name": name, "key": {key: 1}, **({"expireAfterSeconds": options["expireAfterSeconds"]}
                                                                  if "expireAfterSeconds" in options else {})})


def forget(*names):
    for name in names or ("main", "llmhub_inference", "imr_check"):
        sys.modules.pop(name, None)


def test_the_created_at_index_exists_with_the_ttl_unset(monkeypatch, tmp_path):
    main = load_main(monkeypatch, tmp_path)
    collection = IndexedCollection()
    assert main.ensure_created_at_index(collection, "") == "plain"
    assert [i["key"] for i in collection.indexes if "createdAt" in i["key"]] == [{"createdAt": 1}]
    assert not any("expireAfterSeconds" in i for i in collection.indexes)
    forget()


def test_unsetting_the_ttl_drops_the_expiry_index_and_keeps_a_plain_one(monkeypatch, tmp_path):
    main = load_main(monkeypatch, tmp_path)
    collection = IndexedCollection()
    assert main.ensure_record_ttl(collection, "30") is True          # set
    assert any(i.get("expireAfterSeconds") == 30 * 86400 for i in collection.indexes)
    assert main.ensure_created_at_index(collection, "30") == "ttl"   # still set: left as it is
    assert any("expireAfterSeconds" in i for i in collection.indexes)
    assert main.ensure_created_at_index(collection, "") == "plain"   # then unset
    assert not any("expireAfterSeconds" in i for i in collection.indexes)
    assert [i["name"] for i in collection.indexes if "createdAt" in i["key"]] == ["createdAt_1"]
    assert main.ensure_created_at_index(collection, "") == "plain"   # and again: nothing changes
    assert len([i for i in collection.indexes if "createdAt" in i["key"]]) == 1
    forget()


def test_an_index_failure_is_logged_and_never_stops_the_service(monkeypatch, tmp_path):
    main = load_main(monkeypatch, tmp_path)

    class Down(IndexedCollection):
        def list_indexes(self):
            raise RuntimeError("mongo down")

    assert main.ensure_created_at_index(Down(), "") == "failed"
    forget()


@pytest.mark.parametrize("days", ["0", "-3", "ninety", "nan", "inf", "1e-9"])
def test_a_junk_ttl_stops_the_start(monkeypatch, tmp_path, days):
    monkeypatch.setenv("NLP_RECORD_TTL_DAYS", days)
    with pytest.raises(ValueError, match="NLP_RECORD_TTL_DAYS"):
        load_main(monkeypatch, tmp_path)
    forget()


def test_a_good_ttl_and_an_empty_one_start(monkeypatch, tmp_path):
    for days in ("", "  ", "0.5", "30"):
        monkeypatch.setenv("NLP_RECORD_TTL_DAYS", days)
        main = load_main(monkeypatch, tmp_path)
        assert main.RECORD_TTL_DAYS == days.strip()
        forget()


# --- a real MongoDB ----------------------------------------------------------------------------

@pytest.mark.skipif(not MONGO, reason="NLP_TEST_MONGO is not set (the stack's MongoDB)")
def test_on_a_real_mongo_the_prune_reads_the_index_and_unsetting_the_ttl_leaves_no_expiry(monkeypatch, tmp_path):
    from pymongo import MongoClient

    import disk_limit

    client = MongoClient(MONGO, serverSelectionTimeoutMS=3000)
    db = client["lodestar_test_27a"]
    client.drop_database("lodestar_test_27a")
    try:
        collection = db["records"]
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        collection.insert_many([{"n": i, "createdAt": start + timedelta(minutes=i), "pad": "x" * 500}
                                for i in range(400)])
        collection.insert_one({"n": -1, "timestamp": "2020-01-01 00:00:00"})  # no createdAt: the oldest

        def plan():
            return str(collection.find({}, {"_id": 1}).sort("createdAt", 1).limit(50).explain()["queryPlanner"]["winningPlan"])

        assert "COLLSCAN" in plan()                     # before: the whole store is read and sorted
        main = load_main(monkeypatch, tmp_path)
        assert main.ensure_record_ttl(collection, "30") is True        # an earlier start set a TTL
        assert main.ensure_created_at_index(collection, "") == "plain"  # now unset
        indexes = {i["name"]: i for i in collection.list_indexes()}
        assert not any("expireAfterSeconds" in i for i in indexes.values())
        assert "createdAt_1" in indexes
        assert "IXSCAN" in plan() and "COLLSCAN" not in plan()

        # set again (M8 review): the plain index makes way and the expiry is back
        assert main.ensure_record_ttl(collection, "7") is True
        indexes = {i["name"]: i for i in collection.list_indexes()}
        assert indexes["createdAt_ttl"]["expireAfterSeconds"] == 7 * 86400
        assert "createdAt_1" not in indexes
        assert main.ensure_record_ttl(collection, "9") is True  # a changed number of days, by collMod
        assert {i["name"]: i for i in collection.list_indexes()}["createdAt_ttl"]["expireAfterSeconds"] == 9 * 86400
        assert main.ensure_created_at_index(collection, "") == "plain"  # and unset once more
        assert not any("expireAfterSeconds" in i for i in collection.list_indexes())

        # the prune keeps its order on the index: the record without createdAt first, the newest stays
        size = db.command("collStats", "records")["size"]
        assert disk_limit.prune_collection(collection, size // 2) > 0
        assert collection.count_documents({"n": -1}) == 0
        assert collection.find_one(sort=[("createdAt", -1)])["n"] == 399
    finally:
        client.drop_database("lodestar_test_27a")
        forget()


@pytest.mark.skipif(not MONGO, reason="NLP_TEST_MONGO is not set (the stack's MongoDB)")
def test_concurrent_prunes_delete_the_oldest_first_and_keep_the_newest():
    """Decision I: oldest first, newest kept, one prune at a time, even when many writes ask at once."""
    from pymongo import MongoClient

    import disk_limit

    client = MongoClient(MONGO, serverSelectionTimeoutMS=3000)
    db = client["lodestar_test_27a_prune"]
    client.drop_database("lodestar_test_27a_prune")
    try:
        collection = db["records"]
        collection.create_index("createdAt", name="createdAt_1")
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        collection.insert_many([{"n": i, "createdAt": start + timedelta(minutes=i), "pad": "x" * 500}
                                for i in range(600)])
        size = db.command("collStats", "records")["size"]
        pruner = disk_limit.StorePruner(collection, disk_limit.DiskLimit(size_bytes=size // 3), interval=0)
        results = []
        gate = threading.Barrier(8)

        def worker():
            gate.wait()
            results.append(pruner.after_write())

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        left = sorted(d["n"] for d in collection.find({}, {"n": 1}))
        assert left and left[-1] == 599                              # the newest stays
        assert left == list(range(left[0], 600))                     # a tail of the newest, no gap
        assert db.command("collStats", "records")["size"] <= size // 3
        assert sum(results) == 600 - len(left)                       # every deletion counted once
    finally:
        client.drop_database("lodestar_test_27a_prune")

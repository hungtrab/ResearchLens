import sqlite3

import pytest

from researchlens.store import Store
from scripts.collect import abstract, title_key


def test_store_profiles_persist_and_save_idempotently(tmp_path, papers):
    path = tmp_path / "nested" / "state.sqlite"
    store = Store(path)
    store.ingest(papers)
    store.save("alice", "P1")
    store.save("alice", "P1")
    store.save("bob", "P2")
    restored = Store(path)
    assert restored.saved("alice") == ["P1"]
    assert restored.saved("bob") == ["P2"]
    restored.remove("alice", "P2")
    assert restored.saved("bob") == ["P2"]
    restored.remove("alice", "P1")
    assert restored.saved("alice") == []


def test_store_foreign_keys_rollback_and_parameterization(tmp_path, papers):
    store = Store(tmp_path / "state.sqlite")
    store.ingest(papers)
    with pytest.raises(sqlite3.IntegrityError):
        store.save("alice", "unknown")
    profile = "alice'); DROP TABLE papers; --"
    store.save(profile, "P1")
    assert store.saved(profile) == ["P1"] and store.saved("alice") == []
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == len(papers)


def test_ingestion_updates_metadata_without_losing_library(tmp_path, papers):
    store = Store(tmp_path / "state.sqlite")
    store.ingest(papers)
    store.save("alice", "P1")
    papers[0]["title"] = "Corrected title"
    store.ingest(papers)
    assert store.saved("alice") == ["P1"]
    with store.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM papers").fetchone()[0] == len(papers)
        assert "Corrected title" in db.execute("SELECT payload FROM papers WHERE id='P1'").fetchone()[0]


def test_collector_metadata_helpers():
    assert abstract({"graph": [0, 2], "neural": [1]}) == "graph neural graph"
    assert abstract(None) == ""
    assert title_key("Graph Neural Networks: A Review!") == title_key("GRAPH neural networks a review")

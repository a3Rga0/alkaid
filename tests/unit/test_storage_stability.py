"""Storage-layer stability: idempotent column migration on legacy
model_profiles schemas, the new fallback/price fields, and the
ThreadBudgetStore CRUD."""

from __future__ import annotations

import sqlite3

from alkaid.runtime.storage import ModelProfileStore, ThreadBudgetStore, _connect

# The column set as the context-window feature left it: everything
# model-stability adds must arrive through _ensure_columns on top of this.
_LEGACY_COLUMNS = """
CREATE TABLE model_profiles (
  id TEXT PRIMARY KEY,
  label TEXT NOT NULL,
  model TEXT NOT NULL,
  base_url TEXT NOT NULL,
  api_key TEXT,
  extra_body_json TEXT,
  context_window INTEGER,
  max_output_tokens INTEGER,
  compaction_ratio REAL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
"""


def _legacy_db(path) -> None:
    """A database shaped like the previous feature left it."""
    conn = sqlite3.connect(str(path))
    conn.execute(_LEGACY_COLUMNS)
    conn.execute(
        "INSERT INTO model_profiles (id, label, model, base_url, api_key, "
        "extra_body_json, context_window, max_output_tokens, compaction_ratio, "
        "created_at, updated_at) VALUES "
        "('legacy', 'Legacy', 'legacy-model', 'https://old/v1', NULL, NULL, "
        "8192, 1024, 0.5, 1.0, 1.0)"
    )
    conn.commit()
    conn.close()


def test_legacy_schema_gains_the_new_columns_idempotently(tmp_path):
    db = tmp_path / "legacy.db"
    _legacy_db(db)

    store = ModelProfileStore(db)
    try:
        present = {row[1] for row in store._conn.execute("PRAGMA table_info(model_profiles)")}
        assert {"fallback_profile", "input_price_per_million", "output_price_per_million"} <= present
        # the legacy row survived and reads with null defaults
        legacy = store.get("legacy")
        assert legacy is not None
        assert legacy["fallback_profile"] is None
        assert legacy["input_price_per_million"] is None
        assert legacy["output_price_per_million"] is None
        assert legacy["context_window"] == 8192
    finally:
        store.close()

    # re-instantiating is a no-op migration, not a duplicate-column error
    again = ModelProfileStore(db)
    try:
        present = {row[1] for row in again._conn.execute("PRAGMA table_info(model_profiles)")}
        assert len(present) == len(set(present))
    finally:
        again.close()


def test_profile_new_fields_roundtrip_through_upsert_and_credentials(tmp_path):
    db = tmp_path / "profiles.db"
    store = ModelProfileStore(db)
    try:
        saved = store.upsert(
            "priced",
            label="Priced",
            model="m",
            base_url="https://p/v1",
            api_key="sk-x",
            extra_body=None,
            context_window=None,
            max_output_tokens=None,
            compaction_ratio=None,
            fallback_profile="backup",
            input_price_per_million=0.5,
            output_price_per_million=2.0,
        )
        assert saved["fallback_profile"] == "backup"
        assert saved["input_price_per_million"] == 0.5
        assert saved["output_price_per_million"] == 2.0
        assert saved["api_key_set"] is True

        credentials = store.credentials("priced")
        assert credentials is not None
        assert credentials["fallback_profile"] == "backup"
        assert credentials["input_price_per_million"] == 0.5
        assert credentials["api_key"] == "sk-x"  # unmasked for model builds

        # a plain upsert (old call shape) writes nulls, not stale values
        store.upsert(
            "plain",
            label="Plain",
            model="m2",
            base_url="https://p/v1",
            api_key=None,
            extra_body=None,
        )
        plain = store.get("plain")
        assert plain is not None
        assert plain["fallback_profile"] is None
        assert plain["input_price_per_million"] is None
    finally:
        store.close()


def test_thread_budget_store_roundtrip_and_remove(tmp_path):
    db = tmp_path / "budgets.db"
    # the table creates itself on first use, alongside any other store
    ModelProfileStore(db).close()
    store = ThreadBudgetStore(db)
    try:
        assert store.get("t1") is None

        row = store.upsert("t1", max_total_tokens=1000, max_cost_usd=None)
        assert row["max_total_tokens"] == 1000
        assert row["max_cost_usd"] is None

        replaced = store.upsert("t1", max_total_tokens=None, max_cost_usd=2.5)
        assert replaced["max_total_tokens"] is None
        assert replaced["max_cost_usd"] == 2.5
        # created_at is preserved across replacement, updated_at moves on
        assert replaced["created_at"] == row["created_at"]

        assert store.remove("t1") is True
        assert store.get("t1") is None
        assert store.remove("t1") is False
    finally:
        store.close()


def test_thread_budget_store_survives_shared_database(tmp_path):
    """The budgets table coexists with the events/runs tables in one file."""
    from alkaid.agent.events import EventStore

    db = tmp_path / "shared.db"
    events = EventStore(db)
    try:
        events.create_run("r1", "t1", "task")
    finally:
        events.close()
    store = ThreadBudgetStore(db)
    try:
        store.upsert("t1", max_total_tokens=5, max_cost_usd=0.1)
        assert store.get("t1")["max_total_tokens"] == 5
    finally:
        store.close()
    conn = _connect(db)
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        assert {"thread_budgets", "run_events", "runs"} <= tables
    finally:
        conn.close()

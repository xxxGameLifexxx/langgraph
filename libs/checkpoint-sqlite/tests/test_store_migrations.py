import asyncio
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest

from langgraph.store.sqlite import AsyncSqliteStore, SqliteStore


@pytest.fixture
def legacy_store(tmp_path: Path) -> Path:
    path = tmp_path / "store.sqlite"
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("CREATE TABLE store_migrations (v INTEGER PRIMARY KEY)")
        for version, migration in enumerate(SqliteStore.MIGRATIONS[:2]):
            conn.executescript(migration)
            conn.execute("INSERT INTO store_migrations VALUES (?)", (version,))
        conn.execute(
            "INSERT INTO store (prefix, key, value) VALUES (?, ?, ?)",
            ("docs", "draft", '{"text":"saved"}'),
        )
        conn.executescript(
            """
            CREATE TRIGGER interrupt_migration
            BEFORE INSERT ON store_migrations WHEN NEW.v = 2
            BEGIN SELECT RAISE(ABORT, 'migration interrupted'); END;
            """
        )
    return path


def _clear_migration_failure(path: Path) -> None:
    with closing(sqlite3.connect(path, isolation_level=None)) as conn:
        conn.execute("DROP TRIGGER interrupt_migration")


def test_store_migration_without_trailing_semicolon() -> None:
    class IndexedSqliteStore(SqliteStore):
        MIGRATIONS = [
            *SqliteStore.MIGRATIONS,
            "CREATE INDEX docs_by_update ON store(updated_at) -- custom index",
        ]

    with IndexedSqliteStore.from_conn_string(":memory:") as store:
        store.setup()
        assert store.conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index' AND name = ?",
            ("docs_by_update",),
        ).fetchone() == ("docs_by_update",)
        assert store.conn.execute("SELECT MAX(v) FROM store_migrations").fetchone() == (
            len(IndexedSqliteStore.MIGRATIONS) - 1,
        )


def test_store_reopens_after_failed_migration(legacy_store: Path) -> None:
    with SqliteStore.from_conn_string(str(legacy_store)) as store:
        with pytest.raises(sqlite3.IntegrityError, match="migration interrupted"):
            store.setup()
        assert not store.conn.in_transaction

    _clear_migration_failure(legacy_store)
    with SqliteStore.from_conn_string(str(legacy_store)) as store:
        store.setup()
        item = store.get(("docs",), "draft")
        assert item is not None
        assert item.value == {"text": "saved"}


async def test_async_store_reopens_after_failed_migration(legacy_store: Path) -> None:
    async with AsyncSqliteStore.from_conn_string(str(legacy_store)) as store:
        with pytest.raises(sqlite3.IntegrityError, match="migration interrupted"):
            await store.setup()
        assert not store.conn.in_transaction

    _clear_migration_failure(legacy_store)
    async with AsyncSqliteStore.from_conn_string(str(legacy_store)) as store:
        await store.setup()
        item = await store.aget(("docs",), "draft")
        assert item is not None
        assert item.value == {"text": "saved"}


async def test_async_store_can_retry_after_cancelling_failed_migration(
    legacy_store: Path,
) -> None:
    _clear_migration_failure(legacy_store)
    loop = asyncio.get_running_loop()
    migration_started = asyncio.Event()
    allow_failure = threading.Event()

    def pause_migration() -> None:
        loop.call_soon_threadsafe(migration_started.set)
        if not allow_failure.wait(timeout=5):
            raise TimeoutError("Test did not release the SQLite worker")

    async with AsyncSqliteStore.from_conn_string(str(legacy_store)) as store:
        await store.conn.create_function("pause_migration", 0, pause_migration)
        await store.conn.executescript(
            """
            CREATE TRIGGER interrupt_migration
            BEFORE INSERT ON store_migrations WHEN NEW.v = 2
            BEGIN
                SELECT pause_migration();
                SELECT RAISE(ABORT, 'migration interrupted');
            END;
            """
        )
        setup = asyncio.create_task(store.setup())
        try:
            await asyncio.wait_for(migration_started.wait(), timeout=5)
        finally:
            setup.cancel()
            allow_failure.set()
            with pytest.raises(asyncio.CancelledError):
                await setup

        await store.conn.execute("DROP TRIGGER interrupt_migration")
        assert not store.conn.in_transaction
        await store.setup()
        item = await store.aget(("docs",), "draft")
        assert item is not None
        assert item.value == {"text": "saved"}

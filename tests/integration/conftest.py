import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab.db.session import make_engine, session_factory
from rag_eval_lab.settings import get_settings

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def alembic_cfg() -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    return config


def _database_url() -> str:
    url = os.environ.get("RAG_DATABASE_URL")
    if not url:
        pytest.skip("integration tests need RAG_DATABASE_URL and a running Postgres")
    return url


@pytest.fixture(autouse=True)
def _require_database() -> None:
    _database_url()


@pytest.fixture(scope="session")
def database_url() -> str:
    url = _database_url()
    get_settings.cache_clear()
    return url


@pytest.fixture(scope="session")
def migrated_database(database_url: str, alembic_cfg: Config) -> str:
    """Upgrade the database to head once per session.

    Alembic's async env.py calls `asyncio.run`, which needs a thread without a running loop;
    this fixture is synchronous, so it can call the command directly.
    """
    command.upgrade(alembic_cfg, "head")
    return database_url


@pytest.fixture
async def db_session(migrated_database: str) -> AsyncIterator[AsyncSession]:
    """A session on a clean database. The engine is per test so it lives on the test's loop."""
    engine = make_engine(migrated_database)
    try:
        async with session_factory(engine)() as session:
            await session.execute(text("TRUNCATE chunks, documents RESTART IDENTITY CASCADE"))
            await session.commit()
            yield session
    finally:
        await engine.dispose()

from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_eval_lab import seed as seed_module
from rag_eval_lab.db.models import Document
from rag_eval_lab.settings import get_settings

pytestmark = pytest.mark.integration

MINI = Path(__file__).resolve().parents[1] / "fixtures" / "mini_beir"


@pytest.fixture
def offline_seed(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point `seed` at the mini fixture with the hash embedder: no download, no model."""
    monkeypatch.setenv("RAG_EMBEDDER", "hash")
    get_settings.cache_clear()
    monkeypatch.setattr(seed_module, "download_dataset", lambda name, dest: MINI)
    yield
    get_settings.cache_clear()


async def test_seed_is_idempotent(db_session: AsyncSession, offline_seed: None) -> None:
    first = await seed_module.seed(3)
    assert (first.ingested, first.skipped, first.replaced) == (3, 0, 0)

    second = await seed_module.seed(3)
    assert (second.ingested, second.skipped, second.replaced) == (0, 3, 0)

    stored = await db_session.scalar(select(func.count()).select_from(Document))
    assert stored == 3

"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from scout.config import Settings


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    kb = tmp_path / "kb"
    kb.mkdir()
    (kb / "plant.md").write_text(
        "# Plant report\n\n## Downtime\n\nLine 3 lost 142 hours to mould changeovers.\n",
        encoding="utf-8",
    )
    s = Settings()
    s.llm_model = "offline"
    s.knowledge_base = kb
    s.db_path = tmp_path / "scout.db"
    return s

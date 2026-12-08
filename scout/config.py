"""Runtime settings, read from environment variables (and an optional ``.env`` file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def _flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """All knobs in one place, so nothing is hard-coded inside the graph."""

    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "qwen2.5:3b"
    llm_api_key: str = "not-needed"
    llm_timeout: float = 120.0
    db_path: Path = field(default_factory=lambda: ROOT / "data" / "scout.db")
    knowledge_base: Path = field(default_factory=lambda: ROOT / "knowledge_base")
    max_rounds: int = 2  # research -> review cycles per question (bounds cost and loops)
    max_steps_per_round: int = 4  # sub-questions the planner may create
    tool_timeout: float = 15.0
    results_per_search: int = 4
    simulate_web_failure: bool = False  # demo switch for the error-handling path

    @property
    def offline(self) -> bool:
        """True when no LLM should be called (rule-based fallbacks only)."""
        return self.llm_model.lower() in {"offline", "none", ""}

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from the environment (``.env`` in the repo root is loaded first)."""
        load_dotenv(ROOT / ".env")
        s = cls()
        s.llm_base_url = os.getenv("LLM_BASE_URL", s.llm_base_url)
        s.llm_model = os.getenv("LLM_MODEL", s.llm_model)
        s.llm_api_key = os.getenv("LLM_API_KEY", s.llm_api_key)
        s.llm_timeout = float(os.getenv("LLM_TIMEOUT", s.llm_timeout))
        if os.getenv("SCOUT_DB"):
            s.db_path = Path(os.environ["SCOUT_DB"])
        if os.getenv("SCOUT_KB"):
            s.knowledge_base = Path(os.environ["SCOUT_KB"])
        s.max_rounds = int(os.getenv("SCOUT_MAX_ROUNDS", s.max_rounds))
        s.simulate_web_failure = _flag("SCOUT_SIMULATE_WEB_FAILURE")
        return s

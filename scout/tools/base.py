"""Tool definitions (the function-calling interface the LLM sees)."""

from __future__ import annotations

import json

from langchain_core.tools import BaseTool, tool

from scout.config import Settings
from scout.tools.documents import KnowledgeBase
from scout.tools.web import search_web, search_wikipedia


class ToolError(RuntimeError):
    """A tool could not produce results (the message is shown to the agent and the user)."""


# If a tool fails, the same sub-question is retried once with this tool instead.
FALLBACK_TOOL = {
    "web_search": "wikipedia",
    "wikipedia": "web_search",
    "search_documents": "web_search",
}


def _as_json(query: str, results: list[dict]) -> str:
    if not results:
        raise ToolError(f"no results for {query!r}")
    return json.dumps({"query": query, "results": results}, ensure_ascii=False)


def make_tools(settings: Settings) -> list[BaseTool]:
    """Create the three tools, configured from ``settings``.

    The docstrings below are what the LLM reads when it decides which tool to call, so they
    say *when* to use each tool, not only what it does.
    """
    kb = KnowledgeBase(settings.knowledge_base)

    @tool
    def web_search(query: str) -> str:
        """Search the public web (DuckDuckGo). Use for recent news, products, companies,
        statistics and anything not covered by an encyclopedia or the internal documents."""
        if settings.simulate_web_failure:
            raise ToolError("web search unavailable (simulated network outage)")
        try:
            hits = search_web(query, settings.results_per_search, settings.tool_timeout)
        except Exception as exc:
            raise ToolError(f"web search failed: {exc}") from exc
        return _as_json(query, hits)

    @tool
    def wikipedia(query: str) -> str:
        """Look up a topic on English Wikipedia. Use for definitions, background, history and
        well-established concepts."""
        try:
            hits = search_wikipedia(query, 2, settings.tool_timeout)
        except Exception as exc:
            raise ToolError(f"wikipedia lookup failed: {exc}") from exc
        return _as_json(query, hits)

    @tool
    def search_documents(query: str) -> str:
        """Search the company's internal documents (reports, SOPs, notes in the knowledge
        base). Use for anything about 'our' factory, lines, processes, KPIs or incidents."""
        return _as_json(query, kb.search(query, k=5))

    return [web_search, wikipedia, search_documents]

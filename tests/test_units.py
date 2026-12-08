"""Unit tests: JSON extraction, citation guard, retrieval, web-result filtering."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scout.llm import extract_json
from scout.nodes import finalize_citations
from scout.tools import ToolError, make_tools
from scout.tools import web as web_module
from scout.tools.documents import KnowledgeBase, chunk_text, tokenize

SOURCES = {
    "S1": {"id": "S1", "title": "One", "url": "https://one.test", "tool": "web_search"},
    "S2": {"id": "S2", "title": "Two", "url": "https://two.test", "tool": "wikipedia"},
}


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        'Here you go:\n```json\n{"a": 1}\n```',
        '<think>hmm {not json}</think> answer: {"a": 1} trailing',
    ],
)
def test_extract_json_variants(text: str) -> None:
    assert extract_json(text) == {"a": 1}


def test_extract_json_none_when_missing() -> None:
    assert extract_json("no json here") is None


def test_citation_guard_keeps_valid_and_lists_sources() -> None:
    text, cited, removed = finalize_citations("A [S2]. B [S1][S7].", SOURCES, {"S1": "x"})
    assert removed == 1 and "[S7]" not in text
    assert cited == ["S2", "S1"]
    assert text.index("[S1] One") < text.index("[S2] Two")  # sources list sorted by id


def test_citation_guard_attributes_uncited_answer_by_overlap() -> None:
    evidence = {
        "S1": "The one-drop rule is a social classification in American history.",
        "S2": "Mould changeovers caused most downtime on the moulding line in the quarter.",
    }
    answer = "Most downtime came from long mould changeovers on the moulding line."
    text, cited, _ = finalize_citations(answer, SOURCES, evidence)
    assert cited == ["S2"] and "https://two.test" in text and "https://one.test" not in text
    assert "word overlap" in text


def test_cli_compacts_source_lines() -> None:
    from scout.cli import compact_sources

    text = "Answer.\n\n**Sources**\n- [S1] A very good page — https://www.example.com/a/b?c=1"
    assert compact_sources(text).endswith("- [S1] A very good page (www.example.com)")


def test_tokenize_stems_and_drops_stopwords() -> None:
    assert tokenize("The changeovers of Line 3") == ["changeover", "lin", "3"]
    assert tokenize("cause causes caused") == ["caus"] * 3
    assert tokenize("process processes") == ["process", "process"]


def test_chunking_follows_headings() -> None:
    chunks = chunk_text("doc.md", "# Title\n\nintro\n\n## Part A\n\ntext a\n\n## Part B\n\ntext b")
    assert [c.heading for c in chunks] == ["Title", "Part A", "Part B"]
    assert {c.doc_title for c in chunks} == {"Title"}


def test_knowledge_base_ranks_relevant_chunk_first(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text(
        "# Warehouse\n\n## Counting\n\nCycle counting of resin "
        "inventory.\n\n## Safety\n\nWear boots.",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("cycle counting cycle counting", encoding="utf-8")
    hits = KnowledgeBase(tmp_path).search("cycle count inventory")
    assert hits[0]["title"] == "a.md › Counting"
    assert hits[0]["url"] == "kb://a.md#counting"
    assert all("README" not in h["title"] for h in hits)  # README is not indexed


def test_web_search_falls_back_to_next_backend_and_drops_bad_links(monkeypatch) -> None:
    calls: list[str] = []

    class FakeDDGS:
        def __init__(self, timeout: int) -> None:
            pass

        def text(self, query: str, max_results: int, backend: str = "auto"):
            calls.append(backend)
            if backend == "auto":
                raise RuntimeError("No results found.")  # first engine fails -> next one
            return [
                {"title": "redirect", "href": "/go/v1/abc", "body": "x"},
                {"title": "ad", "href": "https://www.bing.com/aclick?ld=xyz", "body": "x"},
                {"title": "Good", "href": "https://good.test", "body": "body"},
                {"title": "Dup", "href": "https://good.test", "body": "body"},
            ]

    import ddgs

    monkeypatch.setattr(ddgs, "DDGS", FakeDDGS)
    monkeypatch.setattr(web_module.time, "sleep", lambda s: None)
    out = web_module.search_web("q", max_results=4)
    assert [r["url"] for r in out] == ["https://good.test"]
    assert calls == ["auto", "yahoo"]


def test_simulated_outage_raises_tool_error(settings) -> None:
    settings.simulate_web_failure = True
    web_search = {t.name: t for t in make_tools(settings)}["web_search"]
    with pytest.raises(ToolError):
        web_search.invoke({"query": "anything"})


def test_document_tool_returns_json(settings) -> None:
    docs = {t.name: t for t in make_tools(settings)}["search_documents"]
    data = json.loads(docs.invoke({"query": "line 3 changeover downtime"}))
    assert data["results"][0]["url"].startswith("kb://plant.md")

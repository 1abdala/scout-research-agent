"""Planning helpers: rule-based splitting/keywords and the LLM-plan clean-up."""

from scout.nodes import _clean_step, _keywords, public_query, split_question, tidy_steps


def test_split_compound_question() -> None:
    parts = split_question("What caused the OEE drop on our Line 3, and what is SMED?")
    assert parts == ["What caused the OEE drop on our Line 3", "what is SMED"]


def test_single_question_is_not_split() -> None:
    assert split_question("How do warehouses and factories share data?") == [
        "How do warehouses and factories share data"
    ]


def test_keywords_strip_question_words() -> None:
    assert _keywords("What is SMED?") == "SMED"
    assert _keywords("Tell me about kanban") == "kanban"


def _steps(*items: tuple[str, str]):
    return [
        _clean_step({"question": q, "tool": t, "query": q}, i, q) for i, (t, q) in enumerate(items)
    ]


def test_tidy_steps_drops_near_duplicates_and_routes_internal_queries() -> None:
    steps = _steps(
        ("web_search", "OEE drop biggest cause proven method fix"),
        ("web_search", "OEE drop biggest cause proven method fix fix"),  # duplicate
        ("web_search", "our Line 3"),  # only internal words -> search_documents
        ("web_search", "Line 3 changeover reduction methods"),  # internal words removed
        ("wikipedia", "single minute exchange of die"),
    )
    out = tidy_steps(steps, max_steps=5)
    assert [(s["tool"], s["query"]) for s in out] == [
        ("web_search", "OEE drop biggest cause proven method fix"),
        ("search_documents", "our Line 3"),
        ("web_search", "changeover reduction methods"),
        ("wikipedia", "single minute exchange of die"),
    ]
    assert [s["id"] for s in out] == [0, 1, 2, 3]


def test_public_query_removes_internal_words() -> None:
    assert public_query("fix OEE drop on our Line 3 last quarter") == "fix OEE drop"
    assert public_query("our Line 3") == ""
    assert public_query("OEE drop on our Line 3, biggest cause") == "OEE drop biggest cause"


def test_tidy_steps_ignores_steps_already_in_the_plan() -> None:
    existing = _steps(("wikipedia", "SMED"))
    new = _steps(("wikipedia", "SMED"), ("web_search", "SMED case study"))
    out = tidy_steps(new, max_steps=2, existing=existing)
    assert [(s["tool"], s["id"]) for s in out] == [("web_search", 1)]

"""The recall node picks relevant earlier findings for memory follow-ups."""

from scout.config import Settings
from scout.nodes import ResearchAgent
from tests.fakes import make_fake_tools


def _agent(settings: Settings) -> ResearchAgent:
    return ResearchAgent(settings, None, make_fake_tools())


def _state(question: str) -> dict:
    sources = {
        f"S{i}": {"id": f"S{i}", "title": t, "url": f"u{i}", "tool": "web_search"}
        for i, t in [(1, "Kanban"), (2, "SMED"), (3, "OEE")]
    }
    findings = [
        {"source_id": "S1", "text": "Kanban limits work in progress.", "step_id": 0, "turn": 1},
        {"source_id": "S2", "text": "SMED cuts changeover time.", "step_id": 0, "turn": 1},
        {
            "source_id": "S3",
            "text": "OEE is availability x performance x quality.",
            "step_id": 1,
            "turn": 1,
        },
    ]
    return {"question": question, "turn": 2, "sources": sources, "findings": findings}


def test_recall_ranks_relevant_findings_first(settings) -> None:
    out = _agent(settings).recall(_state("How much does SMED reduce changeover time?"))
    assert out["recalled"][0]["source_id"] == "S2"


def test_recall_keeps_one_finding_per_source(settings) -> None:
    state = _state("summarise everything so far")
    state["findings"].append({"source_id": "S2", "text": "SMED again.", "step_id": 0, "turn": 1})
    ids = [f["source_id"] for f in _agent(settings).recall(state)["recalled"]]
    assert sorted(ids) == ["S1", "S2", "S3"]

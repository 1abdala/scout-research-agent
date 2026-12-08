"""Responder: internal questions show internal evidence to the model first."""

from langchain_core.messages import HumanMessage

from scout.nodes import ResearchAgent
from tests.fakes import ScriptedLLM, make_fake_tools


def test_internal_question_puts_internal_evidence_first(settings) -> None:
    seen: list[str] = []

    def responder(messages):
        seen.append(messages[-1].content)
        return "Changeovers caused it [S2]."

    llm = ScriptedLLM(script={"responder": responder}, calls=[])
    agent = ResearchAgent(settings, llm, make_fake_tools())
    state = {
        "messages": [HumanMessage("Why did our Line 3 OEE drop?")],
        "question": "Why did your Line 3 OEE drop?",
        "route": "research",
        "turn": 1,
        "sources": {
            "S1": {"id": "S1", "title": "Blog", "url": "https://blog.test", "tool": "web_search"},
            "S2": {
                "id": "S2",
                "title": "report.md › Causes",
                "url": "kb://report.md#causes",
                "tool": "search_documents",
            },
        },
        "findings": [
            {"source_id": "S1", "text": "Generic OEE advice.", "step_id": 0, "turn": 1},
            {
                "source_id": "S2",
                "text": "Changeovers were 38% of downtime.",
                "step_id": 1,
                "turn": 1,
            },
        ],
        "errors": [],
    }
    out = agent.responder(state)
    evidence = seen[0].split("Evidence:\n", 1)[1]
    assert evidence.index("[S2]") < evidence.index("[S1]")
    assert "[S2]" in out["messages"][0].content

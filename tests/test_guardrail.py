"""The planner guardrail adds an internal-documents step the LLM forgot."""

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from scout.graph import build_graph, run_config
from tests.fakes import ScriptedLLM, json_reply, make_fake_tools


def test_internal_question_always_searches_documents(settings) -> None:
    llm = ScriptedLLM(
        script={
            # the model rewrote "our" to "your" and planned web searches only
            "intake": json_reply(
                {"route": "research", "standalone_question": "Why did your Line 3 OEE drop?"}
            ),
            "planner": json_reply(
                {
                    "steps": [
                        {
                            "question": "OEE drop causes",
                            "tool": "web_search",
                            "query": "OEE drop causes",
                        }
                    ]
                }
            ),
            "reviewer": json_reply({"sufficient": True}),
            "responder": "Changeovers [S1].",
        },
        calls=[],
    )
    counter: dict[str, int] = {}
    graph = build_graph(
        settings, llm=llm, tools=make_fake_tools(counter=counter), checkpointer=InMemorySaver()
    )
    state = graph.invoke(
        {"messages": [HumanMessage("Why did our Line 3 OEE drop?")]}, run_config("g")
    )
    assert [s["tool"] for s in state["plan"]] == ["search_documents", "web_search"]
    assert counter["search_documents"] == 1
    assert "added a search_documents step" in state["messages"][-1].content

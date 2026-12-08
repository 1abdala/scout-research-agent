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


def test_factual_question_is_never_answered_as_chat(settings) -> None:
    llm = ScriptedLLM(
        script={
            "intake": json_reply({"route": "chat", "standalone_question": "What does a WMS do?"}),
            "planner": json_reply(
                {
                    "steps": [
                        {
                            "question": "WMS",
                            "tool": "wikipedia",
                            "query": "warehouse management system",
                        }
                    ]
                }
            ),
            "reviewer": json_reply({"sufficient": True}),
            "responder": "A WMS manages warehouse stock [S1].",
            "chat": "answer from model memory, no sources",
        },
        calls=[],
    )
    graph = build_graph(settings, llm=llm, tools=make_fake_tools(), checkpointer=InMemorySaver())
    state = graph.invoke({"messages": [HumanMessage("What does a WMS do?")]}, run_config("c"))
    assert state["route"] == "research" and "chat" not in llm.calls
    assert "[S1]" in state["messages"][-1].content


def test_explicit_summary_request_uses_memory(settings) -> None:
    llm = ScriptedLLM(
        script={
            "intake": json_reply({"route": "research", "standalone_question": "What is SMED?"}),
            "planner": json_reply(
                {"steps": [{"question": "SMED", "tool": "wikipedia", "query": "SMED"}]}
            ),
            "reviewer": json_reply({"sufficient": True}),
            "responder": "SMED cuts changeovers [S1].",
        },
        calls=[],
    )
    counter: dict[str, int] = {}
    graph = build_graph(
        settings, llm=llm, tools=make_fake_tools(counter=counter), checkpointer=InMemorySaver()
    )
    graph.invoke({"messages": [HumanMessage("What is SMED?")]}, run_config("m"))
    before = dict(counter)
    # the model wrongly says "research" again; the guardrail answers from memory instead
    state = graph.invoke(
        {"messages": [HumanMessage("Summarise what you found so far")]}, run_config("m")
    )
    assert state["route"] == "memory" and counter == before


def test_greeting_stays_chat(settings) -> None:
    llm = ScriptedLLM(
        script={
            "intake": json_reply({"route": "chat", "standalone_question": "hello"}),
            "chat": "Hi! Give me a topic.",
        },
        calls=[],
    )
    graph = build_graph(settings, llm=llm, tools=make_fake_tools(), checkpointer=InMemorySaver())
    state = graph.invoke({"messages": [HumanMessage("hello there")]}, run_config("h"))
    assert state["route"] == "chat" and state["messages"][-1].content == "Hi! Give me a topic."

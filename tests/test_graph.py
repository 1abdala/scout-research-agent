"""End-to-end tests of the LangGraph agent with a scripted LLM and fake tools."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from scout.graph import build_graph, list_threads, open_checkpointer, run_config
from tests.fakes import BrokenLLM, ScriptedLLM, json_reply, make_fake_tools, tool_call


def ask(graph, text: str, thread: str = "t1", **extra) -> dict:
    return graph.invoke({"messages": [HumanMessage(text)], **extra}, run_config(thread))


def answer(state: dict) -> str:
    msg = state["messages"][-1]
    assert isinstance(msg, AIMessage)
    return msg.content


def scripted(**overrides) -> ScriptedLLM:
    script = {
        "intake": json_reply({"route": "research", "standalone_question": "What is SMED?"}),
        "planner": json_reply(
            {
                "steps": [
                    {"question": "Definition of SMED", "tool": "wikipedia", "query": "SMED"},
                    {"question": "SMED results", "tool": "web_search", "query": "SMED case study"},
                ]
            }
        ),
        "researcher": lambda m: tool_call("wikipedia", "single minute exchange of die"),
        "reviewer": json_reply({"sufficient": True}),
        "responder": "SMED shortens changeovers [S1]. Case studies report big gains [S3].",
    }
    script.update(overrides)
    return ScriptedLLM(script=script, calls=[])


# ------------------------------------------------------------------------- structure
def test_graph_has_required_nodes_and_conditional_edges(settings) -> None:
    g = build_graph(settings, llm=None, tools=make_fake_tools()).get_graph()
    assert {"intake", "planner", "researcher", "tools", "record", "reflect", "responder"} <= set(
        g.nodes
    )
    conditional_sources = {e.source for e in g.edges if e.conditional}
    assert {"intake", "planner", "researcher", "record", "reflect"} <= conditional_sources


# ------------------------------------------------------------------------- research flow
def test_offline_research_turn_cites_sources(settings) -> None:
    graph = build_graph(settings, llm=None, tools=make_fake_tools(), checkpointer=InMemorySaver())
    state = ask(graph, "What is SMED in manufacturing?")
    text = answer(state)
    assert "[S1]" in text and "**Sources**" in text
    assert all(s["status"] == "done" for s in state["plan"])
    assert set(state["sources"]) >= {"S1", "S2"}
    assert state["route"] == "research"


def test_llm_plans_calls_tools_and_bad_citations_are_removed(settings) -> None:
    llm = scripted(responder="SMED shortens changeovers [S1]. Invented claim [S99].")
    counter: dict[str, int] = {}
    graph = build_graph(
        settings, llm=llm, tools=make_fake_tools(counter=counter), checkpointer=InMemorySaver()
    )
    state = ask(graph, "What is SMED?")
    text = answer(state)
    # the researcher's (LLM) tool choice overrides the planner hint: both steps used wikipedia
    assert counter == {"wikipedia": 2}
    assert "[S99]" not in text and "[S1]" in text
    assert "removed 1 citation" in text
    assert llm.calls[:2] == ["intake", "planner"]


def test_reviewer_can_add_a_research_round(settings) -> None:
    reviews = iter(
        [
            {
                "sufficient": False,
                "missing": "costs",
                "new_steps": [
                    {"question": "SMED cost", "tool": "web_search", "query": "SMED cost"}
                ],
            },
            {"sufficient": True},
        ]
    )
    llm = scripted(
        reviewer=lambda m: __import__("json").dumps(next(reviews)), researcher=""
    )  # no tool call -> planner hints are used
    counter: dict[str, int] = {}
    settings.max_rounds = 3
    graph = build_graph(
        settings, llm=llm, tools=make_fake_tools(counter=counter), checkpointer=InMemorySaver()
    )
    state = ask(graph, "What is SMED?")
    assert len(state["plan"]) == 3 and state["research_round"] == 2
    assert counter == {"wikipedia": 1, "web_search": 2}


# ------------------------------------------------------------------------- multi-turn memory
def test_follow_up_is_answered_from_memory_without_tools(settings) -> None:
    llm = scripted()
    counter: dict[str, int] = {}
    graph = build_graph(
        settings, llm=llm, tools=make_fake_tools(counter=counter), checkpointer=InMemorySaver()
    )
    ask(graph, "What is SMED?")
    calls_after_first = dict(counter)
    llm.script["intake"] = json_reply(
        {"route": "memory", "standalone_question": "Summarise SMED findings"}
    )
    llm.script["responder"] = lambda m: (
        "Earlier sources say it shortens changeovers [S1]."
        if "Fact A" in m[-1].content
        else "no evidence"
    )
    state = ask(graph, "Summarise what you found so far")
    assert counter == calls_after_first  # no new tool calls
    assert state["route"] == "memory" and state["turn"] == 2
    assert "[S1]" in answer(state)
    assert len(state["messages"]) == 4  # two user turns + two answers


def test_state_survives_a_restart_with_sqlite(settings) -> None:
    saver = open_checkpointer(settings.db_path)
    graph = build_graph(settings, llm=None, tools=make_fake_tools(), checkpointer=saver)
    ask(graph, "What is SMED?", thread="persist")
    saver.conn.close()

    # "restart": new connection, new graph object, same database file and thread id
    saver2 = open_checkpointer(settings.db_path)
    graph2 = build_graph(settings, llm=None, tools=make_fake_tools(), checkpointer=saver2)
    snapshot = graph2.get_state(run_config("persist"))
    assert len(snapshot.values["messages"]) == 2 and snapshot.values["sources"]
    assert "persist" in list_threads(saver2)
    state = ask(graph2, "Summarise what you found so far", thread="persist")
    assert state["turn"] == 2 and state["route"] == "memory"
    assert "[S1]" in answer(state)


# ------------------------------------------------------------------------- error handling
def test_failing_tool_falls_back_to_another_tool(settings) -> None:
    counter: dict[str, int] = {}
    graph = build_graph(
        settings,
        llm=None,
        tools=make_fake_tools(fail={"web_search"}, counter=counter),
        checkpointer=InMemorySaver(),
    )
    state = ask(graph, "What is SMED?")
    text = answer(state)
    assert counter["web_search"] == 1 and counter["wikipedia"] == 2  # planned + fallback
    assert "retrying with wikipedia" in text
    assert all(s["status"] == "done" for s in state["plan"])


def test_all_tools_failing_gives_an_honest_answer(settings) -> None:
    graph = build_graph(
        settings,
        llm=None,
        tools=make_fake_tools(fail={"web_search", "wikipedia", "search_documents"}),
        checkpointer=InMemorySaver(),
    )
    state = ask(graph, "What is SMED?")
    assert "couldn't collect any evidence" in answer(state)
    assert all(s["status"] == "failed" for s in state["plan"])


def test_unreachable_llm_degrades_to_extractive_answer(settings) -> None:
    llm = BrokenLLM(script={}, calls=[])
    graph = build_graph(settings, llm=llm, tools=make_fake_tools(), checkpointer=InMemorySaver())
    text = answer(ask(graph, "What is SMED?"))
    assert "extractive summary" in text and "[S1]" in text
    assert "LLM call failed" in text


def test_invalid_json_from_llm_uses_rule_based_plan(settings) -> None:
    llm = scripted(planner="I think you should search the web!!", researcher="")
    graph = build_graph(settings, llm=llm, tools=make_fake_tools(), checkpointer=InMemorySaver())
    state = ask(graph, "What is SMED?")
    assert [s["tool"] for s in state["plan"]] == ["wikipedia", "web_search"]
    assert llm.calls.count("planner") == 2  # original + one repair attempt


def test_empty_message_is_handled(settings) -> None:
    graph = build_graph(settings, llm=None, tools=make_fake_tools(), checkpointer=InMemorySaver())
    state = ask(graph, "   ")
    assert "Please send a research topic" in answer(state)


# ------------------------------------------------------------------------- human in the loop
def test_plan_review_interrupt_and_resume(settings) -> None:
    llm = scripted()
    graph = build_graph(settings, llm=llm, tools=make_fake_tools(), checkpointer=InMemorySaver())
    cfg = run_config("review")
    graph.invoke({"messages": [HumanMessage("What is SMED?")], "review_plan": True}, cfg)
    snap = graph.get_state(cfg)
    assert snap.next == ("review_plan",) and snap.interrupts
    # ask for a change: the planner runs again with the feedback
    graph.invoke(Command(resume="also search internal documents"), cfg)
    assert graph.get_state(cfg).values["plan_feedback"] == "also search internal documents"
    assert llm.calls.count("planner") == 2
    final = graph.invoke(Command(resume="yes"), cfg)
    assert "[S1]" in answer(final)

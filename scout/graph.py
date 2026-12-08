"""Wiring: nodes, conditional edges and the persistent checkpointer."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from scout.config import Settings
from scout.llm import build_llm
from scout.nodes import ResearchAgent
from scout.state import ResearchState
from scout.tools import make_tools

_UNSET = object()


def _tool_error_text(exc: Exception) -> str:
    """Text of the error ToolMessage that ToolNode returns instead of raising."""
    return f"Error: {exc}"


# ----------------------------------------------------------------------- routing functions
# Each conditional edge is a small pure function of the state. The returned key is mapped to
# the next node in ``build_graph`` (the keys also become the edge labels in the diagram).
def route_after_intake(state: ResearchState) -> str:
    """New research, or answer directly from memory / small talk."""
    return state.get("route", "research")


def route_after_planner(state: ResearchState) -> str:
    """Pause for human review of the plan only when the user asked for it."""
    return "review" if state.get("review_plan") else "go"


def route_after_researcher(state: ResearchState) -> str:
    """Run the tools if the researcher produced a tool call."""
    msgs = state.get("research_messages", [])
    return "tools" if msgs and getattr(msgs[-1], "tool_calls", None) else "skip"


def route_after_record(state: ResearchState) -> str:
    """Continue with the next (or retried) step, or review the evidence when the plan is done."""
    return "next_step" if state["step_index"] < len(state["plan"]) else "plan_done"


def route_after_reflect(state: ResearchState) -> str:
    """The reviewer added steps -> research more; otherwise write the answer."""
    return "research_more" if state["step_index"] < len(state["plan"]) else "answer"


# ----------------------------------------------------------------------- graph
def build_graph(
    settings: Settings | None = None,
    llm: BaseChatModel | None | object = _UNSET,
    tools: list[BaseTool] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the research graph.

    ``llm`` and ``tools`` can be injected (tests use a scripted model and fake tools); by
    default they are created from ``settings``.
    """
    settings = settings or Settings.from_env()
    model = build_llm(settings) if llm is _UNSET else llm
    tools = tools if tools is not None else make_tools(settings)
    agent = ResearchAgent(settings, model, tools)  # type: ignore[arg-type]

    g = StateGraph(ResearchState)
    g.add_node("intake", agent.intake)
    g.add_node("recall", agent.recall)
    g.add_node("planner", agent.planner)
    g.add_node("review_plan", agent.review_plan, destinations=("researcher", "planner"))
    g.add_node("researcher", agent.researcher)
    # ToolNode executes the tool calls. handle_tool_errors turns exceptions into error
    # ToolMessages (status="error"), so a failing tool never crashes the graph.
    g.add_node(
        "tools",
        ToolNode(tools, messages_key="research_messages", handle_tool_errors=_tool_error_text),
    )
    g.add_node("record", agent.record)
    g.add_node("reflect", agent.reflect)
    g.add_node("responder", agent.responder)

    g.add_edge(START, "intake")
    g.add_conditional_edges(
        "intake",
        route_after_intake,
        {"research": "planner", "memory": "recall", "chat": "responder"},
    )
    g.add_conditional_edges(
        "planner", route_after_planner, {"review": "review_plan", "go": "researcher"}
    )
    g.add_conditional_edges(
        "researcher", route_after_researcher, {"tools": "tools", "skip": "record"}
    )
    g.add_edge("tools", "record")
    g.add_conditional_edges(
        "record", route_after_record, {"next_step": "researcher", "plan_done": "reflect"}
    )
    g.add_conditional_edges(
        "reflect", route_after_reflect, {"research_more": "researcher", "answer": "responder"}
    )
    g.add_edge("recall", "responder")
    g.add_edge("responder", END)
    return g.compile(checkpointer=checkpointer)


def open_checkpointer(db_path: Path) -> SqliteSaver:
    """SQLite checkpointer: the full state of every thread survives program restarts."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    return SqliteSaver(conn)


def list_threads(saver: SqliteSaver) -> list[str]:
    """Thread ids that have saved state, most recently used first."""
    saver.setup()
    rows = saver.conn.execute(
        "SELECT thread_id, MAX(rowid) AS r FROM checkpoints GROUP BY thread_id ORDER BY r DESC"
    ).fetchall()
    return [r[0] for r in rows]


def run_config(thread_id: str) -> dict:
    """Config for one conversation thread (the recursion limit bounds any runaway loop)."""
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}

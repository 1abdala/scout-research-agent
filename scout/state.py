"""The graph state: everything the agent knows, saved after every node by the checkpointer.

Some fields describe the *conversation* and live for the whole thread (messages, sources,
findings, errors). Others are *scratch space for the current question* and are reset by the
``intake`` node at the start of every turn (plan, step index, research round, tool-call log).
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

ToolName = Literal["web_search", "wikipedia", "search_documents"]
Route = Literal["research", "memory", "chat"]


class Source(TypedDict):
    """A citable source. ``id`` is stable for the whole thread (S1, S2, ...)."""

    id: str
    title: str
    url: str
    tool: str


class Finding(TypedDict):
    """One piece of evidence, always linked to a source id."""

    source_id: str
    text: str
    step_id: int
    turn: int


class PlanStep(TypedDict):
    """One sub-question of the research plan."""

    id: int
    question: str
    tool: str
    query: str
    status: Literal["pending", "done", "failed"]
    attempts: int


class ErrorNote(TypedDict):
    turn: int
    where: str
    message: str


def merge_sources(left: dict[str, Source], right: dict[str, Source]) -> dict[str, Source]:
    """Reducer: sources from new tool results are added to the thread-wide registry."""
    return {**(left or {}), **(right or {})}


class ResearchState(TypedDict, total=False):
    # --- conversation-level memory (kept across turns and across program restarts)
    messages: Annotated[list[AnyMessage], add_messages]  # user turns + final answers
    sources: Annotated[dict[str, Source], merge_sources]  # S-id -> source
    findings: Annotated[list[Finding], operator.add]  # all evidence ever collected
    errors: Annotated[list[ErrorNote], operator.add]  # handled problems, shown to the user
    turn: int

    # --- per-question working state (reset by intake each turn)
    question: str  # the user's message rewritten as a standalone question
    route: Route  # decided by intake: new research, answer from memory, or small talk
    plan: list[PlanStep]
    step_index: int
    research_round: int  # how many plan -> research -> review cycles so far
    research_messages: Annotated[list[AnyMessage], add_messages]  # tool-calling log
    review_notes: str  # what the reviewer said was missing (shown in the trace)
    recalled: list[Finding]  # memory route: earlier findings relevant to this question
    review_plan: bool  # human-in-the-loop: pause after planning so the user can edit the plan
    plan_feedback: str  # the user's change request for the plan, if any

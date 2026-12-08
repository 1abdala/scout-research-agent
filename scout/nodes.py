"""The graph's nodes.

Flow for one user message (see ``graph.py`` for the wiring and README for the diagram)::

    intake ──research──▶ planner ─▶ [review_plan] ─▶ researcher ─▶ tools ─▶ record ─┐
       │                                               ▲                           │
       │                                               └──── next step ◀───────────┤
       │                                               ▲                           ▼
       │                                               └──── more steps ◀──── reflect
       └──memory / chat──────────────────────────────────────────────▶ responder ◀─┘

Every node returns only the state keys it changes; LangGraph merges them using the reducers
declared in ``state.py`` and the checkpointer saves the result after each node.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from scout import prompts
from scout.config import Settings
from scout.llm import ask_json, ask_text, clean_text
from scout.state import Finding, PlanStep, ResearchState, Source
from scout.tools import FALLBACK_TOOL
from scout.tools.documents import KnowledgeBase

TOOL_NAMES = ("web_search", "wikipedia", "search_documents")
MAX_INPUT_CHARS = 2000
_CITATION = re.compile(r"\[(S\d+)\]")
_GREETING = re.compile(r"^(hi|hello|hey|thanks|thank you|thx|bye|good (morning|evening))\b", re.I)
_MEMORY_HINT = re.compile(
    r"\b(summari[sz]e|recap|you (said|found|mentioned)|earlier|so far|which source|"
    r"what sources|list (the )?sources|compare (them|those|these)|of those|of these)\b",
    re.I,
)
_ABOUT_ASSISTANT = re.compile(
    r"\b(who|what) are you\b|\bwhat can you do\b|\bhow do you work\b|\bscout\b|^help\b", re.I
)


def is_small_talk(text: str) -> bool:
    """Greetings, thanks, or questions about the assistant itself (the only "chat" inputs)."""
    t = text.strip()
    return bool((_GREETING.match(t) and len(t.split()) <= 6) or _ABOUT_ASSISTANT.search(t))


_INTERNAL_HINT = re.compile(r"\b(our|we|internal|company|plant|line \d|factory)\b", re.I)
_INTERNAL_WORDS = re.compile(
    r"\b(our|we|internal|company'?s?|plant|factory|line \d+|last quarter|q[1-4]( \d{4})?)\b", re.I
)


# --------------------------------------------------------------------------- LLM output schemas
class IntakeDecision(BaseModel):
    route: str = Field(pattern="^(research|memory|chat)$")
    standalone_question: str
    reason: str = ""


class StepModel(BaseModel):
    question: str
    tool: str
    query: str


class PlanModel(BaseModel):
    steps: list[StepModel] = Field(min_length=1)


class ReviewModel(BaseModel):
    sufficient: bool
    missing: str = ""
    new_steps: list[StepModel] = []


# --------------------------------------------------------------------------- helpers
def _text(msg: BaseMessage) -> str:
    return clean_text(msg.content)


def _history(messages: list[BaseMessage], limit: int = 6, chars: int = 500) -> str:
    """Recent conversation as plain text for prompts."""
    lines = []
    for m in messages[-limit:]:
        who = "User" if isinstance(m, HumanMessage) else "Assistant"
        lines.append(f"{who}: {_text(m)[:chars]}")
    return "\n".join(lines) or "(no earlier messages)"


def _keywords(question: str) -> str:
    """A crude keyword query from a question (used when no LLM is available)."""
    q = question.strip().rstrip("?")
    q = re.sub(
        r"^(what|how|why|when|who|which|where|can|tell me( about)?|explain)\b\s*", "", q, flags=re.I
    )
    q = re.sub(r"^(is|are|was|were|does|do)\b\s*", "", q, flags=re.I)  # what is X -> X
    return q[:120] or question[:120]


def split_question(question: str) -> list[str]:
    """Split a compound question ("What caused X, and what is Y?") into its parts."""
    parts = re.split(
        r"\?|[,;]?\s+and\s+(?=(?:what|how|why|which|who|where|when|is|are|can|"
        r"does|do)\b)",
        question,
        flags=re.I,
    )
    return [p.strip(" ,;") for p in parts if p and len(p.strip(" ,;").split()) >= 2] or [question]


def _clean_step(step: StepModel | dict, idx: int, default_query: str) -> PlanStep:
    s = step.model_dump() if isinstance(step, BaseModel) else step
    tool = s.get("tool", "") if s.get("tool") in TOOL_NAMES else "web_search"
    query = (s.get("query") or "").strip() or default_query
    question = (s.get("question") or "").strip() or query
    return {
        "id": idx,
        "question": question,
        "tool": tool,
        "query": query[:200],
        "status": "pending",
        "attempts": 0,
    }


def public_query(query: str) -> str:
    """Remove internal words from a query meant for the public web ("" if nothing is left).

    "fix OEE drop on our Line 3 last quarter" -> "fix OEE drop".
    """
    q = " ".join(_INTERNAL_WORDS.sub(" ", query).split())
    q = re.sub(r"\s+([,;:])", r"\1", q)  # "drop on , cause" -> "drop on, cause"
    q = re.sub(r"\b(on|in|at|of|for|to|the|a|an|and|with)\b\s*[,;:]", "", q, flags=re.I)
    q = re.sub(r"(\s+\b(on|in|at|of|for|to|the|a|an|and|with)\b)+$", "", q, flags=re.I)
    q = " ".join(q.strip(" ,;:").split())
    return q if len(q.split()) >= 2 else ""


def tidy_steps(
    steps: list[PlanStep], max_steps: int, existing: list[PlanStep] | None = None
) -> list[PlanStep]:
    """Clean an LLM-made plan before it runs.

    * Public searches (web/wikipedia) lose internal words such as "our" or "Line 3": the public
      web knows nothing about our Line 3, and these words only make results worse. A public
      step that is *only* about internal things becomes a search_documents step.
    * Near-duplicate steps (same tool, mostly the same words as an earlier step) are dropped.
    """
    from scout.tools.documents import tokenize

    kept: list[PlanStep] = []
    previous = list(existing or [])
    for s in steps:
        s = dict(s)  # type: ignore[assignment]
        if s["tool"] != "search_documents" and _INTERNAL_HINT.search(s["query"]):
            public = public_query(s["query"])
            if public:
                s["query"] = public
            else:
                s["tool"] = "search_documents"
        words = set(tokenize(s["query"]))
        duplicate = any(
            p["tool"] == s["tool"]
            and len(words & set(tokenize(p["query"])))
            / max(len(words | set(tokenize(p["query"]))), 1)
            >= 0.6
            for p in previous + kept
        )
        if not duplicate:
            kept.append(s)  # type: ignore[arg-type]
    start = len(existing or [])
    return [{**s, "id": start + i} for i, s in enumerate(kept[:max_steps])]  # type: ignore[misc]


def attribute_sources(
    answer: str, evidence: dict[str, str], min_overlap: int = 3, limit: int = 6
) -> list[str]:
    """Guess which evidence an uncited answer used: sources sharing the most content words
    with the answer (at least ``min_overlap``). Falls back to the top 3 by overlap."""
    from scout.tools.documents import tokenize

    words = set(tokenize(answer))
    scored = sorted(
        ((len(words & set(tokenize(txt))), sid) for sid, txt in evidence.items()),
        key=lambda x: (-x[0], int(x[1][1:])),
    )
    picked = [sid for n, sid in scored if n >= min_overlap][:limit]
    return picked or [sid for _, sid in scored[:3]]


def finalize_citations(
    answer: str, sources: dict[str, Source], evidence: dict[str, str]
) -> tuple[str, list[str], int]:
    """Citation guard: drop citations to unknown sources and append the sources list.

    ``evidence`` maps source id -> the evidence text the model saw. Returns
    ``(final_text, cited_ids, n_removed)``. If the model cited nothing although it had
    evidence, the sources that overlap most with the answer are listed (and the answer says
    so), so the user can still check it.
    """
    removed = 0

    def _keep(m: re.Match) -> str:
        nonlocal removed
        if m.group(1) in sources:
            return m.group(0)
        removed += 1
        return ""

    text = _CITATION.sub(_keep, answer).strip()
    cited = list(dict.fromkeys(_CITATION.findall(text)))
    if not cited and evidence:
        cited = attribute_sources(text, evidence)
        text += (
            "\n\n_(No inline citations from the model; sources below were matched to the "
            "answer by word overlap.)_"
        )
    if cited:
        order = sorted(cited, key=lambda s: int(s[1:]))
        lines = [f"- [{sid}] {sources[sid]['title']} — {sources[sid]['url']}" for sid in order]
        text += "\n\n**Sources**\n" + "\n".join(lines)
    return text, cited, removed


# --------------------------------------------------------------------------- the agent
class ResearchAgent:
    """Holds the dependencies (settings, LLM, tools) and exposes one method per graph node."""

    def __init__(
        self, settings: Settings, llm: BaseChatModel | None, tools: list[BaseTool]
    ) -> None:
        self.settings = settings
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.llm_with_tools = None
        if llm is not None:
            try:
                self.llm_with_tools = llm.bind_tools(tools)
            except (NotImplementedError, AttributeError):  # model without tool calling
                self.llm_with_tools = None
        self.kb = KnowledgeBase(settings.knowledge_base)

    # ---------------------------------------------------------------- 1. intake / router
    def intake(self, state: ResearchState) -> dict[str, Any]:
        """Validate the message, resolve follow-ups and choose a route."""
        turn = state.get("turn", 0) + 1
        errors: list[dict] = []
        messages = state.get("messages", [])
        user_text = _text(messages[-1]) if messages else ""
        reset = {  # per-question scratch space starts empty every turn
            "turn": turn,
            "plan": [],
            "step_index": 0,
            "research_round": 0,
            "research_messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
            "review_notes": "",
            "plan_feedback": "",
            "recalled": [],
        }
        if not user_text.strip():
            errors.append({"turn": turn, "where": "intake", "message": "empty message"})
            return {**reset, "route": "chat", "question": "", "errors": errors}
        if len(user_text) > MAX_INPUT_CHARS:
            errors.append(
                {
                    "turn": turn,
                    "where": "intake",
                    "message": f"message truncated to {MAX_INPUT_CHARS} characters",
                }
            )
            user_text = user_text[:MAX_INPUT_CHARS]

        have_memory = bool(state.get("findings"))
        known = ", ".join(s["title"] for s in list(state.get("sources", {}).values())[-12:])
        decision = ask_json(
            self.llm,
            prompts.INTAKE,
            f"Conversation so far:\n{_history(messages[:-1])}\n\n"
            f"Sources already collected: {known or '(none yet)'}\n\n"
            f"Latest user message: {user_text}",
            IntakeDecision,
            errors,
            "intake",
            turn,
        )
        if decision is None:  # rule-based fallback
            if _GREETING.match(user_text) and len(user_text.split()) <= 5:
                route = "chat"
            elif have_memory and _MEMORY_HINT.search(user_text):
                route = "memory"
            else:
                route = "research"
            question = user_text
            prev = state.get("question")
            if (
                route == "research"
                and prev
                and len(user_text.split()) <= 15
                and re.search(r"\b(it|its|they|them|those|these|that|this)\b", user_text, re.I)
            ):
                question = f"{user_text} (context: {prev})"
        else:
            route, question = decision.route, decision.standalone_question.strip() or user_text
        if route == "memory" and not have_memory:
            route = "research"  # nothing to remember yet
        if have_memory and route == "research" and _MEMORY_HINT.search(user_text):
            # Guardrail: "summarise what you found so far" is about the saved findings; new
            # searches would only add noise (a small model re-researched it in a demo run).
            route = "memory"
            errors.append(
                {
                    "turn": turn,
                    "where": "intake",
                    "message": "summary of earlier findings: answered from memory",
                }
            )
        if route == "chat" and not is_small_talk(user_text):
            # Guardrail: factual questions must be researched and cited, never answered from the
            # model's own memory (a small model routed "What does a WMS do?" to chat).
            route = "research"
            errors.append(
                {
                    "turn": turn,
                    "where": "intake",
                    "message": "factual question re-routed from chat to research",
                }
            )
        return {**reset, "route": route, "question": question, "errors": errors}

    # ---------------------------------------------------------------- 1b. recall (memory route)
    def recall(self, state: ResearchState) -> dict[str, Any]:
        """Pick the saved findings most relevant to a follow-up question (no tool calls).

        Findings are ranked by word overlap with the question, with a small bonus for recent
        turns; summary-style questions ("summarise", "so far") take a spread of everything.
        """
        from scout.tools.documents import tokenize

        findings = state.get("findings", [])
        sources = state.get("sources", {})
        q = set(tokenize(state["question"]))
        summary = bool(
            re.search(r"summar|recap|so far|everything|sources", state["question"], re.I)
        )
        turn = state["turn"]

        def score(f: Finding) -> float:
            words = set(
                tokenize(f["text"] + " " + sources.get(f["source_id"], {}).get("title", ""))
            )
            return len(q & words) + 0.5 * (f["turn"] == turn - 1) + (1.0 if summary else 0.0)

        ranked = sorted(findings, key=score, reverse=True)
        picked, seen = [], set()
        for f in ranked:
            if f["source_id"] not in seen:
                picked.append(f)
                seen.add(f["source_id"])
            if len(picked) == 10:
                break
        return {"recalled": picked}

    # ---------------------------------------------------------------- 2. planner
    def planner(self, state: ResearchState) -> dict[str, Any]:
        """Split the question into sub-questions, each with a suggested tool and query."""
        question, turn = state["question"], state["turn"]
        errors: list[dict] = []
        feedback = state.get("plan_feedback", "")
        user = f"Question: {question}"
        if feedback:
            user += f"\n\nThe user reviewed your previous plan and asked: {feedback}"
        plan = ask_json(
            self.llm,
            prompts.PLANNER.format(max_steps=self.settings.max_steps_per_round),
            user,
            PlanModel,
            errors,
            "planner",
            turn,
        )
        kw = _keywords(question)
        if plan is not None:
            steps = [
                _clean_step(s, i, kw)
                for i, s in enumerate(plan.steps[: self.settings.max_steps_per_round])
            ]
        else:  # rule-based plan: one or two steps per part of the question
            raw = []
            for part in split_question(question):
                pkw = _keywords(part)
                if _INTERNAL_HINT.search(part):
                    raw.append({"question": part, "tool": "search_documents", "query": pkw})
                else:
                    raw.append({"question": part, "tool": "wikipedia", "query": pkw})
                    raw.append({"question": part, "tool": "web_search", "query": pkw})
            raw = raw[: self.settings.max_steps_per_round]
            steps = [_clean_step(s, i, kw) for i, s in enumerate(raw)]

        # Guardrail: questions about internal data must search the internal documents, even if
        # the LLM forgot (small models often plan only web searches, or rewrite "our" as "your").
        messages = state.get("messages", [])
        original = _text(messages[-1]) if messages else question
        internal = next((p for p in split_question(original) if _INTERNAL_HINT.search(p)), None)
        if internal and not any(s["tool"] == "search_documents" for s in steps):
            doc_step = _clean_step(
                {"question": internal, "tool": "search_documents", "query": _keywords(internal)},
                0,
                kw,
            )
            steps = [doc_step, *steps]
            errors.append(
                {
                    "turn": turn,
                    "where": "planner",
                    "message": "added a search_documents step (question is about internal data)",
                }
            )
        steps = tidy_steps(steps, self.settings.max_steps_per_round)
        return {"plan": steps, "step_index": 0, "research_round": 1, "errors": errors}

    # ---------------------------------------------------------------- 2b. human review (optional)
    def review_plan(self, state: ResearchState) -> Command:
        """Pause the graph (LangGraph ``interrupt``) and let the user approve or change the plan.

        The pause is saved by the checkpointer, so the user can even answer after a restart.
        """
        answer = interrupt({"question": state["question"], "plan": state["plan"]})
        answer = str(answer or "").strip()
        if answer.lower() in {"", "y", "yes", "ok", "approve", "go"}:
            return Command(goto="researcher")
        return Command(goto="planner", update={"plan_feedback": answer})

    # ---------------------------------------------------------------- 3. researcher
    def researcher(self, state: ResearchState) -> dict[str, Any]:
        """Let the LLM pick the tool call for the current step (function calling).

        Falls back to the planner's suggestion if the model returns no usable tool call, and
        is skipped entirely on a retry (the fallback tool was already chosen by ``record``).
        """
        step = state["plan"][state["step_index"]]
        errors: list[dict] = []
        call = None
        if self.llm_with_tools is not None and step["attempts"] == 0:
            try:
                reply = self.llm_with_tools.invoke(
                    [
                        SystemMessage(prompts.RESEARCHER),
                        HumanMessage(
                            f"Overall question: {state['question']}\n"
                            f"Sub-question: {step['question']}\n"
                            f"Suggested tool: {step['tool']}\n"
                            f"Suggested query: {step['query']}"
                        ),
                    ]
                )
                for tc in getattr(reply, "tool_calls", []) or []:
                    q = (tc.get("args") or {}).get("query")
                    if tc.get("name") in self.tools and isinstance(q, str) and q.strip():
                        call = {"name": tc["name"], "args": {"query": q.strip()[:200]}}
                        break
            except Exception as exc:
                errors.append(
                    {
                        "turn": state["turn"],
                        "where": "researcher",
                        "message": f"tool selection by LLM failed: {exc}",
                    }
                )
        if call is None:
            call = {"name": step["tool"], "args": {"query": step["query"]}}
        if call["name"] != "search_documents" and _INTERNAL_HINT.search(call["args"]["query"]):
            # the LLM put internal words back into a public search: same clean-up as the plan
            call["args"]["query"] = public_query(call["args"]["query"]) or step["query"]
        msg = AIMessage(
            content="",
            tool_calls=[{**call, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}],
        )
        return {"research_messages": [msg], "errors": errors}

    # ---------------------------------------------------------------- 4. record evidence
    def record(self, state: ResearchState) -> dict[str, Any]:
        """Turn tool results into numbered sources + findings, or schedule a fallback tool."""
        msgs = state.get("research_messages", [])
        last_ai = max(i for i, m in enumerate(msgs) if isinstance(m, AIMessage))
        tool_msgs = [m for m in msgs[last_ai + 1 :] if isinstance(m, ToolMessage)]
        call = msgs[last_ai].tool_calls[0] if msgs[last_ai].tool_calls else None
        plan = [dict(s) for s in state["plan"]]
        i, turn = state["step_index"], state["turn"]
        step = plan[i]

        registry = dict(state.get("sources", {}))
        by_url = {s["url"]: sid for sid, s in registry.items()}
        new_sources: dict[str, Source] = {}
        findings: list[Finding] = []
        errors: list[dict] = []
        ok = False
        for tm in tool_msgs:
            content = _text(tm)
            if tm.status == "error" or content.startswith("Error"):
                errors.append(
                    {
                        "turn": turn,
                        "where": f"tool:{tm.name}",
                        "message": content.removeprefix("Error: ")[:300],
                    }
                )
                continue
            try:
                results = json.loads(content)["results"]
            except (json.JSONDecodeError, KeyError, TypeError):
                errors.append(
                    {
                        "turn": turn,
                        "where": f"tool:{tm.name}",
                        "message": "tool returned malformed output",
                    }
                )
                continue
            for r in results:
                sid = by_url.get(r["url"])
                if sid is None:
                    sid = f"S{len(registry) + len(new_sources) + 1}"
                    by_url[r["url"]] = sid
                    new_sources[sid] = {
                        "id": sid,
                        "title": r["title"],
                        "url": r["url"],
                        "tool": tm.name or (call or {}).get("name", ""),
                    }
                findings.append(
                    {"source_id": sid, "text": r["text"], "step_id": step["id"], "turn": turn}
                )
            ok = ok or bool(results)

        next_index = i + 1
        if ok:
            step["status"] = "done"
        else:
            step["attempts"] += 1
            fallback = FALLBACK_TOOL.get(step["tool"])
            if step["attempts"] < 2 and fallback:
                errors.append(
                    {
                        "turn": turn,
                        "where": "record",
                        "message": f"{step['tool']} failed for step {i + 1}; "
                        f"retrying with {fallback}",
                    }
                )
                step["tool"], step["status"] = fallback, "pending"
                next_index = i  # same step again, with the fallback tool
            else:
                step["status"] = "failed"
        plan[i] = step
        return {
            "plan": plan,
            "step_index": next_index,
            "sources": new_sources,
            "findings": findings,
            "errors": errors,
        }

    # ---------------------------------------------------------------- 5. reflect / self-review
    def reflect(self, state: ResearchState) -> dict[str, Any]:
        """Check the evidence; add follow-up steps if something important is missing."""
        turn, rnd = state["turn"], state.get("research_round", 1)
        current = [f for f in state.get("findings", []) if f["turn"] == turn]
        plan = list(state["plan"])
        if rnd >= self.settings.max_rounds:
            return {"review_notes": f"research budget reached ({rnd} round(s))"}
        errors: list[dict] = []
        review = ask_json(
            self.llm,
            prompts.REVIEWER,
            f"Question: {state['question']}\n\nEvidence:\n{self._evidence(state, current, 220)}",
            ReviewModel,
            errors,
            "reflect",
            turn,
        )
        kw = _keywords(state["question"])
        if review is None:  # rule-based: only dig further if nothing was found at all
            tried = {s["tool"] for s in plan}
            missing_tools = [t for t in ("wikipedia", "web_search") if t not in tried]
            review = ReviewModel(
                sufficient=bool(current) or not missing_tools,
                missing="" if current else "no evidence found yet",
                new_steps=[
                    StepModel(question=state["question"], tool=t, query=kw) for t in missing_tools
                ],
            )
        if review.sufficient or not review.new_steps:
            return {"review_notes": "evidence is sufficient", "errors": errors}
        extra = [_clean_step(s, len(plan) + j, kw) for j, s in enumerate(review.new_steps[:2])]
        extra = tidy_steps(extra, 2, existing=plan)
        if not extra:  # the reviewer only proposed searches we already did
            return {"review_notes": "no new searches to try; answering", "errors": errors}
        return {
            "plan": plan + extra,
            "research_round": rnd + 1,
            "errors": errors,
            "review_notes": f"missing: {review.missing or 'more detail'}",
        }

    # ---------------------------------------------------------------- 6. responder
    def responder(self, state: ResearchState) -> dict[str, Any]:
        """Write the final answer (with citation guard) and add it to the conversation."""
        turn, route = state["turn"], state.get("route", "research")
        messages = state.get("messages", [])
        errors: list[dict] = []
        if route == "chat":
            if not state.get("question"):
                text = "Please send a research topic or question, e.g. *How does a WMS work?*"
            else:
                text = ask_text(
                    self.llm,
                    [SystemMessage(prompts.CHAT), *messages[-6:]],
                    errors,
                    "responder",
                    turn,
                ) or (
                    "Hi! I'm Scout, a research assistant. Give me a topic and I'll plan the "
                    "research, search the web, Wikipedia and internal documents, and answer "
                    "with sources."
                )
            return {"messages": [AIMessage(text)], "errors": errors}

        if route == "research":
            findings = [f for f in state.get("findings", []) if f["turn"] == turn]
        else:  # memory: the findings chosen by the recall node
            findings = state.get("recalled") or state.get("findings", [])
        sources = state.get("sources", {})
        if not findings:
            notes = self._notes(state, errors)
            text = "I couldn't collect any evidence for this question, so I won't guess." + (
                f"\n\n{notes}" if notes else ""
            )
            return {"messages": [AIMessage(text)], "errors": errors}

        if self._is_internal(state):
            # internal questions: our own documents first, so the model anchors on them
            sources_ = state.get("sources", {})
            findings = sorted(
                findings,
                key=lambda f: (
                    not sources_.get(f["source_id"], {}).get("url", "").startswith("kb://")
                ),
            )
        evidence = self._evidence(state, findings, 450)
        answer = ask_text(
            self.llm,
            [
                SystemMessage(prompts.RESPONDER),
                HumanMessage(
                    f"Conversation so far:\n{_history(messages[:-1], 4, 600)}\n\n"
                    f"Question: {state['question']}\n\nEvidence:\n{evidence}"
                ),
            ],
            errors,
            "responder",
            turn,
        )
        if answer is None:  # extractive fallback: quote the evidence, cited
            answer = self._extractive_answer(state["question"], findings)
        evidence: dict[str, str] = {}
        for f in findings:
            evidence[f["source_id"]] = evidence.get(f["source_id"], "") + " " + f["text"]
        text, _, removed = finalize_citations(answer, sources, evidence)
        if removed:
            errors.append(
                {
                    "turn": turn,
                    "where": "responder",
                    "message": f"removed {removed} citation(s) to unknown sources",
                }
            )
        notes = self._notes(state, errors)
        if notes:
            text += f"\n\n{notes}"
        return {"messages": [AIMessage(text)], "errors": errors}

    # ---------------------------------------------------------------- shared helpers
    @staticmethod
    def _is_internal(state: ResearchState) -> bool:
        """Is the current question about the company's own data (judged on the user's words)?"""
        msgs = state.get("messages", [])
        human = [m for m in msgs if isinstance(m, HumanMessage)]
        text = _text(human[-1]) if human else state.get("question", "")
        return bool(_INTERNAL_HINT.search(text) or _INTERNAL_HINT.search(state.get("question", "")))

    @staticmethod
    def _evidence(
        state: ResearchState, findings: list[Finding], chars: int, limit: int = 10
    ) -> str:
        sources = state.get("sources", {})
        seen, lines = set(), []
        for f in findings:
            key = (f["source_id"], f["text"][:80])
            if key in seen:
                continue
            seen.add(key)
            title = sources.get(f["source_id"], {}).get("title", "")
            snippet = " ".join(f["text"].split())[:chars]
            lines.append(f"[{f['source_id']}] {title}: {snippet}")
            if len(lines) == limit:
                break
        return "\n".join(lines) or "(none)"

    @staticmethod
    def _extractive_answer(question: str, findings: list[Finding]) -> str:
        out = [
            f"Here is what I found about **{_keywords(question)}** (extractive summary, "
            "no language model was available):",
            "",
        ]
        seen = set()
        for f in findings:
            if f["source_id"] in seen:
                continue
            seen.add(f["source_id"])
            flat = re.sub(r"(^|\n)\s*(?:[-*•]|\d+\.)\s+", " ", f["text"])  # drop list markers
            sentences = re.split(r"(?<=[.!?])\s+", " ".join(flat.split()))
            out.append(f"- {' '.join(sentences[:2])[:400]} [{f['source_id']}]")
            if len(seen) == 6:
                break
        return "\n".join(out)

    @staticmethod
    def _notes(state: ResearchState, new_errors: list[dict]) -> str:
        """Problems handled during this turn, phrased for the user (deduplicated)."""
        turn = state.get("turn", 0)
        items = [e for e in state.get("errors", []) + new_errors if e["turn"] == turn]
        msgs = list(dict.fromkeys(f"{e['where']}: {e['message']}" for e in items))
        if not msgs:
            return ""
        return "**Notes** (handled automatically)\n" + "\n".join(f"- {m}" for m in msgs[:5])

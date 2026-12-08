"""Test doubles: a scripted chat model and fake tools (no network, no real LLM)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool

from scout import prompts
from scout.tools import ToolError

ROLE_OF = {
    prompts.INTAKE: "intake",
    prompts.RESEARCHER: "researcher",
    prompts.REVIEWER: "reviewer",
    prompts.RESPONDER: "responder",
    prompts.CHAT: "chat",
}


def role_of(messages: list[BaseMessage]) -> str:
    system = messages[0].content if messages and isinstance(messages[0], SystemMessage) else ""
    if system.startswith("You plan research"):
        return "planner"
    return ROLE_OF.get(system, "unknown")


class ScriptedLLM(BaseChatModel):
    """Answers by role (detected from the system prompt). ``script[role]`` is either a string,
    an ``AIMessage``, or a callable ``(messages) -> str | AIMessage``. Records every call."""

    script: dict[str, Any] = {}
    calls: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedLLM:
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        role = role_of(messages)
        self.calls.append(role)
        out = self.script.get(role, "")
        if isinstance(out, Exception):
            raise out
        if callable(out) and not isinstance(out, AIMessage):
            out = out(messages)
        msg = out if isinstance(out, AIMessage) else AIMessage(content=str(out))
        return ChatResult(generations=[ChatGeneration(message=msg)])


class BrokenLLM(ScriptedLLM):
    """Every call fails, like an unreachable endpoint."""

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.calls.append(role_of(messages))
        raise ConnectionError("connection refused")


def make_fake_tools(
    fail: set[str] | None = None, counter: dict[str, int] | None = None
) -> list[BaseTool]:
    """Three tools with the real names; each returns two deterministic results."""
    fail = fail or set()
    counter = counter if counter is not None else {}

    def results(name: str, query: str) -> str:
        counter[name] = counter.get(name, 0) + 1
        if name in fail:
            raise ToolError(f"{name} unavailable (test)")
        slug = query.lower().replace(" ", "-")[:30]
        return json.dumps(
            {
                "query": query,
                "results": [
                    {
                        "title": f"{name} result A for {query}",
                        "url": f"https://{name}.test/{slug}/a",
                        "text": f"Fact A about {query}. It is important.",
                    },
                    {
                        "title": f"{name} result B for {query}",
                        "url": f"https://{name}.test/{slug}/b",
                        "text": f"Fact B about {query}. It is also relevant.",
                    },
                ],
            }
        )

    @tool
    def web_search(query: str) -> str:
        """Search the web."""
        return results("web_search", query)

    @tool
    def wikipedia(query: str) -> str:
        """Look up Wikipedia."""
        return results("wikipedia", query)

    @tool
    def search_documents(query: str) -> str:
        """Search internal documents."""
        return results("search_documents", query)

    return [web_search, wikipedia, search_documents]


def tool_call(name: str, query: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": {"query": query}, "id": "call_test", "type": "tool_call"}
        ],
    )


def json_reply(obj: dict) -> Callable[[list[BaseMessage]], str]:
    return lambda _m: "Sure! ```json\n" + json.dumps(obj) + "\n```"

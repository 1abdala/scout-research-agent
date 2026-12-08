"""LLM access with graceful degradation.

Every LLM call in the graph goes through :func:`ask_json` or :func:`ask_text`. Both return
``None`` instead of raising when the model is unreachable or answers with something unusable,
and they log the problem into the state's ``errors``. Each node then falls back to a simple
rule-based behaviour, so a flaky model (or no model at all) degrades the answer instead of
crashing the conversation.
"""

from __future__ import annotations

import json
import re
from typing import TypeVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from scout.config import Settings

T = TypeVar("T", bound=BaseModel)
_THINK = re.compile(r"<think>.*?</think>", re.S)


def build_llm(settings: Settings) -> BaseChatModel | None:
    """Create the chat model, or ``None`` in offline mode.

    Any OpenAI-compatible endpoint works: OpenAI, Groq, OpenRouter, Ollama, llama.cpp, vLLM.
    """
    if settings.offline:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        temperature=0,
        timeout=settings.llm_timeout,
        max_retries=1,
    )


def clean_text(content: object) -> str:
    """Message content as plain text, without ``<think>`` blocks some local models emit."""
    if isinstance(content, list):  # some providers return content blocks
        content = "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return _THINK.sub("", str(content)).strip()


def extract_json(text: str) -> dict | None:
    """Find the first JSON object in ``text`` (handles ```json fences and chatty prefixes)."""
    text = clean_text(text)
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def ask_json(
    llm: BaseChatModel | None,
    system: str,
    user: str,
    schema: type[T],
    errors: list[dict],
    where: str,
    turn: int = 0,
) -> T | None:
    """Ask for a JSON object matching ``schema``; one repair attempt; ``None`` on failure."""
    if llm is None:
        return None
    prompt = user
    for attempt in range(2):
        try:
            reply = llm.invoke([SystemMessage(system), HumanMessage(prompt)])
        except Exception as exc:  # network, auth, timeout, rate limit ...
            errors.append({"turn": turn, "where": where, "message": f"LLM call failed: {exc}"})
            return None
        data = extract_json(str(reply.content))
        try:
            if data is None:
                raise ValueError("no JSON object found")
            return schema.model_validate(data)
        except (ValidationError, ValueError) as exc:
            prompt = (
                f"{user}\n\nYour previous reply was not valid JSON for the schema ({exc}). "
                "Reply with ONLY the JSON object."
            )
            if attempt == 1:
                errors.append(
                    {
                        "turn": turn,
                        "where": where,
                        "message": "LLM reply was not valid JSON; used rule-based fallback",
                    }
                )
    return None


def ask_text(
    llm: BaseChatModel | None,
    messages: list[BaseMessage],
    errors: list[dict],
    where: str,
    turn: int = 0,
) -> str | None:
    """Free-text completion; ``None`` (and an error note) if the call fails or is empty."""
    if llm is None:
        return None
    try:
        text = clean_text(llm.invoke(messages).content)
    except Exception as exc:
        errors.append({"turn": turn, "where": where, "message": f"LLM call failed: {exc}"})
        return None
    return text or None

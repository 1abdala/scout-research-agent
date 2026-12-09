# 🔭 Scout: a LangGraph research assistant agent

Scout takes a research question, **plans** it, calls **tools** (web search, Wikipedia and a
company's internal documents), **reviews** its own evidence, and answers **with sources**. Every
conversation is saved, so follow-up questions work across turns and across program restarts.

It is built for a manufacturing setting: it can combine the public web with internal plant
documents (downtime reports, warehouse SOPs, MES notes). A synthetic sample factory is included,
so you can try questions like *"What caused the OEE drop on our Line 3, and what proven method
could fix it?"*

## Features

| Requirement | How Scout does it |
|---|---|
| Research topic as input | CLI (`python -m scout`), one-shot `--ask`, or `graph.invoke(...)` from Python |
| ≥ 2 tools | `web_search` (DuckDuckGo), `wikipedia` (Wikipedia API), `search_documents` (BM25 over `knowledge_base/`, Markdown/TXT/PDF) |
| Tool / function calling | Tools are LangChain `@tool`s; the **researcher** node lets the LLM choose the tool and query via `bind_tools`; LangGraph's `ToolNode` executes the call |
| ≥ 3 nodes | 9 nodes: `intake`, `recall`, `planner`, `review_plan`, `researcher`, `tools`, `record`, `reflect`, `responder` |
| Conditional edges | 5 decision points: intake route, plan review on/off, tool call or not, next step or done, research more or answer |
| State management | Typed `ResearchState` with reducers (messages, source registry, findings, errors) plus per-question scratch state reset each turn |
| State persistence | `SqliteSaver` checkpointer, one `thread_id` per conversation; quit, restart, `--thread <id>`, continue |
| Sources | Numbered, thread-wide source registry (`[S1]`, `[S2]`…); a **citation guard** removes citations to sources that don't exist and appends the source list |
| Error handling | Failing tool → automatic retry with a fallback tool; LLM down or bad JSON → rule-based fallback per node; empty input; no evidence → honest "I won't guess"; recursion limit |
| Extras | Human-in-the-loop plan review (`interrupt`/`Command(resume=...)`), self-review loop, Supports local LLM inference through Ollama, or remote inference through, works with **no LLM at all** |

## Architecture

![LangGraph graph](docs/graph.png)

```mermaid
flowchart TD
    START([user message]) --> intake
    intake -- "research" --> planner
    intake -- "memory" --> recall["recall<br/>(pick relevant saved findings)"]
    recall --> responder
    intake -- "chat" --> responder
    planner -- "review on" --> review_plan{{"review_plan<br/>(interrupt: human approves/edits plan)"}}
    planner -- "review off" --> researcher
    review_plan -- "approved" --> researcher
    review_plan -- "change request" --> planner
    researcher -- "tool call" --> tools["tools (ToolNode)<br/>web_search · wikipedia · search_documents"]
    researcher -- "no call" --> record
    tools --> record
    record -- "next step / retry with fallback tool" --> researcher
    record -- "plan done" --> reflect
    reflect -- "evidence missing (max 2 rounds)" --> researcher
    reflect -- "enough evidence" --> responder
    responder --> END([answer with sources])
    subgraph state["ResearchState (saved after every node by SqliteSaver)"]
        direction LR
        m[messages] ~~~ s["sources S1..Sn"] ~~~ f[findings] ~~~ e[errors] ~~~ p["plan / step / round"]
    end
```

| Node | Job |
|---|---|
| `intake` | Validates input, rewrites follow-ups into standalone questions ("that method" → "SMED"), picks a route |
| `recall` | Memory route: ranks the findings saved in earlier turns by relevance to the follow-up (no tool calls) |
| `planner` | Splits the question into 1–4 sub-questions, each with a tool and a query; guardrails add an internal-docs step when the question is about "our" data and drop duplicate steps |
| `review_plan` | Optional pause (`--review-plan`): the user approves the plan or asks for changes |
| `researcher` | Function calling: the LLM picks the tool and refines the query; falls back to the planner's suggestion if the model returns no usable call |
| `tools` | LangGraph `ToolNode`; exceptions become error messages instead of crashes |
| `record` | Turns results into numbered sources + findings; on failure schedules a fallback tool for the same step |
| `reflect` | Self-review: is the evidence enough? If not, adds up to 2 steps (bounded by `SCOUT_MAX_ROUNDS`) |
| `responder` | Writes the answer from evidence only, with `[S#]` citations; the citation guard checks them |

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/1abdala/scout-research-agent.git
cd scout-research-agent
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env                                   # then pick an LLM (below)
```

**Choose an LLM** in `.env`. Anything with an OpenAI-compatible API works:

| Option | `.env` |
|---|---|
| Local and free: [Ollama](https://ollama.com) (`ollama pull qwen2.5:3b`) | `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:3b`, `LLM_API_KEY=ollama` |
| OpenAI | `LLM_BASE_URL=https://api.openai.com/v1`, `LLM_MODEL=gpt-4o-mini`, `LLM_API_KEY=sk-...` |
| Groq (free tier) | `LLM_BASE_URL=https://api.groq.com/openai/v1`, `LLM_MODEL=llama-3.3-70b-versatile`, `LLM_API_KEY=gsk_...` |
| No LLM | `LLM_MODEL=offline` (rule-based plan + extractive cited answer) |

Web search and Wikipedia need no API keys.

## Usage

```bash
python -m scout                          # chat; conversation "default"
python -m scout --thread factory         # start or resume the conversation "factory"
python -m scout --review-plan            # approve/edit each research plan first
python -m scout --ask "What is SMED?"    # one question, then exit
bash scripts/demo.sh                     # the scripted 4-turn demo (see below)
```

In the chat: `/sources`, `/history`, `/state`, `/threads`, `/thread <name>`, `/review on|off`,
`/help`, `/quit`.

Example session (trace lines show what each node did):

```
You: What caused the OEE drop on our Line 3 last quarter, and what proven method could fix it?
🧭 intake   route=research
🗺  planner  3 step(s)
     1. search_documents  “OEE drop Line 3 last quarter”
     2. wikipedia  “single minute exchange of die”
     3. web_search  “SMED changeover reduction case study”
🔎 researcher calls search_documents("OEE drop Line 3 causes")
🛠  tools     search_documents → 5 result(s)
📌 record    +5 source(s): S1, S2, S3, S4, S5
...
🧐 reflect   evidence is sufficient
✍  responder writing the answer
```

## Demo

`scripts/demo.sh` runs four turns, **each in a new process** (so turns 2–4 only work because the
state is persisted):

1. A multi-step question that needs internal documents *and* public sources.
2. A follow-up with a pronoun ("that method"), rewritten using the saved conversation.
3. "Summarise what you found", answered **from memory** with no new tool calls.
4. Web search forced down (`SCOUT_SIMULATE_WEB_FAILURE=1`): the agent reports the failure,
   switches to Wikipedia and still answers with sources.

**Video:** [`docs/demo.mp4`](docs/demo.mp4) (≈2 min). It is a real recording of
`scripts/demo.sh` (`docs/demo.cast` is the raw asciinema file). The time spent waiting for the
model is shortened, and each answer is held on screen so it can be read
(`scripts/pace_cast.py` changes only timing, never output).

It runs on a **1.5B-parameter local model (qwen2.5:1.5b via Ollama) on a 2-vCPU, 4 GB RAM
cloud VM with no GPU and no paid API**. In real time each turn takes about 1–2 minutes. A model
this small makes visible mistakes:

- **Turn 2 contains an unsupported claim:** "typically takes 3–4 weeks" does not appear in any
  collected source (checked against the saved findings). The citation guard only verifies that
  cited sources *exist*, not that they *support* the sentence; see "What I'd improve" in
  `WRITEUP.md`.
- It cites in bulk (`[S1][S2][S3][S4][S5]`), including an irrelevant Wikipedia hit ("One-drop
  rule", returned for the query "OEE drop").
- In turn 3 it writes its own extra, messy source list above the clean one added by the
  citation guard.

The graph, tools, persistence and error handling are identical with a larger model
(GPT-4o-mini, Llama-3.3-70B); only `.env` changes.

## Tests

```bash
pytest -q        # 38 tests, ~2 s, no network and no LLM needed
ruff check .
```

The graph tests use a scripted fake LLM and fake tools. They cover the full research flow,
LLM-chosen tool calls, the self-review loop, memory follow-ups (no new tool calls), persistence
across a "restart" (new SQLite connection and new graph object), tool-failure fallback, all
tools failing, an unreachable LLM, invalid JSON from the LLM, empty input, the internal-data and
chat-routing guardrails, and the human-in-the-loop interrupt/resume.

## Project layout

```
scout/
  graph.py        graph wiring, conditional-edge functions, SQLite checkpointer
  nodes.py        the node implementations (+ guardrails, citation guard)
  state.py        ResearchState and reducers
  llm.py          OpenAI-compatible client, JSON parsing, graceful fallbacks
  prompts.py      system prompts
  tools/          web_search + wikipedia (web.py), BM25 document search (documents.py)
  cli.py          interactive CLI with live trace
knowledge_base/   synthetic internal documents of a fictional plant (replace with your own)
scripts/          demo.sh, draw_graph.py
tests/            pytest suite with fake LLM and tools
WRITEUP.md        design write-up (architecture, decisions, trade-offs, challenges)
```

The documents in `knowledge_base/` are **synthetic sample data** about a fictional company,
written for this demo.

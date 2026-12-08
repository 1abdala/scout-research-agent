# Scout: design write-up

*Research assistant agent built with LangGraph. AI Engineer Intern pre-task.*

## 1. Architecture

![graph](docs/graph.png)

Scout is one `StateGraph` with 9 nodes. A user message enters at **intake**, which validates it,
rewrites follow-ups into a standalone question and chooses one of three routes:

- **research**: `planner` → (`review_plan`) → `researcher` ⇄ `tools` → `record` → `reflect` → `responder`
- **memory**: `recall` → `responder` (follow-ups answered from saved findings, no tool calls)
- **chat**: `responder` (greetings, questions about the assistant)

The research loop runs one plan step at a time. `researcher` asks the LLM (function calling via
`bind_tools`) which tool to use and with what query. LangGraph's `ToolNode` executes the call.
`record` stores the results as numbered sources and findings. Two conditional edges control the
loop: `record` decides between "next step" and "plan done", and `reflect` (a self-review)
decides between "research more" (up to `SCOUT_MAX_ROUNDS`) and "answer". `responder` writes the
answer only from the collected evidence, with `[S#]` citations.

**State.** `ResearchState` is a `TypedDict` with two kinds of fields:

- *Conversation memory*, kept for the whole thread through reducers: `messages`
  (`add_messages`), `sources` (a merged registry, so `S3` means the same source in every turn),
  `findings` and `errors` (appended).
- *Per-question scratch space*, reset by `intake` each turn: `plan`, `step_index`,
  `research_round`, `recalled`, and `research_messages`. The tool-call log is kept in its own
  message list (`ToolNode(messages_key="research_messages")`) so tool chatter never pollutes the
  user-facing conversation.

**Persistence.** The graph is compiled with a `SqliteSaver` checkpointer, keyed by `thread_id`.
The state is saved after every node, so a conversation survives a restart (`--thread <id>`). The
demo runs every turn as a separate process to prove this. The same checkpointer stores the
`interrupt` used for optional human plan review.

## 2. Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| Explicit plan → step loop instead of one ReAct agent | Each step is visible, testable and bounded; easy to show the user the plan and let them edit it | Less flexible than letting the model call tools freely; more LLM calls per question |
| Separate `reflect` node with a round limit | Catches missing evidence (self-correction) without infinite loops | Extra latency; a weak model may judge "sufficient" too early |
| Memory route (`recall`) | Follow-ups like "summarise" don't repeat searches: faster, cheaper, consistent sources | If the router wrongly picks memory, the answer is limited to old evidence |
| Thread-wide numbered source registry + citation guard | Citations stay stable across turns; invented ids like `[S99]` are removed automatically | The guard checks that a source *exists*, not that it supports the sentence |
| Every LLM call wrapped with a rule-based fallback | A flaky or missing LLM degrades the answer instead of crashing it; the agent even runs with `LLM_MODEL=offline` | Fallback answers are extractive and plainer |
| BM25 for internal documents | No embedding model or vector DB: tiny, fast, explainable, runs anywhere | Misses synonyms/paraphrases that embeddings would catch |
| OpenAI-compatible client | One code path for OpenAI, Groq, OpenRouter, Ollama, llama.cpp | Provider-specific features (e.g. native structured output) are not used |
| JSON-in-prompt + tolerant parser + one repair retry | Works with small local models that don't support strict structured output | Slightly more fragile than native JSON mode on big APIs |

**Error handling (graceful).** Tool exceptions are converted into error `ToolMessage`s by
`ToolNode`. `record` then retries the same step with a fallback tool (web ↔ Wikipedia, documents
→ web). If every tool fails, the agent says it found no evidence instead of guessing. LLM errors
or invalid JSON trigger the node's rule-based behaviour. Empty input gets a helpful reply, and a
recursion limit bounds runaway loops. All handled problems are logged in `errors` and shown to
the user under "Notes". Each path is covered by a test (`tests/test_graph.py`).

## 3. One challenge and how I solved it

**Small local models break agent assumptions.** I wanted the demo to run without paid APIs, on a
4 GB CPU-only VM, using `qwen2.5:1.5b` through Ollama (a 3B model ran out of memory). The first
real run gave a confident but wrong answer. Looking at the trace showed three separate failures:

1. `intake` rewrote *"our Line 3"* as *"your Line 3"*, and the planner then planned **only web
   searches**, so the internal downtime report was never read. The answer used generic blog
   posts.
2. The model often returned **no tool call** at all, or near-duplicate queries
   (`"... proven method fix"` and `"... proven method fix fix"`).
3. It frequently **didn't cite**, or cited sources in bulk.
4. In a later test run it routed a factual question ("What does a warehouse management system
   do?") to the *chat* route, so it answered from its own memory with no tools and no sources.

Prompting alone didn't fix this reliably, so I added deterministic guardrails *around* the LLM
instead of trusting it:

- A planner guardrail checks the **original** user text. If it refers to internal data, a
  `search_documents` step is added.
- `tidy_steps` strips internal words ("our", "Line 3", "last quarter") from public web queries,
  and removes near-duplicate steps (Jaccard word overlap ≥ 0.6).
- `researcher` falls back to the planner's suggested tool when the model returns no usable
  tool call.
- The citation guard removes unknown citations and always appends the source list.
- The *chat* route is only allowed for greetings and questions about the assistant
  (`is_small_talk`). Anything else is re-routed to research, so factual answers always have
  sources.

After these changes, the same 1.5B model answered from the internal report (changeovers: 38% of
downtime, availability 84% → 76%) and cited it. Each guardrail has a unit test. The general
lesson: put the parts that must always hold into code, and use the LLM for the parts where
judgment helps.

## 4. What I would improve with more time

- **Retrieval:** hybrid BM25 + embeddings with re-ranking, and full-page fetching (not only
  search snippets).
- **Citation faithfulness:** the guard checks that a cited source exists, not that it
  supports the sentence. In the recorded demo the 1.5B model wrote "typically takes 3–4 weeks"
  with citations, but no collected source says that. Next step: a claim-check node that
  verifies each sentence against its cited snippets (entailment model or LLM judge) and drops
  or flags unsupported claims; plus filtering off-topic results (e.g. "One-drop rule" for
  "OEE drop") by relevance before they reach the responder.
- **Evaluation:** a small benchmark of questions with expected sources, to measure routing
  accuracy, retrieval recall and citation faithfulness.
- **Parallel research:** run independent plan steps concurrently with LangGraph's `Send` API
  (map-reduce); today steps run sequentially.
- **Memory at scale:** summarise long threads, and store findings in a vector store, instead
  of keeping everything in the checkpoint.
- **Production:** streaming tokens to a web UI (FastAPI + SSE), Postgres checkpointer,
  LangSmith tracing, per-tool rate limits and caching.
- **Enterprise tools:** connectors to ERP/WMS/MES data (SQL over production and inventory
  tables), with permission checks, so "research" can include live plant data.

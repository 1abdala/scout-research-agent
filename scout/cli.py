"""Interactive command-line interface with a live trace of the graph.

python -m scout                      # new conversation in thread "default"
python -m scout --thread factory     # resume a saved conversation (state is in SQLite)
python -m scout --review-plan        # approve or edit the research plan before it runs
python -m scout --ask "question"     # one question, then exit (scripting / demo)
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from scout.config import Settings
from scout.graph import build_graph, list_threads, open_checkpointer, run_config

console = Console()

HELP = """[bold]Commands[/bold]
  /sources          sources collected in this conversation
  /history          the conversation so far
  /state            internal state summary (turn, route, plan, errors)
  /threads          saved conversations
  /thread NAME      switch to (or create) another conversation
  /review on|off    pause for plan approval before researching
  /help, /quit"""


# --------------------------------------------------------------------------- trace printing
def print_update(node: str, update: dict[str, Any], seen_errors: set[str]) -> None:
    """One readable line (or a few) per node, so you can watch the agent think."""
    if not isinstance(update, dict):
        return
    if node == "intake":
        console.print(
            f"[cyan]🧭 intake[/]   route=[bold]{update.get('route')}[/]  "
            f"question: [italic]{update.get('question', '')}[/]"
        )
    elif node == "planner":
        console.print(f"[cyan]🗺  planner[/]  {len(update.get('plan', []))} step(s)")
        for s in update.get("plan", []):
            console.print(
                f"     {s['id'] + 1}. [magenta]{s['tool']}[/]  “{s['query']}”  "
                f"[dim]— {s['question']}[/]"
            )
    elif node == "researcher":
        for m in update.get("research_messages", []):
            for tc in getattr(m, "tool_calls", []) or []:
                console.print(
                    f"[cyan]🔎 researcher[/] calls [magenta]{tc['name']}[/]"
                    f"([green]{json.dumps(tc['args'].get('query', ''))}[/])"
                )
    elif node == "tools":
        for m in update.get("research_messages", []):
            if getattr(m, "status", "") == "error":
                console.print(f"[red]   ⚠ {m.name} failed:[/] {str(m.content)[:120]}")
            else:
                try:
                    n = len(json.loads(m.content)["results"])
                except (ValueError, KeyError, TypeError):
                    n = "?"
                console.print(f"[cyan]🛠  tools[/]     {m.name} → {n} result(s)")
    elif node == "record":
        new = update.get("sources", {})
        if new:
            console.print(f"[cyan]📌 record[/]    +{len(new)} source(s): {', '.join(new)}")
    elif node == "reflect":
        console.print(f"[cyan]🧐 reflect[/]   {update.get('review_notes', '')}")
    elif node == "responder":
        console.print("[cyan]✍  responder[/] writing the answer")
    for e in update.get("errors", []) or []:
        key = f"{e['turn']}:{e['where']}:{e['message']}"
        if key not in seen_errors:
            seen_errors.add(key)
            console.print(f"[yellow]   ↳ handled: {e['where']}: {e['message'][:140]}[/]")


def compact_sources(text: str, max_title: int = 58) -> str:
    """Shorter source lines for the terminal: '[S4] title (domain)'. /sources shows full URLs."""
    import re
    from urllib.parse import urlparse

    def short(m: re.Match) -> str:
        sid, title, url = m.group(1), m.group(2).strip(), m.group(3).strip()
        where = url.split("#")[0] if url.startswith("kb://") else urlparse(url).netloc
        title = title if len(title) <= max_title else title[: max_title - 1] + "…"
        return f"- [{sid}] {title} ({where})"

    return re.sub(r"^- \[(S\d+)\] (.*) — (\S+)$", short, text, flags=re.M)


def run_turn(graph, thread: str, text: str, review: bool) -> None:
    """Stream one user turn through the graph, handling plan-review interrupts."""
    cfg = run_config(thread)
    payload: Any = {"messages": [HumanMessage(text)], "review_plan": review}
    seen: set[str] = set()
    t0 = time.time()
    while True:
        interrupted = None
        for chunk in graph.stream(payload, cfg, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupted = update[0].value
                else:
                    print_update(node, update, seen)
        if interrupted is None:
            break
        console.print(
            Panel(
                "\n".join(
                    f"{s['id'] + 1}. [{s['tool']}] {s['query']} — {s['question']}"
                    for s in interrupted["plan"]
                ),
                title="Plan review",
                border_style="yellow",
            )
        )
        reply = Prompt.ask("Approve with [bold]y[/], or type what to change")
        payload = Command(resume=reply)
    final = graph.get_state(cfg).values["messages"][-1]
    console.print(
        Panel(
            Markdown(compact_sources(str(final.content))),
            title=f"Scout  ({time.time() - t0:.0f}s)",
            border_style="green",
        )
    )


# --------------------------------------------------------------------------- commands
def show_sources(graph, thread: str) -> None:
    values = graph.get_state(run_config(thread)).values
    table = Table("id", "title", "url", "tool")
    for s in values.get("sources", {}).values():
        table.add_row(s["id"], s["title"][:60], s["url"][:70], s["tool"])
    console.print(table if table.row_count else "[dim]no sources yet[/]")


def show_history(graph, thread: str) -> None:
    for m in graph.get_state(run_config(thread)).values.get("messages", []):
        who = "[bold blue]You[/]" if isinstance(m, HumanMessage) else "[bold green]Scout[/]"
        first = str(m.content).split("\n\n**Sources**")[0]
        console.print(f"{who}: {first[:400]}")


def show_state(graph, thread: str) -> None:
    v = graph.get_state(run_config(thread)).values
    console.print(
        f"thread={thread}  turn={v.get('turn', 0)}  route={v.get('route')}  "
        f"messages={len(v.get('messages', []))}  sources={len(v.get('sources', {}))}  "
        f"findings={len(v.get('findings', []))}  errors={len(v.get('errors', []))}"
    )
    for s in v.get("plan", []):
        console.print(f"  step {s['id'] + 1}: {s['tool']:<16} {s['status']:<8} {s['query']}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Scout: LangGraph research assistant")
    parser.add_argument("--thread", default="default", help="conversation id (persisted)")
    parser.add_argument("--review-plan", action="store_true", help="approve plans before research")
    parser.add_argument("--ask", help="ask one question and exit")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    saver = open_checkpointer(settings.db_path)
    graph = build_graph(settings, checkpointer=saver)
    thread, review = args.thread, args.review_plan
    mode = "offline (rule-based)" if settings.offline else settings.llm_model
    console.print(
        Panel(
            f"model: [bold]{mode}[/]   thread: [bold]{thread}[/]   "
            f"memory: {settings.db_path.name}\n"
            f"tools: web_search · wikipedia · search_documents   (/help for commands)",
            title="🔭 Scout research assistant",
            border_style="cyan",
        )
    )
    if graph.get_state(run_config(thread)).values.get("messages"):
        turns = graph.get_state(run_config(thread)).values.get("turn", 0)
        console.print(f"[green]Resumed thread '{thread}' with {turns} earlier turn(s).[/]")

    if args.ask:
        run_turn(graph, thread, args.ask, review)
        return
    while True:
        try:
            text = Prompt.ask("\n[bold blue]You[/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in {"/quit", "/exit"}:
            break
        if text == "/help":
            console.print(HELP)
        elif text == "/sources":
            show_sources(graph, thread)
        elif text == "/history":
            show_history(graph, thread)
        elif text == "/state":
            show_state(graph, thread)
        elif text == "/threads":
            console.print(", ".join(list_threads(saver)) or "[dim]none[/]")
        elif text.startswith("/thread "):
            thread = text.split(maxsplit=1)[1]
            console.print(f"switched to thread '{thread}'")
        elif text.startswith("/review"):
            review = text.endswith("on")
            console.print(f"plan review {'on' if review else 'off'}")
        else:
            try:
                run_turn(graph, thread, text, review)
            except Exception as exc:  # last-resort guard: the saved state stays intact
                console.print(
                    f"[red]Something went wrong: {exc}. Your conversation is saved; "
                    "please try again.[/]"
                )


if __name__ == "__main__":
    main()

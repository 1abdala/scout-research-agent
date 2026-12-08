#!/usr/bin/env bash
# Scripted demo used for the recorded video. Every turn is a SEPARATE run of the program, so
# turns 2-4 only "remember" turn 1 because the LangGraph state is persisted in SQLite.
#
#   bash scripts/demo.sh            # uses the LLM configured in .env
#   LLM_MODEL=offline bash scripts/demo.sh   # no LLM at all
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
unset PYTHONPATH
THREAD="${THREAD:-demo-$(date +%H%M%S)}"
say() { printf '\n\033[1;33m══ %s ══\033[0m\n' "$*"; sleep "${DEMO_PAUSE:-1}"; }

say "Turn 1: a multi-step research question (internal documents + web + Wikipedia)"
python -m scout --thread "$THREAD" --ask \
  "What caused the OEE drop on our Line 3 last quarter, and what proven method could fix the biggest cause?"

say "Turn 2 (new process): a follow-up that only makes sense with the conversation state"
python -m scout --thread "$THREAD" --ask "How long does it usually take to implement that method?"

say "Turn 3 (new process): answered from memory, no new tool calls"
python -m scout --thread "$THREAD" --ask "Summarise what you found so far and which sources were internal."

say "Turn 4: error handling - web search is down (simulated outage)"
SCOUT_SIMULATE_WEB_FAILURE=1 python -m scout --thread "$THREAD" --ask \
  "What does a warehouse management system do?"

say "Saved state of thread $THREAD"
python - "$THREAD" <<'EOF'
import sys
from scout.config import Settings
from scout.graph import open_checkpointer, run_config, build_graph
s = Settings.from_env()
g = build_graph(s, llm=None, checkpointer=open_checkpointer(s.db_path))
v = g.get_state(run_config(sys.argv[1])).values
print(f"turns={v['turn']}  messages={len(v['messages'])}  sources={len(v['sources'])}  "
      f"findings={len(v['findings'])}  handled errors={len(v['errors'])}")
EOF

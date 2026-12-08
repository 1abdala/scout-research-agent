"""Export the compiled graph as Mermaid text and PNG (docs/graph.mmd, docs/graph.png).

The diagram is generated from the real compiled graph, so it cannot drift from the code.
PNG rendering uses the public mermaid.ink service (needs internet).
"""

from __future__ import annotations

from pathlib import Path

from scout.config import ROOT, Settings
from scout.graph import build_graph


def main() -> None:
    settings = Settings.from_env()
    settings.llm_model = "offline"  # no model needed to draw the structure
    graph = build_graph(settings, llm=None).get_graph()
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "graph.mmd").write_text(graph.draw_mermaid(), encoding="utf-8")
    try:
        Path(out / "graph.png").write_bytes(graph.draw_mermaid_png())
        print("wrote docs/graph.mmd and docs/graph.png")
    except Exception as exc:  # offline: the .mmd file still works on GitHub
        print(f"wrote docs/graph.mmd (PNG rendering failed: {exc})")


if __name__ == "__main__":
    main()

"""Re-time an asciinema v3 recording for a watchable video.

Waiting for the model (often 30-90 s on a small CPU) is compressed to ``--max-idle`` seconds,
and every finished answer panel (a line starting with ``╰``) is held for ``--answer-hold``
seconds so it can be read. Only timing changes; the recorded output is untouched.

Usage: python scripts/pace_cast.py docs/demo.cast docs/demo_paced.cast
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--max-idle", type=float, default=2.0)
    p.add_argument("--answer-hold", type=float, default=12.0)
    a = p.parse_args()
    lines = open(a.src, encoding="utf-8").read().splitlines()
    header = json.loads(lines[0])
    header["idle_time_limit"] = a.answer_hold
    out = [json.dumps(header, ensure_ascii=False)]
    hold_next = in_answer = False
    for line in lines[1:]:
        interval, kind, data = json.loads(line)
        interval = a.answer_hold if hold_next else min(interval, a.max_idle)
        hold_next = False
        if kind == "o" and "Scout  (" in data:  # top border of an answer panel
            in_answer = True
        if kind == "o" and in_answer and "╰" in data[data.find("Scout  (") + 1 :]:
            hold_next, in_answer = True, False
        out.append(json.dumps([round(interval, 3), kind, data], ensure_ascii=False))
    open(a.dst, "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()

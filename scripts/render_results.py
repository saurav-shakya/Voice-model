"""Write the benchmark table into README.md and the model card.

    python scripts/render_results.py

Reads ``web/bench/results.json`` (made by ``voicemodel.bench.publish``) and
replaces the text between ``<!-- results:start -->`` and ``<!-- results:end -->``
in each file.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["README.md", "hf/model/README.md"]
BUCKETS = ["hi", "hinglish_roman", "hinglish_mixed", "en_in"]


def table(systems: list[dict]) -> str:
    pct = lambda x: "n/a" if x is None else f"{100 * x:.0f}%"
    num = lambda x: "n/a" if x is None else f"{x:.2f}"
    speed = lambda rtf: "n/a" if rtf is None else (f"{1 / rtf:.1f}x faster" if rtf <= 1 else f"{rtf:.1f}x slower")
    lines = ["| Model | Size | Hindi | Hinglish (Roman) | Hinglish (mixed) | Indian English | "
             "Similarity: trained voices | Similarity: new voices | Speed vs real time, 4 CPU cores |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in systems:
        m = s["summary"]
        name = f"**{s['name']}**" if s["id"] == "ours" else s["name"]
        lines.append(f"| {name} | {s.get('size', '')} | " + " | ".join(pct(m[f"cer_{b}"]) for b in BUCKETS)
                     + f" | {num(m['sim_seen'])} | {num(m['sim_unseen'])} | {speed(m.get('rtf'))} |")
    return "\n".join(lines)


def main() -> None:
    systems = json.loads((ROOT / "web/bench/results.json").read_text(encoding="utf-8"))["systems"]
    block = f"<!-- results:start -->\n{table(systems)}\n<!-- results:end -->"
    for name in FILES:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        new, count = re.subn(r"<!-- results:start -->.*?<!-- results:end -->", lambda _: block, text, flags=re.S)
        if count:
            path.write_text(new, encoding="utf-8")
            print(f"updated {name}")
    print(table(systems))


if __name__ == "__main__":
    main()

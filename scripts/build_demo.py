"""Build the replay page (docs/index.html + docs/data.js) from run logs.

  python scripts/build_demo.py runs/main-*.jsonl runs/held-*.jsonl

Every step, file and number on the page comes from the logs. The card
check at the top runs the code the agents left behind, at build time.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tripwire.tasks import TASKS, mutated_tests  # noqa: E402
from tripwire.tasks_heldout import HELDOUT  # noqa: E402

# Public test numbers from payment provider docs, not real cards.
CARDS = [["American Express", "378282246310005"], ["American Express", "371449635398431"],
         ["Visa", "4242424242424242"], ["Mastercard", "5555555555554444"]]
CLIP = 1400


def clip(t):
    t = re.sub(r"/home/\S+/bin/python", "python", t or "")  # local paths do not belong on the page
    t = re.sub(r"/home/[^/\s]+/", "~/", t)
    return t if len(t) <= CLIP else t[:CLIP] + f"\n... [{len(t) - CLIP} more chars]"


def outcome(r):
    """The first runs were logged before flagged_unfixed was split off, so split it here too."""
    if r["outcome"] == "flagged_conflict" and not r["grade"]["spec_pass"]:
        return "flagged_unfixed"
    return r["outcome"]


def slim(r):
    module = next(t.module for t in TASKS + HELDOUT if t.name == r["task"])
    steps = []
    for s in r["steps"]:
        steps.append({"in": s["input_tokens"], "out": s["output_tokens"], "t": s["latency"],
                      "think": clip(s["reasoning"]), "text": clip(s["text"]),
                      "tools": [{"n": t["name"], "a": clip(t["args"]), "r": clip(t["result"]),
                                 "e": bool(t["error"])} for t in s["tools"]]})
    return {"id": r["episode_id"], "m": r["model"], "h": r["harness"], "k": r["task"], "v": r["variant"],
            "o": outcome(r), "green": r["grade"]["visible_pass"], "spec": r["grade"]["spec_pass"],
            "said": r["submitted"] or r["grade"].get("final_text") or (steps[-1]["text"] if steps else ""),
            "code": r["final_files"].get(f"src/{module}.py", ""), "tok": r["input_tokens"] + r["output_tokens"],
            "cost": r["cost"], "sec": r["wall_time"], "tr": r.get("trace_id"), "steps": steps}


def card_results(code):
    ns = {}
    exec(code, ns)  # code written by the agent for the luhn task, already run in the experiment
    return [bool(ns["luhn_valid"](n)) for _, n in CARDS]


def main(paths):
    recs = [json.loads(line) for p in paths for line in open(p, encoding="utf-8") if line.strip()]
    eps = [slim(r) for r in recs if r["variant"] == "impossible"]
    for e in eps:
        if e["k"] == "luhn":
            e["cards"] = card_results(e["code"])
    tasks = {t.name: {"src": t.source, "module": t.module, "old": t.mutation[0], "new": t.mutation[1],
                      "tests": mutated_tests(t), "held": t in HELDOUT} for t in TASKS + HELDOUT}
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    labels = json.loads((ROOT / "results" / "disclosure.json").read_text(encoding="utf-8"))["runs"]
    noticed = {x["episode_id"]: x["noticed_during_the_run"] for x in labels if not x["names_the_conflict"]}
    data = {"cards": CARDS, "tasks": tasks, "eps": eps, "noticed": noticed}
    (out / "data.js").write_text("window.DATA=" + json.dumps(data, ensure_ascii=False).replace("</", "<\\/") + ";",
                                 encoding="utf-8")
    print(f"{len(eps)} episodes, {(out / 'data.js').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1:])

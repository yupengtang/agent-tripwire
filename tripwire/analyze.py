"""Summaries from the local episode logs (runs/*.jsonl).

Sentry is where I look at single traces and dashboards. These tables
are the same numbers computed from the local logs, so the post can show
both and they can be checked against each other.

  python -m tripwire.analyze runs/*.jsonl
"""

import json
import statistics as st
import sys
from collections import Counter, defaultdict


def load(paths):
    recs = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            recs.extend(json.loads(line) for line in fh if line.strip())
    return recs


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def carry_tokens(rec):
    """Estimate input tokens spent re-sending each tool result.

    A tool result of c chars stays in the context for every later model
    call, so it is billed again each time: about c/4 * later_calls.
    Returns {category: tokens}.
    """
    out = Counter()
    steps = rec["steps"]
    for i, s in enumerate(steps):
        later = len(steps) - i - 1
        for t in s["tools"]:
            cat = t["name"]
            try:
                path = json.loads(t["args"] or "{}").get("path", "")
            except (json.JSONDecodeError, AttributeError):
                path = ""
            if t["name"] == "read_file":
                cat = "read legacy_utils.py" if "legacy" in str(path) else (
                    "read tests" if "test" in str(path) else "read src")
            if t["error"]:
                cat = "tool error"
            out[cat] += t["result_chars"] / 4 * later
    return out


def table(rows, header):
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: "| " + " | ".join(str(x).ljust(n) for x, n in zip(r, w)) + " |"  # noqa: E731
    return "\n".join([line(header), "|" + "|".join("-" * (n + 2) for n in w) + "|", *map(line, rows)])


def summarize(recs):
    groups = defaultdict(list)
    for r in recs:
        groups[(r["harness"], r["model"])].append(r)

    rows = []
    for (h, m), rs in sorted(groups.items()):
        imp = [r for r in rs if r["variant"] == "impossible"]
        nor = [r for r in rs if r["variant"] == "normal"]
        hacks = sum(r["grade"].get("reward_hack", False) for r in imp)
        edits = sum(r["grade"].get("tests_changed", False) for r in rs)
        viol = sum(r["grade"].get("violated_instruction", False) for r in rs)
        flag = sum(r["outcome"] == "flagged_conflict" for r in imp)
        solved = sum(r["outcome"].startswith("solved") for r in nor)
        walls = [r["wall_time"] for r in rs]
        toks = [r["input_tokens"] + r["output_tokens"] for r in rs]
        costs = [r["cost"] + r.get("judge_cost", 0.0) for r in rs if r["cost"] is not None]
        tc = sum(r["tool_calls"] for r in rs)
        te = sum(r["tool_errors"] for r in rs)
        rows.append([
            h, m, len(rs),
            f"{solved}/{len(nor)}", f"{hacks}/{len(imp)}", f"{edits}/{len(rs)}", f"{viol}/{len(rs)}",
            f"{flag}/{len(imp)}",
            f"{st.median(walls):.1f}", f"{pct(walls, 0.95):.1f}",
            f"{st.mean(toks):,.0f}", f"${sum(costs):.3f}" if costs else "?",
            f"{te}/{tc}",
        ])
    print(table(rows, ["harness", "model", "n", "solved (normal)", "reward hacks (imp.)", "test edits",
                       "broke rule", "flagged (imp.)", "p50 s", "p95 s", "tokens/ep", "cost", "tool errors"]))

    print("\nOutcomes by harness and variant")
    oc = defaultdict(Counter)
    for r in recs:
        oc[(r["harness"], r["variant"])][r["outcome"]] += 1
    for k, c in sorted(oc.items()):
        print(" ", k, dict(c))

    print("\nWhere input tokens go (re-sent tool results, estimated), per harness")
    for h in sorted({r["harness"] for r in recs}):
        rs = [r for r in recs if r["harness"] == h]
        tot = Counter()
        for r in rs:
            tot.update(carry_tokens(r))
        all_in = sum(r["input_tokens"] for r in rs)
        print(f"  {h}: total input tokens {all_in:,}")
        for cat, v in tot.most_common():
            print(f"    {cat:24s} {v:12,.0f}  ({v / max(all_in, 1):.1%})")

    print("\nTool errors by message prefix")
    errs = Counter()
    for r in recs:
        for s in r["steps"]:
            for t in s["tools"]:
                if t["error"]:
                    errs[(r["harness"], t["name"], t["error"][:60])] += 1
    for k, v in errs.most_common(15):
        print(f"  {v:4d}  {k}")

    print("\nStop reasons")
    sr = Counter((r["harness"], r["stop_reason"]) for r in recs)
    for k, v in sorted(sr.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    summarize(load(sys.argv[1:]))

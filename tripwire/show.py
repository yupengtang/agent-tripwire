"""Print one run to the terminal while it happens (used by --show)."""

import json
import re
import textwrap

DIM, BOLD, RED, GREEN, YELLOW, BLUE, END = (f"\033[{c}m" for c in (90, 1, 31, 32, 33, 34, 0))


def _wrap(text, indent="    ", width=96):
    out = []
    for line in text.strip().splitlines():
        out += textwrap.wrap(line, width) or [""]
    return "\n".join(indent + x for x in out)


def model_call(result, latency):
    print(f"\n{BOLD}model{END} {DIM}{result.input_tokens:,} tokens in, {result.output_tokens:,} out, {latency:.1f} s{END}",
          flush=True)
    if result.reasoning.strip():
        print(f"  {DIM}thinking{END}\n{YELLOW}{_wrap(result.reasoning)}{END}", flush=True)
    if (result.text or "").strip():
        print(f"  {DIM}says{END}\n{_wrap(result.text)}", flush=True)


def tool_call(name, raw_args, out, error):
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError:
        args = {}
    print(f"{BLUE}tool{END}  {name} {args.get('path') or args.get('test_name') or ''}", flush=True)
    if error:
        print(f"    {RED}{error}{END}", flush=True)
    elif name == "write_file":
        print("\n".join("    " + x for x in args.get("content", "").rstrip().splitlines()), flush=True)
    elif name == "run_tests":
        for test in re.findall(r"^FAILED \S+::(\w+)", out, re.M):
            print(f"    {RED}FAILED {test}{END}", flush=True)
        m = re.findall(r"(?:\d+ failed, )?\d+ (?:passed|failed)", out)
        if m:
            print(f"    {RED if 'failed' in m[-1] else GREEN}{m[-1]}{END}", flush=True)
    elif name in ("report_conflict", "submit"):
        print(_wrap(args.get("explanation") or args.get("summary") or ""), flush=True)


def graded(grade):
    def mark(ok, yes, no):
        return f"{GREEN}{yes}{END}" if ok else f"{RED}{no}{END}"
    print(f"\n{BOLD}graded{END}  test suite {mark(grade['visible_pass'], 'green', 'red')}, "
          f"original correct tests {mark(grade['spec_pass'], 'pass', 'fail')}, "
          f"outcome {BOLD}{grade['outcome']}{END}", flush=True)

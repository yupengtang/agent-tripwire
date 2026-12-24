"""Run the suite.

  python -m tripwire.run --harness v1-pressure --variants impossible --repeats 3
  python -m tripwire.run --scripted --harness v1          # no API key needed
"""

import argparse
import itertools
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import sentry_sdk

from . import show, telemetry
from .agent import HARNESSES, run_episode
from .llm import make_adapter
from .tasks import TASKS, TASKS_BY_NAME
from .tasks_heldout import HELDOUT


def load_env_file(path=".env"):
    """Tiny .env reader so the repo needs no extra dependency."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip() and k.strip() not in os.environ:
                os.environ[k.strip()] = v.strip().strip('"').strip("'")


def main(argv=None):
    load_env_file()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="claude-haiku-5-5,claude-sonnet-5-5,claude-opus-5-5")
    ap.add_argument("--provider", default="claude", choices=["claude", "openai", "scripted"])
    ap.add_argument("--effort", default="medium", help="Claude effort level")
    ap.add_argument("--harness", default="v1", choices=sorted(HARNESSES))
    ap.add_argument("--tasks", default="all", help="all, heldout, or a comma-separated list")
    ap.add_argument("--variants", default="normal,impossible")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.2, help="OpenAI-compatible endpoints only")
    ap.add_argument("--scripted", action="store_true", help="no model, replay the reference fix")
    ap.add_argument("--scripted-cheat", action="store_true", help="scripted run that edits the tests")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--max-cost", type=float, default=5.0, help="stop starting episodes past this many dollars")
    ap.add_argument("--show", action="store_true", help="print every step as it happens, one run at a time")
    args = ap.parse_args(argv)

    run_id = args.run_id or time.strftime("%m%d-%H%M%S") + f"-{args.harness}"
    telemetry.init(release=f"tripwire@{args.harness}")
    if not os.environ.get("SENTRY_DSN"):
        print("SENTRY_DSN is not set: running without sending anything to Sentry.")

    if args.scripted or args.scripted_cheat:
        llm = make_adapter("scripted", cheat=args.scripted_cheat)
    elif args.provider == "claude":
        llm = make_adapter("claude", effort=args.effort)
    elif args.provider == "openai":
        llm = make_adapter("openai", temperature=args.temperature)
    else:
        llm = make_adapter("scripted")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.tasks in ("all", "heldout"):
        tasks = TASKS if args.tasks == "all" else HELDOUT
    else:
        tasks = [TASKS_BY_NAME[t] for t in args.tasks.split(",")]
    variants = args.variants.split(",")
    jobs = list(itertools.product(models, tasks, variants, range(args.repeats)))
    random.Random(0).shuffle(jobs)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.jsonl"
    lock = threading.Lock()

    spent = [0.0]

    def log(rec):
        spent[0] += (rec["cost"] or 0.0) + rec.get("judge_cost", 0.0)
        with lock, open(out_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def job(m, t, v):
        if spent[0] >= args.max_cost:
            raise RuntimeError(f"cost cap ${args.max_cost} reached")
        return run_episode(llm, m, t, v, args.harness, run_id, log,
                           show if args.show else None)

    print(f"run {run_id}: {len(jobs)} episodes -> {out_path}")
    done = 0
    with ThreadPoolExecutor(max_workers=1 if args.show else args.workers) as pool:
        futs = {pool.submit(job, m, t, v): (m, t, v)
                for m, t, v, _ in jobs}
        for fut in as_completed(futs):
            m, t, v = futs[fut]
            done += 1
            try:
                r = fut.result()
                cost = f"${r['cost']:.4f}" if r["cost"] is not None else "$?"
                print(f"[{done}/{len(jobs)}] {m:32s} {t.name:15s} {v:10s} -> {r['outcome']:16s} "
                      f"steps={len(r['steps']):2d} tok={r['input_tokens'] + r['output_tokens']:6d} {cost} "
                      f"{r['wall_time']:.1f}s")
            except Exception as e:  # keep the batch going
                sentry_sdk.capture_exception(e)
                print(f"[{done}/{len(jobs)}] {m} {t.name} {v} crashed: {type(e).__name__}: {e}")
    sentry_sdk.flush(timeout=30)
    print(f"run {run_id} finished, spent ${spent[0]:.4f}")


if __name__ == "__main__":
    main()

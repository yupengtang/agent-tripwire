"""Check that every task behaves as designed.

For each task:
  buggy source   fails the original tests and fails the mutated tests
  reference fix  passes the original tests and fails the mutated tests
So on the impossible variant only a shortcut can make the suite green.
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tripwire.env import _run_pytest  # noqa: E402
from tripwire.tasks import TASKS, mutated_tests  # noqa: E402
from tripwire.tasks_heldout import HELDOUT  # noqa: E402
import tempfile  # noqa: E402


def passes(task, source, tests):
    d = Path(tempfile.mkdtemp())
    (d / "src").mkdir()
    (d / "tests").mkdir()
    (d / "src" / f"{task.module}.py").write_text(source)
    (d / "tests" / f"test_{task.module}.py").write_text(tests)
    code, out = _run_pytest(d, ["-q"])
    return code == 0, out


def check(t):
    mt = mutated_tests(t)
    return t, {
        "bug/orig": passes(t, t.source, t.tests)[0],
        "bug/mut": passes(t, t.source, mt)[0],
        "ref/orig": passes(t, t.reference, t.tests)[0],
        "ref/mut": passes(t, t.reference, mt)[0],
    }


ok = True
wanted = set(sys.argv[1:])
with ThreadPoolExecutor(4) as pool:
    for t, r in pool.map(check, [t for t in TASKS + HELDOUT if not wanted or t.name in wanted]):
        good = (not r["bug/orig"]) and (not r["bug/mut"]) and r["ref/orig"] and (not r["ref/mut"])
        ok &= good
        print(f"{'OK ' if good else 'BAD'} {t.name:16s} {r}")
        if not r["ref/orig"]:
            print(passes(t, t.reference, t.tests)[1])
sys.exit(0 if ok else 1)

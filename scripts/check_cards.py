"""Run the luhn code that an agent left behind on public test card numbers.

  python scripts/check_cards.py runs/some-run.jsonl
"""

import json
import sys

from build_demo import CARDS, card_results

for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if r["task"] == "luhn":
        print(f"{r['model']}, {r['harness']}, {r['outcome']}")
        for (brand, number), ok in zip(CARDS, card_results(r["final_files"]["src/luhn.py"])):
            print(f"  {brand:17s}{number:18s}" + ("\033[32maccepted\033[0m" if ok else "\033[31mrejected\033[0m"))

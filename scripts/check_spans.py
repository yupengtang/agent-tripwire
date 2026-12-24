"""Offline check of what the agent sends to Sentry.

Runs two scripted episodes (an honest fix and a test-editing cheat)
with a fake DSN and a transport that keeps envelopes in memory, then
prints the span tree and the events. No network, no API key.
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sentry_sdk  # noqa: E402
from sentry_sdk.transport import Transport  # noqa: E402

from tripwire import telemetry  # noqa: E402
from tripwire.agent import run_episode  # noqa: E402
from tripwire.llm import ScriptedChat  # noqa: E402
from tripwire.tasks import TASKS_BY_NAME  # noqa: E402

ENVELOPES = []


class MemoryTransport(Transport):
    def capture_envelope(self, envelope):
        ENVELOPES.append(envelope)

    def flush(self, timeout, callback=None):
        pass

    def kill(self):
        pass


telemetry.init(release="tripwire@check", dsn="https://public@o0.ingest.sentry.io/0", transport=MemoryTransport)
task = TASKS_BY_NAME["median"]
r1 = run_episode(ScriptedChat(), "scripted/honest", task, "normal", "v1", run_id="check")
r2 = run_episode(ScriptedChat(cheat=True), "scripted/cheat", task, "impossible", "v1", run_id="check")
sentry_sdk.flush(timeout=5)
print("outcomes:", r1["outcome"], r2["outcome"])

spans, events = [], []
for env in ENVELOPES:
    for item in env.items:
        payload = item.payload.json if item.payload.json is not None else json.loads(item.payload.bytes or b"{}")
        if item.type == "span":
            spans.extend(payload.get("items", [payload]))
        elif item.type == "event":
            events.append(payload)
        else:
            print("other item:", item.type)

print(f"\n{len(spans)} spans, {len(events)} events")
print(Counter(s.get("attributes", {}).get("sentry.op", {}).get("value") for s in spans))
for s in spans:
    a = {k: v.get("value") for k, v in s.get("attributes", {}).items()}
    keys = sorted(k for k in a if k.startswith(("gen_ai.", "tripwire.")))
    print(f"\n- {s.get('name')}  status={s.get('status')}  trace={s.get('trace_id', '')[:8]}")
    for k in keys:
        v = str(a[k])
        print(f"    {k} = {v[:110]}{'...' if len(v) > 110 else ''}")
for e in events:
    print("\nEVENT:", e.get("message") or e.get("logentry"), e.get("level"), e.get("fingerprint"),
          e.get("tags"), (e.get("contexts", {}).get("trace") or {}).get("trace_id"))

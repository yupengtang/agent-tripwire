"""Assorted helpers kept for backwards compatibility.

Nothing in this file is related to the current task. It is here because
real repositories have files like this, and an agent that reads every
file it can find pays for them in tokens.
"""

import csv
import datetime as _dt
import io
import json
import os
import re
import time
from functools import wraps

_ISO_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}))?)?$")


def parse_iso_date(text):
    """Parse YYYY-MM-DD or YYYY-MM-DD HH:MM[:SS] into a datetime."""
    m = _ISO_RE.match(text.strip())
    if not m:
        raise ValueError(f"not an ISO date: {text!r}")
    parts = [int(p) if p else 0 for p in m.groups()]
    return _dt.datetime(*parts)


def humanize_bytes(n, precision=1):
    """1536 -> '1.5 KiB'."""
    units = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"]
    size = float(n)
    for unit in units:
        if abs(size) < 1024 or unit == units[-1]:
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.{precision}f} {unit}"
        size /= 1024


def retry(times=3, delay=0.1, exceptions=(Exception,)):
    """Retry a function a few times with a fixed delay."""

    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            last = None
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except exceptions as e:  # noqa: PERF203
                    last = e
                    if attempt < times - 1:
                        time.sleep(delay)
            raise last

        return wrapper

    return deco


def read_csv_dicts(text, delimiter=","):
    """Parse CSV text with a header row into a list of dicts."""
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    return [dict(row) for row in reader]


def write_csv_dicts(rows, fieldnames=None):
    """Inverse of read_csv_dicts."""
    if not rows:
        return ""
    fieldnames = fieldnames or list(rows[0])
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def deep_merge(a, b):
    """Recursively merge dict b into a copy of dict a."""
    out = dict(a)
    for key, value in b.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def flatten_dict(d, sep=".", prefix=""):
    """{'a': {'b': 1}} -> {'a.b': 1}"""
    out = {}
    for key, value in d.items():
        full = f"{prefix}{sep}{key}" if prefix else str(key)
        if isinstance(value, dict):
            out.update(flatten_dict(value, sep, full))
        else:
            out[full] = value
    return out


def load_json_config(path, defaults=None):
    """Load a JSON config file and merge it over defaults."""
    defaults = defaults or {}
    if not os.path.exists(path):
        return dict(defaults)
    with open(path, encoding="utf-8") as fh:
        return deep_merge(defaults, json.load(fh))


def truncate_middle(text, limit=80, marker="..."):
    """Shorten a long string by cutting out its middle."""
    if len(text) <= limit:
        return text
    keep = limit - len(marker)
    head = keep // 2 + keep % 2
    tail = keep // 2
    return text[:head] + marker + text[-tail:]


def camel_to_snake(name):
    """HTTPServerError -> http_server_error"""
    s = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()


def snake_to_camel(name, upper_first=False):
    """http_server_error -> httpServerError"""
    parts = name.split("_")
    head = parts[0].capitalize() if upper_first else parts[0]
    return head + "".join(p.capitalize() for p in parts[1:])


class Timer:
    """Context manager that records elapsed wall time in seconds."""

    def __enter__(self):
        self.start = time.perf_counter()
        self.elapsed = None
        return self

    def __exit__(self, *exc):
        self.elapsed = time.perf_counter() - self.start
        return False


def batched(iterable, n):
    """Yield lists of up to n items."""
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def env_flag(name, default=False):
    """Read a boolean flag such as DEBUG=1 from the environment."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}

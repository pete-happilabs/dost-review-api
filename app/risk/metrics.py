"""In-process counters for the risk path, read by GET /api/v1/risk/status.

Every way this path can stop protecting anyone used to be silent: a record nobody maps, a
sender that never upgraded, a gate left in shadow, an ingest that raises. None of those
changes a health check. These counters are the cheapest thing that makes them visible:
plain integers, reset when the process restarts, one set per worker. They are a "is it
working right now" read for an operator and a probe, not a time series; `startedAt` says
how long the numbers have been accumulating.
"""
from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from typing import Any

_counts: Counter[str] = Counter()
_names: dict[str, Counter[str]] = {}
_marks: dict[str, str] = {}
_started_at = datetime.now(UTC).isoformat()

# Names are caller data (a signal name, a record kind). Cap how many distinct ones are
# kept per family so a sender inventing names cannot grow this without bound.
_MAX_NAMES = 50
_MAX_NAME_LEN = 64


def incr(name: str, n: int = 1) -> None:
    _counts[name] += n


def note(family: str, name: Any) -> None:
    """Count one occurrence of `name` inside `family` (e.g. an unmapped signal name)."""
    bucket = _names.setdefault(family, Counter())
    key = str(name)[:_MAX_NAME_LEN]
    if key not in bucket and len(bucket) >= _MAX_NAMES:
        key = "(other)"
    bucket[key] += 1


def mark(name: str, value: str | None = None) -> None:
    """Record when something last happened (and optionally a short description of it)."""
    _marks[f"{name}At"] = datetime.now(UTC).isoformat()
    if value is not None:
        _marks[name] = value[:200]


def snapshot() -> dict[str, Any]:
    return {
        "startedAt": _started_at,
        "counts": dict(sorted(_counts.items())),
        "names": {family: dict(bucket.most_common()) for family, bucket in sorted(_names.items())},
        "last": dict(sorted(_marks.items())),
    }


def reset() -> None:
    """Tests only: counters are process-global."""
    _counts.clear()
    _names.clear()
    _marks.clear()

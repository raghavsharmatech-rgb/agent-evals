"""Minimal tracing: one JSON line per span.

Use it inside the agent to record steps (retrieval, model call, tool call),
so that when a score drops you can see which step went wrong.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class Tracer:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.spans: list[dict[str, Any]] = []
        self._case_id: str | None = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("", encoding="utf-8")

    def set_case(self, case_id: str | None) -> None:
        self._case_id = case_id

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[dict[str, Any]]:
        record: dict[str, Any] = {"case_id": self._case_id, "name": name, "attrs": dict(attrs)}
        start = time.perf_counter()
        try:
            yield record["attrs"]
            record["status"] = "ok"
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["duration_ms"] = round((time.perf_counter() - start) * 1000, 3)
            self.spans.append(record)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, default=str) + "\n")

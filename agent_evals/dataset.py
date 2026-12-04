"""Golden dataset loading.

A dataset is a JSONL file. Each line is one case:

    {"id": "refund-1", "input": "...", "expected": {"tool": "refund"}, "tags": ["refund"]}

`expected` is free-form. Checks decide which keys they read.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Case:
    id: str
    input: str
    expected: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()


def load_dataset(path: str | Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: not valid JSON ({exc.msg})") from exc
        for key in ("id", "input"):
            if key not in row:
                raise ValueError(f"{path}:{line_no}: missing required key '{key}'")
        if row["id"] in seen:
            raise ValueError(f"{path}:{line_no}: duplicate case id '{row['id']}'")
        seen.add(row["id"])
        cases.append(
            Case(
                id=row["id"],
                input=row["input"],
                expected=row.get("expected", {}),
                tags=tuple(row.get("tags", ())),
            )
        )
    if not cases:
        raise ValueError(f"{path}: dataset is empty")
    return cases

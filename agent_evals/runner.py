"""Run an agent over a golden dataset and score it."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .checks import Check
from .dataset import Case
from .tracing import Tracer


@dataclass
class Report:
    rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def check_names(self) -> list[str]:
        names: list[str] = []
        for row in self.rows:
            for name in row["checks"]:
                if name not in names:
                    names.append(name)
        return names

    def pass_rate(self, check: str | None = None) -> float:
        """Share of cases that pass `check`, or all checks when check is None."""
        if not self.rows:
            return 0.0
        if check is None:
            passed = sum(1 for r in self.rows if all(c["passed"] for c in r["checks"].values()))
        else:
            passed = sum(1 for r in self.rows if r["checks"][check]["passed"])
        return passed / len(self.rows)

    def failures(self) -> list[dict[str, Any]]:
        return [r for r in self.rows if not all(c["passed"] for c in r["checks"].values())]

    def summary(self) -> dict[str, Any]:
        return {
            "cases": len(self.rows),
            "pass_rate": round(self.pass_rate(), 4),
            "by_check": {name: round(self.pass_rate(name), 4) for name in self.check_names},
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({"summary": self.summary(), "rows": self.rows}, indent=2), encoding="utf-8"
        )

    def regressions(self, baseline_path: str | Path) -> list[str]:
        """Case ids that passed every check in the baseline and fail now."""
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        was_passing = {
            r["id"] for r in baseline["rows"] if all(c["passed"] for c in r["checks"].values())
        }
        return [r["id"] for r in self.failures() if r["id"] in was_passing]

    def render(self) -> str:
        s = self.summary()
        lines = [f"cases: {s['cases']}   all checks passed: {s['pass_rate']:.0%}", ""]
        width = max((len(n) for n in s["by_check"]), default=0)
        for name, rate in s["by_check"].items():
            lines.append(f"  {name.ljust(width)}  {rate:.0%}")
        failures = self.failures()
        if failures:
            lines += ["", "failures:"]
            for row in failures:
                for name, res in row["checks"].items():
                    if not res["passed"]:
                        lines.append(f"  {row['id']}  {name}: {res['detail']}")
        return "\n".join(lines)


def run(
    agent: Callable[[str], str],
    cases: Sequence[Case],
    checks: Sequence[Check],
    tracer: Tracer | None = None,
) -> Report:
    """Call `agent(case.input)` for each case and apply every check.

    An agent exception is recorded as an empty output with the error in the
    row, so one crash does not hide the results of the other cases.
    """
    report = Report()
    for case in cases:
        if tracer:
            tracer.set_case(case.id)
        error = ""
        start = time.perf_counter()
        try:
            output = agent(case.input)
        except Exception as exc:
            output, error = "", f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - start) * 1000
        results = {}
        for check in checks:
            res = check(case, output, latency_ms)
            results[check.name] = {"passed": res.passed and not error, "detail": error or res.detail}
        report.rows.append(
            {
                "id": case.id,
                "tags": list(case.tags),
                "output": output,
                "latency_ms": round(latency_ms, 3),
                "checks": results,
            }
        )
    if tracer:
        tracer.set_case(None)
    return report

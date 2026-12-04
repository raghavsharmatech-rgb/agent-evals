"""Deterministic checks.

A check is a named function of (case, output, latency_ms) that returns a
CheckResult. Keep these cheap: they run on every case, on every change.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from .dataset import Case


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class Check:
    name: str
    fn: Callable[[Case, str, float], CheckResult]

    def __call__(self, case: Case, output: str, latency_ms: float) -> CheckResult:
        return self.fn(case, output, latency_ms)


def _parse(output: str) -> tuple[Any, str]:
    try:
        return json.loads(output), ""
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc.msg} at char {exc.pos}"


def valid_json() -> Check:
    """Output must parse as a JSON object."""

    def fn(case: Case, output: str, latency_ms: float) -> CheckResult:
        data, err = _parse(output)
        if err:
            return CheckResult(False, err)
        if not isinstance(data, dict):
            return CheckResult(False, f"expected a JSON object, got {type(data).__name__}")
        return CheckResult(True)

    return Check("valid_json", fn)


def json_field_equals(field: str, expected_key: str | None = None) -> Check:
    """output[field] must equal case.expected[expected_key].

    Cases that do not define the expected key are skipped (counted as passed)
    so one dataset can carry cases for several checks.
    """
    key = expected_key or field

    def fn(case: Case, output: str, latency_ms: float) -> CheckResult:
        if key not in case.expected:
            return CheckResult(True, "skipped: no expectation")
        data, err = _parse(output)
        if err:
            return CheckResult(False, err)
        if not isinstance(data, dict) or field not in data:
            return CheckResult(False, f"field '{field}' missing from output")
        if data[field] != case.expected[key]:
            return CheckResult(False, f"{field}={data[field]!r}, expected {case.expected[key]!r}")
        return CheckResult(True)

    return Check(f"{field}_matches", fn)


def contains(expected_key: str = "must_contain") -> Check:
    """Every string in case.expected[expected_key] must appear in the output."""

    def fn(case: Case, output: str, latency_ms: float) -> CheckResult:
        needles = case.expected.get(expected_key)
        if not needles:
            return CheckResult(True, "skipped: no expectation")
        lowered = output.lower()
        missing = [n for n in needles if n.lower() not in lowered]
        if missing:
            return CheckResult(False, f"missing: {', '.join(missing)}")
        return CheckResult(True)

    return Check("contains", fn)


def max_latency_ms(limit: float) -> Check:
    """The agent call must finish within `limit` milliseconds."""

    def fn(case: Case, output: str, latency_ms: float) -> CheckResult:
        if latency_ms > limit:
            return CheckResult(False, f"{latency_ms:.0f} ms > {limit:.0f} ms")
        return CheckResult(True)

    return Check("latency", fn)

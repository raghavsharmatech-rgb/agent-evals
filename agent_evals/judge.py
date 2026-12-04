"""LLM-as-judge check.

The judge is any callable `complete(prompt) -> str`, so this module has no
provider dependency. Pass a function that calls your model of choice.

The judge is asked for a fixed format and the reply is parsed strictly. A
reply that does not follow the format counts as a failure with the reason
"judge reply not parseable", not as a pass. A judge that cannot be read is
not evidence that the answer was good.
"""

from __future__ import annotations

import re
from typing import Callable

from .checks import Check, CheckResult
from .dataset import Case

PROMPT = """You are grading the answer of an AI agent.

Rubric:
{rubric}

User input:
{input}

Agent answer:
{output}

Reply with exactly two lines:
VERDICT: PASS or FAIL
REASON: one sentence
"""

_VERDICT = re.compile(r"^\s*VERDICT:\s*(PASS|FAIL)\s*$", re.IGNORECASE | re.MULTILINE)
_REASON = re.compile(r"^\s*REASON:\s*(.+)$", re.IGNORECASE | re.MULTILINE)


def parse_verdict(reply: str) -> CheckResult:
    verdicts = _VERDICT.findall(reply)
    if len(verdicts) != 1:
        return CheckResult(False, "judge reply not parseable")
    reason = _REASON.search(reply)
    return CheckResult(verdicts[0].upper() == "PASS", reason.group(1).strip() if reason else "")


def JudgeCheck(
    complete: Callable[[str], str],
    rubric_key: str = "rubric",
    name: str = "judge",
) -> Check:
    """Grade the output against case.expected[rubric_key] using a model.

    Cases without a rubric are skipped.
    """

    def fn(case: Case, output: str, latency_ms: float) -> CheckResult:
        rubric = case.expected.get(rubric_key)
        if not rubric:
            return CheckResult(True, "skipped: no rubric")
        try:
            reply = complete(PROMPT.format(rubric=rubric, input=case.input, output=output))
        except Exception as exc:  # a judge outage must not look like a pass
            return CheckResult(False, f"judge call failed: {type(exc).__name__}: {exc}")
        return parse_verdict(reply)

    return Check(name, fn)

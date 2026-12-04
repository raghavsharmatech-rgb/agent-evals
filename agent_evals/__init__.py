"""agent-evals: a small evaluation harness for LLM agents."""

from .checks import Check, CheckResult, contains, json_field_equals, max_latency_ms, valid_json
from .dataset import Case, load_dataset
from .judge import JudgeCheck, parse_verdict
from .runner import Report, run
from .tracing import Tracer

__all__ = [
    "Case",
    "Check",
    "CheckResult",
    "JudgeCheck",
    "Report",
    "Tracer",
    "contains",
    "json_field_equals",
    "load_dataset",
    "max_latency_ms",
    "parse_verdict",
    "run",
    "valid_json",
]

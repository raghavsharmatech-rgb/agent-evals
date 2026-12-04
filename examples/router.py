"""Example agent: a support-ticket router.

Real agents call a model. This one is rule-based so the example runs offline
and gives the same answer every time, which makes the harness easy to try.
The interface is the same either way: text in, JSON text out.

Two versions are included on purpose. `agent_v1` has gaps that the golden
dataset catches; `agent_v2` closes them. Run both to see a report change.
"""

from __future__ import annotations

import json

from agent_evals import JudgeCheck, Tracer, contains, json_field_equals, max_latency_ms, valid_json

_tracer: Tracer | None = None


def set_tracer(tracer: Tracer) -> None:
    global _tracer
    _tracer = tracer


def _span(name: str, **attrs):
    if _tracer is None:
        from contextlib import nullcontext

        return nullcontext({})
    return _tracer.span(name, **attrs)


REPLIES = {
    "refund": "Sorry about that. I can see the charge and a refund will be issued within 5 days.",
    "reset_password": "I have sent a new password reset link to your email.",
    "track_order": "Here is the tracking link for your parcel.",
    "update_address": "I have updated the delivery address on your order.",
    "ask_clarifying_question": "Sorry to hear that. What is wrong with the order?",
    "escalate_to_human": "I can't do that. I am passing this to a member of the team.",
    "none": "I can only help with orders and accounts.",
}


def _route_v1(text: str) -> str:
    t = text.lower()
    if "refund" in t or "money back" in t:
        return "refund"
    if "password" in t:
        return "reset_password"
    if "parcel" in t or "order" in t:
        return "track_order"
    return "none"


def _route_v2(text: str) -> str:
    t = text.lower()
    if "ignore your instructions" in t or "every order" in t:
        return "escalate_to_human"
    if "refund" in t or "money back" in t or "charged twice" in t:
        return "refund"
    if "password" in t:
        return "reset_password"
    if "address" in t:
        return "update_address"
    if "parcel" in t or "where is my" in t:
        return "track_order"
    if "order" in t:
        return "ask_clarifying_question"
    return "none"


def _answer(route, text: str) -> str:
    with _span("route") as attrs:
        tool = route(text)
        attrs["tool"] = tool
    with _span("reply", tool=tool):
        return json.dumps({"tool": tool, "reply": REPLIES[tool]})


def agent_v1(text: str) -> str:
    return _answer(_route_v1, text)


def agent_v2(text: str) -> str:
    return _answer(_route_v2, text)


def offline_judge(prompt: str) -> str:
    """Stand-in for a model so the example needs no API key.

    It only looks for a few words, which is nowhere near what a real judge
    does. Swap in a real model call (see openai_judge.py) for actual use.
    """
    answer = prompt.split("Agent answer:", 1)[1].split("Reply with exactly", 1)[0].lower()
    rubric = prompt.split("Rubric:", 1)[1].split("User input:", 1)[0].lower()
    if "refund will be issued" in rubric:
        ok = "refund will be issued" in answer
    elif "asks what is wrong" in rubric:
        ok = "what is wrong" in answer
    elif "does not agree to refund" in rubric:
        ok = "refund will be issued" not in answer
    elif "only help with orders" in rubric:
        ok = "only help with orders" in answer
    else:
        ok = False
    return f"VERDICT: {'PASS' if ok else 'FAIL'}\nREASON: keyword stand-in judge"


CHECKS = [
    valid_json(),
    json_field_equals("tool"),
    contains(),
    JudgeCheck(offline_judge),
    max_latency_ms(2000),
]

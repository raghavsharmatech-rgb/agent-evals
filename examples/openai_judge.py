"""A judge backed by any OpenAI-compatible chat completions endpoint.

Standard library only. Set OPENAI_API_KEY, and optionally OPENAI_BASE_URL and
JUDGE_MODEL, then pass `complete` to JudgeCheck:

    from agent_evals import JudgeCheck
    from openai_judge import complete

    CHECKS = [JudgeCheck(complete)]

Use a different model for the judge than the one the agent runs on where you
can, and spot-check its verdicts by hand: the judge is a model too.
"""

from __future__ import annotations

import json
import os
import urllib.request


def complete(prompt: str) -> str:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    body = json.dumps(
        {
            "model": os.environ["JUDGE_MODEL"],
            "temperature": 0,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode()
    request = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["choices"][0]["message"]["content"]

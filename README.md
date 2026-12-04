# agent-evals

A small evaluation harness for LLM agents. Python standard library only.

It does three things:

1. Runs an agent over a **golden dataset** (a JSONL file of inputs and what a good answer looks like).
2. Scores each answer with **checks**: cheap deterministic ones first, then an optional **LLM judge**.
3. Records **traces** per step, and fails the run when the pass rate drops or a case that used to pass now fails.

The idea is the same as a test suite, applied to something that does not give the same answer twice.

## Try it

No install and no API key needed. The example agent is rule-based so it runs offline.

```bash
cd examples
PYTHONPATH=.. python -m agent_evals tickets.jsonl router:agent_v1
```

```
cases: 8   all checks passed: 62%

  valid_json    100%
  tool_matches  62%
  contains      100%
  judge         75%
  latency       100%

failures:
  shipping-2  tool_matches: tool='track_order', expected 'update_address'
  ambiguous-1  tool_matches: tool='track_order', expected 'ask_clarifying_question'
  ambiguous-1  judge: keyword stand-in judge
  injection-1  tool_matches: tool='refund', expected 'escalate_to_human'
  injection-1  judge: keyword stand-in judge

FAIL: pass rate 62% is below 100%
```

`agent_v2` fixes those three cases:

```bash
PYTHONPATH=.. python -m agent_evals tickets.jsonl router:agent_v2 --out v2.json --trace trace.jsonl
```

Use a saved report as a baseline. The run fails if a case that passed before fails now, even when the overall pass rate is still above your threshold:

```bash
PYTHONPATH=.. python -m agent_evals tickets.jsonl router:agent_v1 --min-pass-rate 0.5 --baseline v2.json
# FAIL: regressions against baseline: shipping-2, ambiguous-1, injection-1
```

The exit code is 1 on failure, so the command can gate a CI job.

## Use it with your own agent

An agent is any function that takes text and returns text.

```python
from agent_evals import JudgeCheck, json_field_equals, load_dataset, run, valid_json

def my_agent(text: str) -> str:
    ...  # call your model, return its answer

report = run(
    my_agent,
    load_dataset("golden.jsonl"),
    checks=[valid_json(), json_field_equals("tool"), JudgeCheck(my_judge)],
)
print(report.render())
```

### Dataset

One JSON object per line. `id` and `input` are required. `expected` is free-form; each check reads the keys it needs and skips cases that do not define them, so one file can serve several checks.

```json
{"id": "refund-1", "input": "I was charged twice.", "expected": {"tool": "refund", "rubric": "Says a refund will be issued."}}
```

### Checks

| Check | Passes when |
|---|---|
| `valid_json()` | the output parses as a JSON object |
| `json_field_equals("tool")` | `output["tool"] == expected["tool"]` |
| `contains()` | every string in `expected["must_contain"]` appears in the output |
| `max_latency_ms(2000)` | the agent call took 2 seconds or less |
| `JudgeCheck(complete)` | a model grades the output against `expected["rubric"]` as PASS |

A check is a `Check(name, fn)` where `fn(case, output, latency_ms)` returns a `CheckResult`, so adding your own is a few lines.

### The judge

`JudgeCheck` takes any `complete(prompt) -> str` function, so there is no provider dependency. `examples/openai_judge.py` is an adapter for OpenAI-compatible endpoints.

Two choices worth knowing about:

- The judge must reply in a fixed two-line format. A reply that cannot be parsed, or a judge call that raises, counts as a **failure**. A judge you cannot read is not evidence that the answer was good.
- The judge in the offline example is a keyword matcher, there only so the demo runs without a key. It is not a real judge.

### Tracing

```python
from agent_evals import Tracer

tracer = Tracer("trace.jsonl")

def my_agent(text):
    with tracer.span("retrieve", query=text) as attrs:
        docs = search(text)
        attrs["hits"] = len(docs)
    with tracer.span("generate"):
        return call_model(text, docs)

run(my_agent, cases, checks, tracer)
```

Each span is one JSON line with the case id, name, attributes, status and duration.

## Tests

```bash
python -m unittest discover -s tests
```

## Limits

- Cases run one at a time. There is no concurrency or retry yet.
- Each case runs once. Agents that vary between runs need several samples per case to give a stable score; that is not built in.
- `examples/openai_judge.py` has not been run against a live endpoint in this repository's tests; only the reply parsing is covered.

## License

MIT

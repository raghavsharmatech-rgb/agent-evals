"""Command line: python -m agent_evals <dataset.jsonl> <module:agent> [options]

The agent is any `callable(str) -> str`. Checks come from a
`CHECKS` list in the same module, if it defines one.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

from . import Tracer, load_dataset, run, valid_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent_evals", description=__doc__.splitlines()[0])
    parser.add_argument("dataset", help="path to a JSONL golden dataset")
    parser.add_argument("agent", help="import path of the agent, as module:function")
    parser.add_argument("--min-pass-rate", type=float, default=1.0, help="fail below this (0-1)")
    parser.add_argument("--baseline", help="earlier report; fail if a passing case now fails")
    parser.add_argument("--out", help="write the report as JSON to this path")
    parser.add_argument("--trace", help="write spans as JSONL to this path")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(Path.cwd()))
    module_name, _, attr = args.agent.partition(":")
    if not attr:
        parser.error("agent must look like module:function")
    module = importlib.import_module(module_name)
    agent = getattr(module, attr)
    checks = getattr(module, "CHECKS", [valid_json()])

    tracer = Tracer(args.trace) if args.trace else None
    if tracer and hasattr(module, "set_tracer"):
        module.set_tracer(tracer)

    report = run(agent, load_dataset(args.dataset), checks, tracer)
    print(report.render())
    if args.out:
        report.save(args.out)

    failed = False
    if report.pass_rate() < args.min_pass_rate:
        print(f"\nFAIL: pass rate {report.pass_rate():.0%} is below {args.min_pass_rate:.0%}")
        failed = True
    if args.baseline:
        regressed = report.regressions(args.baseline)
        if regressed:
            print(f"\nFAIL: regressions against baseline: {', '.join(regressed)}")
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

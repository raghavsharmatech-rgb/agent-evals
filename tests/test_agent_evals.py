import json
import tempfile
import unittest
from pathlib import Path

from agent_evals import (
    Case,
    JudgeCheck,
    Tracer,
    contains,
    json_field_equals,
    load_dataset,
    max_latency_ms,
    parse_verdict,
    run,
    valid_json,
)
from agent_evals.__main__ import main

ROOT = Path(__file__).resolve().parent.parent


class DatasetTests(unittest.TestCase):
    def write(self, text):
        f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
        f.write(text)
        f.close()
        return f.name

    def test_loads_cases_and_skips_blank_and_comment_lines(self):
        path = self.write('# header\n\n{"id": "a", "input": "hi", "tags": ["x"]}\n')
        cases = load_dataset(path)
        self.assertEqual(cases, [Case(id="a", input="hi", expected={}, tags=("x",))])

    def test_rejects_duplicate_ids(self):
        path = self.write('{"id": "a", "input": "1"}\n{"id": "a", "input": "2"}\n')
        with self.assertRaisesRegex(ValueError, "duplicate case id"):
            load_dataset(path)

    def test_rejects_bad_json_with_line_number(self):
        path = self.write('{"id": "a", "input": "1"}\n{oops\n')
        with self.assertRaisesRegex(ValueError, ":2: not valid JSON"):
            load_dataset(path)

    def test_rejects_missing_key_and_empty_file(self):
        with self.assertRaisesRegex(ValueError, "missing required key 'input'"):
            load_dataset(self.write('{"id": "a"}\n'))
        with self.assertRaisesRegex(ValueError, "empty"):
            load_dataset(self.write("\n"))


class CheckTests(unittest.TestCase):
    case = Case(id="c", input="q", expected={"tool": "refund", "must_contain": ["Refund"]})

    def test_valid_json(self):
        check = valid_json()
        self.assertTrue(check(self.case, '{"a": 1}', 0).passed)
        self.assertFalse(check(self.case, "not json", 0).passed)
        self.assertFalse(check(self.case, "[1, 2]", 0).passed)

    def test_json_field_equals(self):
        check = json_field_equals("tool")
        self.assertTrue(check(self.case, '{"tool": "refund"}', 0).passed)
        wrong = check(self.case, '{"tool": "none"}', 0)
        self.assertFalse(wrong.passed)
        self.assertIn("expected 'refund'", wrong.detail)
        self.assertFalse(check(self.case, '{"other": 1}', 0).passed)
        self.assertFalse(check(self.case, "nope", 0).passed)

    def test_checks_skip_cases_without_expectation(self):
        bare = Case(id="b", input="q")
        self.assertTrue(json_field_equals("tool")(bare, "nope", 0).passed)
        self.assertTrue(contains()(bare, "", 0).passed)

    def test_contains_is_case_insensitive(self):
        self.assertTrue(contains()(self.case, "a refund is coming", 0).passed)
        self.assertFalse(contains()(self.case, "nothing here", 0).passed)

    def test_max_latency(self):
        self.assertTrue(max_latency_ms(100)(self.case, "", 99).passed)
        self.assertFalse(max_latency_ms(100)(self.case, "", 101).passed)


class JudgeTests(unittest.TestCase):
    case = Case(id="j", input="q", expected={"rubric": "be polite"})

    def test_parse_verdict(self):
        self.assertTrue(parse_verdict("VERDICT: PASS\nREASON: fine").passed)
        result = parse_verdict("verdict: fail\nreason: rude")
        self.assertFalse(result.passed)
        self.assertEqual(result.detail, "rude")

    def test_unparseable_or_ambiguous_reply_fails(self):
        self.assertFalse(parse_verdict("I think it passes").passed)
        self.assertFalse(parse_verdict("VERDICT: PASS\nVERDICT: FAIL").passed)

    def test_judge_check_sends_rubric_and_output(self):
        seen = []

        def complete(prompt):
            seen.append(prompt)
            return "VERDICT: PASS\nREASON: ok"

        self.assertTrue(JudgeCheck(complete)(self.case, "hello there", 0).passed)
        self.assertIn("be polite", seen[0])
        self.assertIn("hello there", seen[0])

    def test_judge_outage_is_a_failure_not_a_pass(self):
        def complete(prompt):
            raise TimeoutError("no answer")

        result = JudgeCheck(complete)(self.case, "x", 0)
        self.assertFalse(result.passed)
        self.assertIn("judge call failed", result.detail)

    def test_judge_skips_cases_without_rubric(self):
        def complete(prompt):
            raise AssertionError("should not be called")

        self.assertTrue(JudgeCheck(complete)(Case(id="n", input="q"), "x", 0).passed)


class RunnerTests(unittest.TestCase):
    cases = [
        Case(id="ok", input="a", expected={"tool": "x"}),
        Case(id="bad", input="b", expected={"tool": "y"}),
    ]
    checks = [valid_json(), json_field_equals("tool")]

    def test_pass_rates_and_failures(self):
        report = run(lambda text: '{"tool": "x"}', self.cases, self.checks)
        self.assertEqual(report.pass_rate(), 0.5)
        self.assertEqual(report.pass_rate("valid_json"), 1.0)
        self.assertEqual(report.pass_rate("tool_matches"), 0.5)
        self.assertEqual([r["id"] for r in report.failures()], ["bad"])
        self.assertIn("bad  tool_matches", report.render())

    def test_agent_exception_fails_the_case_but_not_the_run(self):
        def agent(text):
            if text == "b":
                raise RuntimeError("boom")
            return '{"tool": "x"}'

        report = run(agent, self.cases, self.checks)
        self.assertEqual(len(report.rows), 2)
        bad = report.rows[1]["checks"]
        self.assertFalse(bad["valid_json"]["passed"])
        self.assertIn("RuntimeError: boom", bad["valid_json"]["detail"])

    def test_regressions_against_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.json"
            run(lambda t: json.dumps({"tool": "x" if t == "a" else "y"}), self.cases, self.checks).save(baseline)
            now = run(lambda t: '{"tool": "y"}', self.cases, self.checks)
            self.assertEqual(now.regressions(baseline), ["ok"])

    def test_tracer_records_spans_per_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracer = Tracer(Path(tmp) / "t" / "trace.jsonl")

            def agent(text):
                with tracer.span("step", size=len(text)) as attrs:
                    attrs["done"] = True
                return "{}"

            run(agent, self.cases, [valid_json()], tracer)
            lines = [json.loads(l) for l in tracer.path.read_text().splitlines()]
            self.assertEqual([l["case_id"] for l in lines], ["ok", "bad"])
            self.assertEqual(lines[0]["attrs"], {"size": 1, "done": True})
            self.assertEqual(lines[0]["status"], "ok")

    def test_tracer_records_errors(self):
        tracer = Tracer()
        with self.assertRaises(ValueError):
            with tracer.span("step"):
                raise ValueError("bad")
        self.assertEqual(tracer.spans[0]["status"], "error")


class CliTests(unittest.TestCase):
    def setUp(self):
        import os, sys

        self._cwd = os.getcwd()
        os.chdir(ROOT / "examples")
        sys.path.insert(0, str(ROOT / "examples"))

    def tearDown(self):
        import os

        os.chdir(self._cwd)

    def test_example_v1_fails_and_v2_passes(self):
        self.assertEqual(main(["tickets.jsonl", "router:agent_v1"]), 1)
        self.assertEqual(main(["tickets.jsonl", "router:agent_v2"]), 0)

    def test_min_pass_rate_and_baseline_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "v2.json")
            self.assertEqual(main(["tickets.jsonl", "router:agent_v2", "--out", out]), 0)
            self.assertEqual(main(["tickets.jsonl", "router:agent_v1", "--min-pass-rate", "0.3"]), 0)
            self.assertEqual(
                main(["tickets.jsonl", "router:agent_v1", "--min-pass-rate", "0.3", "--baseline", out]), 1
            )


if __name__ == "__main__":
    unittest.main()

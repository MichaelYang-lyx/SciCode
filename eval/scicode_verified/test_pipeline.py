import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('verified_pipeline', ROOT / 'pipeline.py')
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


class Response:
    def __init__(self, payload):
        self.payload = payload
    def __enter__(self):
        return io.BytesIO(json.dumps(self.payload).encode())
    def __exit__(self, *args):
        return False


class RequestTests(unittest.TestCase):
    def config(self, protocol='openai_chat'):
        return {'model': {'name': 'test-model', 'base_url': 'https://example.test/v1',
                          'protocol': protocol, 'api_key_env': 'FAKE_TEST_KEY'},
                'generation': {'max_tokens': 123, 'temperature': None, 'top_p': None,
                               'top_k': None, 'reasoning_effort': None, 'stream': False,
                               'api_timeout_seconds': 10, 'extra_body': {}}}

    def test_openai_request_and_invalid_short_response(self):
        seen = []
        def request(req, **kwargs):
            seen.append((req.full_url, json.loads(req.data)))
            return Response({'choices': [{'message': {'content': '!'}, 'finish_reason': 'stop'}]})
        with mock.patch.dict(os.environ, {'FAKE_TEST_KEY': 'dummy'}), mock.patch.object(pipeline.urllib.request, 'urlopen', request):
            with self.assertRaisesRegex(pipeline.GenerationIncomplete, 'one-character'):
                pipeline.generate(self.config(), 'hello')
        self.assertEqual(seen[0][0], 'https://example.test/v1/chat/completions')
        self.assertEqual(seen[0][1]['max_tokens'], 123)
        self.assertEqual(seen[0][1]['messages'][0]['content'], 'hello')

    def test_anthropic_request(self):
        seen = []
        def request(req, **kwargs):
            seen.append((req.full_url, json.loads(req.data)))
            return Response({'content': [{'type': 'text', 'text': 'code'}], 'stop_reason': 'end_turn'})
        with mock.patch.dict(os.environ, {'FAKE_TEST_KEY': 'dummy'}), mock.patch.object(pipeline.urllib.request, 'urlopen', request):
            result = pipeline.generate(self.config('anthropic'), 'hello')
        self.assertEqual(result['content'], 'code')
        self.assertEqual(seen[0][0], 'https://example.test/v1/messages')
        self.assertEqual(seen[0][1]['max_tokens'], 123)

    def test_request_budget_and_backoff(self):
        for version, status, delays in [
            ("v2.2", 429, [12, 24, 48, 90, 90, 90, 90]),
            ("v2.2", 503, [3, 6, 12, 24, 48, 90, 90]),
            ("v2", 503, []),
        ]:
            cfg = dict(self.config(), benchmark={"version": version})
            errors = [pipeline.urllib.error.HTTPError("https://example.test", status, "error", {},
                                                     io.BytesIO(b"{}")) for _ in range(8)]
            with (self.subTest(version=version, status=status),
                  mock.patch.object(pipeline.urllib.request, "urlopen", side_effect=errors) as call,
                  mock.patch.object(pipeline.time, "sleep") as sleep):
                with self.assertRaises(pipeline.RequestFailure):
                    pipeline.request_generation(cfg, "prompt")
                self.assertEqual(call.call_count, len(delays) + 1)
                self.assertEqual(sleep.call_args_list, [mock.call(n) for n in delays])

    def test_effort_rejection_and_recovery(self):
        cfg = dict(self.config(), benchmark={"version": "v2.2"})
        cfg["generation"]["extra_body"]["reasoning_effort"] = "max"
        err = pipeline.urllib.error.HTTPError("https://example.test", 400, "error", {},
            io.BytesIO(b'{"error":{"message":"reasoning_effort unsupported"}}'))
        ok = Response({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})
        with (mock.patch.object(pipeline.urllib.request, "urlopen", side_effect=[err, TimeoutError(), ok, ok]) as call,
              mock.patch.object(pipeline.time, "sleep") as sleep):
            for _ in range(2):
                self.assertEqual(pipeline.request_generation(cfg, "prompt")["content"], "ok")
            sleep.assert_called_once_with(6)
            efforts = [json.loads(c.args[0].data).get("reasoning_effort") for c in call.call_args_list]
            self.assertEqual(efforts, ["max", None, None, None])
            self.assertEqual(cfg["generation"]["extra_body"]["reasoning_effort"], "max")

    def test_no_new_answer_on_truncation(self):
        cfg = dict(self.config(), benchmark={"version": "v2.2"})
        response = Response({"choices": [{"message": {"content": "partial"}, "finish_reason": "length"}]})
        with mock.patch.object(pipeline.urllib.request, "urlopen", return_value=response) as call:
            with self.assertRaises(pipeline.GenerationIncomplete):
                pipeline.request_generation(cfg, "prompt")
            call.assert_called_once()

    def test_incomplete_round_is_not_replayed_in_v22(self):
        for version, expected in [("v2.2", 1), ("v2", 2)]:
            with (tempfile.TemporaryDirectory() as folder,
                  mock.patch.object(pipeline, "load_upstream", return_value=SimpleNamespace()),
                  mock.patch.object(pipeline, "verify_config"),
                  mock.patch.object(pipeline, "preflight", return_value=[]),
                  mock.patch.object(pipeline, "run_round", return_value={
                      "round": 1, "status": "incomplete", "incomplete": [{"step": "28.1"}]}) as run):
                path = Path(folder) / "experiment.json"
                path.write_text(json.dumps(dict(source=folder, output=folder, preflight={}, model={"name": "test"},
                                                benchmark=dict(version=version, rounds=1))))
                with mock.patch.object(sys, "argv", ["pipeline.py", "--experiment", str(path)]):
                    pipeline.main()
                self.assertEqual(run.call_count, expected)
                self.assertEqual(json.loads((Path(folder) / "final-summary.json").read_text())["status"], "incomplete")

    def test_resume_generation_compatibility(self):
        a = self.config()['generation']
        b = dict(a, workers_per_round=4, api_timeout_seconds=3600)
        a['workers_per_round'] = 1
        self.assertTrue(pipeline.generation_compatible(a, b))
        self.assertFalse(pipeline.generation_compatible(a, dict(b, temperature=0.5)))


class GradingIsolationTests(unittest.TestCase):
    def test_grading_error_excludes_verdict_and_keeps_later_problems_running(self):
        def grade(config, code, cases, step, directory, stop):
            if step == "33.1":
                raise RuntimeError("injected grader exception")
            return {"step_id": step, "passed": True}

        upstream = SimpleNamespace(
            SKIP=set(), build_prompt=lambda *args: "test prompt", extract_code=lambda text: text,
        )
        problems = [
            {"problem_id": problem, "required_dependencies": "", "sub_steps": [
                {"step_number": f"{problem}.{step}", "test_cases": []} for step in range(1, 4)
            ]}
            for problem in range(33, 38)
        ]
        response = {"content": "pass", "reasoning_content": None, "finish_reason": "stop", "usage": {}}
        with (
            tempfile.TemporaryDirectory() as output,
            mock.patch.object(pipeline, "verify_config"),
            mock.patch.object(pipeline, "generate", return_value=response),
            mock.patch.object(pipeline, "grade_step", side_effect=grade),
        ):
            config = {
                "output": output, "model": {"name": "test", "api_key_env": "FAKE_TEST_KEY"},
                "benchmark": {"with_background": True}, "grading": {"workers_per_round": 1},
                "generation": {"workers_per_round": 1, "stop_on_api_error": False},
                "_config_digest": "test",
            }
            stop = threading.Event()
            result = pipeline.run_round(config, upstream, problems, 1, stop)
            error = json.loads((Path(output) / "errors/round_1/grading_33.1.json").read_text())
            self.assertEqual(error["error_message"], "injected grader exception")
            self.assertFalse(list(Path(output).rglob("33.1.score.json")))
        self.assertFalse(stop.is_set())
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["steps_total"], 14)
        self.assertEqual(result["incomplete"], [
            {"problem_id": "33", "step": "33.1", "phase": "grading", "error": "RuntimeError"}
        ])
        scores = {row["problem_id"]: row for row in result["results"]}
        self.assertIsNone(scores["33"]["problem_correct"])
        self.assertTrue(all(scores[str(i)]["n_steps_scored"] == 3 for i in range(34, 38)))


    def test_v22_mixed_errors_do_not_cancel_the_batch(self):
        def generate(config, prompt):
            if prompt == "34":
                raise TimeoutError()
            return dict(content="pass", reasoning_content=None, finish_reason="stop", usage={})

        def grade(config, code, cases, step, directory, stop):
            if step == "33.1":
                raise pipeline.InfrastructureError("sandbox down")
            if step == "35.1":
                raise OSError("spawn failed")
            return {"step_id": step, "passed": True}

        upstream = SimpleNamespace(SKIP=set(), build_prompt=lambda p, *_: str(p["problem_id"]),
                                   extract_code=lambda text: text)
        problems = [dict(problem_id=i, required_dependencies="", sub_steps=[
            dict(step_number=f"{i}.{j}", test_cases=[]) for j in range(1, 4)]) for i in range(33, 38)]
        with (tempfile.TemporaryDirectory() as output, mock.patch.object(pipeline, "verify_config"),
              mock.patch.object(pipeline, "generate", side_effect=generate),
              mock.patch.object(pipeline, "grade_step", side_effect=grade)):
            config = dict(output=output, model=dict(name="test", api_key_env="TEST_KEY"),
                          benchmark=dict(version="v2.2", with_background=True),
                          grading=dict(workers_per_round=1), _config_digest="test",
                          generation=dict(workers_per_round=1, stop_on_api_error=True))
            stop = threading.Event()
            result = pipeline.run_round(config, upstream, problems, 1, stop)
            self.assertFalse(stop.is_set())
            self.assertEqual(result["steps_total"], 10)
            self.assertEqual({x["step"] for x in result["incomplete"]}, {"33.1", "34.1", "35.1"})
            self.assertEqual(sum(p["problem_correct"] is True for p in result["results"]), 2)
            self.assertEqual(len(list(Path(output).glob("errors/round_1/*.json"))), 3)

    def test_load_upstream_keeps_the_release_extractor(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "eval_clean/run_deepseek_eval.py"
            script.parent.mkdir()
            script.write_text("def extract_code(text): return 'official:' + text")
            upstream = pipeline.load_upstream(Path(folder))
            self.assertEqual(upstream.extract_code("answer"), "official:answer")

    def test_first_pass_and_full_envs(self):
        from contextlib import nullcontext
        for version, flag, first, expected in [
            ("v2.2", None, 0, {"2024": True}),
            ("v2.2", False, 0, {"2024": True}),
            ("v2.2", False, 1, {"2024": False, "2025": True}),
            ("v2.2", True, 0, {"2024": True, "2025": True}),
            ("v2", None, 0, {"2024": True, "2025": True}),
        ]:
            config = {"benchmark": {"version": version}, "source": "/tmp",
                      "grading": {"envs": {"2025": "b", "2024": "a"}, "timeout_seconds": 1800}}
            if flag is not None:
                config["grading"]["full_envs"] = flag
            def proc(rc):
                child = mock.Mock(returncode=rc)
                child.communicate.return_value = ("", "")
                return child
            with (self.subTest(version=version, flag=flag, first=first), tempfile.TemporaryDirectory() as folder,
                  mock.patch.object(pipeline, "cpu_slot", side_effect=lambda *_: nullcontext(0)),
                  mock.patch.object(pipeline, "sandbox_command", return_value=[]) as cmd,
                  mock.patch.object(pipeline.subprocess, "Popen", side_effect=[proc(first), proc(0)])):
                score = pipeline.grade_step(config, "pass", [], "28.1", Path(folder), threading.Event())
                self.assertEqual(score["per_env"], expected)
                self.assertEqual([c.args[0] for c in cmd.call_args_list], ["a","b"][:len(expected)])
                self.assertEqual(pipeline.saved_env_labels(config, score), tuple(expected))
                self.assertEqual((Path(folder) / "28.1.execution.2025.json").exists(), "2025" in expected)
                self.assertNotIn("environment_warnings", score)
                self.assertTrue(score["passed"])
        config["grading"]["full_envs"] = "false"
        with self.assertRaises(ValueError):
            pipeline.full_envs(config)

    def test_official_import_is_not_rewritten(self):
        from contextlib import nullcontext

        config = {"benchmark": {"version": "v2.2"}, "source": "/tmp",
                  "grading": {"envs": {"2024": "a", "2025": "b"}, "timeout_seconds": 1800}}
        code = "import numpy as np\nfrom scipy.integrate import simps\n\ndef answer(): pass"
        scripts = []
        def command(python, path, *args):
            scripts.append(path.read_text())
            return [python]
        first, second = mock.Mock(returncode=1), mock.Mock(returncode=1)
        first.communicate.return_value = ("", "AssertionError")
        second.communicate.return_value = ("", '  File "/test.py", line 2, in <module>\n'
                                           "    from scipy.integrate import simps\n"
                                           "ImportError: cannot import name 'simps'")
        with (tempfile.TemporaryDirectory() as folder,
              mock.patch.object(pipeline, "cpu_slot", side_effect=lambda *_: nullcontext(0)),
              mock.patch.object(pipeline, "sandbox_command", side_effect=command),
              mock.patch.object(pipeline.subprocess, "Popen", side_effect=[first, second])):
            score = pipeline.grade_step(config, code, [], "28.1", Path(folder), threading.Event())
        self.assertEqual(len(scripts), 2)
        self.assertTrue(all(script.startswith(code) for script in scripts))
        self.assertFalse(score["passed"])
        self.assertEqual(score["environment_warnings"], ["2025"])

    def test_environment_failure_does_not_turn_into_a_wrong_answer(self):
        from contextlib import nullcontext

        config = {"benchmark": {"version": "v2"}, "source": "/tmp",
                  "grading": {"envs": {"2024": "a", "2025": "b"}, "timeout_seconds": 1800}}
        def proc(exit_code, trace):
            child = mock.Mock(returncode=exit_code)
            child.communicate.return_value = ("", trace)
            return child
        trace = ('Traceback (most recent call last):\n  File "/test.py", line 1, in <module>\n'
                 '    import missing_dependency\nModuleNotFoundError: missing_dependency')
        for passed in (True, False):
            with (tempfile.TemporaryDirectory() as folder,
                  mock.patch.object(pipeline, "cpu_slot", side_effect=lambda *_: nullcontext(0)),
                  mock.patch.object(pipeline, "sandbox_command", return_value=[]),
                  mock.patch.object(pipeline.subprocess, "Popen", side_effect=[
                      proc(1, trace), proc(0 if passed else 1, "" if passed else "AssertionError")])):
                args = (config, "import missing_dependency\n\ndef answer(): pass", [], "5.1",
                        Path(folder), threading.Event())
                if passed:
                    self.assertTrue(pipeline.grade_step(*args)["passed"])
                else:
                    with self.assertRaisesRegex(RuntimeError, "environment unavailable"):
                        pipeline.grade_step(*args)
                    self.assertFalse((Path(folder) / "5.1.score.json").exists())
                self.assertTrue(json.loads((Path(folder) / "5.1.execution.2024.json").read_text())["environment_error"])


if __name__ == '__main__':
    unittest.main()

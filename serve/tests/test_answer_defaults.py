"""(Lapilli, v0.13) The answers' defaults the page sets (the model configurator): the kept file, the order (the command line or
--config, then the page, then the model file), applied to the next request without a restart, a request's own value still
first, "null" giving the page's own back, the refusals, and the HTTP route beside the context and the image input."""
import json
import tempfile
import time
import unittest
from pathlib import Path

from serve.engine import settings as page
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.tests.test_engine_settings import TEMPLATE, Applied, SpawnEngine
from serve.util.text import ByteTokenizer


class KeptDefaults(unittest.TestCase):
    def test_round_trip_keeps_each_part(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / page.FILE
            page.save(p, {"max_context": 65536, "vision": "off", "defaults": {"temperature": 0.6, "reasoning_effort": "high"}})
            self.assertEqual(page.load(p), {"max_context": 65536, "vision": "off",
                                            "defaults": {"temperature": 0.6, "reasoning_effort": "high"}})
            page.save(p, {"max_context": 65536, "defaults": {}})       # an empty set is not written
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), {"max_context": 65536})

    def test_a_value_it_cannot_accept_is_dropped_alone(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / page.FILE
            p.write_text(json.dumps({"defaults": {"temperature": -1, "top_p": 0.9, "seed": 4, "reasoning_effort": "huge",
                                                  "reasoning_budget_tokens": 2048}}), encoding="utf-8")
            self.assertEqual(page.load(p), {"defaults": {"top_p": 0.9, "reasoning_budget_tokens": 2048}})

    def test_check_default(self):
        self.assertEqual(page.check_default("temperature", 1), 1.0)
        self.assertIsInstance(page.check_default("temperature", 1), float)
        self.assertEqual(page.check_default("top_k", 40.0), 40)
        self.assertEqual(page.check_default("reasoning_budget_tokens", 0), 0)
        for k, v in (("temperature", -0.1), ("top_p", 0), ("top_p", 1.5), ("min_p", 2), ("top_k", -2), ("top_k", 1.5),
                     ("repetition_penalty", 0), ("reasoning_effort", "huge"), ("reasoning_budget_tokens", -1),
                     ("reasoning_budget_tokens", True), ("temperature", None), ("temperature", "0.5"), ("seed", 1)):
            with self.subTest(key=k, value=v), self.assertRaises(ValueError):
                page.check_default(k, v)


class Order(unittest.TestCase):
    def service(self, file=None, launch=None, reasoning=None, kept=None):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        tok = ByteTokenizer()
        svc = Service(SpawnEngine(tok, ["--model", "m.basalt", "--max-context", "32768"]), tok, ChatTemplate.from_file(TEMPLATE),
                      sampling_defaults={**(file or {}), **(launch or {})})
        svc.page_settings = {"path": str(Path(self.dir.name) / page.FILE), "native_context": 65536,
                             "context_source": "default", "vision_source": "default", "vision_available": False}
        svc.sampling_file = dict(file or {})
        svc.sampling_launch = dict(launch or {})
        svc.reasoning_launch = {"reasoning_effort": None, "reasoning_budget_tokens": None, **(reasoning or {})}
        svc.page_defaults = dict(kept or {})
        svc.apply_answer_defaults()
        return svc

    def test_launch_then_page_then_model_file(self):
        svc = self.service(file={"temperature": 0.7, "top_p": 0.8, "top_k": 20}, launch={"top_k": 50},
                           kept={"temperature": 0.3, "top_k": 10, "reasoning_effort": "low"})
        self.assertEqual(svc.sampling_defaults, {"temperature": 0.3, "top_p": 0.8, "top_k": 50})
        self.assertEqual(svc.reasoning_effort, "low")
        self.assertEqual(svc.reasoning_budget_tokens, 0)
        view = {d["key"]: d for d in svc.answer_defaults()}
        self.assertEqual((view["temperature"]["value"], view["temperature"]["source"], view["temperature"]["model_file"]), (0.3, "page", 0.7))
        self.assertEqual((view["top_k"]["value"], view["top_k"]["source"]), (50, "launch"))
        self.assertEqual((view["top_p"]["value"], view["top_p"]["source"]), (0.8, "model file"))
        self.assertEqual((view["min_p"]["value"], view["min_p"]["source"]), (None, "none"))
        self.assertEqual((view["reasoning_effort"]["value"], view["reasoning_effort"]["source"]), ("low", "page"))

    def test_the_launch_reasoning_wins(self):
        svc = self.service(reasoning={"reasoning_effort": "high", "reasoning_budget_tokens": 1024},
                           kept={"reasoning_effort": "low", "reasoning_budget_tokens": 64})
        self.assertEqual((svc.reasoning_effort, svc.reasoning_budget_tokens), ("high", 1024))

    def test_set_applies_at_once_keeps_and_takes_back(self):
        svc = self.service(file={"temperature": 0.7})
        out = svc.set_answer_defaults({"temperature": 0.2, "reasoning_effort": "max", "reasoning_budget_tokens": 4096})
        self.assertEqual(out["status"], "ok")
        self.assertEqual(svc.with_defaults({})["temperature"], 0.2)                 # the next request takes it
        self.assertEqual(svc.with_defaults({"temperature": 0.9})["temperature"], 0.9)   # its own value first
        self.assertEqual((svc.reasoning_effort, svc.reasoning_budget_tokens), ("max", 4096))
        self.assertEqual(page.load(svc.page_settings["path"])["defaults"],
                         {"temperature": 0.2, "reasoning_effort": "max", "reasoning_budget_tokens": 4096})
        svc.set_answer_defaults({"temperature": None, "reasoning_effort": None})    # "↺": the page's own taken back
        self.assertEqual(svc.with_defaults({})["temperature"], 0.7)                 # the model file's again
        self.assertIsNone(svc.reasoning_effort)
        self.assertEqual(page.load(svc.page_settings["path"])["defaults"], {"reasoning_budget_tokens": 4096})

    def test_refusals_change_nothing(self):
        svc = self.service(file={"temperature": 0.7}, launch={"top_k": 50})
        for changes, said in (({"top_k": 10}, "command line"), ({"seed": 1}, "not a setting"), ({"temperature": -1}, "expected"),
                              ({"temperature": 0.5, "top_p": 0}, "top_p"), ({}, "object"), ([1], "object")):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, said):
                    svc.set_answer_defaults(changes)
        self.assertEqual(svc.sampling_defaults, {"temperature": 0.7, "top_k": 50})   # the half-good one left nothing behind
        self.assertFalse(Path(svc.page_settings["path"]).exists())

    def test_without_a_kept_file_it_says_so(self):
        svc = self.service()
        svc.page_settings = None
        with self.assertRaisesRegex(ValueError, "cannot keep"):
            svc.set_answer_defaults({"temperature": 0.5})


class Running(unittest.TestCase):
    def test_each_flag_says_where_it_comes_from(self):
        tok = ByteTokenizer()
        eng = SpawnEngine(tok, ["--model", "m.basalt", "--max-context", "32768", "--vision", "--kv", "int8", "--gpu", "0",
                                "--spec", "4", "--grammar", "on"])
        svc = Service(eng, tok, ChatTemplate.from_file(TEMPLATE))
        svc.page_settings = {"path": "x", "context_source": "page", "vision_source": "default"}
        svc.engine_from = {"config": ["--kv", "--spec"], "command line": ["--spec", "--max-context"]}
        got = [(r["flag"], r["value"], r["source"]) for r in svc.engine_running()]
        self.assertEqual(got, [("--model", "m.basalt", "server"), ("--max-context", "32768", "page"), ("--vision", "", "default"),
                               ("--kv", "int8", "config"), ("--gpu", "0", "engine"), ("--spec", "4", "command line"),
                               ("--grammar", "on", "server")])
        svc.page_settings["context_source"] = "command line"
        self.assertEqual(svc.engine_running()[1]["source"], "command line")

    def test_without_an_engine_command_there_is_no_list(self):
        tok = ByteTokenizer()
        from serve.engine.mock import MockEngine
        svc = Service(MockEngine(tok, "Hi."), tok, ChatTemplate.from_file(TEMPLATE))
        self.assertIsNone(svc.engine_running())


class Route(Applied):
    """Over HTTP, beside the context and the image input (the same server as test_engine_settings.Applied)."""

    def test_defaults_alone_are_applied_at_once(self):
        code, body = self.request("/api/engine-settings", {"defaults": {"temperature": 0.25}})
        self.assertEqual((code, body["status"]), (200, "ok"))
        got = {d["key"]: d for d in self.request("/api/engine-settings")[1]["defaults"]}
        self.assertEqual((got["temperature"]["value"], got["temperature"]["source"]), (0.25, "page"))
        self.assertEqual(self.svc.with_defaults({})["temperature"], 0.25)
        self.assertEqual(self.engine.starts, [])                                     # no restart

    def test_with_a_context_both_are_done_and_the_file_keeps_both(self):
        code, body = self.request("/api/engine-settings", {"defaults": {"top_p": 0.9}, "context": 65536})
        self.assertEqual((code, body["status"]), (202, "pending"))
        self.assertEqual({d["key"]: d["value"] for d in body["defaults"]}["top_p"], 0.9)
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual(page.load(self.svc.page_settings["path"]), {"max_context": 65536, "defaults": {"top_p": 0.9}})
        self.request("/api/engine-settings", {"vision": "off"})                  # a later restart keeps the defaults too
        self.assertEqual(self.wait_state("ok", "failed")["status"], "ok")
        self.assertEqual(page.load(self.svc.page_settings["path"])["defaults"], {"top_p": 0.9})

    def test_route_refusals(self):
        code, body = self.request("/api/engine-settings", {"defaults": {"temperature": "hot"}})
        self.assertEqual(code, 400)
        self.assertIn("temperature", body["error"]["message"])
        code, _ = self.request("/api/engine-settings", {"defaults": {"temperature": 0.5}}, headers={"Origin": "http://evil.example"})
        self.assertEqual(code, 403)                                                # only from the server's own page
        self.assertNotIn("temperature", self.svc.page_defaults)

    # the context/vision tests of the parent run again here with the defaults in place: not needed twice
    test_get_tells_what_runs_and_what_the_page_may_offer = None
    test_a_new_context_restarts_the_engine_and_is_kept = None
    test_vision_off_then_on = None
    test_a_context_that_does_not_start_goes_back = None
    test_when_the_previous_settings_fail_too_the_state_says_so = None
    test_refusals = None


if __name__ == "__main__":
    unittest.main()

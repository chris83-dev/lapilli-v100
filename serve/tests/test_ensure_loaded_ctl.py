"""ensure_loaded's control lines: a ctl held past START_CTL_S refuses when the engine is alive or asleep, and only
continues when the holder is draining a dead process. The fake engine and a spy for _ensure_loaded keep the test host
only: no subprocess, no CUDA.
"""
import threading
import unittest

from serve.engine.errors import EngineStuck
from serve.service_load import ServiceLoad


class FakeEngine:
    def __init__(self, asleep=False):
        self.asleep = asleep
        self.ctl = threading.Lock()

    def alive(self):
        return False


def bare_service(engine, start_ctl_s=0.2):
    """A ServiceLoad with only what ensure_loaded touches, its _ensure_loaded replaced by a call counter."""
    svc = object.__new__(ServiceLoad)
    svc.engine = engine
    svc.vision = None
    svc.external_sleep = False
    svc.boot_error = None
    svc.booting = False
    svc.on_loaded = None
    svc.last_request_at = 0.0
    svc.stopping = threading.Event()
    svc.START_CTL_S = start_ctl_s
    # ServiceCore.loaded(), which Service inherits beside ServiceLoad
    svc.loaded = lambda: not hasattr(svc.engine, "alive") or svc.engine.alive()
    svc.ensure_calls = 0
    def _spy():
        svc.ensure_calls += 1
    svc._ensure_loaded = _spy
    return svc


class EnsureLoadedCtl(unittest.TestCase):
    def test_ctl_held_while_asleep_refuses(self):
        engine = FakeEngine(asleep=True)
        assert engine.ctl.acquire()
        svc = bare_service(engine)
        try:
            with self.assertRaises(EngineStuck):
                svc.ensure_loaded()
        finally:
            engine.ctl.release()
        self.assertEqual(svc.ensure_calls, 0, "_ensure_loaded ran without the control lines")
        self.assertFalse(svc.loading, "loading was left set after the refusal")
        self.assertTrue(engine.ctl.locked() is False)

    def test_ctl_held_while_dead_continues(self):
        engine = FakeEngine(asleep=False)
        assert engine.ctl.acquire()
        svc = bare_service(engine)
        try:
            svc.ensure_loaded()   # the holder drains a dead process: the restart may go on unlocked
        finally:
            engine.ctl.release()
        self.assertEqual(svc.ensure_calls, 1)
        self.assertFalse(svc.loading)

    def test_ctl_free_takes_it_and_releases(self):
        engine = FakeEngine(asleep=False)
        svc = bare_service(engine)
        svc.ensure_loaded()
        self.assertEqual(svc.ensure_calls, 1)
        self.assertFalse(engine.ctl.locked(), "the taken control lines were not released")
        self.assertFalse(svc.loading)


if __name__ == "__main__":
    unittest.main()

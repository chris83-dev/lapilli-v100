"""(Lapilli) The Images tab and the models loaded at once (--max-loaded-models), in v0.17. With one model loaded at a time (the
default, even with several models registered) a job runs as before (Images._run): it takes the shown model's turn and its fifo,
and ends its engine. With several at once it is refused at the start with a sentence the page says in French
(ONE_MODEL_AT_A_TIME, serve/web/lapilli-langue.js), and nothing ends: the cards are shared in v0.18."""
from __future__ import annotations

import threading
import unittest

from serve import images as I
from serve.tests.test_co_resident import CoResident


class ImageJob:
    """One job of the Images tab, run as the tab's worker runs it, sd-server faked (never started): the job, and what the
    engines and the router's books were while it generated."""

    def image(self, card):
        seen = {}
        im = I.Images.__new__(I.Images)                 # no __init__: no worker thread, no installer
        im.router, im.lock, im.queue, im.busy, im.closing = self.router, threading.Lock(), [], 0, False
        im.wake, im.on_completed = threading.Condition(im.lock), None
        im.cfg = I.ImagesConfig(server="sd-server", models="models", card=card)
        im.lanes = [I.Lane(im.cfg, card, im.cfg.port)]

        def generate(lane, part):
            seen["engines"] = {n: self.engines[n].alive() for n in self.NAMES}
            seen["books"] = self.loaded()
            return "completed", None
        im._generate = generate
        job = I.Job(id="1", params={"model": next(iter(I.MODELS)), "count": 1})
        im._run(job)
        return job, seen

    def fresh(self, *names):
        """`names` loaded, in that order (the last one shown), no request running, the events cleared."""
        for name in names:
            self.assertEqual(self.chat(name)[0], 200)
        self.wait_until(self.idle)
        self.assertEqual(self.loaded(), list(names))
        del self.events[:]


class SeveralAtOnce(ImageJob, CoResident):
    NAMES = ("A", "B")
    CARDS = {"A": [0], "B": [1]}
    MAX = 2

    def test_a_job_is_refused_and_nothing_ends(self):
        self.fresh("A", "B")
        job, seen = self.image(0)
        said = getattr(I, "ONE_MODEL_AT_A_TIME", "")
        self.assertEqual((job.state, job.error), ("failed", said.format(n=2)))
        self.assertTrue(job.done.is_set())
        self.assertEqual(seen, {})                      # it never generated
        self.assertEqual(self.order(), [])              # nothing ended, nothing loaded
        self.assertEqual(self.loaded(), ["A", "B"])     # the router's books as they were
        self.assertEqual({n: self.engines[n].alive() for n in self.NAMES}, {"A": True, "B": True})
        with self.router.cv:
            self.assertEqual((self.router.running, sum(self.router.busy.values()), list(self.router.queue)), (0, 0, []))
        self.assertEqual(self.chat("A")[0], 200)        # the models go on serving
        self.assertEqual(self.chat("B")[0], 200)
        self.assertEqual(self.order(), [])


class OneAtATimeSeveralRegistered(ImageJob, CoResident):
    """--max-loaded-models 1 (the default) with several models registered: the path of before, line for line."""
    NAMES = ("A", "B")
    CARDS = {"A": [0], "B": [1]}
    MAX = 1

    def test_the_job_runs_as_before(self):
        self.assertEqual((self.router.multi, self.router.max_loaded), (True, 1))
        self.fresh("B")                                 # B on card 1, the shown model
        job, seen = self.image(0)
        self.assertEqual(seen["engines"], {"A": False, "B": False})   # the shown model ends, whatever its card
        self.assertEqual(seen["books"], ["B"])          # its books as before
        self.assertEqual(self.order(), [("end", "B")])
        self.assertIn("[server] chat model unloaded: the cards make images", self.out.getvalue())
        self.assertNotEqual(job.state, "failed")
        self.assertEqual(self.chat("B")[0], 200)        # its next request loads it again
        self.assertEqual(self.order(), [("end", "B"), ("start", "B")])


class OneModel(ImageJob, CoResident):
    """A router of one model: the job takes its turn and its fifo and ends its engine, whatever its card, as before."""
    NAMES = ("A",)
    CARDS = {"A": [1]}
    MAX = 1

    def test_one_model_leaves_the_cards_as_before(self):
        self.assertFalse(self.router.multi)
        job, seen = self.image(0)                       # not loaded: nothing ends, nothing loads
        self.assertEqual((seen["engines"], self.order()), ({"A": False}, []))
        self.fresh("A")
        job, seen = self.image(0)
        self.assertEqual(seen["engines"], {"A": False})
        self.assertEqual(seen["books"], ["A"])          # a router of one model keeps it in its books, as before
        self.assertEqual(self.order(), [("end", "A")])
        self.assertIn("[server] chat model unloaded: the cards make images", self.out.getvalue())
        self.assertEqual(self.chat("A")[0], 200)
        self.assertEqual(self.order(), [("end", "A"), ("start", "A")])


class OneModelSeveralAllowed(OneModel):
    """A router of one model with --max-loaded-models 2: it cannot load two, so the job runs as before."""
    MAX = 2


if __name__ == "__main__":
    unittest.main()

"""Images.stop(): the state is written even when the waits fail, and self.proc is kept for poll() callers. A fake
process whose wait raises twice (TimeoutExpired on the first and on the kill's second) must not make stop() raise.
"""
import subprocess
import unittest

from serve.images import Images


class FlakyProc:
    """Alive by poll(); terminate and kill are recorded; wait always raises TimeoutExpired."""

    def __init__(self):
        self.calls = []

    def poll(self):
        return None

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")

    def wait(self, timeout=None):
        self.calls.append(f"wait:{timeout}")
        raise subprocess.TimeoutExpired("sd-server", timeout)


class QuietProc:
    """Alive by poll(); the first wait succeeds."""

    def __init__(self):
        self.calls = []

    def poll(self):
        return None

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")

    def wait(self, timeout=None):
        self.calls.append(f"wait:{timeout}")
        return 0


def bare_images(proc):
    images = object.__new__(Images)
    images.proc = proc
    images.server_state = "ready"
    return images


class ImagesStop(unittest.TestCase):
    def test_wait_raises_twice_still_stops(self):
        proc = FlakyProc()
        images = bare_images(proc)
        images.stop()   # must not raise
        self.assertEqual(images.server_state, "stopped")
        self.assertIs(images.proc, proc, "stop() nulled self.proc: poll() callers lost the handle")
        self.assertEqual(proc.calls, ["terminate", "wait:30", "kill", "wait:10"])

    def test_wait_succeeds_without_kill(self):
        proc = QuietProc()
        images = bare_images(proc)
        images.stop()
        self.assertEqual(images.server_state, "stopped")
        self.assertEqual(proc.calls, ["terminate", "wait:30"])

    def test_no_process_still_stops(self):
        images = bare_images(None)
        images.stop()
        self.assertEqual(images.server_state, "stopped")


if __name__ == "__main__":
    unittest.main()

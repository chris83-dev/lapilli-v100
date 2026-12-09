"""(Lapilli) The newer-version check: what the page is told, from GitHub's answer for the latest release (its real shape: the
fields tag_name, html_url and published_at of GET /repos/{owner}/{repo}/releases/latest), offline, turned off."""
from __future__ import annotations

import io
import json
import unittest
import urllib.error

from serve.update_check import RELEASES_PAGE, UpdateCheck, version_tuple

RELEASE = {"tag_name": "v0.13.0-v100.1", "name": "Lapilli v0.13.0",
           "html_url": "https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.13.0-v100.1",
           "published_at": "2026-12-20T10:00:00Z", "assets": []}


class Reponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def ouvreur(corps=None, erreur=None, vu=None):
    def ouvrir(req, timeout=None):
        if vu is not None:
            vu.append((req.full_url, dict(req.header_items()), timeout))
        if erreur:
            raise erreur
        return Reponse(json.dumps(corps).encode() if not isinstance(corps, bytes) else corps)
    return ouvrir


class UpdateCheckTests(unittest.TestCase):
    def test_version_tuple(self):
        self.assertEqual(version_tuple("0.12.0"), (0, 12, 0))
        self.assertEqual(version_tuple("v0.12.0-v100.1"), (0, 12, 0))
        self.assertIsNone(version_tuple("latest"))
        self.assertIsNone(version_tuple(None))

    def test_a_newer_release(self):
        vu = []
        u = UpdateCheck(True, "0.12.0", opener=ouvreur(RELEASE, vu=vu), clock=lambda: 1000.0)
        u.check()
        v = u.view()
        self.assertEqual(v, {"enabled": True, "current": "0.12.0", "checked": 1000, "latest": "v0.13.0-v100.1",
                             "url": RELEASE["html_url"], "published": "2026-12-20", "newer": True, "failed": False})
        url, entetes, delai = vu[0]
        self.assertEqual(url, "https://api.github.com/repos/chris83-dev/lapilli-v100/releases/latest")
        self.assertEqual(entetes.get("User-agent"), "lapilli-update-check")        # generic: nothing about this machine
        self.assertNotIn("Authorization", entetes)
        self.assertEqual(delai, 10)

    def test_the_same_version_or_a_packaging_suffix_is_not_newer(self):
        for tag in ("v0.12.0-v100.1", "v0.12.0-v100.2", "v0.11.0-v100.1"):
            u = UpdateCheck(True, "0.12.0", opener=ouvreur({**RELEASE, "tag_name": tag}))
            u.check()
            self.assertIs(u.view()["newer"], False, tag)

    def test_offline_says_nothing_and_never_up_to_date(self):
        u = UpdateCheck(True, "0.12.0", opener=ouvreur(erreur=urllib.error.URLError("offline")), clock=lambda: 5.0)
        u.check()
        v = u.view()
        self.assertIsNone(v["newer"])
        self.assertIsNone(v["checked"])
        self.assertTrue(v["failed"])

    def test_a_failure_keeps_the_last_answer(self):
        t = [100.0]
        u = UpdateCheck(True, "0.12.0", opener=ouvreur(RELEASE), clock=lambda: t[0])
        u.check()
        u.opener = ouvreur(erreur=TimeoutError())
        t[0] = 200.0
        u.check()
        v = u.view()
        self.assertTrue(v["newer"])
        self.assertEqual(v["checked"], 100)
        self.assertTrue(v["failed"])

    def test_an_unexpected_link_falls_back_to_the_releases_page(self):
        u = UpdateCheck(True, "0.12.0", opener=ouvreur({**RELEASE, "html_url": "https://example.com/x"}))
        u.check()
        self.assertEqual(u.view()["url"], RELEASES_PAGE)

    def test_unreadable_or_too_long_answers_fail(self):
        for corps in (b"not json", b"{" + b" " * 300000 + b"}", {**RELEASE, "tag_name": "nightly"}):
            u = UpdateCheck(True, "0.12.0", opener=ouvreur(corps))
            u.check()
            self.assertTrue(u.view()["failed"])
            self.assertIsNone(u.view()["latest"])

    def test_turned_off(self):
        vu = []
        u = UpdateCheck(False, "0.12.0", opener=ouvreur(RELEASE, vu=vu))
        u.start()
        self.assertIsNone(u.thread)
        self.assertEqual(u.view(), {"enabled": False, "current": "0.12.0"})
        self.assertEqual(vu, [])

    def test_the_thread_waits_then_checks(self):
        vu = []
        u = UpdateCheck(True, "0.12.0", opener=ouvreur(RELEASE, vu=vu), first_delay_s=0.01, interval_s=3600)
        u.start()
        for _ in range(200):
            if vu:
                break
            u.stop.wait(0.01)
        u.stop.set()
        u.thread.join(1)
        self.assertEqual(len(vu), 1)


if __name__ == "__main__":
    unittest.main()

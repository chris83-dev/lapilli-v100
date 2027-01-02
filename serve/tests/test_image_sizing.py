"""A request's image size (min_pixels, max_pixels, do_resize), from each API's fields to the encoder's ENC line."""
import contextlib
import io
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace

from serve.api.responses import input_messages
from serve.engine.vision import EngineVision
from serve.frontend import anthropic_to_messages, media_of, openai_to_messages
from serve.service_prompt import ServicePrompt, _sizing_words

URL = "data:image/png;base64,AA=="


def chat(*parts, **req):
    return openai_to_messages({"messages": [{"role": "user", "content": list(parts)}], **req})[0]


def picture(**options):
    return {"type": "image_url", "image_url": {"url": URL}, **options}


def words(messages):
    return [_sizing_words(item) for item in media_of(messages)]


class Requests(unittest.TestCase):
    def test_each_api_takes_the_size_on_the_part(self):
        want = ["min_pixels=70000 max_pixels=900000"]
        size = {"min_pixels": 70000, "max_pixels": 900000}
        self.assertEqual(words(chat(picture(**size))), want)
        self.assertEqual(words(chat({"type": "image_url", "image_url": {"url": URL, **size}})), want)
        self.assertEqual(words(input_messages({"input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": URL, **size}]}]})), want)
        self.assertEqual(words(anthropic_to_messages({"messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}, **size}]}]})[0]), want)
        self.assertEqual(words(chat(picture(do_resize=False), picture(do_resize=True), picture())), ["resize=0", "", ""])

    def test_the_requests_size_is_for_parts_that_ask_for_none(self):
        for kw in ({"max_pixels": 500000}, {"images_kwargs": {"max_pixels": 500000}}, {"size": {"longest_edge": 500000}}):
            with self.subTest(kw=kw):
                self.assertEqual(words(chat(picture(), picture(max_pixels=9000), picture(do_resize=False), mm_processor_kwargs=kw)),
                                 ["max_pixels=500000", "max_pixels=9000", "resize=0"])
        self.assertEqual(words(input_messages({"mm_processor_kwargs": {"do_resize": False}, "input": [{"role": "user", "content": [
            {"type": "input_image", "image_url": URL}]}]})), ["resize=0"])
        with self.assertRaises(ValueError):
            chat(picture(), mm_processor_kwargs=[1])

    def test_bad_sizes_are_refused(self):
        svc = SimpleNamespace(vision=object())
        for bad in ({"max_pixels": 0}, {"max_pixels": "9"}, {"min_pixels": 1.5}, {"max_pixels": True}, {"do_resize": 0},
                    {"min_pixels": 2000, "max_pixels": 1000}, {"do_resize": False, "max_pixels": 1000}):
            with self.subTest(bad=bad), contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "pixels|do_resize"):
                ServicePrompt._check_images(svc, chat(picture(**bad)), [URL])


class Cache(unittest.TestCase):
    def test_each_size_is_encoded_and_cached_apart(self):
        sent = []

        def encode_images(jobs):
            for _, out, *size in jobs:
                sent.append(size)
                out.write_bytes(" ".join(size).encode() or b"own")
            return ["OK 7 2 2 5"] * len(jobs)

        v = EngineVision({})
        v.attach(SimpleNamespace(encode_images=encode_images))
        self.addCleanup(lambda: shutil.rmtree(v.dir, ignore_errors=True))
        jobs = [("image", b"a", words) for words in ("", "max_pixels=9000", "resize=0")]
        for _ in range(2):
            combined = Path(v.encode_media(jobs)[0]).read_bytes()
            for rows in (b"own", b"max_pixels=9000", b"resize=0"):
                self.assertIn(rows, combined)
        self.assertEqual(sent, [[], ["max_pixels=9000"], ["resize=0"]])


if __name__ == "__main__":
    unittest.main()

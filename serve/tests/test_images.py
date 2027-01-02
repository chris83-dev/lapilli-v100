"""(Lapilli, V100) Images beside the chat (serve/images.py): the checks of a request, OpenAI's request, and the switch
of the cards against a stand-in sd-server run as a real process (fixtures/fake_sd_server.py): a job unloads the chat
engine and starts the image server, a chat load afterwards stops it first; what sd-server is asked (the recipe, the
catalog files, the Turbo's own schedule kept, the base's steps and guidance); a cancel; the HTTP routes."""
from __future__ import annotations

import base64
import contextlib
import dataclasses
import io
import os
import http.client
import json
import socket
import sys
import subprocess
import tempfile
import time
import types
import unittest
from unittest import mock
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.images import AREA_MAX, Images, ImagesConfig, ImagesError, card_compute_cap, check, openai_params
import serve.images as images_mod
from serve.router import Router
from serve.service import Service
from serve.tests.test_lifecycle import ResidentEngine
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
FAKE = Path(__file__).resolve().parent / "fixtures" / "fake_sd_server.py"
QWEN = ROOT / "serve/chat_template.jinja"
REF = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 64).decode()


def png_url(w: int, h: int) -> str:
    """A real PNG of w×h (gray), as a data: URL: the edit model reads the size of its references from their header."""
    import struct
    import zlib

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    rows = b"".join(b"\x00" + b"\x80" * w for _ in range(h))
    raw = chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + raw).decode()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


EDIT_2511 = ("diffusion_models/qwen-image-edit-2511-Q8_0.gguf", "text_encoders/Qwen2.5-VL-7B-Instruct.Q8_0.gguf",
             "text_encoders/Qwen2.5-VL-7B-Instruct.mmproj-f16.gguf", "vae/qwen_image_vae.safetensors")


WAN22 = ("diffusion_models/Wan2.2-TI2V-5B-Q8_0.gguf", "text_encoders/umt5-xxl-encoder-Q8_0.gguf", "vae/wan2.2_vae.safetensors")
# LTX-2.3 Distilled: the 1.0 model sits beside the 1.1 (the catalog takes the 1.1), Gemma 3 12B and its mmproj beside it
LTX23 = ("diffusion_models/ltx-2.3-22b-distilled-Q8_0.gguf", "diffusion_models/ltx-2.3-22b-distilled-1.1-Q8_0.gguf",
         "text_encoders/gemma-3-12b-it-Q8_0.gguf", "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
         "vae/ltx-2.3-22b-distilled_video_vae.safetensors", "vae/ltx-2.3-22b-distilled_audio_vae.safetensors")
# ffmpeg for the video tests: LAPILLI_TEST_FFMPEG, or the one on the PATH
FFMPEG = os.environ.get("LAPILLI_TEST_FFMPEG") or __import__("shutil").which("ffmpeg")


def models_dir(root: Path, vision: bool = True, edit: bool = False, video: bool = False, ltx: bool = False) -> Path:
    m = root / "modeles"
    for rel in ("diffusion_models/qwen_image_2.1-Q8_0.gguf", "diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf",
                "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf", "vae/qwen_image_2.1_vae_bf16.safetensors") + \
            (("text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf",) if vision else ()) + (EDIT_2511 if edit else ()) + \
            (WAN22 if video else ()) + (LTX23 if ltx else ()):
        (m / rel).parent.mkdir(parents=True, exist_ok=True)
        (m / rel).write_bytes(b"x")
    return m


class Checks(unittest.TestCase):
    def test_a_good_request(self):
        p = check({"prompt": "a fox", "width": 1024, "height": 768, "seed": 7, "count": 2, "refs": [REF]})
        self.assertEqual((p["model"], p["width"], p["height"], p["seed"], p["count"], len(p["refs"])), ("turbo", 1024, 768, 7, 2, 1))

    def test_what_is_refused(self):
        for req, word in (({"prompt": " "}, "prompt"), ({"prompt": "x" * 4001}, "prompt"), ({"prompt": "a", "model": "sdxl"}, "model"),
                          ({"prompt": "a", "width": 1000}, "width"), ({"prompt": "a", "height": 128}, "height"),
                          ({"prompt": "a", "width": 2816, "height": 2816}, "size"), ({"prompt": "a", "steps": 0}, "steps"),
                          ({"prompt": "a", "cfg": 21}, "cfg"), ({"prompt": "a", "seed": -2}, "seed"),
                          ({"prompt": "a", "count": 5}, "count"), ({"prompt": "a", "refs": [REF] * 5}, "refs"),
                          ({"prompt": "a", "refs": ["http://example.org/a.png"]}, "refs[0]"),
                          ({"prompt": "a", "refs": ["data:image/png;base64,@@@"]}, "refs[0]"),
                          ({"prompt": "a", "width": True}, "width")):
            with self.subTest(req=str(req)[:60]):
                with self.assertRaisesRegex(ImagesError, "^" + word.replace("[", r"\[").replace("]", r"\]")):
                    check(req)

    def test_a_photo_stored_turned_is_sent_upright(self):
        """A phone's portrait photo can be stored on its side, a tag telling which way is up: the image engine does not read the tag."""
        try:
            from serve.tests.test_exif_orientation import jpeg
            turned, plain = ("data:image/jpeg;base64," + base64.b64encode(jpeg((64, 32), tag)).decode() for tag in (6, None))
        except AttributeError:
            self.skipTest("Pillow is not installed")
        refs = check({"prompt": "a", "refs": [turned, plain, REF]})["refs"]
        self.assertEqual((images_mod.image_size(refs[0]), refs[1:]), ((32, 64), [plain, REF]))

    def test_the_largest_sizes_of_the_model_card_pass(self):
        for w, h in ((2048, 2048), (2400, 1792), (2752, 1536), (1536, 2752), (2528, 1696)):
            self.assertLessEqual(w * h, AREA_MAX)
            check({"prompt": "a", "width": w, "height": h})

    def test_openai_request(self):
        p = openai_params({"prompt": "a fox", "size": "1536x1024", "n": 2})
        self.assertEqual((p["width"], p["height"], p["count"], p["model"]), (1536, 1024, 2, "turbo"))
        self.assertEqual(openai_params({"prompt": "a", "model": "qwen-image-2.1"})["model"], "base")
        self.assertEqual(openai_params({"prompt": "a", "model": "qwen-image-edit-2511"})["model"], "edit-2511")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            for name, m in images_mod.MODELS.items():        # as the page writes it, and as its own API does
                if m.get("kind") != "video":
                    self.assertEqual([openai_params({"prompt": "a", "model": x})["model"] for x in (name, m["label"], m["label"].lower())], [name] * 3)
            openai_params({"prompt": "a"})
        self.assertEqual(out.getvalue(), "")
        with contextlib.redirect_stdout(out):                # OpenAI's own names: a program made for it sends them, whatever answers
            self.assertEqual(openai_params({"prompt": "a", "model": "dall-e-3"})["model"], "turbo")
        self.assertIn("'dall-e-3'", out.getvalue())
        self.assertIn("Qwen Image 2.1 Turbo", out.getvalue())
        with self.assertRaisesRegex(ImagesError, "response_format"):
            openai_params({"prompt": "a", "response_format": "url"})
        with self.assertRaisesRegex(ImagesError, "size"):
            openai_params({"prompt": "a", "size": "big"})

    def test_images_card(self):
        from serve.tests.test_config import parse
        for given, want in ((1, "1"), ("0,1", "0,1"), ("0, 1", "0,1")):      # a number in the file still works
            self.assertEqual(str(parse([], {"server": {"images-card": given}})[0].images_card), want)
        self.assertEqual(parse([])[0].images_card, "0")
        for bad in ("x", "0,", "0,0", "-1"):
            with self.assertRaises((SystemExit, ValueError), msg=bad):
                parse(["--images-card=" + bad])


class CardComputeCap(unittest.TestCase):
    """(Lapilli) The card check before sd-server: nvidia-smi's compute_cap, or None when it cannot tell."""

    def run_with(self, **kw):
        with mock.patch.object(images_mod.subprocess, "run", **kw) as run:
            cap = card_compute_cap(1)
        return cap, run

    def test_a_v100(self):
        cap, run = self.run_with(return_value=subprocess.CompletedProcess([], 0, stdout="7.0\n", stderr=""))
        self.assertEqual(cap, "7.0")
        self.assertEqual(run.call_args.args[0], ["nvidia-smi", "-i", "1", "--query-gpu=compute_cap", "--format=csv,noheader"])

    def test_another_card(self):
        self.assertEqual(self.run_with(return_value=subprocess.CompletedProcess([], 0, stdout="12.0\n", stderr=""))[0], "12.0")

    def test_nothing_known(self):
        for kw in ({"return_value": subprocess.CompletedProcess([], 6, stdout="", stderr="No devices were found")},
                   {"return_value": subprocess.CompletedProcess([], 0, stdout="[N/A]\n", stderr="")},
                   {"return_value": subprocess.CompletedProcess([], 0, stdout="", stderr="")},
                   {"side_effect": FileNotFoundError("nvidia-smi")},
                   {"side_effect": subprocess.TimeoutExpired("nvidia-smi", 5)}):
            self.assertIsNone(self.run_with(**kw)[0], kw)


class Ports(unittest.TestCase):
    def neighbours(self, n: int) -> int:
        """`n` ports in a row, held until the test ends; the first of them."""
        while True:
            with contextlib.ExitStack() as held:
                first = held.enter_context(socket.create_server(("127.0.0.1", 0))).getsockname()[1]
                with contextlib.suppress(OSError, OverflowError):
                    for i in range(1, n):
                        held.enter_context(socket.create_server(("127.0.0.1", first + i)))
                    self.addCleanup(held.pop_all().close)
                    return first

    def test_the_ports_that_a_refusal_names_are_free(self):
        """The other Lapilli may have two cards for its images, and so two ports: the one after its first is taken too."""
        for theirs, mine in ((1, "0"), (2, "0"), (3, "0"), (1, "0,1"), (2, "0,1"), (3, "0,1")):
            with self.subTest(theirs=theirs, mine=mine):
                cfg = ImagesConfig(server="sd-server", models="models/images", port=self.neighbours(theirs), card=mine)
                lanes = [images_mod.Lane(cfg, int(card), i) for i, card in enumerate(mine.split(","))]
                with self.assertRaisesRegex(RuntimeError, f"^port {cfg.port} is already taken") as e:
                    Images.check_port(types.SimpleNamespace(lanes=lanes))
                named = int(str(e.exception).split("--images-port ")[1].split(",")[0])
                self.assertEqual([p for p in range(named, named + len(lanes)) if images_mod.port_taken(p)], [])


class Bench(unittest.TestCase):
    """A chat model, the images beside it and the fake sd-server; no test of its own, so that none runs once in each class."""
    CARD = 1

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.log = root / "fake.jsonl"
        self.models = models_dir(root)
        import os
        self._env = os.environ.get("FAKE_SD_LOG")
        os.environ["FAKE_SD_LOG"] = str(self.log)
        os.environ["GGML_CUDA_P2P"] = "1"                  # the image server must not see it
        tok = ByteTokenizer()
        self.engine = ResidentEngine(tok)
        self.engine.restart = lambda tries=1, e=self.engine: ResidentEngine.restart(e)
        self.engine.restart()
        self.svc = Service(self.engine, tok, ChatTemplate.from_file(QWEN), model_name="chat")
        self.router = Router([self.svc])
        # the base interpreter: a venv's python.exe on Windows only LAUNCHES it, as a child (its reads would not be the
        # process's own, as sd-server.exe's are)
        self.images = Images(ImagesConfig(server=[getattr(sys, "_base_executable", sys.executable), str(FAKE)], models=str(self.models), card=self.CARD,
                                          port=free_port(), log=str(root / "sd.log"), ffmpeg=FFMPEG), self.router)
        self.svc.release_gpu = self.images.release_gpu

    def tearDown(self):
        import os
        self.images.close()
        os.environ.pop("GGML_CUDA_P2P", None)
        if self._env is None:
            os.environ.pop("FAKE_SD_LOG", None)
        else:
            os.environ["FAKE_SD_LOG"] = self._env
        self.tmp.cleanup()

    def notes(self):
        return [json.loads(l) for l in self.log.read_text(encoding="utf-8").splitlines()] if self.log.exists() else []

    def run_job(self, **req):
        job = self.images.submit(check({"prompt": "a fox", **req}))
        self.assertTrue(self.images.wait(job, 60), job.view(with_images=False))
        return job


class Switch(Bench):
    def test_lapilli_starts_the_image_server_on_a_v100_only(self):
        # (Lapilli) a card that reports another compute capability is refused before sd-server starts; a V100 starts it
        with mock.patch.object(images_mod, "card_compute_cap", return_value="8.9") as asked:
            job = self.run_job()
        self.assertEqual(job.state, "failed")
        self.assertIn("V100 cards only", job.error)
        self.assertIn("card 1 reports 8.9", job.error)
        asked.assert_called_with(1)
        self.assertFalse(any("argv" in n for n in self.notes()))     # sd-server never started
        self.assertFalse(self.images._alive())
        with mock.patch.object(images_mod, "card_compute_cap", return_value="7.0"):
            job = self.run_job()
        self.assertEqual(job.state, "completed", job.error)

    def test_a_job_unloads_the_chat_then_a_chat_load_stops_the_image_server(self):
        self.assertTrue(self.engine.alive())
        job = self.run_job()
        self.assertEqual(job.state, "completed", job.error)
        self.assertEqual(len(job.images), 1)
        self.assertFalse(self.engine.alive())               # the chat engine left the cards
        self.assertEqual(self.engine.closes, 1)
        self.assertTrue(self.images._alive())
        start = next(n for n in self.notes() if "argv" in n)
        self.assertEqual((start["cuda_visible_devices"], start["ggml_cuda_p2p"]), ("1", False))
        self.assertIn("127.0.0.1", start["argv"])
        with self.svc.fifo:                                 # a chat request: the image server goes, the engine comes back
            self.svc.ensure_loaded()
        self.assertFalse(self.images._alive())
        self.assertTrue(self.engine.alive())
        self.assertEqual(self.engine.starts, 2)

    def test_what_sd_server_is_asked(self):
        self.run_job()
        turbo = [n["img_gen"] for n in self.notes() if "img_gen" in n][-1]
        self.assertEqual(turbo["model"]["recipe"], "qwen-image-21-turbo")
        self.assertEqual(turbo["model"]["models"], {"diffusion_model": "diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf",
                                                    "llm": "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf",
                                                    "llm_vision": "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
                                                    "vae": "vae/qwen_image_2.1_vae_bf16.safetensors"})
        self.assertNotIn("sample_params", turbo)            # the Turbo keeps its recipe's fixed 8-step schedule
        self.assertEqual((turbo["preview"], turbo["output_format"], turbo["width"]), ("proj", "png", 1024))
        self.run_job(model="base", refs=[REF], negative_prompt="blurry")
        base = [n["img_gen"] for n in self.notes() if "img_gen" in n][-1]
        self.assertEqual(base["model"]["recipe"], "qwen-image-21")
        self.assertEqual(base["model"]["models"]["diffusion_model"], "diffusion_models/qwen_image_2.1-Q8_0.gguf")
        self.assertEqual(base["sample_params"], {"sample_steps": 40, "guidance": {"txt_cfg": 6.0}})
        self.assertEqual((base["ref_images"], base["negative_prompt"]), ([REF], "blurry"))

    def test_one_card_asks_it_the_same_to_the_byte(self):
        """--images-card takes several cards: with one, the requests, the command line and the environment are those of before."""
        self.run_job(count=3, seed=7)
        self.run_job(model="base", seed=-1, negative_prompt="blurry")
        files = lambda name: (f'{{"diffusion_model": "diffusion_models/{name}-Q8_0.gguf", "llm": "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf", '
                              '"llm_vision": "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf", "vae": "vae/qwen_image_2.1_vae_bf16.safetensors"}')
        start, *asked = self.notes()                        # the bytes read, then written again: json gives the same ones
        self.assertEqual([json.dumps(n["img_gen"]) for n in asked], [
            '{"prompt": "a fox", "width": 1024, "height": 1024, "seed": 7, "preview": "proj", "preview_interval": 1, "output_format": "png", '
            f'"model": {{"recipe": "qwen-image-21-turbo", "models": {files("qwen_image_2.1_turbo")}}}, "batch_count": 3}}',
            '{"prompt": "a fox", "width": 1024, "height": 1024, "seed": -1, "preview": "proj", "preview_interval": 1, "output_format": "png", '
            f'"model": {{"recipe": "qwen-image-21", "models": {files("qwen_image_2.1")}}}, "batch_count": 1, "negative_prompt": "blurry", '
            '"sample_params": {"sample_steps": 40, "guidance": {"txt_cfg": 6.0}}}'])
        self.assertEqual(start, {"argv": ["--model-dir", str(self.models), "--listen-ip", "127.0.0.1", "--listen-port", str(self.images.cfg.port),
                                          "-W", "1024", "-H", "1024"], "cuda_visible_devices": "1",
                                 "cuda_device_order": "PCI_BUS_ID", "ggml_cuda_p2p": False})   # --images-card counts as nvidia-smi does

    def test_a_cancel_reaches_sd_server(self):
        job = self.images.submit(check({"prompt": "a fox"}))
        deadline = time.time() + 30
        while job.state != "generating" and time.time() < deadline:
            time.sleep(0.05)
        self.images.cancel(job.id)
        self.assertTrue(self.images.wait(job, 30))
        self.assertEqual(job.state, "cancelled")
        self.assertTrue(any("cancel" in n for n in self.notes()))

    def test_a_cancel_sd_server_does_not_hear_ends_the_job(self):
        """Stuck, or reading a model's files for minutes: it goes on saying "generating". Its process is stopped, the cards come back."""
        with mock.patch("serve.images.CANCEL_S", 1, create=True):
            job = self.images.submit(check({"prompt": "never ends"}))
            deadline = time.time() + 30
            while job.state != "generating" and time.time() < deadline:
                time.sleep(0.05)
            self.images.cancel(job.id)
            self.assertTrue(self.images.wait(job, 10), "the job keeps the cards for ever")
        self.assertEqual((job.state, self.images.making()), ("cancelled", False))
        self.assertEqual(self.run_job().state, "completed")      # the next one starts another sd-server

    def test_two_servers_with_one_images_port(self):
        """Two Lapilli on one machine, each with its Images tab: sd-server shares its port, so the second one's started too, and each image
        went to either. It is refused, before the chat model leaves the card."""
        self.run_job(prompt="the first server's")
        self.svc.release_gpu = None                          # a chat model on its card again, sd-server left where it is
        self.engine.restart()
        first, port = self.images, self.images.cfg.port
        self.images = Images(dataclasses.replace(first.cfg, card=0), self.router)
        try:
            job = self.run_job(prompt="the second server's")
            self.assertEqual((job.state, job.error), ("failed", f"port {port} is already taken, maybe by another Lapilli: restart this server "
                                                                f"with --images-port {port + 1}, for example"))
            self.assertEqual([n["img_gen"]["prompt"] for n in self.notes() if "img_gen" in n], ["the first server's"])
            self.assertTrue(self.engine.alive())
            first.stop()                                     # the port it leaves is free at once
            self.assertEqual(self.run_job().state, "completed")
        finally:
            first.close()

    def test_a_model_installed_during_an_image_is_there_for_the_next_one(self):
        """sd-server knows the files that were there when it started: one at work when an install ends starts again after its image."""
        turbo = self.models / "diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf"
        turbo.unlink()
        job = self.images.submit(check({"prompt": "a fox", "model": "base"}))
        deadline = time.time() + 30
        while job.state != "generating" and time.time() < deadline:
            time.sleep(0.05)
        turbo.write_bytes(b"x")                             # the install puts its last file, then says so
        self.images._installed()
        self.assertTrue(self.images.wait(job, 30))
        self.assertEqual(job.state, "completed", job.error)  # the image under way was left to end
        job = self.run_job(model="turbo")
        self.assertEqual((job.state, job.error), ("completed", None))

    def test_each_model_takes_its_own_files(self):
        """The Edit 2511 files sort BEFORE the 2.1's ("qwen-image-edit" < "qwen_image_2.1", "Qwen2.5" < "Qwen3VL"):
        the first version picked files by sort order and would have given the 2.1 models the edit model and its encoder."""
        models_dir(Path(self.tmp.name), edit=True)
        f = self.images.files()
        self.assertEqual(f["base"], {"diffusion_model": "diffusion_models/qwen_image_2.1-Q8_0.gguf",
                                     "llm": "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf",
                                     "llm_vision": "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
                                     "vae": "vae/qwen_image_2.1_vae_bf16.safetensors"})
        self.assertEqual(f["turbo"]["diffusion_model"], "diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf")
        self.assertEqual(f["edit-2511"], {"diffusion_model": "diffusion_models/qwen-image-edit-2511-Q8_0.gguf",
                                          "llm": "text_encoders/Qwen2.5-VL-7B-Instruct.Q8_0.gguf",
                                          "llm_vision": "text_encoders/Qwen2.5-VL-7B-Instruct.mmproj-f16.gguf",
                                          "vae": "vae/qwen_image_vae.safetensors"})
        st = self.images.state()["models"]
        self.assertEqual(list(st), ["turbo", "base", "edit-2511-lightning", "edit-2511", "wan22-5b", "ltx23"])   # the page's order
        self.assertFalse(st["edit-2511-lightning"]["available"])           # its LoRA is not in loras/ here
        self.assertEqual((st["edit-2511"]["refs"], st["edit-2511"]["steps"], st["edit-2511"]["cfg"], st["turbo"]["fixed"]),
                         ("required", 20, 4.0, True))
        self.assertEqual((st["edit-2511"]["refs_area_max"], st["edit-2511"]["area_max"], st["turbo"]["refs_area_max"]), (768 * 768, 1024 * 1024, None))

    def test_the_edit_model_edits(self):
        models_dir(Path(self.tmp.name), edit=True)
        with self.assertRaisesRegex(ImagesError, "^refs: the Qwen Image Edit 2511 model edits images"):
            self.images.submit(check({"prompt": "make it night", "model": "edit-2511"}))
        ref768 = png_url(768, 768)
        job = self.run_job(model="edit-2511", refs=[ref768])            # 768×768: the largest reference it reads right
        self.assertEqual(job.state, "completed", job.error)
        body = [n["img_gen"] for n in self.notes() if "img_gen" in n][-1]
        self.assertEqual(body["model"]["recipe"], "qwen-image-edit-2511")
        self.assertEqual(body["model"]["models"]["llm"], "text_encoders/Qwen2.5-VL-7B-Instruct.Q8_0.gguf")
        self.assertEqual(body["sample_params"], {"sample_steps": 20, "guidance": {"txt_cfg": 4.0}})
        self.assertEqual(body["ref_images"], [ref768])

    def test_the_edit_model_reads_its_references_small_enough(self):
        """(measured) sd.cpp gives the vision encoder each reference at its own size: beyond ~0.6 megapixels in all the
        edits drift (896×896 a wrong sign, 1024×1024 a drawing, on the GPU as on the CPU; two of 768×768, the instruction
        ignored). The references together: 768×768 at most, refused beyond with the reason; the output ~1 megapixel at most."""
        models_dir(Path(self.tmp.name), edit=True)
        with self.assertRaisesRegex(ImagesError, r"^refs: the Qwen Image Edit 2511 model reads its reference images together at up "
                                                 r"to 0\.59 megapixels here, 0\.80 sent: make them smaller$"):
            self.images.submit(check({"prompt": "night", "model": "edit-2511", "refs": [png_url(896, 896)]}))
        with self.assertRaisesRegex(ImagesError, r"^refs: .* 0\.59 megapixels here, 0\.60 sent"):      # two that fit alone
            self.images.submit(check({"prompt": "night", "model": "edit-2511", "refs": [png_url(544, 544), png_url(544, 560)]}))
        with self.assertRaisesRegex(ImagesError, "^size: the Qwen Image Edit 2511 model makes images of 1.0 megapixels at most"):
            self.images.submit(check({"prompt": "night", "model": "edit-2511", "width": 1376, "height": 1024, "refs": [png_url(256, 256)]}))
        with self.assertRaisesRegex(ImagesError, r"^refs\[1\]: the size of this image could not be read"):
            self.images.submit(check({"prompt": "night", "model": "edit-2511", "refs": [png_url(256, 256), REF]}))
        two = self.run_job(model="edit-2511", width=1024, height=768, refs=[png_url(528, 528), png_url(528, 528)])
        self.assertEqual(two.state, "completed", two.error)                 # 2 × 278,784 pixels: read right (measured)

    def test_a_model_with_a_lora(self):
        """A model may name LoRAs (an acceleration such as Lightning): offered only with its file, sent by the id
        sd-server lists for it, with its own fixed schedule (8 steps, guidance 1) sent too."""
        from serve import images as im
        models_dir(Path(self.tmp.name), edit=True)
        im.MODELS["edit-fast"] = {**im.MODELS["edit-2511"], "label": "Edit fast", "steps": 8, "cfg": 1.0, "fixed": True,
                                  "loras": [{"file": "loras/Lightning-8steps*.safetensors", "multiplier": 1.0}]}
        try:
            self.assertNotIn("edit-fast", self.images.files())          # its LoRA is not there yet
            (self.models / "loras").mkdir()
            (self.models / "loras/Lightning-8steps-V1.0-bf16.safetensors").write_bytes(b"x")
            self.assertTrue(self.images.state()["models"]["edit-fast"]["fast"])
            job = self.run_job(model="edit-fast", refs=[png_url(512, 512)])
            self.assertEqual(job.state, "completed", job.error)
            body = [n["img_gen"] for n in self.notes() if "img_gen" in n][-1]
            self.assertEqual(body["lora"], [{"path": "Lightning-8steps-V1.0-bf16.safetensors", "multiplier": 1.0}])
            self.assertEqual(body["sample_params"], {"sample_steps": 8, "guidance": {"txt_cfg": 1.0}})
            self.assertNotIn("@loras", body["model"]["models"])
        finally:
            del im.MODELS["edit-fast"]

    def test_a_change_of_model_says_what_it_reads(self):
        """(soir) after Edit 2511, the Turbo's first image waited 3 min 15 s under "preparing": sd-server read the
        Turbo's files from the hard disk. The job says it, measured: the bytes read for it, and the bytes of its files."""
        import serve.images as im
        for rel in ("diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf", "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf"):
            (self.models / rel).write_bytes(os.urandom(3 << 20))
        size = sum(f.stat().st_size for f in (self.models / r for r in (
            "diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf", "text_encoders/Qwen3VL-8B-Instruct-Q8_0.gguf",
            "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf", "vae/qwen_image_2.1_vae_bf16.safetensors")))
        seen = []
        with mock.patch.object(im, "READ_SHOWN", 1 << 20):
            for _ in range(2):                              # the first image reads the files; the second, same model, does not
                job = self.images.submit(check({"prompt": "a fox"}))
                marks = []
                while not self.images.wait(job, 0.05):
                    pr = dict(job.progress)
                    if "read_bytes" in pr:
                        marks.append((pr["stage"], pr["read_bytes"], pr["files_bytes"]))
                self.assertEqual(job.state, "completed", job.error)
                seen.append(marks)
        self.assertTrue(seen[0], "no reading shown for the first image")
        self.assertEqual({(st, fb) for st, _, fb in seen[0]}, {("preparing", size)})
        self.assertGreaterEqual(max(rb for _, rb, _ in seen[0]), 3 << 20)
        self.assertLessEqual(max(rb for _, rb, _ in seen[0]), size)
        self.assertEqual(seen[1], [])

    @unittest.skipUnless(FFMPEG, "ffmpeg is needed for the video tests (LAPILLI_TEST_FFMPEG)")
    def test_a_video_job(self):
        """Wan 2.2 TI2V-5B: sd-server's vid_gen with its frames, 24 frames a second, the start image as init_image,
        the AVI it gives (MJPEG) made MP4 by ffmpeg, the job telling its frames and frame rate."""
        models_dir(Path(self.tmp.name), video=True)
        st = self.images.state()["models"]["wan22-5b"]
        self.assertEqual((st["available"], st["kind"], st["fps"], st["frames_max"], st["frames_step"], st["refs_max"]),
                         (True, "video", 24, 121, 4, 1))
        debut = png_url(832, 480)
        job = self.run_job(model="wan22-5b", width=832, height=480, frames=33, refs=[debut])
        self.assertEqual(job.state, "completed", job.error)
        body = [n["vid_gen"] for n in self.notes() if "vid_gen" in n][-1]
        self.assertEqual((body["model"]["recipe"], body["video_frames"], body["fps"], body["output_format"], body["init_image"]),
                         ("wan22-ti2v-5b", 33, 24, "avi", debut))
        self.assertNotIn("ref_images", body)
        self.assertNotIn("batch_count", body)
        self.assertEqual(body["sample_params"], {"sample_steps": 20, "guidance": {"txt_cfg": 5.0}})
        self.assertTrue(body["negative_prompt"].startswith("色调艳丽，过曝，静态"))   # Wan's own, none being given
        self.assertEqual(len(body["negative_prompt"]), 137)
        self.assertEqual(job.video[4:8], b"ftyp")                       # an MP4
        self.assertEqual(job.poster[:3], b"\xff\xd8\xff")                 # its first frame, a JPEG
        # H.264 in the standard range (the MJPEG frames are full range: many players show that washed out)
        probe = Path(FFMPEG).with_name("ffprobe" + Path(FFMPEG).suffix)
        if probe.is_file():
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "v.mp4").write_bytes(job.video)
                out = subprocess.run([str(probe), "-v", "error", "-select_streams", "v:0", "-show_entries",
                                      "stream=codec_name,pix_fmt,color_range", "-of", "compact=p=0", str(Path(d) / "v.mp4")],
                                     capture_output=True, text=True, timeout=60).stdout.strip()
            self.assertEqual(out, "codec_name=h264|pix_fmt=yuv420p|color_range=tv")
        v = job.view(with_images=False)
        self.assertEqual((v["kind"], v["video"]["frames"], v["video"]["fps"], v["video"]["mime"], v["video"]["bytes"],
                          v["video"]["poster"]), ("video", 5, 24, "video/mp4", len(job.video), len(job.poster)))
        self.assertEqual(job.images, [])
        self.assertEqual((st["negative_default"], st["decode_us_per_px"]), (True, 2.2))
        # a negative prompt given is sent as it is
        job = self.run_job(model="wan22-5b", width=832, height=480, frames=9, negative_prompt="blurry, static")
        self.assertEqual(job.state, "completed", job.error)
        body = [n["vid_gen"] for n in self.notes() if "vid_gen" in n][-1]
        self.assertEqual((body["negative_prompt"], body["video_frames"]), ("blurry, static", 9))
        self.assertNotIn("init_image", body)
        # an image model has no default negative prompt
        self.assertFalse(self.images.state()["models"]["turbo"]["negative_default"])
        # the pill's "Video model loaded": the kind of the last model the image server ran, none once it stops
        self.assertEqual(self.images.summary()["loaded"], "video")
        self.assertEqual(self.run_job().state, "completed")             # a Turbo image after it
        self.assertEqual(self.images.summary()["loaded"], "image")
        self.images.release_gpu()
        self.assertIsNone(self.images.summary()["loaded"])

    @unittest.skipUnless(FFMPEG, "ffmpeg is needed for the video tests (LAPILLI_TEST_FFMPEG)")
    def test_an_ltx_video_with_its_sound(self):
        """LTX-2.3 Distilled 1.1: sd-server's recipe ltx23-distilled with its five files (the 1.1 model, not the 1.0
        beside it; Gemma, not its mmproj), no steps nor guidance sent (the recipe's 8 and 1), 24 frames a second; its AVI's sound
        kept in the MP4 (AAC) and told by the job."""
        root = Path(self.tmp.name)
        models_dir(root, video=True, ltx=True)
        (root / "modeles" / "text_encoders" / "gemma-3-12b-it-mmproj-F16.gguf").write_bytes(b"x")
        st = self.images.state()["models"]["ltx23"]
        self.assertEqual((st["available"], st["kind"], st["fps"], st["frames_step"], st["fixed"], st["audio"], st["decode_us_per_px"]),
                         (True, "video", 24, 8, True, True, 0.32))
        self.assertEqual(list(self.images.state()["models"])[-2:], ["wan22-5b", "ltx23"])
        job = self.run_job(model="ltx23", width=768, height=512, frames=121)
        self.assertEqual(job.state, "completed", job.error)
        body = [n["vid_gen"] for n in self.notes() if "vid_gen" in n][-1]
        self.assertEqual((body["model"]["recipe"], body["video_frames"], body["fps"]), ("ltx23-distilled", 121, 24))
        self.assertEqual(body["model"]["models"], {
            "diffusion_model": "diffusion_models/ltx-2.3-22b-distilled-1.1-Q8_0.gguf", "llm": "text_encoders/gemma-3-12b-it-Q8_0.gguf",
            "embeddings_connectors": "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
            "vae": "vae/ltx-2.3-22b-distilled_video_vae.safetensors", "audio_vae": "vae/ltx-2.3-22b-distilled_audio_vae.safetensors"})
        self.assertNotIn("sample_params", body)                 # the recipe's own 8 steps, guidance 1
        self.assertNotIn("negative_prompt", body)               # no default (guidance 1 makes no negative pass)
        self.assertEqual(job.view(with_images=False)["video"]["audio"], True)
        probe = Path(FFMPEG).with_name("ffprobe" + Path(FFMPEG).suffix)
        if probe.is_file():
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "v.mp4").write_bytes(job.video)
                out = subprocess.run([str(probe), "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of", "compact=p=0",
                                      str(Path(d) / "v.mp4")], capture_output=True, text=True, timeout=60).stdout.split()
            self.assertEqual(sorted(out), ["codec_name=aac|codec_type=audio", "codec_name=h264|codec_type=video"])
        # Wan 2.2's video has no sound, and says so
        job = self.run_job(model="wan22-5b", width=832, height=480, frames=9)
        self.assertEqual((job.state, job.view(with_images=False)["video"]["audio"]), ("completed", False))
        # its frames go by 8
        with self.assertRaisesRegex(ImagesError, r"^frames: from 9 to 121, one more than a multiple of 8"):
            check({"prompt": "a storm", "model": "ltx23", "frames": 33 + 4})
        self.assertEqual(check({"prompt": "a storm", "model": "ltx23", "frames": 49})["frames"], 49)

    def test_the_video_checks(self):
        """A video: 1 + 4k frames up to 121, one at a time, one start image at most, 1280×704 at most."""
        for req, motif in (({"frames": 34}, r"^frames: from 5 to 121, one more than a multiple of 4"),
                           ({"frames": 125}, r"^frames: from 5 to 121"), ({"frames": True}, r"^frames"),
                           ({"count": 2}, r"^count: a video is made one at a time"),
                           ({"refs": [REF, REF]}, r"^refs: one start image at most")):
            with self.subTest(req=str(req)[:40]):
                with self.assertRaisesRegex(ImagesError, motif):
                    check({"prompt": "a fox", "model": "wan22-5b", **req})
        self.assertEqual(check({"prompt": "a fox", "model": "wan22-5b"})["frames"], 49)     # 2 s at 24 frames a second
        models_dir(Path(self.tmp.name), video=True)
        if FFMPEG:
            with self.assertRaisesRegex(ImagesError, "^size: the Wan 2.2 Video model makes videos of 0.9 megapixels at most"):
                self.images.submit(check({"prompt": "a fox", "model": "wan22-5b", "width": 1376, "height": 768}))

    def test_a_video_model_needs_ffmpeg(self):
        """Without ffmpeg the page could not play sd-server's AVI: the video model is not offered. The ffmpeg is the
        one given (--images-ffmpeg), else the one the tab's Install put in the model folder, else the system's (PATH)."""
        from serve.images_install import ffmpeg_path
        models_dir(Path(self.tmp.name), video=True)
        self.images.cfg.ffmpeg = None
        with mock.patch("serve.images.shutil.which", lambda name: None):
            self.assertFalse(self.images.state()["models"]["wan22-5b"]["available"])
            # the one Install put in the model folder
            p = ffmpeg_path(self.images.cfg.models)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"ffmpeg")
            self.assertTrue(self.images.state()["models"]["wan22-5b"]["available"])
            self.assertEqual(self.images.ffmpeg(), str(p))
            p.unlink()
        with mock.patch("serve.images.shutil.which", lambda name: "/usr/bin/ffmpeg"):
            self.assertTrue(self.images.state()["models"]["wan22-5b"]["available"])     # the system's
        # one given that is not there: nothing else is looked for
        self.images.cfg.ffmpeg = str(Path(self.tmp.name) / "absent" / "ffmpeg.exe")
        with mock.patch("serve.images.shutil.which", lambda name: "/usr/bin/ffmpeg"):
            self.assertFalse(self.images.state()["models"]["wan22-5b"]["available"])

    def test_edit_2511_lightning(self):
        """The same files as Edit 2511, with lightx2v's Lightning LoRA: 8 steps and guidance 1 sent, the LoRA by
        sd-server's own id; offered only with its LoRA file."""
        models_dir(Path(self.tmp.name), edit=True)
        (self.models / "loras").mkdir()
        (self.models / "loras/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors").write_bytes(b"x")
        self.assertTrue(self.images.state()["models"]["edit-2511-lightning"]["available"])
        job = self.run_job(model="edit-2511-lightning", refs=[png_url(768, 768)])
        self.assertEqual(job.state, "completed", job.error)
        body = [n["img_gen"] for n in self.notes() if "img_gen" in n][-1]
        self.assertEqual((body["model"]["recipe"], body["model"]["models"]["diffusion_model"]),
                         ("qwen-image-edit-2511", "diffusion_models/qwen-image-edit-2511-Q8_0.gguf"))
        self.assertEqual(body["lora"], [{"path": "Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors", "multiplier": 1.0}])
        self.assertEqual(body["sample_params"], {"sample_steps": 8, "guidance": {"txt_cfg": 1.0}})

    def test_an_edit_model_without_its_vision_projector_is_not_offered(self):
        models_dir(Path(self.tmp.name), edit=True)
        (self.models / "text_encoders/Qwen2.5-VL-7B-Instruct.mmproj-f16.gguf").unlink()
        self.assertNotIn("edit-2511", self.images.files())
        self.assertFalse(self.images.state()["models"]["edit-2511"]["available"])
        self.assertTrue(self.images.state()["models"]["base"]["available"])

    def test_editing_needs_the_vision_projector(self):
        (self.models / "text_encoders/mmproj-Qwen3VL-8B-Instruct-F16.gguf").unlink()
        with self.assertRaisesRegex(ImagesError, "vision projector"):
            self.images.submit(check({"prompt": "a", "refs": [REF]}))
        self.assertFalse(self.images.state()["models"]["turbo"]["edit"])



class TwoCards(Bench):
    """--images-card 0,1: an sd-server on each card, batches shared, queued jobs side by side."""
    CARD = "0,1"

    def setUp(self):
        for what in (mock.patch.object(images_mod, "card_compute_cap", return_value="7.0"),      # whatever this machine's cards are
                     mock.patch("serve.util.vram.free_mib", return_value=32_000)):
            what.start()
            self.addCleanup(what.stop)
        super().setUp()
        for lane in self.images.lanes:                  # the port after a free one may be another test's
            lane.port = free_port()

    def until(self, what):
        end = time.monotonic() + 30
        while not what():
            self.assertLess(time.monotonic(), end, "still waiting after 30 s")
            time.sleep(0.01)

    def bodies(self):
        return [n["img_gen"] for n in self.notes() if "img_gen" in n]

    def test_a_batch_is_shared_between_the_cards(self):
        job = self.run_job(count=3, seed=10)
        self.assertEqual((job.state, len(job.images)), ("completed", 3), job.error)
        self.assertEqual(sorted((b["seed"], b["batch_count"]) for b in self.bodies()), [(10, 2), (12, 1)])
        starts = [n for n in self.notes() if "argv" in n]
        self.assertEqual(sorted(n["cuda_visible_devices"] for n in starts), ["0", "1"])
        self.assertEqual({n["cuda_device_order"] for n in starts}, {"PCI_BUS_ID"})      # the same numbers for both programs
        self.assertEqual(len({n["argv"][n["argv"].index("--listen-port") + 1] for n in starts}), 2)
        with self.svc.fifo:
            self.svc.ensure_loaded()
        self.assertFalse(any(lane.alive() for lane in self.images.lanes))
        self.assertTrue(self.engine.alive())

    def test_one_image_uses_one_card_and_the_one_that_has_the_model(self):
        self.run_job()
        self.run_job(model="base", count=1)
        self.assertEqual(sum("argv" in n for n in self.notes()), 1)

    def test_queued_jobs_run_side_by_side(self):
        jobs = [self.images.submit(check({"prompt": "a fox"})) for _ in range(2)]
        for j in jobs:
            self.assertTrue(self.images.wait(j, 60))
            self.assertEqual(j.state, "completed", j.error)
        self.assertLess(max(j.started for j in jobs), min(j.finished for j in jobs))

    def test_a_waiting_chat_goes_before_the_next_queued_job(self):
        first = self.images.submit(check({"prompt": "a fox"}))
        self.until(lambda: first.parts)
        turn = self.router.join(self.svc)
        second = self.images.submit(check({"prompt": "a fox"}))
        self.assertTrue(self.router.wait(turn, 60))
        self.assertEqual((first.state, second.started), ("completed", None))
        self.router.leave(turn)
        self.assertTrue(self.images.wait(second, 60))
        self.assertGreaterEqual(second.started, first.finished)

    def test_cancel_stops_both_shares(self):
        job = self.images.submit(check({"prompt": "a fox", "count": 4}))
        self.until(lambda: len(job.parts) == 2 and all(x.remote for x in job.parts))
        self.images.cancel(job.id)
        self.assertTrue(self.images.wait(job, 30))
        self.assertEqual(job.state, "cancelled")
        self.assertGreaterEqual(sum("cancel" in n for n in self.notes()), 2)

    def test_a_cancel_one_card_does_not_hear_stops_its_sd_server_alone(self):
        stuck, other = [self.images.submit(check({"prompt": p})) for p in ("never ends", "a fox")]
        self.until(lambda: stuck.state == other.state == "generating")
        with mock.patch.object(images_mod, "CANCEL_S", 1):
            self.images.cancel(stuck.id)
            self.assertTrue(self.images.wait(stuck, 30), "the job keeps its card for ever")
        self.assertTrue(self.images.wait(other, 30))
        self.assertEqual((stuck.state, other.state), ("cancelled", "completed"), other.error)
        self.assertEqual([lane.alive() for lane in self.images.lanes], [False, True])

    def test_a_model_installed_during_an_image_waits_for_an_sd_server_that_knows_it(self):
        """The idle card's sd-server started before the install ended: it would refuse the new model's files."""
        turbo = self.models / "diffusion_models/qwen_image_2.1_turbo-Q8_0.gguf"
        turbo.unlink()
        self.assertEqual(self.run_job(model="base", count=2).state, "completed")      # an sd-server on each card
        first = self.images.submit(check({"prompt": "a fox", "model": "base"}))
        self.until(lambda: first.state == "generating")
        turbo.write_bytes(b"x")                             # the install puts its last file, then says so
        self.images._installed()
        job = self.run_job(model="turbo")
        self.assertEqual((first.state, job.state, job.error), ("completed", "completed", None))

    def test_a_card_that_fails_fails_the_batch_and_the_next_job_runs(self):
        with mock.patch.object(images_mod, "card_compute_cap", side_effect=lambda c: "8.9" if c == 1 else "7.0"):
            job = self.run_job(count=2)
        self.assertEqual(job.state, "failed")
        self.assertIn("card 1 reports 8.9", job.error)
        self.assertEqual(self.run_job(count=2).state, "completed")

    def side_by_side(self, *asked):
        """Jobs at work at the same time, each on its card."""
        jobs = [self.images.submit(check({"prompt": "a fox", **x})) for x in asked]
        self.until(lambda: all(j.parts and j.parts[0].remote for j in jobs))
        self.assertEqual([j.state for j in jobs], ["generating"] * len(jobs))
        self.assertEqual(sorted(j.parts[0].lane.card for j in jobs), [0, 1])
        return jobs

    @unittest.skipUnless(FFMPEG, "ffmpeg is needed for the video tests (LAPILLI_TEST_FFMPEG)")
    def test_a_video_beside_an_image(self):
        models_dir(Path(self.tmp.name), video=True)
        video, image = self.side_by_side({"model": "wan22-5b", "width": 832, "height": 480, "frames": 9}, {})
        for job in (video, image):
            self.assertTrue(self.images.wait(job, 60))
            self.assertEqual(job.state, "completed", job.error)
        self.assertEqual((video.video[4:8], video.images, image.video, len(image.images)), (b"ftyp", [], None, 1))
        self.assertEqual({x.loaded_kind for x in self.images.lanes}, {"video", "image"})

    def test_a_cancel_of_one_of_two_jobs(self):
        kept, dropped = self.side_by_side({}, {})
        self.images.cancel(dropped.id)
        for job, state in ((dropped, "cancelled"), (kept, "completed")):
            self.assertTrue(self.images.wait(job, 60))
            self.assertEqual(job.state, state, job.error)
        self.assertEqual([x.alive() for x in self.images.lanes], [True, True])

    def test_an_sd_server_that_dies_during_a_batch(self):
        """The job fails and says it, the other card's share ends at once; the next batch starts that sd-server again, and it alone."""
        job = self.images.submit(check({"prompt": "a fox", "count": 4}))
        self.until(lambda: len(job.parts) == 2 and all(x.remote for x in job.parts))
        dead = job.parts[1].lane
        dead.proc.kill()
        self.assertTrue(self.images.wait(job, 30))
        self.assertEqual((job.state, job.error, job.images), ("failed", "the image server stopped during the job", []))
        self.assertEqual((job.parts[0].state, sum("cancel" in n for n in self.notes())), ("cancelled", 1))
        self.assertEqual([x.alive() for x in self.images.lanes], [x is not dead for x in self.images.lanes])
        self.assertEqual(self.run_job(count=2).state, "completed")
        self.assertEqual([n["cuda_visible_devices"] for n in self.notes() if "argv" in n][2:], [str(dead.card)])

    def test_the_images_of_a_batch_keep_their_order(self):
        job = images_mod.Job(id="x", params={"count": 3})
        first, last = job.parts = [images_mod.Part(job, 0, 2), images_mod.Part(job, 2, 1)]
        first.images, last.images = ["1", "2"], ["3"]
        self.images._part_done(last, "completed", None)         # the last card is done first
        self.assertFalse(job.done.is_set())
        self.images._part_done(first, "completed", None)
        self.assertEqual((job.state, job.images), ("completed", ["1", "2", "3"]))

    def test_the_tab_names_every_card(self):
        self.assertEqual(self.images.state()["card"], "0, 1")

    def test_each_card_has_its_log(self):
        """Two programs that write one file overwrite each other on Windows; and the error names the log to read."""
        logs = [Path(self.tmp.name) / name for name in ("sd.log", "sd.card1.log")]
        self.assertEqual(self.run_job(count=2).state, "completed")
        for lane, log in zip(self.images.lanes, logs):
            self.assertEqual(log.read_text().strip(), f"listening on port {lane.port}")
        self.images.stop()
        self.images.lanes[1].cfg = dataclasses.replace(self.images.cfg, server=[sys.executable, "-c", "raise SystemExit(7)"])
        job = self.run_job(count=2)
        self.assertEqual((job.state, job.error), ("failed", f"the image server stopped at start (exit code 7, log {logs[1]})"))

    def test_the_batch_progress_counts_every_image(self):
        job = images_mod.Job(id="x", params={"count": 4})
        job.parts = [images_mod.Part(job, 0, 2, progress={"pass": 2, "completed": 3}), images_mod.Part(job, 2, 2, progress={"pass": 1, "completed": 5})]
        self.images._merge(job)
        self.assertEqual((job.progress["pass"], job.progress["completed"]), (2, 5))


class Routes(Bench):
    def setUp(self):
        super().setUp()
        self.router.images = self.images
        self.httpd = serve(self.router, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.router.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        super().tearDown()

    def call(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            c.request(method, path, json.dumps(body) if body is not None else None,
                      {"Content-Type": "application/json", **(headers or {})})
            r = c.getresponse()
            return r.status, json.loads(r.read() or b"null")
        finally:
            c.close()

    @unittest.skipUnless(FFMPEG, "ffmpeg is needed for the video tests (LAPILLI_TEST_FFMPEG)")
    def test_the_video_route(self):
        """GET /api/images/jobs/{id}/video: the MP4 itself (video/mp4, its length), 404 for a job without one."""
        models_dir(Path(self.tmp.name), video=True)
        code, j = self.call("POST", "/api/images/jobs", {"prompt": "a fox", "model": "wan22-5b", "width": 832, "height": 480, "frames": 9})
        self.assertEqual(code, 202, j)
        job = self.images.get(j["id"])
        self.assertTrue(self.images.wait(job, 60))
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            c.request("GET", f"/api/images/jobs/{j['id']}/video")
            r = c.getresponse()
            data = r.read()
            self.assertEqual((r.status, r.getheader("Content-Type"), int(r.getheader("Content-Length"))), (200, "video/mp4", len(data)))
            self.assertEqual(data, job.video)
            c.request("GET", f"/api/images/jobs/{j['id']}/poster")
            r = c.getresponse()
            data = r.read()
            self.assertEqual((r.status, r.getheader("Content-Type"), data), (200, "image/jpeg", job.poster))
        finally:
            c.close()
        code, st = self.call("GET", f"/api/images/jobs/{j['id']}?images=0")
        self.assertEqual((code, st["kind"], st["video"]["mime"]), (200, "video/mp4"[:0] or "video", "video/mp4"))
        code, err = self.call("GET", "/api/images/jobs/img-0-0/video")
        self.assertEqual((code, err["error"]["message"]), (404, "no video for this job"))
        code, err = self.call("GET", "/api/images/jobs/img-0-0/poster")
        self.assertEqual((code, err["error"]["message"]), (404, "no poster for this job"))

    def test_the_page_routes(self):
        code, st = self.call("GET", "/api/images")
        self.assertEqual((code, st["configured"], st["models"]["turbo"]["available"], st["models"]["base"]["steps"]), (200, True, True, 40))
        code, job = self.call("POST", "/api/images/jobs", {"prompt": "a fox", "width": 512, "height": 512})
        deadline = time.time() + 30
        while job["state"] != "generating" and time.time() < deadline:   # a job with a preview, then stopped: it keeps it
            time.sleep(0.05)
            code, job = self.call("GET", f"/api/images/jobs/{job['id']}?images=0")
        while not job.get("preview") and time.time() < deadline:
            time.sleep(0.1)
            code, job = self.call("GET", f"/api/images/jobs/{job['id']}?images=0")
        self.call("POST", f"/api/images/jobs/{job['id']}/cancel", {})
        while job["state"] != "cancelled" and time.time() < deadline:
            time.sleep(0.1)
            code, job = self.call("GET", f"/api/images/jobs/{job['id']}?images=0")
        self.assertEqual(job["state"], "cancelled")
        self.assertTrue(job["preview"])                     # the page shows it behind "Stopped"
        code, st = self.call("GET", "/api/images")
        self.assertNotIn("preview", st["jobs"][0])          # the list stays light
        code, job = self.call("POST", "/api/images/jobs", {"prompt": "a fox", "width": 512, "height": 512})
        self.assertEqual(code, 202, job)
        deadline = time.time() + 60
        while job["state"] not in ("completed", "failed", "cancelled") and time.time() < deadline:
            time.sleep(0.2)
            code, job = self.call("GET", f"/api/images/jobs/{job['id']}?images=0")
        self.assertEqual(job["state"], "completed", job)
        self.assertNotIn("images", job)
        code, full = self.call("GET", f"/api/images/jobs/{job['id']}")
        self.assertEqual(len(full["images"]), 1)
        code, err = self.call("POST", "/api/images/jobs", {"prompt": "a fox", "width": 1000})
        self.assertEqual(code, 400, err)
        code, err = self.call("POST", "/api/images/jobs", {"prompt": "a"}, {"Origin": "http://evil.example"})
        self.assertEqual(code, 403, err)

    def test_metrics_tell_what_the_cards_make(self):
        code, m = self.call("GET", "/metrics")
        self.assertEqual((code, m["images"]), (200, {"server": "stopped", "job": None, "queued": 0, "loaded": None}))
        job = self.images.submit(check({"prompt": "a fox"}))
        seen, deadline = None, time.time() + 30
        while seen is None and time.time() < deadline:
            code, m = self.call("GET", "/metrics")
            j = m["images"]["job"]
            if j and j["state"] == "generating" and j["progress"].get("stage") == "sampling":
                seen = j
            time.sleep(0.05)
        self.assertIsNotNone(seen, "no generating job seen in /metrics")
        self.assertEqual((seen["id"], seen["model"], seen["width"], seen["count"], seen["source"], seen["kind"]),
                         (job.id, "turbo", 1024, 1, "page", "image"))
        self.assertNotIn("preview", seen)                   # /metrics stays small: no preview, no image
        self.assertTrue(self.images.wait(job, 60))
        code, m = self.call("GET", "/metrics")
        self.assertEqual((m["images"]["server"], m["images"]["job"], m["images"]["loaded"]), ("ready", None, "image"))
        code, v = self.call("GET", f"/api/images/jobs/{job.id}?images=0")
        self.assertLess(abs(v["now"] - time.time()), 5)    # the server's clock, for the page's timings

    def test_openai_generations(self):
        code, out = self.call("POST", "/v1/images/generations", {"prompt": "a fox", "size": "512x512", "n": 2, "model": "dall-e-3"})
        self.assertEqual(code, 200, out)
        self.assertEqual((len(out["data"]), out["model"]), (2, "turbo"))           # the one that made them, whatever was asked
        base64.b64decode(out["data"][0]["b64_json"], validate=True)
        # the address the page gives, opened in a browser: it says which method it takes, never that it does not exist
        code, out = self.call("GET", "/v1/images/generations")
        self.assertEqual((code, out["error"]["message"]), (405, "/v1/images/generations answers a POST, not a GET"))


class NotConfigured(unittest.TestCase):
    def test_the_tab_says_so(self):
        tok = ByteTokenizer()
        engine = ResidentEngine(tok)
        router = Router([Service(engine, tok, ChatTemplate.from_file(QWEN), model_name="chat")])
        router.images = None
        httpd = serve(router, port=0)
        try:
            c = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
            c.request("GET", "/api/images")
            r = c.getresponse()
            self.assertEqual((r.status, json.loads(r.read())), (200, {"configured": False}))
            c.request("GET", "/metrics")
            r = c.getresponse()
            self.assertNotIn("images", json.loads(r.read()))
        finally:
            router.stop()
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()

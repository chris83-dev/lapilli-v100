#!/usr/bin/env python3
"""Check DFlash 2 greedy identity and two-chain serving on a local split engine.

    python3 tools/dflash_batch_identity.py ENGINE MODEL.basalt --log-dir DIR -- ENGINE_ARGS

ENGINE_ARGS must configure a two-GPU layer split and any model-specific placement/KV
options. Use a locally available qwen4exp pack containing DFlash 2. The harness
starts its own native-protocol processes; it uses no network or listening port.
It runs --spec 0 and --drafter dflash2 --spec 8 for 2, 4 and 8 slots, comparing
each slot alone and in cold/warm concurrent runs, including prompt reads beside
decoding. All slots must fit concurrently. The on-run must report pipelined work
on both chains, and the split diagnostic must compare overlapped windows.
Increase --passes or --tokens if replies stop before 256-window telemetry.

The structured and coding prompts come from data/bench/serve/decode.jsonl. A
longer prompt is interleaved with short ones, and output limits vary by slot.
Logs are kept in DIR. For stable greedy comparisons, pin expert placement with
appropriate engine arguments; near ties may otherwise change with placement.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPE = re.compile(r"pipelined (\d+) \(chain A (\d+), chain B (\d+)\)")


class Engine:
    def __init__(self, command: list[str], log: Path):
        self.log = log.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log, bufsize=0)
        self.rid = 0
        while True:
            line = self.read()
            if line.startswith("READY"):
                break
            if line.startswith("ERR"):
                raise RuntimeError(line)

    def read(self) -> str:
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"engine exited (status {self.proc.poll()}); see {self.log.name}")
        return line.decode("utf-8", errors="replace").rstrip("\r\n")

    def send_job(self, slot: int, prompt: str, limit: int, more: bool) -> None:
        self.rid += 1
        payload = prompt.encode("utf-8")
        header = f"BGENT {slot} {self.rid} {limit} more={int(more)} {len(payload)}\n".encode()
        self.proc.stdin.write(header + payload)
        self.proc.stdin.flush()

    def stop(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(b"QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=60)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
        finally:
            self.log.close()


def run_jobs(eng: Engine, jobs: list[tuple[int, str, int]], require_together: bool) -> tuple[dict[int, list[int]], tuple[int, int]]:
    tokens = {slot: [] for slot, _, _ in jobs}
    active: set[int] = set()
    admitted: set[int] = set()
    finished: set[int] = set()
    counts = [0, 0]
    peak = 0

    def receive(line: str, admitting: int | None) -> bool:
        nonlocal peak
        f = line.split()
        if not f:
            return False
        if f[0] == "ERR":
            raise RuntimeError(line)
        if f[0] == "T":
            if admitting is None:
                raise RuntimeError(f"unattributed admission token: {line}")
            tokens[admitting].append(int(f[1]))
        elif f[0] == "BT":
            slot = int(f[1])
            if slot not in tokens:
                raise RuntimeError(f"unexpected slot: {line}")
            tokens[slot].extend(map(int, f[2:]))
        elif f[0] == "BDONE":
            slot = int(f[1])
            if slot not in active:
                raise RuntimeError(f"unexpected completion: {line}")
            if len(f) < 5 or f[3] == "room":
                raise RuntimeError(f"incomplete request: {line}")
            if int(f[2]) != len(tokens[slot]):
                raise RuntimeError(f"token count mismatch: {line}, received {len(tokens[slot])}")
            if len(f) >= 7:
                counts[0] += int(f[5])
                counts[1] += int(f[6])
            active.remove(slot)
            finished.add(slot)
        elif f[0] == "BWAIT":
            raise RuntimeError(f"KV admission refused; all slots must fit concurrently: {line}")
        elif f[0] == "BADM":
            slot = int(f[1])
            if slot != admitting or slot in admitted:
                raise RuntimeError(f"unexpected admission: {line}")
            admitted.add(slot)
            if f[2] != "0":
                active.add(slot)
                peak = max(peak, len(active))
            else:
                finished.add(slot)
            return True
        return False

    for i, (slot, prompt, limit) in enumerate(jobs):
        eng.send_job(slot, prompt, limit, i + 1 < len(jobs))
        while not receive(eng.read(), slot):
            pass
    while active:
        receive(eng.read(), None)
    if finished != set(tokens):
        raise RuntimeError(f"missing completions: {set(tokens) - finished}")
    if require_together and peak != len(jobs):
        raise RuntimeError(f"only {peak}/{len(jobs)} slots were active together")
    if any(not value for value in tokens.values()):
        raise RuntimeError("an empty completion cannot establish greedy identity")
    return tokens, tuple(counts)


def fixture_jobs(n: int, base_tokens: int) -> list[tuple[int, str, int]]:
    rows = [json.loads(line) for line in (ROOT / "data/bench/serve/decode.jsonl").read_text().splitlines()]
    texts = {row["id"]: row["prompt"] for row in rows}
    # A distinct long read beside active decoders, not a repeated special token sequence.
    long_read = (ROOT / "data/bench/serve/document.txt").read_text()[:6000]
    prompts = [texts["structured"], texts["code"] + "\n\n" + long_read,
               long_read + "\nSummarize the document in detail.", texts["conversation"]]
    return [(i, prompts[i % len(prompts)], base_tokens - (i % 3) * (base_tokens // 4)) for i in range(n)]


def check_equal(label: str, want: dict[int, list[int]], got: dict[int, list[int]]) -> None:
    for slot in want:
        if want[slot] != got[slot]:
            a, b = want[slot], got[slot]
            at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise RuntimeError(f"{label} slot {slot}: differs at token {at} (lengths {len(a)} and {len(b)})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--log-dir", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--slots", default="2,4,8", help="comma-separated subset of 2,4,8 (default: all)")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    extra = argv[cut + 1:]
    if a.tokens < 16 or a.passes < 2:
        ap.error("--tokens must be >= 16 and --passes >= 2")
    parts = a.slots.split(",")
    if not parts or any(part.strip() not in {"2", "4", "8"} for part in parts):
        ap.error("--slots must be a comma-separated subset of 2,4,8")
    slots = [int(part.strip()) for part in parts]
    if len(set(slots)) != len(slots):
        ap.error("--slots must not contain duplicates")
    forbidden = {"--model", "--serve", "--max-running", "--spec", "--drafter", "--greedy", "--seed",
                 "--temperature", "--prompt-cache", "--conversation-cache-mib", "--tokens", "--tokens-file",
                 "--max-new", "--diag-batch-check"}
    if any(arg.split("=", 1)[0] in forbidden for arg in extra):
        ap.error("ENGINE_ARGS must not override harness model, slot, sampling, cache or drafter settings")
    a.log_dir.mkdir(parents=True, exist_ok=True)
    try:
        for n in slots:
            jobs = fixture_jobs(n, a.tokens)
            diag_log = a.log_dir / f"dflash-{n}-diagnostic.log"
            diag_cmd = [a.engine, "--model", a.model, "--max-running", str(n), "--greedy",
                        *extra, "--drafter", "dflash2", "--spec", "8", "--diag-batch-check",
                        "--tokens-file", str(ROOT / "data/bench/struct.ids"), "--max-new", "4"]
            with diag_log.open("w", encoding="utf-8") as out:
                diag = subprocess.run(diag_cmd, stdout=out, stderr=subprocess.STDOUT)
            report = diag_log.read_text(errors="replace")
            staged = re.search(r"staged pass .*?: (\d+) windows compared, 0 differ", report)
            overlap = re.search(r"overlapped pass .*?: (\d+) windows compared, 0 differ", report)
            if (diag.returncode != 0 or not staged or not overlap or int(staged[1]) == 0 or
                    int(overlap[1]) == 0 or "batch check:" not in report or "PASSED" not in report):
                raise RuntimeError(f"{n} slots: split pipeline diagnostic did not pass with overlap; see {diag_log}")
            reference = None
            for spec in (0, 8):
                log = a.log_dir / f"dflash-{n}-spec{spec}.log"
                cmd = [a.engine, "--model", a.model, "--serve", "--max-running", str(n),
                       "--prompt-cache", "0", "--conversation-cache-mib", "0", "--greedy",
                       *extra, "--drafter", "dflash2", "--spec", str(spec)]
                eng = Engine(cmd, log)
                try:
                    alone = {}
                    for job in jobs:
                        alone.update(run_jobs(eng, [job], False)[0])
                    if reference is None:
                        reference = alone
                    else:
                        check_equal(f"{n} slots DFlash alone", reference, alone)
                    accepted = offered = 0
                    for iteration in range(a.passes):
                        result, (acc, off) = run_jobs(eng, jobs, True)
                        accepted += acc
                        offered += off
                        check_equal(f"{n} slots spec={spec} pass={iteration + 1}", reference, result)
                finally:
                    eng.stop()
                if spec:
                    if offered == 0:
                        raise RuntimeError(f"{n} slots: no DFlash drafts offered; see {log}")
                    matches = [tuple(map(int, m)) for m in PIPE.findall(log.read_text(errors="replace"))]
                    if not any(p > 0 and x > 0 and y > 0 for p, x, y in matches):
                        raise RuntimeError(f"{n} slots: no two-chain pipelined telemetry; see {log} (increase --passes if fewer than 256 windows)")
                    print(f"{n} slots: IDENTICAL; drafts accepted/offered {accepted}/{offered}, rejected {offered - accepted}; pipeline {matches}", flush=True)
        return 0
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

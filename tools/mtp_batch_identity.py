#!/usr/bin/env python3
"""Compare mixed, reused MTP slots with an unmodified engine's greedy output.

    python3 tools/mtp_batch_identity.py ENGINE REFERENCE_ENGINE MODEL --log-dir DIR -- ENGINE_ARGS

Both binaries use the same model and placement arguments. The reference runs with
speculation disabled, alone per request; both binaries then run MTP concurrently
with 5 and 8 slots, replacing each finished request while others are still active.
Pin expert placement across binaries and slot counts for stable greedy comparisons.
Processes use native stdio, not a port. Logs are retained; monitor NVLink externally
while the harness runs (it does not reset counters or control the GPUs).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def fixture_jobs(n: int, base_tokens: int) -> list[tuple[int, str, int]]:
    rows = [json.loads(line) for line in (ROOT / "data/bench/serve/decode.jsonl").read_text().splitlines()]
    texts = {row["id"]: row["prompt"] for row in rows}
    long_read = (ROOT / "data/bench/serve/document.txt").read_text()[:6000]
    prompts = [texts["structured"], texts["code"] + "\n\n" + long_read,
               long_read + "\nSummarize the document in detail.", texts["conversation"]]
    return [(i, prompts[i % len(prompts)], base_tokens - (i % 3) * (base_tokens // 4)) for i in range(n)]


def requests(n: int, tokens: int) -> list[tuple[int, str, int]]:
    first = fixture_jobs(n, tokens)
    return [(slot, prompt + f"\n\nAnswer request {generation * n + slot + 1} precisely.",
             limit if generation == 0 else max(16, limit - tokens // 8))
            for generation in range(2) for slot, prompt, limit in first]


def single(eng: Engine, job: tuple[int, str, int]) -> list[int]:
    slot, prompt, limit = job
    tokens: list[int] = []
    admitted = False
    eng.send_job(slot, prompt, limit, False)
    while True:
        fields = eng.read().split()
        if not fields:
            continue
        kind = fields[0]
        if kind in ("ERR", "BWAIT"):
            raise RuntimeError(" ".join(fields))
        if kind == "T":
            tokens.append(int(fields[1]))
        elif kind == "BADM":
            if admitted or int(fields[1]) != slot:
                raise RuntimeError("unexpected admission: " + " ".join(fields))
            admitted = True
            if fields[2] == "0":
                break
        elif kind == "BT":
            if not admitted or int(fields[1]) != slot:
                raise RuntimeError("unexpected token: " + " ".join(fields))
            tokens.extend(map(int, fields[2:]))
        elif kind == "BDONE":
            if not admitted or int(fields[1]) != slot or len(fields) < 5 or fields[3] == "room":
                raise RuntimeError("unexpected completion: " + " ".join(fields))
            if int(fields[2]) != len(tokens):
                raise RuntimeError("token count mismatch: " + " ".join(fields))
            break
    if not tokens:
        raise RuntimeError("empty completion cannot establish identity")
    return tokens


def mixed(eng: Engine, jobs: list[tuple[int, str, int]], n: int) -> tuple[dict[int, list[int]], int, int]:
    result = {i: [] for i in range(len(jobs))}
    active: dict[int, int] = {}
    pending = list(range(n))
    admitting: int | None = None
    peak = reused_with_peers = offered = 0
    while pending or active or admitting is not None:
        if admitting is None and pending:
            i = pending.pop(0)
            slot, prompt, limit = jobs[i]
            if slot in active:
                raise RuntimeError(f"slot {slot} reused while active")
            admitting = i
            eng.send_job(slot, prompt, limit, bool(pending))
        fields = eng.read().split()
        if not fields:
            continue
        kind = fields[0]
        if kind in ("ERR", "BWAIT"):
            raise RuntimeError(" ".join(fields))
        if kind == "T":
            if admitting is None:
                raise RuntimeError("unattributed admission token")
            result[admitting].append(int(fields[1]))
        elif kind == "BADM":
            if admitting is None or int(fields[1]) != jobs[admitting][0]:
                raise RuntimeError("unexpected admission: " + " ".join(fields))
            slot = int(fields[1])
            if fields[2] == "0":
                if admitting < n:
                    pending.append(admitting + n)
            else:
                if admitting >= n and active:
                    reused_with_peers += 1
                active[slot] = admitting
                peak = max(peak, len(active))
            admitting = None
        elif kind == "BT":
            slot = int(fields[1])
            if slot not in active:
                raise RuntimeError("token for inactive slot: " + " ".join(fields))
            result[active[slot]].extend(map(int, fields[2:]))
        elif kind == "BDONE":
            slot = int(fields[1])
            if slot not in active or len(fields) < 7 or fields[3] == "room":
                raise RuntimeError("unexpected completion: " + " ".join(fields))
            i = active.pop(slot)
            if int(fields[2]) != len(result[i]):
                raise RuntimeError("token count mismatch: " + " ".join(fields))
            offered += int(fields[6])
            if i < n:
                pending.append(i + n)
    if peak != n or not reused_with_peers:
        raise RuntimeError(f"insufficient overlap: peak {peak}/{n}, {reused_with_peers} reused with peers")
    if any(not value for value in result.values()):
        raise RuntimeError("empty completion cannot establish identity")
    return result, offered, reused_with_peers


def compare(label: str, expected: dict[int, list[int]], actual: dict[int, list[int]]) -> None:
    for i, want in expected.items():
        got = actual[i]
        if want != got:
            at = next((j for j, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
            raise RuntimeError(f"{label} request {i}: differs at token {at}, lengths {len(want)}/{len(got)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("reference_engine")
    ap.add_argument("model")
    ap.add_argument("--log-dir", required=True, type=Path)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--slots", default="5,8")
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    extra = argv[cut + 1:]
    if a.tokens < 32:
        ap.error("--tokens must be at least 32")
    parts = a.slots.split(",")
    if any(p not in ("5", "8") for p in parts) or len(parts) != len(set(parts)):
        ap.error("--slots must be a subset of 5,8 without duplicates")
    forbidden = {"--model", "--serve", "--max-running", "--spec", "--drafter", "--greedy", "--seed",
                 "--temperature", "--prompt-cache", "--conversation-cache-mib", "--tokens", "--tokens-file", "--max-new",
                 "--suffix-draft"}
    if any(arg.split("=", 1)[0] in forbidden for arg in extra):
        ap.error("ENGINE_ARGS must not override harness model, slots, sampling, cache or drafter")
    a.log_dir.mkdir(parents=True, exist_ok=True)
    try:
        for n in map(int, parts):
            jobs = requests(n, a.tokens)
            def start(binary: str, spec: int, label: str) -> Engine:
                cmd = [binary, "--model", a.model, "--serve", "--max-running", str(n), "--greedy",
                       "--prompt-cache", "0", "--conversation-cache-mib", "0", "--suffix-draft", "0",
                       *extra, "--drafter", "mtp", "--spec", str(spec)]
                return Engine(cmd, a.log_dir / f"mtp-{n}-{label}.log")
            eng = start(a.reference_engine, 0, "reference-greedy")
            try:
                expected = {i: single(eng, job) for i, job in enumerate(jobs)}
            finally:
                eng.stop()
            for binary, label in ((a.reference_engine, "reference-mtp"), (a.engine, "wide-mtp")):
                eng = start(binary, 8, label)
                try:
                    actual, offered, reused = mixed(eng, jobs, n)
                finally:
                    eng.stop()
                compare(f"{n} slots {label}", expected, actual)
                if label == "wide-mtp" and offered == 0:
                    raise RuntimeError(f"{n} slots {label}: no MTP drafts offered")
                print(f"{n} slots {label}: IDENTICAL, drafts offered {offered}, reused with peers {reused}", flush=True)
        return 0
    except (RuntimeError, OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

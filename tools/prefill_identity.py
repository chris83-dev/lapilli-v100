#!/usr/bin/env python3
"""Compare long-prefill output and timings on already-running OpenAI chat endpoints.

    python3 tools/prefill_identity.py --url http://localhost:8080 --model MODEL --out baseline.json
    python3 tools/prefill_identity.py --url http://localhost:8080 --model MODEL --baseline baseline.json --out peer.json
    python3 tools/prefill_identity.py --url http://host-a:8080 --compare-url http://host-b:8080 --model MODEL --out comparison.json

Set OPENAI_API_KEY if authentication is needed. URLs are server roots or end in /v1.
Each run sends a small warmup and both 50k and 100k requests, twice by default.
All long requests, including the first of each size, are recorded and reported.
The tool uses /apply-template and /tokenize to calibrate the first endpoint's
prompts to exactly those sizes; completion usage must also report exact counts.
Configure both servers for the same model, context of at least 102k tokens,
deterministic greedy decoding, and disabled prompt caching (Lapilli: --prompt-cache 0).
The tool does not configure or start servers. Timings include HTTP and queue
latency; TTFT is measured at the first nonempty content delta, not the initial
role chunk. Server timings and raw SSE responses are retained. A baseline retains
the calibrated prompt parameters for comparison after restarting the endpoint.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
import urllib.error
import urllib.request

SIZES = (50000, 100000)
NEEDLES = {50000: "cobalt-4827-lemur", 100000: "quartz-9136-falcon"}


def prompt_for(size, repeats, suffix, suffix_text):
    needle = NEEDLES[size]
    filler = "A small stone rests beside the river. "
    return (f"This is document {size}. Find the secret value in the document.\n"
            + filler * (repeats // 2)
            + f"\nThe secret value is {needle}.\n"
            + (filler * (repeats - repeats // 2)).rstrip()
            + "\nPadding:" + suffix_text * suffix
            + "\nReply with only the secret value, with no punctuation or explanation.")


def endpoint(url):
    url = url.rstrip("/")
    return url + ("/chat/completions" if url.endswith("/v1") else "/v1/chat/completions")


def json_post(url, path, body, timeout):
    root = url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    req = urllib.request.Request(root + path, json.dumps(body).encode(), headers, method="POST")
    old_handler = signal.getsignal(signal.SIGALRM)

    def expired(_signum, _frame):
        raise TimeoutError(f"{path} exceeded {timeout} seconds")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def prompt_tokens(url, model, prompt, timeout):
    rendered = json_post(url, "/apply-template", {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }, timeout)["prompt"]
    tokens = json_post(url, "/tokenize", {
        "model": model, "content": rendered, "parse_special": True,
    }, timeout)["tokens"]
    if not isinstance(tokens, list):
        raise ValueError("/tokenize did not return a token list")
    return len(tokens)


def calibrate(url, model, size, timeout):
    repeats = size // 8
    seen = set()
    for _ in range(32):
        if repeats in seen:
            break
        seen.add(repeats)
        count = prompt_tokens(url, model, prompt_for(size, repeats, 0, ""), timeout)
        delta = size - count
        if delta == 0:
            return {"repeats": repeats, "suffix": 0, "suffix_text": ""}
        if 0 < delta <= 16:
            # Check actual tokenization at the fixed, whitespace-free padding boundary.
            # The final count is measured too; token merges need not be linear.
            for text in (" x", " a", " z", " 1", " ."):
                one = prompt_tokens(url, model, prompt_for(size, repeats, 1, text), timeout)
                two = prompt_tokens(url, model, prompt_for(size, repeats, 2, text), timeout)
                if one != count + 1 or two != count + 2:
                    continue
                final = prompt_tokens(url, model, prompt_for(size, repeats, delta, text), timeout)
                if final == size:
                    return {"repeats": repeats, "suffix": delta, "suffix_text": text}
            repeats -= 1
        else:
            repeats += delta // 8
        if repeats < 1:
            break
    raise ValueError(f"could not calibrate {size} tokens within 32 attempts")


def request(url, model, prompt, timeout):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": 42, "max_tokens": 64, "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
    req = urllib.request.Request(endpoint(url), json.dumps(body).encode(), headers, method="POST")
    raw = bytearray()
    result = {"raw_sse": "", "output": "", "ttft_s": None, "elapsed_s": None,
              "usage": None, "server_timings": None, "finish_reason": None, "error": None}
    start = time.monotonic()
    old_handler = signal.getsignal(signal.SIGALRM)

    def expired(_signum, _frame):
        raise TimeoutError(f"request exceeded {timeout} seconds")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raw.extend(response.read())
                raise ValueError("server did not return an SSE stream")
            data = []
            done = False
            while True:
                line = response.readline()
                if not line:
                    break
                raw.extend(line)
                if line in (b"\n", b"\r\n"):
                    if not data:
                        continue
                    event = b"\n".join(data).decode("utf-8")
                    data = []
                    if event == "[DONE]":
                        done = True
                        break
                    chunk = json.loads(event)
                    if chunk.get("error"):
                        raise ValueError(f"server error: {chunk['error']}")
                    if chunk.get("usage") is not None:
                        result["usage"] = chunk["usage"]
                    if chunk.get("timings") is not None:
                        result["server_timings"] = chunk["timings"]
                    for choice in chunk.get("choices", []):
                        if choice.get("index", 0) != 0:
                            raise ValueError("unexpected multiple choices")
                        delta = choice.get("delta") or {}
                        if delta.get("tool_calls") or delta.get("reasoning_content"):
                            raise ValueError("unexpected tool call or reasoning output")
                        text = delta.get("content") or ""
                        if text and result["ttft_s"] is None:
                            result["ttft_s"] = time.monotonic() - start
                        result["output"] += text
                        if choice.get("finish_reason") is not None:
                            result["finish_reason"] = choice["finish_reason"]
                elif line.startswith(b"data:"):
                    data.append(line[5:].lstrip(b" ").rstrip(b"\r\n"))
            if not done:
                raise ValueError("stream ended without [DONE]")
    except urllib.error.HTTPError as exc:
        raw.extend(exc.read())
        result["error"] = f"HTTP {exc.code}: {exc.reason}"
    except (OSError, ValueError, UnicodeError, json.JSONDecodeError) as exc:
        result["error"] = str(exc)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
        result["elapsed_s"] = time.monotonic() - start
        result["raw_sse"] = raw.decode("utf-8", errors="replace")
    return result


def run(url, model, timeout, repeat, fixtures=None):
    warmup = request(url, model, "Reply with only OK.", timeout)
    results = {"url": url, "model": model, "warmup": warmup, "cases": {}}
    if warmup["error"] or warmup["finish_reason"] != "stop" or not warmup["output"]:
        results["warmup_error"] = "warmup did not complete with output"
    for size in SIZES:
        fixture = calibrate(url, model, size, timeout) if fixtures is None else fixtures[str(size)]
        prompt = prompt_for(size, fixture["repeats"], fixture["suffix"], fixture["suffix_text"])
        count = prompt_tokens(url, model, prompt, timeout)
        if count != size:
            raise ValueError(f"{url} {size}: calibrated prompt tokenizes to {count}, not {size}")
        measurements = [request(url, model, prompt, timeout) for _ in range(repeat)]
        results["cases"][str(size)] = {
            "requested_prompt_tokens": size, "expected_output": NEEDLES[size],
            "fixture": fixture, "calibrated_prompt_tokens": count,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "measurements": measurements,
        }
    return results


def errors(run_result):
    problems = []
    if run_result.get("warmup_error"):
        problems.append(run_result["warmup_error"])
    for size in SIZES:
        case = run_result["cases"][str(size)]
        if not case["measurements"]:
            problems.append(f"{run_result['url']} {size}: no measurements")
        for index, measurement in enumerate(case["measurements"], 1):
            prefix = f"{run_result['url']} {size} run {index}"
            if measurement["error"]:
                problems.append(f"{prefix}: {measurement['error']}")
            if measurement["output"] != NEEDLES[size]:
                problems.append(f"{prefix}: expected {NEEDLES[size]!r}, got {measurement['output']!r}")
            if measurement["finish_reason"] != "stop" or measurement["ttft_s"] is None:
                problems.append(f"{prefix}: missing output or normal stop")
            usage = measurement["usage"] or {}
            count = usage.get("prompt_tokens")
            if not isinstance(count, int) or isinstance(count, bool) or count != size:
                problems.append(f"{prefix}: actual prompt tokens {count!r}, expected exactly {size}")
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            if cached:
                problems.append(f"{prefix}: {cached} cached prompt tokens; disable prompt caching")
            prompt_n = (measurement["server_timings"] or {}).get("prompt_n")
            if isinstance(prompt_n, (int, float)) and prompt_n < size:
                problems.append(f"{prefix}: server processed only {prompt_n} prompt tokens; disable caching")
            if not isinstance(usage.get("completion_tokens"), int):
                problems.append(f"{prefix}: missing completion token count")
    return problems


def compare(left, right):
    problems = []
    for size in SIZES:
        a, b = left["cases"][str(size)], right["cases"][str(size)]
        for key in ("prompt_sha256", "expected_output"):
            if a[key] != b[key]:
                problems.append(f"{size}: {key} differs between runs")
        reference = a["measurements"][0]["output"]
        for index, measurement in enumerate(b["measurements"], 1):
            if measurement["output"] != reference:
                problems.append(f"{size}: peer run {index} output differs from baseline")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare-url")
    group.add_argument("--baseline", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=1800, help="total seconds per request (default: 1800)")
    parser.add_argument("--repeat", type=int, default=2, help="requests per size (default: 2)")
    args = parser.parse_args()
    if not 0 < args.timeout <= 86400:
        parser.error("--timeout must be greater than zero and at most 86400 seconds")
    if not 1 <= args.repeat <= 100:
        parser.error("--repeat must be between 1 and 100")
    if args.baseline and args.baseline.resolve() == args.out.resolve():
        parser.error("--out must not overwrite --baseline")
    try:
        baseline = None
        if args.baseline:
            baseline_doc = json.loads(args.baseline.read_text(encoding="utf-8"))
            baseline = baseline_doc["runs"][0]
            if errors(baseline):
                raise ValueError("baseline contains failed cases")
        fixtures = ({str(size): baseline["cases"][str(size)]["fixture"] for size in SIZES}
                    if baseline else None)
        runs = [run(args.url, args.model, args.timeout, args.repeat, fixtures)]
        if args.compare_url:
            fixtures = {str(size): runs[0]["cases"][str(size)]["fixture"] for size in SIZES}
            runs.append(run(args.compare_url, args.model, args.timeout, args.repeat, fixtures))
        problems = [problem for result in runs for problem in errors(result)]
        if baseline:
            problems.extend(compare(baseline, runs[0]))
        elif len(runs) == 2:
            problems.extend(compare(runs[0], runs[1]))
        report = {"version": 1, "runs": runs, "errors": problems}
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for result in runs:
            for size in SIZES:
                for index, measurement in enumerate(result["cases"][str(size)]["measurements"], 1):
                    print(f"{result['url']} {size} run {index}: "
                          f"prompt_tokens={(measurement['usage'] or {}).get('prompt_tokens')} "
                          f"ttft_s={measurement['ttft_s']} elapsed_s={measurement['elapsed_s']} "
                          f"output={measurement['output']!r}")
        for problem in problems:
            print(f"ERROR: {problem}", file=sys.stderr)
        return 1 if problems else 0
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

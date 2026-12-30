"""Time a single model configuration through Mirai's loopback chat server."""

import argparse
from http.client import HTTPConnection
import json
from statistics import median
from time import perf_counter

from examples import PROMPT

MODEL = "trymirai/Qwen3.5-9B-M"


def measure(port, limit):
    payload = {
        "model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0, "max_tokens": limit, "seed": 13, "stream": False
    }
    conn = HTTPConnection("127.0.0.1", port, timeout=300)
    body = json.dumps(payload)
    try:
        start = perf_counter()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise RuntimeError(f"Local Mirai server returned HTTP {res.status}")
        raw = res.read()
        elapsed = perf_counter() - start
    finally:
        conn.close()

    reply = json.loads(raw)
    choice, usage = reply["choices"][0], reply["usage"]
    count = usage["completion_tokens"]
    if type(count) is not int or count <= 0 or choice["finish_reason"] not in ("stop", "length"):
        raise ValueError("Server returned no usable generation")
    return {
        "reported_model": reply["model"], "completion_tokens": count,
        "spec_verify_ct": usage.get("spec_verify_ct"), "wall_seconds": elapsed,
        "wall_tokens_per_second": count / elapsed, "finish": choice["finish_reason"],
        "content": choice["message"].get("content")
    }


def benchmark(port, limit, runs):
    warmup = measure(port, limit)
    samples = [measure(port, limit) for _ in range(runs)]
    if any(row["reported_model"] != warmup["reported_model"] for row in samples):
        raise ValueError("The server changed models during measurement")
    return {"requested_model": MODEL, "prompt": PROMPT, "token_limit": limit,
            "runs": samples, "median_wall_tokens_per_second":
            median(row["wall_tokens_per_second"] for row in samples)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.limit < 1 or args.runs < 1:
        parser.error("select a valid port and positive limit and run count")
    try:
        print(json.dumps(benchmark(args.port, args.limit, args.runs), indent=2))
    except (OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError) as exc:
        parser.exit(1, f"Mirai measurement failed: {exc}\n")

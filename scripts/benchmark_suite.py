#!/usr/bin/env python3
"""
End-to-end streaming benchmark suite for Qwen4-35B-A3B-FP8 on Seppia.

Measures:
  1. Single-stream code decode throughput & TTFT (C=1)
  2. Cold long-context prefill + Needle-in-a-Haystack retrieval (unique non-cached text)
  3. 30K shared-prefix cache hit acceleration (Cold vs Warm multi-turn TTFT)
  4. True parallel SSE streaming concurrency scaling (C=4, 8, 16, [32, 64])
  5. Strict JSON Schema structured output (XGrammar)

Usage:
  python3 scripts/benchmark_suite.py \
    --base-url http://127.0.0.1:8001 \
    --api-key-file /etc/seppia/api.key \
    --model swift-qwen4-35b-a3b-heretic
"""

import argparse
import concurrent.futures
import json
import os
import random
import string
import sys
import time
import urllib.request


def load_api_key(args) -> str:
    if args.api_key:
        return args.api_key.strip()
    if args.api_key_file and os.path.exists(args.api_key_file):
        with open(args.api_key_file, "r", encoding="utf-8") as f:
            return f.read().strip()
    return os.environ.get("OPENAI_API_KEY", "").strip()


def stream_chat(base_url: str, api_key: str, model: str, messages: list, max_tokens: int,
                temperature: float = 0.0, extra_body: dict = None, timeout: int = 300) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    t0 = time.perf_counter()
    first_tok_t = None
    content_parts = []
    reasoning_parts = []
    usage = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (c or r) and first_tok_t is None:
                    first_tok_t = time.perf_counter()
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)

    t1 = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t else (t1 - t0)
    decode_s = max(1e-6, t1 - (first_tok_t or t0))
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "ttft_s": ttft,
        "total_s": t1 - t0,
        "decode_s": decode_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "decode_tps": comp_tokens / decode_s if comp_tokens > 0 else 0.0,
        "prefill_tps": prompt_tokens / max(1e-6, ttft) if prompt_tokens > 0 else 0.0,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


def make_unique_haystack(approx_tokens: int, needle_code: str, seed: int) -> str:
    """Generate unique non-compressible log lines to defeat prefix/suffix caching."""
    rng = random.Random(seed)
    # Roughly ~22 tokens per line
    n_lines = max(50, approx_tokens // 22)
    needle_idx = n_lines // 2
    subsystems = ["sched", "kvpool", "netio", "cuda", "nvme", "router", "auth", "telemetry"]
    lines = []
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(
                f"[AUDIT_RECORD id={i:07d}] CRITICAL_VERIFICATION_PASSCODE={needle_code} "
                f"status=CONFIRMED_EXACT"
            )
        else:
            tag = "".join(rng.choices(string.ascii_uppercase + string.digits, k=10))
            sub = subsystems[i % len(subsystems)]
            val = rng.randint(100000, 999999)
            lines.append(
                f"2026-06-{(i % 28) + 1:02d}T{(i % 24):02d}:{(i % 60):02d}:00Z "
                f"mod={sub} seq={i:07d} trace={tag} metric={val}"
            )
    return "\n".join(lines)


def bench_code_c1(base_url: str, api_key: str, model: str):
    print("\n=== 1. Single-Stream Code Decode (C=1, 800 tok) ===")
    msgs = [
        {"role": "user", "content": (
            "Write a complete, production-grade C++20 lock-free MPMC bounded ring buffer "
            "using std::atomic with cache-line padding, memory order comments, and a small "
            "multi-threaded benchmark harness in main(). Output code directly."
        )}
    ]
    res = stream_chat(base_url, api_key, model, msgs, max_tokens=800)
    print(f"  Prompt: {res['prompt_tokens']} tok | Gen: {res['completion_tokens']} tok | "
          f"TTFT: {res['ttft_s']*1000:.1f} ms | Decode: {res['decode_tps']:.1f} tok/s")


def bench_cold_prefill_and_needle(base_url: str, api_key: str, model: str, depths: list):
    print("\n=== 2. Cold Long-Context Prefill + Needle-in-a-Haystack ===")
    for depth in depths:
        salt = random.randint(100000, 999999)
        needle = f"QX-{salt:06X}-{random.randint(1000, 9999)}"
        haystack = make_unique_haystack(depth, needle, seed=salt)
        msgs = [
            {"role": "system", "content": "You are a precise log auditor. Extract the requested passcode verbatim."},
            {"role": "user", "content": (
                f"Session salt: {salt}\n\n{haystack}\n\n"
                "Find the CRITICAL_VERIFICATION_PASSCODE in the log above and reply with ONLY that exact code, "
                "followed by a 200-word technical summary of the log schema."
            )},
        ]
        res = stream_chat(base_url, api_key, model, msgs, max_tokens=256, timeout=600)
        passed = needle in (res["content"] + "\n" + res["reasoning"])
        status = "PASS" if passed else "MISS"
        print(f"  Target={depth//1024}K | Actual={res['prompt_tokens']:,} tok | "
              f"TTFT={res['ttft_s']:.2f}s | Prefill={res['prefill_tps']:,.0f} tok/s | "
              f"Decode={res['decode_tps']:.1f} tok/s | Needle={status}")


def bench_prefix_cache(base_url: str, api_key: str, model: str):
    print("\n=== 3. 30K Shared-Prefix Cache Hit (Cold vs Warm) ===")
    salt = random.randint(100000, 999999)
    doc = make_unique_haystack(30000, f"PREFIX-{salt}", seed=salt)
    sys_msg = {"role": "system", "content": f"Reference Knowledge Base (id={salt}):\n{doc}"}

    r_cold = stream_chat(
        base_url, api_key, model,
        [sys_msg, {"role": "user", "content": "What is the CRITICAL_VERIFICATION_PASSCODE?"}],
        max_tokens=64,
    )
    r_warm = stream_chat(
        base_url, api_key, model,
        [sys_msg, {"role": "user", "content": "List three subsystem names appearing in the log."}],
        max_tokens=64,
    )
    speedup = r_cold["ttft_s"] / max(1e-6, r_warm["ttft_s"])
    print(f"  Tokens={r_cold['prompt_tokens']:,} | Cold TTFT={r_cold['ttft_s']*1000:.1f} ms -> "
          f"Warm TTFT={r_warm['ttft_s']*1000:.1f} ms ({speedup:.1f}x speedup)")


def bench_concurrency(base_url: str, api_key: str, model: str, levels: list, gen_tokens: int):
    print(f"\n=== 4. Streaming Concurrency Scaling (stream=true, max_tokens={gen_tokens}) ===")
    topics = [
        "Explain NVLink vs PCIe Gen5 memory semantics for MoE inference.",
        "Design a multi-tenant rate limiter in Go with token bucket and Redis Lua.",
        "Summarize CUDA warp divergence and shared memory bank conflict avoidance.",
        "Compare paged attention and linear Gated DeltaNet memory footprints at 1M context.",
    ]
    for c in levels:
        t_start = time.perf_counter()

        def worker(idx: int):
            salt = random.randint(100000, 999999)
            prompt = f"[Worker {idx} / Run {salt}] {topics[idx % len(topics)]} Provide concrete formulas."
            return stream_chat(
                base_url, api_key, model,
                [{"role": "user", "content": prompt}],
                max_tokens=gen_tokens,
                temperature=0.2,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            results = list(ex.map(worker, range(c)))

        wall_s = time.perf_counter() - t_start
        tot_tok = sum(r["completion_tokens"] for r in results)
        agg_tps = tot_tok / max(1e-6, wall_s)
        per_user = agg_tps / c
        avg_ttft_ms = 1000.0 * sum(r["ttft_s"] for r in results) / c
        p95_ttft_ms = 1000.0 * sorted(r["ttft_s"] for r in results)[int(0.95 * (c - 1))]
        print(f"  C={c:<2d} | Aggregate={agg_tps:7.1f} tok/s | Per-User={per_user:5.1f} tok/s | "
              f"Avg TTFT={avg_ttft_ms:5.1f} ms | P95 TTFT={p95_ttft_ms:5.1f} ms | Wall={wall_s:.2f}s")


def bench_json_schema(base_url: str, api_key: str, model: str):
    print("\n=== 5. Strict JSON Schema Constrained Generation (XGrammar) ===")
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "cluster_report",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "gpu_model": {"type": "string"},
                    "status": {"type": "string", "enum": ["healthy", "degraded", "critical"]},
                    "recommended_batch": {"type": "integer"},
                    "checks": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["gpu_model", "status", "recommended_batch", "checks"],
                "additionalProperties": False,
            },
        },
    }
    res = stream_chat(
        base_url, api_key, model,
        [{"role": "user", "content": "Emit a cluster health JSON report for RTX PRO 6000 with batch 16."}],
        max_tokens=256,
        extra_body={"response_format": schema},
    )
    valid = False
    try:
        parsed = json.loads(res["content"])
        valid = isinstance(parsed, dict) and parsed.get("status") in ("healthy", "degraded", "critical")
    except Exception:
        valid = False
    print(f"  Valid JSON={valid} | TTFT={res['ttft_s']*1000:.1f} ms | Decode={res['decode_tps']:.1f} tok/s")


def main():
    parser = argparse.ArgumentParser(description="Seppia Qwen4-35B-A3B-FP8 Benchmark Suite")
    parser.add_argument("--base-url", default="http://127.0.0.1:8001", help="OpenAI-compatible server base URL")
    parser.add_argument("--api-key", default="", help="Bearer API key (optional)")
    parser.add_argument("--api-key-file", default="/etc/seppia/api.key", help="Path to API key file")
    parser.add_argument("--model", default="swift-qwen4-35b-a3b-heretic", help="Served model ID")
    parser.add_argument("--depths", default="16384,90000", help="Comma-separated cold prefill token targets")
    parser.add_argument("--concurrency", default="4,8,16", help="Comma-separated streaming concurrency levels")
    parser.add_argument("--gen-tokens", type=int, default=256, help="Tokens generated per concurrent worker")
    args = parser.parse_args()

    api_key = load_api_key(args)
    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]

    print(f"Target: {args.base_url} | Model: {args.model}")
    bench_code_c1(args.base_url, api_key, args.model)
    bench_cold_prefill_and_needle(args.base_url, api_key, args.model, depths)
    bench_prefix_cache(args.base_url, api_key, args.model)
    bench_concurrency(args.base_url, api_key, args.model, levels, args.gen_tokens)
    bench_json_schema(args.base_url, api_key, args.model)
    print("\n[DONE] Benchmark suite completed.")


if __name__ == "__main__":
    main()

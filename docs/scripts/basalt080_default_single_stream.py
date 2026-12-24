"""Basalt 0.8.0 DEFAULT config: single-stream, small-input peak decode speed.

Engine started with `basalt serve MODEL.basalt` (no tuning config): spec=8,
ctx=8192, slots=1, images=off. Measures output token speed at c=1 with a short
prompt, for both default thinking (high) and thinking off.

Usage: run while the default-config server is up on 8080.
"""

from __future__ import annotations

import json
import statistics
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "http://127.0.0.1:8080/v1"
MODEL = "Swift-Qwen4-35B-A3B NVFP4"
OUT = HERE / "basalt080-default-single-stream.json"
ROUNDS = 8
MAX_TOKENS = 1024

PROMPTS = [
    "写一篇关于量子计算的详细科普文章,涵盖原理、算法和应用,越详细越好。",
    "详细解释快速排序的原理,给出Python实现并逐步分析每一步的时间复杂度。",
    "请详细论述气候变化的主要原因、影响和应对措施,分段展开。",
    "写一个完整的Python Web爬虫项目,包含代码、注释和架构说明。",
]


def now():
    return datetime.now(timezone.utc).isoformat()


def med(v):
    v = [float(x) for x in v if x is not None]
    return round(statistics.median(v), 2) if v else None


def chat_once(prompt: str, effort: dict | None) -> dict:
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 0.95,
        "max_tokens": MAX_TOKENS,
    }
    if effort:
        payload.update(effort)
    req = urllib.request.Request(
        API + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    wall = time.perf_counter() - t0
    tm = resp.get("timings") or {}
    us = resp.get("usage") or {}
    comp = us.get("completion_tokens", 0)
    reason = (us.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
    return {
        "wall_s": round(wall, 3),
        "prompt_tokens": tm.get("prompt_n", us.get("prompt_tokens", 0)),
        "completion_tokens": comp,
        "reasoning_tokens": reason,
        "visible_tokens": comp - reason,
        "decode_tps": float(tm.get("predicted_per_second") or 0),
        "decode_ms": float(tm.get("predicted_ms") or 0),
        "ttft_ms": float(tm.get("time_to_first_token_ms") or tm.get("prompt_ms") or 0),
        "prompt_tps": float(tm.get("prompt_per_second") or 0),
        "draft_n": int(tm.get("draft_n") or 0),
        "draft_accepted": int(tm.get("draft_n_accepted") or 0),
        "finish": str(resp.get("choices", [{}])[0].get("finish_reason", "")),
    }


def run_case(name: str, effort: dict | None) -> dict:
    rows = []
    print(f"START {name}", flush=True)
    for i in range(ROUNDS):
        p = PROMPTS[i % len(PROMPTS)]
        r = chat_once(p, effort)
        rows.append(r)
        print(
            f"  r{i+1}: decode={r['decode_tps']:.1f}tok/s out={r['completion_tokens']} "
            f"(reason={r['reasoning_tokens']}+vis={r['visible_tokens']}) "
            f"ttft={r['ttft_ms']:.0f}ms finish={r['finish']}",
            flush=True,
        )
    rates = [r["draft_accepted"] / r["draft_n"] for r in rows if r["draft_n"]]
    return {
        "case": name,
        "rounds": rows,
        "decode_tps_median": med([r["decode_tps"] for r in rows]),
        "decode_tps_max": round(max(r["decode_tps"] for r in rows), 2),
        "completion_tokens_median": med([r["completion_tokens"] for r in rows]),
        "visible_tokens_median": med([r["visible_tokens"] for r in rows]),
        "ttft_ms_median": med([r["ttft_ms"] for r in rows]),
        "prompt_tps_median": med([r["prompt_tps"] for r in rows]),
        "draft_accept_rate": round(statistics.median(rates), 4) if rates else None,
    }


def main():
    payload = {
        "meta": {
            "created_at": now(),
            "engine": "Basalt 0.8.0 DEFAULT (basalt serve MODEL.basalt, no config)",
            "model": MODEL,
            "config": {"spec": 8, "ctx": 8192, "slots": 1, "images": "off", "kv": "default"},
            "stream": "single (c=1)",
            "max_tokens": MAX_TOKENS,
            "rounds": ROUNDS,
            "note": "small input (~40 tokens), long output cap to saturate decode",
        },
        "cases": [],
    }
    # thinking off = pure decode peak; default = engine's own high reasoning
    payload["cases"].append(run_case("thinking_off", {"reasoning_effort": "none"}))
    payload["cases"].append(run_case("default_thinking", None))
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED", OUT, flush=True)
    for c in payload["cases"]:
        print(
            f"SUMMARY {c['case']}: decode median={c['decode_tps_median']} max={c['decode_tps_max']} "
            f"out_med={c['completion_tokens_median']} vis_med={c['visible_tokens_median']} "
            f"ttft={c['ttft_ms_median']}ms draft_accept={c['draft_accept_rate']}",
            flush=True,
        )


if __name__ == "__main__":
    main()

"""1M max-context, spec 6, 200K prompt, concurrency 3-8 matrix."""

from __future__ import annotations

import json
import statistics
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import basalt_matrix as bm  # noqa: E402

MAX_CONTEXT = 1_048_576
CONCURRENCIES = [3, 4, 5, 6, 7, 8]
SPEC = 6
TARGET = 204800
ROUNDS = 3
MAX_TOKENS = 256
OUT = HERE / "basalt-ctx1m-200k-slots.json"
BASE = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def stat(values):
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"median": None, "mean": None, "min": None, "max": None}
    return {
        "median": round(statistics.median(vals), 3),
        "mean": round(statistics.mean(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def prompt() -> str:
    global BASE
    if BASE is None:
        BASE = bm.build_long_prompt(TARGET)
    return f"Context marker {uuid.uuid4().hex}. " + BASE


def run_round(c: int, rnd: int) -> dict:
    prompts = [prompt() for _ in range(c)]
    t0 = time.perf_counter()
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=c) as ex:
        futs = {ex.submit(bm.chat_once, p, MAX_TOKENS, 1800): i for i, p in enumerate(prompts)}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append({"index": futs[fut], "error": str(exc)})
    wall = time.perf_counter() - t0
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_out = sum(r["completion_tokens"] for r in results)
    predicted_ms = [
        r["completion_tokens"] / r["decode_tps"] * 1000
        for r in results if r.get("decode_tps")
    ]
    return {
        "round": rnd,
        "wall_s": round(wall, 3),
        "requests_ok": len(results),
        "requests_error": len(errors),
        "errors": errors,
        "prompt_tokens_total": total_prompt,
        "completion_tokens_total": total_out,
        "end_to_end_prompt_tps": round(total_prompt / wall, 3) if wall and total_prompt else 0,
        "end_to_end_output_tps": round(total_out / wall, 3) if wall and total_out else 0,
        "aggregate_decode_after_prefill": round(total_out / (max(predicted_ms) / 1000), 3) if predicted_ms and max(predicted_ms) else 0,
        "per_request_actual_prompt_tokens": [r["prompt_tokens"] for r in results],
        "per_request_ttft_ms": [round(r["ttft_ms"], 3) for r in results],
        "per_request_prompt_tps": [round(r["prompt_tps"], 3) for r in results],
        "per_request_decode_tps": [round(r["decode_tps"], 3) for r in results],
        "draft_accept_rate": (
            round(sum(r["draft_accepted"] for r in results) / sum(r["draft_n"] for r in results), 4)
            if sum(r["draft_n"] for r in results) else None
        ),
    }


def main():
    payload = {
        "meta": {
            "created_at": now(),
            "model": bm.MODEL,
            "max_context": MAX_CONTEXT,
            "spec": SPEC,
            "drafter": "dflash2",
            "kv": "int8",
            "vision": "off",
            "target_tokens_per_request": TARGET,
            "concurrency": CONCURRENCIES,
            "rounds": ROUNDS,
            "max_tokens": MAX_TOKENS,
        },
        "results": [],
    }
    for c in CONCURRENCIES:
        rec = {"concurrency": c, "ok": False, "rounds": [], "started_at": now()}
        cfg = bm.CONFIG_DIR / f"ctx1m-200k-c{c}.json"
        log = bm.LOG_DIR / f"ctx1m-200k-c{c}.log"
        bm.write_config(cfg, c, SPEC, "dflash2", MAX_CONTEXT)
        print(f"START c={c} {now()}", flush=True)
        proc = None
        try:
            proc = bm.start_server(cfg, log, timeout=300)
            bm.run_concurrency_round(c, 128, f"ctx1m-200k-warm-c{c}", timeout=900)
            for rnd in range(1, ROUNDS + 1):
                r = run_round(c, rnd)
                rec["rounds"].append(r)
                print(
                    f"  round {rnd}: wall={r['wall_s']:.1f}s ok={r['requests_ok']}/{c} "
                    f"ttft={stat(r['per_request_ttft_ms'])['median']:.0f}ms "
                    f"e2e_pp={r['end_to_end_prompt_tps']:.0f} "
                    f"agg_tg={r['aggregate_decode_after_prefill']:.1f}",
                    flush=True,
                )
            rec["ok"] = all(r["requests_ok"] == c and not r["errors"] for r in rec["rounds"])
            rec["vram_mib_after"] = bm.nvidia_vram_mib()
            rec["wall_s"] = stat([r["wall_s"] for r in rec["rounds"]])
            rec["ttft_ms"] = stat([v for r in rec["rounds"] for v in r["per_request_ttft_ms"]])
            rec["prompt_tps"] = stat([v for r in rec["rounds"] for v in r["per_request_prompt_tps"]])
            rec["decode_tps"] = stat([v for r in rec["rounds"] for v in r["per_request_decode_tps"]])
            rec["actual_prompt_tokens"] = stat([v for r in rec["rounds"] for v in r["per_request_actual_prompt_tokens"]])
            rec["end_to_end_prompt_tps"] = stat([r["end_to_end_prompt_tps"] for r in rec["rounds"]])
            rec["end_to_end_output_tps"] = stat([r["end_to_end_output_tps"] for r in rec["rounds"]])
            rec["aggregate_decode_after_prefill"] = stat([r["aggregate_decode_after_prefill"] for r in rec["rounds"]])
            rates = [r["draft_accept_rate"] for r in rec["rounds"] if r["draft_accept_rate"] is not None]
            rec["draft_accept_rate"] = stat(rates)["median"] if rates else None
            kv = [line for line in log.read_text(encoding="utf-8", errors="replace").splitlines() if "[server] kv " in line]
            rec["kv_line"] = kv[-1] if kv else None
        except Exception as exc:
            rec["error"] = str(exc)
            print(f"  ERROR {exc}", flush=True)
        finally:
            bm.stop_server(proc)
            rec["finished_at"] = now()
            payload["results"].append(rec)
            OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"DONE c={c} ok={rec['ok']}", flush=True)


if __name__ == "__main__":
    main()

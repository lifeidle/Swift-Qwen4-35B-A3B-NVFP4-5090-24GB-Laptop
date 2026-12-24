"""Basalt 0.8.0: 1M max-context, spec 6, 200K prompt, concurrency 1-8 matrix.

Same harness/config as basalt_ctx1m_200k_slots.py (the 0.7.3 baseline) so the
engine-version difference is the only variable. Runs its own Basalt 0.8.0
server on 8080; production must be stopped first (24GB card holds one model).
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import basalt_matrix as bm  # noqa: E402

WORKSPACE = HERE.parents[2]
BASALT_ROOT = WORKSPACE / "basalt" / "v0.8.0" / "basalt-v0.8.0-windows-x64"
BASALT_EXE = BASALT_ROOT / "bin" / "basalt.exe"
SERVE_PY = WORKSPACE / "basalt" / "serve-venv" / "Scripts"

MODEL = r"<MODEL_DIR>\Swift-Qwen4-35B-A3B-NVFP4.basalt"

MAX_CONTEXT = 1_048_576
CONCURRENCIES = [1, 2, 3, 4, 5, 6, 7, 8]
SPEC = 6
TARGET = 204800
ROUNDS = 3
MAX_TOKENS = 256
OUT = HERE / "basalt080-ctx1m-200k-slots.json"
BASE = None


def count_tokens(text: str) -> int:
    """Count tokens via the running Basalt server (local GGUF tokenizer was removed)."""
    req = urllib.request.Request(
        "http://127.0.0.1:8080/tokenize",
        data=json.dumps({"content": text}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.load(r)
    return len(data["tokens"])


def build_long_prompt(target: int) -> str:
    base = (
        "The cache holds quantized mixture-of-experts weights and a small attention state. "
        "Each token is routed to eight experts out of 256, and the n-gram table is read from memory. "
        "Prompt processing is bandwidth bound while decoding is latency bound. "
    )
    prefix = "Context marker " + uuid.uuid4().hex + ". "
    block = base + " "
    per = count_tokens(block)
    n = max(1, (target - count_tokens(prefix)) // per + 2)
    text = prefix + block * n
    # trim to just above target using exact server count
    while count_tokens(text) > target + per * 2 and n > 1:
        n -= 1
        text = prefix + block * n
    return text + "\nQuestion: What is bandwidth bound during prompt processing and what is latency bound during decoding? Answer briefly."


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
        BASE = build_long_prompt(TARGET)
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
    predicted_ms = [r["completion_tokens"] / r["decode_tps"] * 1000 for r in results if r.get("decode_tps")]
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


def write_config(path: Path, concurrency: int) -> None:
    cfg = {
        "version": 2,
        "models": [{
            "model": MODEL,
            "alias": "Qwen4-35B-A3B",
            "gpu": "0",
            "kv": "int8",
            "max-context": MAX_CONTEXT,
            "ple-io": "ram",
            "drafter": "dflash2",
            "spec": SPEC,
            "max-running": concurrency,
            "vision": "dynamic",
        }],
        "server": {"host": "127.0.0.1", "port": 8080},
    }
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def start_server(config_path: Path, log_path: Path, timeout: int = 400):
    env = os.environ.copy()
    env["PATH"] = str(SERVE_PY) + os.pathsep + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONHOME"] = ""
    env["PYTHONPATH"] = ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8", buffering=1)
    py = str(SERVE_PY / "python.exe")
    proc = subprocess.Popen(
        [str(BASALT_EXE), "serve", "--config", str(config_path), "--python", py,
         "--request-lines", "--health-loading", "503"],
        cwd=str(BASALT_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(bm.API + "/models", timeout=3) as r:
                data = json.load(r)
            models = data.get("data") or []
            if models and all((m.get("status") or {}).get("value") == "loaded" for m in models):
                return proc
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2)
    bm.stop_server(proc)
    raise RuntimeError(f"server did not become ready: {last_err}; see {log_path}")


def main():
    payload = {
        "meta": {
            "created_at": now(),
            "engine_version": "0.8.0",
            "basalt_exe": str(BASALT_EXE),
            "model": MODEL,
            "max_context": MAX_CONTEXT,
            "spec": SPEC,
            "drafter": "dflash2",
            "kv": "int8",
            "vision": "off",
            "target_tokens_per_request": TARGET,
            "concurrency": CONCURRENCIES,
            "rounds": ROUNDS,
            "max_tokens": MAX_TOKENS,
            "baseline": "basalt-ctx1m-200k-slots.json (0.7.3, official NVFP4; model differs - current Swift NVFP4)",
        },
        "results": [],
    }
    for c in CONCURRENCIES:
        rec = {"concurrency": c, "ok": False, "rounds": [], "started_at": now()}
        cfg = bm.CONFIG_DIR / f"v080-ctx1m-200k-c{c}.json"
        log = bm.LOG_DIR / f"v080-ctx1m-200k-c{c}.log"
        write_config(cfg, c)
        print(f"START 0.8.0 c={c} {now()}", flush=True)
        proc = None
        try:
            proc = start_server(cfg, log)
            bm.run_concurrency_round(c, 128, f"v080-warm-c{c}", timeout=900)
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
            rec["end_to_end_prompt_tps"] = stat([r["end_to_end_prompt_tps"] for r in rec["rounds"]])
            rec["end_to_end_output_tps"] = stat([r["end_to_end_output_tps"] for r in rec["rounds"]])
            rec["aggregate_decode_after_prefill"] = stat([r["aggregate_decode_after_prefill"] for r in rec["rounds"]])
            rates = [r["draft_accept_rate"] for r in rec["rounds"] if r["draft_accept_rate"] is not None]
            rec["draft_accept_rate"] = stat(rates)["median"] if rates else None
        except Exception as exc:
            rec["error"] = str(exc)
            print(f"  ERROR {exc}", flush=True)
        finally:
            bm.stop_server(proc)
            time.sleep(5)
            rec["finished_at"] = now()
            payload["results"].append(rec)
            OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"DONE c={c} ok={rec['ok']}", flush=True)


if __name__ == "__main__":
    main()

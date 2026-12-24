"""Swift NVFP4: 200K prompt, 4/5/6 slots, production params unchanged.

Starts/stops its own Basalt 0.7.3 server on 8080 for each slot setting.
Requires 8080 to be free (gateway may stay up; it just sees no backend).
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
BASALT_ROOT = WORKSPACE / "basalt" / "v0.7.3" / "basalt-v0.7.3-windows-x64"
BASALT_EXE = BASALT_ROOT / "bin" / "basalt.exe"
SERVE_PY = WORKSPACE / "basalt" / "serve-venv" / "Scripts"
API = "http://127.0.0.1:8080/v1"
MODEL = r"<MODEL_DIR>\Swift-Qwen4-35B-A3B-NVFP4.basalt"
ALIAS = "Qwen4-35B-A3B"

MAX_CONTEXT = 1_048_576
CONCURRENCIES = [4, 5, 6]
if len(sys.argv) > 1:
    CONCURRENCIES = [int(x) for x in sys.argv[1].split(",")]
SPEC = 6
TARGET = 204800
ROUNDS = 3
MAX_TOKENS = 256
OUT = HERE / "basalt-swift-200k-slots.json"

_BASE = None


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
    global _BASE
    if _BASE is None:
        _BASE = bm.build_long_prompt(TARGET)
    return f"Context marker {uuid.uuid4().hex}. " + _BASE


def chat_once(p: str) -> dict:
    payload = {
        "model": ALIAS,
        "messages": [{"role": "user", "content": p}],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "reasoning_effort": "off",
        "max_tokens": MAX_TOKENS,
    }
    req = urllib.request.Request(
        API + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        resp = json.load(r)
    wall = time.perf_counter() - t0
    timing = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    out = int(timing.get("predicted_n") or usage.get("completion_tokens") or 0)
    draft_n = int(timing.get("draft_n") or 0)
    accepted = int(timing.get("draft_n_accepted") or 0)
    return {
        "wall_s": round(wall, 3),
        "prompt_tokens": int(timing.get("prompt_n") or usage.get("prompt_tokens") or 0),
        "completion_tokens": out,
        "prompt_tps": float(timing.get("prompt_per_second") or 0),
        "decode_tps": float(timing.get("predicted_per_second") or 0),
        "ttft_ms": float(timing.get("time_to_first_token_ms") or timing.get("prompt_ms") or 0),
        "draft_n": draft_n,
        "draft_accepted": accepted,
        "pred_ms": out / float(timing.get("predicted_per_second") or 1) * 1000 if timing.get("predicted_per_second") else 0,
    }


def run_round(c: int, rnd: int) -> dict:
    prompts = [prompt() for _ in range(c)]
    t0 = time.perf_counter()
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=c) as ex:
        futs = {ex.submit(chat_once, p): i for i, p in enumerate(prompts)}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append({"index": futs[fut], "error": str(exc)})
    wall = time.perf_counter() - t0
    total_prompt = sum(r["prompt_tokens"] for r in results)
    total_out = sum(r["completion_tokens"] for r in results)
    predicted_ms = [r["pred_ms"] for r in results if r["pred_ms"]]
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
        "aggregate_decode_after_prefill": round(total_out / (max(predicted_ms) / 1000), 3) if predicted_ms else 0,
        "per_request_prompt_tokens": [r["prompt_tokens"] for r in results],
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
            "alias": ALIAS,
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


def start_server(config_path: Path, log_path: Path, timeout: int = 900):
    env = os.environ.copy()
    env["PATH"] = str(SERVE_PY) + os.pathsep + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONHOME"] = ""
    env["PYTHONPATH"] = ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        [str(BASALT_EXE), "serve", "--config", str(config_path), "--request-lines", "--health-loading", "503"],
        cwd=str(BASALT_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    deadline = time.time() + timeout
    last_err = ""
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early rc={proc.returncode}; see {log_path}")
        try:
            with urllib.request.urlopen(API + "/models", timeout=3) as r:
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
            "model": MODEL,
            "basalt": str(BASALT_EXE),
            "max_context": MAX_CONTEXT,
            "spec": SPEC,
            "drafter": "dflash2",
            "kv": "int8",
            "ple_io": "ram",
            "vision": "dynamic",
            "reasoning_effort": "off",
            "target_tokens_per_request": TARGET,
            "concurrency": CONCURRENCIES,
            "rounds": ROUNDS,
            "max_tokens": MAX_TOKENS,
        },
        "results": [],
    }
    for c in CONCURRENCIES:
        rec = {"concurrency": c, "ok": False, "rounds": [], "started_at": now()}
        cfg = bm.CONFIG_DIR / f"swift-200k-c{c}.json"
        log = bm.LOG_DIR / f"swift-200k-c{c}.log"
        write_config(cfg, c)
        print(f"START c={c} {now()}", flush=True)
        proc = None
        try:
            proc = start_server(cfg, log)
            bm.run_concurrency_round(c, 128, f"swift-warm-c{c}", timeout=900)
            for rnd in range(1, ROUNDS + 1):
                r = run_round(c, rnd)
                rec["rounds"].append(r)
                print(
                    f"  round {rnd}: wall={r['wall_s']:.1f}s ok={r['requests_ok']}/{c} "
                    f"ttft={stat(r['per_request_ttft_ms'])['median']:.0f}ms "
                    f"e2e_pp={r['end_to_end_prompt_tps']:.0f} "
                    f"agg_tg={r['aggregate_decode_after_prefill']:.1f} "
                    f"accept={r['draft_accept_rate']}",
                    flush=True,
                )
            rec["ok"] = all(r["requests_ok"] == c and not r["errors"] for r in rec["rounds"])
            rec["vram_mib_after"] = bm.nvidia_vram_mib()
            rec["wall_s"] = stat([r["wall_s"] for r in rec["rounds"]])
            rec["ttft_ms"] = stat([v for r in rec["rounds"] for v in r["per_request_ttft_ms"]])
            rec["prompt_tps"] = stat([v for r in rec["rounds"] for v in r["per_request_prompt_tps"]])
            rec["decode_tps"] = stat([v for r in rec["rounds"] for v in r["per_request_decode_tps"]])
            rec["actual_prompt_tokens"] = stat([v for r in rec["rounds"] for v in r["per_request_prompt_tokens"]])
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
            proc = None
            deadline = time.time() + 30
            while time.time() < deadline:
                try:
                    urllib.request.urlopen(API + "/models", timeout=1)
                except Exception:
                    break
                time.sleep(1)
            rec["finished_at"] = now()
            payload["results"].append(rec)
            OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"DONE c={c} ok={rec['ok']}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

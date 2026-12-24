"""Official vs Swift NVFP4: 300K prompt, xhigh reasoning, 4 slots.

Same harness for both models so the token-economy difference is measurable.
Runs its own Basalt 0.7.3 server on 8080 per model; 8080 must be free.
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
ALIAS = "Qwen4-35B-A3B"

MODELS = {
    "official": r"<MODEL_DIR>\Qwen4-35B-A3B-NVFP4.basalt",
    "swift": r"<MODEL_DIR>\Swift-Qwen4-35B-A3B-NVFP4.basalt",
}

MAX_CONTEXT = 1_048_576
SLOTS = 4
SPEC = 6
TARGET = 307200
ROUNDS = 3
MAX_TOKENS = 16384
EFFORT = "xhigh"
OUT = HERE / "basalt-xhigh-300k-compare.json"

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
    # A task that actually rewards careful reasoning at xhigh.
    task = (
        "Read the context above carefully. Then solve this problem step by step: "
        "A cache holds five nested loops; loop i runs i+2 times, and inside it a "
        "key is hashed and compared against a table of 256 buckets. Derive a "
        "closed-form count of the total number of hash operations for i=1..5, "
        "show the summation, verify it by expanding each term, and state the "
        "time complexity. End with a single line: ANSWER=<number>."
    )
    return f"Context marker {uuid.uuid4().hex}. {_BASE}\n\n{task}"


def chat_once(p: str) -> dict:
    payload = {
        "model": ALIAS,
        "messages": [{"role": "user", "content": p}],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "reasoning_effort": EFFORT,
        "max_tokens": MAX_TOKENS,
    }
    req = urllib.request.Request(
        API + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=2400) as r:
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
        "finish": str(timing.get("stopped_by") or resp.get("choices", [{}])[0].get("finish_reason") or ""),
    }


def run_round(rnd: int) -> dict:
    prompts = [prompt() for _ in range(SLOTS)]
    t0 = time.perf_counter()
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=SLOTS) as ex:
        futs = {ex.submit(chat_once, p): i for i, p in enumerate(prompts)}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append({"index": futs[fut], "error": str(exc)})
    wall = time.perf_counter() - t0
    total_out = sum(r["completion_tokens"] for r in results)
    return {
        "round": rnd,
        "wall_s": round(wall, 3),
        "requests_ok": len(results),
        "requests_error": len(errors),
        "errors": errors,
        "completion_tokens_total": total_out,
        "per_request_completion_tokens": [r["completion_tokens"] for r in results],
        "per_request_wall_s": [r["wall_s"] for r in results],
        "per_request_ttft_ms": [r["ttft_ms"] for r in results],
        "per_request_decode_tps": [r["decode_tps"] for r in results],
        "finish_reasons": [r["finish"] for r in results],
        "draft_accept_rate": (
            round(sum(r["draft_accepted"] for r in results) / sum(r["draft_n"] for r in results), 4)
            if sum(r["draft_n"] for r in results) else None
        ),
    }


def write_config(path: Path, model: str) -> None:
    cfg = {
        "version": 2,
        "models": [{
            "model": model,
            "alias": ALIAS,
            "gpu": "0",
            "kv": "int8",
            "max-context": MAX_CONTEXT,
            "ple-io": "ram",
            "drafter": "dflash2",
            "spec": SPEC,
            "max-running": SLOTS,
            "vision": "dynamic",
        }],
        "server": {"host": "127.0.0.1", "port": 8080},
    }
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def wait_port_free(timeout: int = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(API + "/models", timeout=1)
        except Exception:
            return
        time.sleep(1)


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
            "basalt": str(BASALT_EXE),
            "models": MODELS,
            "max_context": MAX_CONTEXT,
            "spec": SPEC,
            "drafter": "dflash2",
            "kv": "int8",
            "ple_io": "ram",
            "vision": "dynamic",
            "reasoning_effort": EFFORT,
            "max_tokens": MAX_TOKENS,
            "target_prompt_tokens": TARGET,
            "slots": SLOTS,
            "rounds": ROUNDS,
        },
        "results": [],
    }
    for name, model in MODELS.items():
        wait_port_free()
        rec = {"model": name, "ok": False, "rounds": [], "started_at": now()}
        cfg = bm.CONFIG_DIR / f"xhigh-300k-{name}.json"
        log = bm.LOG_DIR / f"xhigh-300k-{name}.log"
        write_config(cfg, model)
        print(f"START {name} {now()}", flush=True)
        proc = None
        try:
            proc = start_server(cfg, log)
            # warm-up with a short prompt so weights/template are hot
            bm.run_concurrency_round(SLOTS, 128, f"xhigh-warm-{name}", timeout=900)
            wait_port_free(5)
            for rnd in range(1, ROUNDS + 1):
                r = run_round(rnd)
                rec["rounds"].append(r)
                print(
                    f"  round {rnd}: wall={r['wall_s']:.1f}s ok={r['requests_ok']}/{SLOTS} "
                    f"out={stat(r['per_request_completion_tokens'])['median']:.0f}tok "
                    f"ttft={stat(r['per_request_ttft_ms'])['median']:.0f}ms "
                    f"decode={stat(r['per_request_decode_tps'])['median']:.1f} "
                    f"finish={set(r['finish_reasons'])}",
                    flush=True,
                )
            rec["ok"] = all(r["requests_ok"] == SLOTS and not r["errors"] for r in rec["rounds"])
            rec["vram_mib_after"] = bm.nvidia_vram_mib()
            rec["wall_s"] = stat([r["wall_s"] for r in rec["rounds"]])
            rec["completion_tokens"] = stat([v for r in rec["rounds"] for v in r["per_request_completion_tokens"]])
            rec["ttft_ms"] = stat([v for r in rec["rounds"] for v in r["per_request_ttft_ms"]])
            rec["decode_tps"] = stat([v for r in rec["rounds"] for v in r["per_request_decode_tps"]])
            rates = [r["draft_accept_rate"] for r in rec["rounds"] if r["draft_accept_rate"] is not None]
            rec["draft_accept_rate"] = stat(rates)["median"] if rates else None
        except Exception as exc:
            rec["error"] = str(exc)
            print(f"  ERROR {exc}", flush=True)
        finally:
            bm.stop_server(proc)
            rec["finished_at"] = now()
            payload["results"].append(rec)
            OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"DONE {name} ok={rec['ok']}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

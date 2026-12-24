"""Basalt NVFP4 concurrency x spec benchmark matrix.

Starts one Basalt server per configuration so that max-running and spec are real
startup settings, then runs warm-up + N measured rounds and records stable stats.

Examples:
  python benchmarks/basalt_matrix.py --smoke
  python benchmarks/basalt_matrix.py --mode matrix
  python benchmarks/basalt_matrix.py --mode mtp --concurrency 4
  python benchmarks/basalt_matrix.py --mode long --concurrency 1 --spec 8
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
REPO = DOCS.parent
WORKSPACE = REPO.parent
BASALT_ROOT = WORKSPACE / "basalt" / "v0.7.2" / "basalt-v0.7.2-windows-x64"
BASALT_EXE = BASALT_ROOT / "bin" / "basalt.exe"
SERVE_PY = WORKSPACE / "basalt" / "serve-venv" / "Scripts"
MODEL = r"<MODEL_DIR>\Qwen4-35B-A3B-NVFP4.basalt"
ALIAS = "Qwen4-35B-A3B"
API = "http://127.0.0.1:8080/v1"
OUT_DIR = DOCS / "benchmarks"
CONFIG_DIR = OUT_DIR / "matrix-configs"
LOG_DIR = OUT_DIR / "matrix-logs"
JSON_PATH = OUT_DIR / "basalt-matrix.json"
CSV_PATH = OUT_DIR / "basalt-matrix.csv"
ROUND_CSV_PATH = OUT_DIR / "basalt-matrix-rounds.csv"
TOKENIZER_EXE = WORKSPACE / "runtime" / "bin" / "llama-tokenize.exe"
TOKENIZER_MODEL = (
    r"<MODEL_DIR>-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
)

CODE_QUESTION = (
    "写一个 Python 函数 judge_prime(n) 判断质数，并给出时间复杂度。直接给代码。"
)

LONG_BASE = (
    "The cache holds quantized mixture-of-experts weights and a small attention state. "
    "Each token is routed to eight experts out of 256, and the n-gram table is read from memory. "
    "Prompt processing is bandwidth bound while decoding is latency bound. "
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stats(values: list[float]) -> dict:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"n": 0, "median": None, "mean": None, "min": None, "max": None, "stdev": None, "cv_pct": None}
    med = statistics.median(vals)
    mean = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "n": len(vals),
        "median": round(med, 3),
        "mean": round(mean, 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
        "stdev": round(sd, 3),
        "cv_pct": round(100 * sd / mean, 2) if mean else None,
    }


def nvidia_vram_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=20,
        ).strip().splitlines()[0]
        return int(out.strip())
    except Exception:
        return None


def write_config(path: Path, concurrency: int, spec: int, drafter: str, max_context: int) -> None:
    cfg = {
        "version": 2,
        "models": [
            {
                "model": MODEL,
                "alias": ALIAS,
                "gpu": "0",
                "kv": "int8",
                "max-context": max_context,
                "ple-io": "ram",
                "drafter": drafter,
                "spec": spec,
                "max-running": concurrency,
                "vision": "off",
            }
        ],
        "server": {"host": "127.0.0.1", "port": 8080},
    }
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
    except Exception:
        pass
    try:
        proc.wait(timeout=20)
    except Exception:
        pass
    time.sleep(1.0)


def start_server(config_path: Path, log_path: Path, timeout: int = 240) -> subprocess.Popen:
    env = os.environ.copy()
    env["PATH"] = str(SERVE_PY) + os.pathsep + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONHOME"] = ""
    env["PYTHONPATH"] = ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        [str(BASALT_EXE), "serve", "--config", str(config_path), "--request-lines"],
        cwd=str(BASALT_ROOT),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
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
        time.sleep(1)
    stop_server(proc)
    raise RuntimeError(f"server did not become ready: {last_err}; see {log_path}")


def chat_once(prompt: str, max_tokens: int = 512, timeout: int = 900) -> dict:
    payload = {
        "model": ALIAS,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "reasoning_effort": "off",
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        API + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.load(r)
    wall = time.perf_counter() - t0
    timing = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    predicted_n = int(timing.get("predicted_n") or usage.get("completion_tokens") or 0)
    draft_n = int(timing.get("draft_n") or 0)
    accepted = int(timing.get("draft_n_accepted") or 0)
    return {
        "wall_s": round(wall, 3),
        "prompt_tokens": int(timing.get("prompt_n") or usage.get("prompt_tokens") or 0),
        "completion_tokens": predicted_n,
        "prompt_tps": float(timing.get("prompt_per_second") or 0),
        "decode_tps": float(timing.get("predicted_per_second") or 0),
        "ttft_ms": float(timing.get("time_to_first_token_ms") or timing.get("prompt_ms") or 0),
        "draft_n": draft_n,
        "draft_accepted": accepted,
        "draft_accept_rate": round(accepted / draft_n, 4) if draft_n else None,
    }


def run_concurrency_round(concurrency: int, max_tokens: int, prefix: str, timeout: int = 900) -> dict:
    prompts = [f"Context marker {prefix}-{i}-{uuid.uuid4().hex[:8]}. {CODE_QUESTION}" for i in range(concurrency)]
    t0 = time.perf_counter()
    results = []
    errors = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = {ex.submit(chat_once, p, max_tokens, timeout): i for i, p in enumerate(prompts)}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append({"index": futs[fut], "error": str(exc)})
    wall = time.perf_counter() - t0
    total_out = sum(r["completion_tokens"] for r in results)
    return {
        "wall_s": round(wall, 3),
        "requests_ok": len(results),
        "requests_error": len(errors),
        "errors": errors,
        "total_completion_tokens": total_out,
        "aggregate_decode_tps": round(total_out / wall, 3) if wall and total_out else 0.0,
        "per_request_decode_tps": [round(r["decode_tps"], 3) for r in results],
        "per_request_wall_s": [r["wall_s"] for r in results],
        "prompt_tps": [round(r["prompt_tps"], 3) for r in results],
        "ttft_ms": [round(r["ttft_ms"], 3) for r in results],
        "draft_n": sum(r["draft_n"] for r in results),
        "draft_accepted": sum(r["draft_accepted"] for r in results),
        "draft_accept_rate": (
            round(sum(r["draft_accepted"] for r in results) / sum(r["draft_n"] for r in results), 4)
            if sum(r["draft_n"] for r in results)
            else None
        ),
    }


def save_results(payload: dict) -> None:
    JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "concurrency", "spec", "drafter", "rounds", "ok",
            "aggregate_median", "aggregate_mean", "aggregate_min", "aggregate_max", "aggregate_cv_pct",
            "per_req_decode_median", "per_req_decode_mean", "per_req_decode_cv_pct",
            "draft_accept_mean", "ttft_ms_median", "vram_mib", "note",
        ])
        for r in payload["results"]:
            a = r.get("aggregate_decode_tps", {})
            d = r.get("per_request_decode_tps", {})
            w.writerow([
                r["concurrency"], r["spec"], r["drafter"], r.get("rounds_measured", 0), r.get("ok", False),
                a.get("median"), a.get("mean"), a.get("min"), a.get("max"), a.get("cv_pct"),
                d.get("median"), d.get("mean"), d.get("cv_pct"),
                r.get("draft_accept_rate_mean"), r.get("ttft_ms", {}).get("median"),
                r.get("vram_mib_after"), r.get("note", ""),
            ])
    with open(ROUND_CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["concurrency", "spec", "drafter", "round", "wall_s", "aggregate_decode_tps", "total_tokens", "ok_requests", "error_requests", "draft_accept_rate"])
        for r in payload["results"]:
            for i, rd in enumerate(r.get("rounds", []), 1):
                w.writerow([
                    r["concurrency"], r["spec"], r["drafter"], i, rd["wall_s"],
                    rd["aggregate_decode_tps"], rd["total_completion_tokens"],
                    rd["requests_ok"], rd["requests_error"], rd["draft_accept_rate"],
                ])


def run_matrix(max_context: int, contexts: list[int], specs: list[int], rounds: int, max_tokens: int, resume: bool) -> dict:
    payload = {
        "meta": {
            "created_at": now_iso(),
            "mode": "matrix",
            "model": MODEL,
            "max_context": max_context,
            "kv": "int8",
            "ple_io": "ram",
            "drafter": "dflash2",
            "workload": CODE_QUESTION,
            "max_tokens": max_tokens,
            "rounds": rounds,
            "contexts": contexts,
            "specs": specs,
        },
        "results": [],
    }
    if resume and JSON_PATH.exists():
        old = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        payload["results"] = old.get("results", [])
    done = {(r["concurrency"], r["spec"], r.get("drafter")) for r in payload["results"] if r.get("ok")}

    for c in contexts:
        for s in specs:
            key = (c, s, "dflash2")
            if key in done:
                print(f"skip c={c} spec={s} (already done)", flush=True)
                continue
            cfg_name = f"c{c}-spec{s}.json"
            log_name = f"c{c}-spec{s}.log"
            cfg_path = CONFIG_DIR / cfg_name
            log_path = LOG_DIR / log_name
            write_config(cfg_path, c, s, "dflash2", max_context)
            print(f"START c={c} spec={s} {now_iso()}", flush=True)
            proc = None
            rec = {
                "concurrency": c,
                "spec": s,
                "drafter": "dflash2",
                "started_at": now_iso(),
                "ok": False,
                "rounds": [],
            }
            try:
                proc = start_server(cfg_path, log_path)
                # Warm-up: one full-concurrency round, not measured.
                warm = run_concurrency_round(c, max_tokens, f"warm-{c}-{s}", timeout=900)
                rec["warmup_requests_ok"] = warm["requests_ok"]
                rec["warmup_errors"] = warm["errors"]
                time.sleep(1)
                for rnd in range(1, rounds + 1):
                    result = run_concurrency_round(c, max_tokens, f"m-{c}-{s}-r{rnd}", timeout=900)
                    result["round"] = rnd
                    rec["rounds"].append(result)
                    print(
                        f"  round {rnd}/{rounds}: agg={result['aggregate_decode_tps']:.1f} "
                        f"ok={result['requests_ok']}/{c}",
                        flush=True,
                    )
                rec["vram_mib_after"] = nvidia_vram_mib()
                rec["ok"] = all(r["requests_ok"] == c and not r["errors"] for r in rec["rounds"])
                rec["rounds_measured"] = len(rec["rounds"])
                rec["aggregate_decode_tps"] = stats([r["aggregate_decode_tps"] for r in rec["rounds"]])
                all_per = [v for r in rec["rounds"] for v in r["per_request_decode_tps"]]
                rec["per_request_decode_tps"] = stats(all_per)
                rec["ttft_ms"] = stats([v for r in rec["rounds"] for v in r["ttft_ms"]])
                rec["draft_accept_rate_mean"] = round(
                    statistics.mean([r["draft_accept_rate"] for r in rec["rounds"] if r["draft_accept_rate"] is not None]),
                    4,
                ) if any(r["draft_accept_rate"] is not None for r in rec["rounds"]) else None
                rec["note"] = "spec 0/1 = drafting off" if s <= 1 else ""
            except Exception as exc:
                rec["error"] = str(exc)
                print(f"  ERROR: {exc}", flush=True)
            finally:
                stop_server(proc)
                rec["finished_at"] = now_iso()
                payload["results"].append(rec)
                save_results(payload)
                print(f"DONE c={c} spec={s} ok={rec['ok']} {now_iso()}", flush=True)
    return payload


def count_tokens(text: str, timeout: int = 300) -> int:
    out = subprocess.run(
        [str(TOKENIZER_EXE), "-m", TOKENIZER_MODEL, "--stdin", "--show-count"],
        input=text,
        text=True,
        capture_output=True,
        timeout=timeout,
    ).stdout
    m = re.search(r"Total number of tokens:\s*(\d+)", out)
    if not m:
        raise RuntimeError("token count failed")
    return int(m.group(1))


def build_long_prompt(target: int) -> str:
    base_tokens = count_tokens(LONG_BASE + "\n")
    parts = [f"Context marker {uuid.uuid4().hex}. "]
    estimate = count_tokens(parts[0]) + 40
    while estimate < target:
        parts.append(LONG_BASE + " ")
        estimate += base_tokens
    text = " ".join(parts) + "\nQuestion: What is bandwidth bound during prompt processing and what is latency bound during decoding? Answer briefly."
    # One exact count; if short, add one block at a time (rare).
    while count_tokens(text) < target:
        text = text + " " + LONG_BASE
    return text


def run_long(max_context: int, c: int, spec: int, drafter: str, targets: list[int]) -> dict:
    cfg_path = CONFIG_DIR / f"long-c{c}-spec{spec}-{drafter}.json"
    log_path = LOG_DIR / f"long-c{c}-spec{spec}-{drafter}.log"
    write_config(cfg_path, c, spec, drafter, max_context)
    out_path = OUT_DIR / "basalt-long-context.json"
    payload = {
        "meta": {
            "created_at": now_iso(),
            "mode": "long",
            "model": MODEL,
            "max_context": max_context,
            "concurrency": c,
            "spec": spec,
            "drafter": drafter,
            "targets": targets,
        },
        "results": [],
    }
    proc = None
    try:
        proc = start_server(cfg_path, log_path)
        for target in targets:
            print(f"LONG START target={target}", flush=True)
            prompt = build_long_prompt(target)
            actual = count_tokens(prompt)
            rec = {"target": target, "actual_prompt_tokens": actual, "ok": False}
            try:
                res = chat_once(prompt, max_tokens=64, timeout=1800)
                rec.update(res)
                rec["vram_mib_after"] = nvidia_vram_mib()
                rec["ok"] = True
                print(
                    f"  pp={res['prompt_tps']:.0f} ttft={res['ttft_ms']/1000:.1f}s tg={res['decode_tps']:.1f}",
                    flush=True,
                )
            except Exception as exc:
                rec["error"] = str(exc)
                print(f"  ERROR {exc}", flush=True)
            payload["results"].append(rec)
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        stop_server(proc)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def run_mtp_reference(max_context: int, rounds: int, max_tokens: int) -> dict:
    """MTP reference at the two most useful deployment shapes."""
    combos = [(1, 8), (8, 6)]
    out_path = OUT_DIR / "basalt-mtp-reference.json"
    payload = {
        "meta": {
            "created_at": now_iso(),
            "mode": "mtp_reference",
            "model": MODEL,
            "max_context": max_context,
            "drafter": "mtp",
            "combos": combos,
            "rounds": rounds,
        },
        "results": [],
    }
    for c, s in combos:
        cfg_path = CONFIG_DIR / f"mtp-c{c}-spec{s}.json"
        log_path = LOG_DIR / f"mtp-c{c}-spec{s}.log"
        write_config(cfg_path, c, s, "mtp", max_context)
        print(f"MTP START c={c} spec={s}", flush=True)
        proc = None
        rec = {"concurrency": c, "spec": s, "drafter": "mtp", "ok": False, "rounds": []}
        try:
            proc = start_server(cfg_path, log_path)
            warm = run_concurrency_round(c, max_tokens, f"mtp-warm-{c}-{s}", timeout=900)
            rec["warmup_requests_ok"] = warm["requests_ok"]
            for rnd in range(1, rounds + 1):
                result = run_concurrency_round(c, max_tokens, f"mtp-{c}-{s}-r{rnd}", timeout=900)
                rec["rounds"].append(result)
                print(f"  round {rnd}/{rounds}: agg={result['aggregate_decode_tps']:.1f}", flush=True)
            rec["vram_mib_after"] = nvidia_vram_mib()
            rec["ok"] = all(r["requests_ok"] == c and not r["errors"] for r in rec["rounds"])
            rec["rounds_measured"] = len(rec["rounds"])
            rec["aggregate_decode_tps"] = stats([r["aggregate_decode_tps"] for r in rec["rounds"]])
            rec["per_request_decode_tps"] = stats(
                [v for r in rec["rounds"] for v in r["per_request_decode_tps"]]
            )
            rec["draft_accept_rate_mean"] = round(
                statistics.mean([r["draft_accept_rate"] for r in rec["rounds"] if r["draft_accept_rate"] is not None]),
                4,
            ) if any(r["draft_accept_rate"] is not None for r in rec["rounds"]) else None
        except Exception as exc:
            rec["error"] = str(exc)
            print(f"  ERROR {exc}", flush=True)
        finally:
            stop_server(proc)
            payload["results"].append(rec)
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["matrix", "mtp", "long"], default="matrix")
    ap.add_argument("--max-context", type=int, default=1048576)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--spec", type=int, default=8)
    ap.add_argument("--drafter", default="dflash2")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--long-targets", default="32768,65536,131072,262144,524288,1048576")
    args = ap.parse_args()

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        contexts = [1, 2]
        specs = [0, 8]
        rounds = 1
        max_tokens = 128
        print("SMOKE MODE", flush=True)
        run_matrix(args.max_context, contexts, specs, rounds, max_tokens, resume=False)
        return

    if args.mode == "matrix":
        run_matrix(
            max_context=args.max_context,
            contexts=list(range(1, 9)),
            specs=list(range(0, 9)),
            rounds=args.rounds,
            max_tokens=args.max_tokens,
            resume=args.resume,
        )
    elif args.mode == "mtp":
        run_mtp_reference(args.max_context, args.rounds, args.max_tokens)
    else:
        targets = [int(x) for x in args.long_targets.split(",") if x.strip()]
        run_long(args.max_context, args.concurrency, args.spec, args.drafter, targets)


if __name__ == "__main__":
    main()

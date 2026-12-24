"""Probe Swift NVFP4 reasoning effort tiers: supported list + real output lengths."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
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

CONFIG = bm.CONFIG_DIR / "effort-probe.json"
LOG = bm.LOG_DIR / "effort-probe.log"
OUT = HERE / "basalt-effort-probe.json"


def start():
    cfg = {
        "version": 2,
        "models": [{
            "model": MODEL, "alias": "Qwen4-35B-A3B", "gpu": "0", "kv": "int8",
            "max-context": 1048576, "ple-io": "ram", "drafter": "dflash2",
            "spec": 6, "max-running": 4, "vision": "dynamic",
        }],
        "server": {"host": "127.0.0.1", "port": 8080},
    }
    CONFIG.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = str(SERVE_PY) + os.pathsep + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"; env["PYTHONHOME"] = ""; env["PYTHONPATH"] = ""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG, "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(
        [str(BASALT_EXE), "serve", "--config", str(CONFIG), "--health-loading", "503"],
        cwd=str(BASALT_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    deadline = time.time() + 900
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}; see {LOG}")
        try:
            with urllib.request.urlopen(API + "/models", timeout=3) as r:
                data = json.load(r)
            models = data.get("data") or []
            if models and all((m.get("status") or {}).get("value") == "loaded" for m in models):
                return proc, data
        except Exception:
            pass
        time.sleep(2)
    bm.stop_server(proc)
    raise RuntimeError("server timeout")


def ask(effort):
    payload = {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": (
            "A cache has five nested loops; loop i runs i+2 times. Derive the total "
            "hash operations for i=1..5 with the summation and final numeric answer."
        )}],
        "temperature": 1.0, "top_p": 0.95, "max_tokens": 8192,
    }
    if effort is not None:
        payload["reasoning_effort"] = effort
    req = urllib.request.Request(
        API + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.load(r)
    t = resp.get("timings") or {}
    return {
        "effort": effort if effort is not None else "(unset -> default)",
        "prompt_n": t.get("prompt_n"),
        "predicted_n": t.get("predicted_n"),
        "predicted_s": round(t.get("predicted_s") or 0, 1),
    }


def main():
    proc, models = start()
    result = {"models_reasoning": None, "probes": []}
    try:
        m = (models.get("data") or [{}])[0]
        result["models_reasoning"] = m.get("reasoning")
        print("models reasoning:", json.dumps(result["models_reasoning"], ensure_ascii=False), flush=True)
        for effort in [None, "none", "low", "medium", "high", "xhigh", "max"]:
            try:
                r = ask(effort)
            except Exception as exc:
                r = {"effort": effort, "error": str(exc)}
            result["probes"].append(r)
            print("  ", json.dumps(r, ensure_ascii=False), flush=True)
    finally:
        bm.stop_server(proc)
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("DONE", flush=True)


if __name__ == "__main__":
    main()

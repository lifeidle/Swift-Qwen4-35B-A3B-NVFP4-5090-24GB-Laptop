# Swift-Qwen4-35B-A3B NVFP4 on RTX 5090 Laptop 24GB

[简体中文](README_CN.md) · English

Real-world benchmarks, head-to-head comparisons, and the final production stack for running **Swift-Qwen4-35B-A3B-NVFP4** on a single **RTX 5090 Laptop 24GB** with **Basalt 0.8.0**. Every number below was measured on this machine — not quoted from a model card.

> **Final choice:** Basalt **0.8.0** + `Swift-Qwen4-35B-A3B-NVFP4.basalt` (34.4 GB) + DFlash2 + int8 KV + 1M context + 4 slots + `xhigh` default reasoning.

---

## Visual summary

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/swift-xhigh-impact.svg">
  <img src="docs/charts/swift-xhigh-impact.svg" alt="Swift NVFP4 vs Official NVFP4 at 300K xhigh">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/v080-slots-1to8.svg">
  <img src="docs/charts/v080-slots-1to8.svg" alt="Basalt 0.8.0 wall time from 1 to 8 concurrent slots">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/v080-vs-v073.svg">
  <img src="docs/charts/v080-vs-v073.svg" alt="Basalt 0.8.0 vs 0.7.3 on the same Swift model">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/single-stream-peak.svg">
  <img src="docs/charts/single-stream-peak.svg" alt="Single-stream peak decode speed under default configuration">
</picture>

---

## TL;DR — the decision

| Question | Answer |
|---|---|
| Best engine on this GPU | **Basalt 0.8.0** (native Windows x64, Blackwell NVFP4) |
| Best model pack | **Swift-Qwen4-35B-A3B-NVFP4.basalt** |
| Why Swift over official NVFP4 | Same quant recipe, reasoning-efficient base: **-41% output tokens**, **-12% wall time** at 300K xhigh |
| Why Basalt 0.8.0 over 0.7.3 | Same model/config: **4.5–5.6% faster wall**, **8–10% lower TTFT**, 5–6% higher prefill |
| Peak single-stream decode | **361 tok/s** (thinking off), **284 tok/s** median, **57 ms** TTFT at factory defaults |
| Concurrency sweet spot | **4 slots × 200–300K**; all 1–8 slots verified stable |
| KV cache | Elastic pool, no fixed floor; ~0.25 GiB idle → ~3.2 GiB for one 200K request, expert cache 10240 → ~9500 slots (90–96% hit rate) |

---

## 1. Why Swift NVFP4 over official NVFP4

The two `.basalt` packs use **the same quantization recipe** (NVFP4, Top-1 93.7%, PPL ≈ 1.046). The difference is the **post-trained base model**: Swift is a reasoning-efficient derivative that reaches comparable answers with fewer reasoning tokens.

**300K prompt · 4 slots · `xhigh` · 3-round median (Basalt 0.7.3):**

| Metric | Official NVFP4 | Swift NVFP4 | Delta |
|---|---:|---:|---:|
| Output tokens | 1295 | 763 | **-41.1%** |
| Wall time / round | 131.0 s | 115.4 s | **-11.9%** |
| Time to first token | 31,435 ms | 27,890 ms | -11.3% |
| Decode tok/s | 60.15 | 61.30 | +1.9% |
| Draft accept rate | 0.724 | 0.729 | ~flat |

Decode speed per token did **not** change. The gain comes from generating fewer tokens.

**200K prompt · thinking off · 3-round median** (prefill-bound):

| Slots | Official wall | Swift wall | Official prompt tok/s | Swift prompt tok/s |
|---:|---:|---:|---:|---:|
| 4 | 66.8 s | 67.2 s | 12,262 | 12,196 |
| 5 | 82.7 s | 84.3 s | 12,394 | 12,158 |
| 6 | 98.8 s | 101.7 s | 12,439 | 12,094 |

When thinking is off and prefill dominates, both packs are effectively tied (Swift 1–3% slower, within run-to-run variance). **Swift's advantage only materializes on reasoning-heavy workloads** — which matches our production traffic.

---

## 2. Quality comparison

| Pack | Fidelity vs its own BF16 base | Notes |
|---|---|---|
| Official Basalt NVFP4 | KLD 0.0711, Top-1 93.67% (417 conversations); code 97.62%, reasoning 97.79%, chat 91.36% | 150K–900K needle-in-haystack evidence |
| **Swift NVFP4** | KLD 0.06564 ± 0.00346, Top-1 ≈ 93.7%, PPL ≈ 1.046 | KLD measured at ≤5120 tokens |
| Basalt MXFP8 | KLD 0.0390 ± 0.0020, Top-1 95.37% | 61.9 GB — impractical on 24 GB |
| UD-IQ4_XS (GGUF) | KLD 0.0532, Top-1 91.83%, 300-question 95.2% vs BF16 95.3% | 20.5 GB resident |
| Magnitude NVFP4 | GSM8K 98.5% vs BF16 99.0%; AIME 2025 88.33% = BF16 | Upstream task scores, no same-suite KLD |

**Important caveat:** the two NVFP4 packs have **different KLD reference models** (official vs Qwen4 BF16, Swift vs Swift BF16). 0.06564 must **not** be read as "Swift is closer to original Qwen4" — it only shows the quantization loss is of the same order. The real behavioral difference is the base model's reasoning efficiency. Swift's public MMLU-Pro is slightly below the base while most other benchmarks improve.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/quant-fidelity.svg">
  <img src="docs/charts/quant-fidelity.svg" alt="Quantization fidelity overview">
</picture>

---

## 3. Engine upgrade: Basalt 0.8.0 vs 0.7.3

Same Swift pack, same 200K prompt, thinking off, 3-round median:

| Slots | 0.7.3 wall | 0.8.0 wall | Delta | 0.7.3 TTFT | 0.8.0 TTFT | Delta |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 67.2 s | 64.16 s | **-4.5%** | 16,510 ms | 15,080 ms | **-8.7%** |
| 5 | 84.3 s | 79.73 s | **-5.4%** | 16,465 ms | 15,162 ms | -7.9% |
| 6 | 101.7 s | 95.99 s | **-5.6%** | 16,559 ms | 14,954 ms | **-9.7%** |

A modest, consistent improvement with zero regressions. Earlier engine surveys (Basalt / llama.cpp / Strata / Magnitude / FreeToken) are in [`docs/reports/engine-benchmarks.md`](docs/reports/engine-benchmarks.md).

---

## 4. Full concurrency matrix — Basalt 0.8.0, 200K prompt

All 1–8 slots × 3 rounds succeeded, zero errors:

| Slots | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wall (s) | 15.07 | 29.65 | 44.93 | 64.16 | 79.73 | 95.99 | 111.15 | 127.10 |
| TTFT (ms) | 14,939 | 14,722 | 14,827 | 15,080 | 15,162 | 14,954 | 14,962 | 15,134 |
| Prefill tok/s | 13,596 | 13,825 | 13,684 | 12,778 | 12,853 | 12,811 | 12,908 | 12,900 |

---

## 5. Single-stream peak (factory defaults)

Launched with `basalt serve MODEL.basalt` — **no tuning config**: spec 8, 8K context, 1 slot, vision off. Input ~37 tokens, output cap 1024, 8 runs each:

| Mode | Median decode | Peak decode | TTFT |
|---|---:|---:|---:|
| Thinking off | **283.6 tok/s** | **361.5 tok/s** | 56.5 ms |
| Default thinking | 274.0 tok/s (visible output) | 331.2 tok/s | 57.2 ms |

Speed is bimodal and tracks draft acceptance: code/algorithm prompts accept 58–64% of drafts → 330–361 tok/s; prose/essay prompts accept 31–42% → 188–250 tok/s. Under default thinking, half of the 1024 tokens are reasoning tokens.

---

## 6. Production configuration

```json
{
  "model": "Swift-Qwen4-35B-A3B-NVFP4.basalt",
  "alias": "Qwen4-35B-A3B",
  "gpu": "0",
  "kv": "int8",
  "max-context": 1048576,
  "ple-io": "ram",
  "drafter": "dflash2",
  "spec": 6,
  "max-running": 4,
  "vision": "dynamic",
  "reasoning-effort": "xhigh"
}
```

- **Reasoning effort:** Basalt's `/v1/models` exposes `max/xhigh/high/medium/low/none`, with four real internal tiers. The config sets `xhigh` as the **default**; an explicit client value still overrides it.
- **KV pool:** elastic, no reserved floor. Startup `0.1/18.3 GiB` is the *ceiling*, not a reservation — 18.3 GiB / 1,622,016 tokens is the maximum the card can back for all 4 slots. In daily use the pool starts at 0.25 GiB and grows on demand; idle conversations park in host RAM and return VRAM to the expert cache.
- **Dual-node gateway:** two identical nodes behind one weighted-least-active gateway with persistent session affinity (2 h TTL), keeping each conversation on its warm KV cache. Session migration was reduced from 93% occurring at normal request intervals to near zero.

---

## 7. Reproduce

```bash
# 0.8.0 full 1-8 slot matrix (200K, thinking off)
python docs/scripts/basalt080_ctx1m_200k_slots.py

# Factory-default single-stream peak
basalt serve <MODEL_DIR>/Swift-Qwen4-35B-A3B-NVFP4.basalt
python docs/scripts/basalt080_default_single_stream.py

# Official vs Swift at 300K xhigh
python docs/scripts/basalt_xhigh_compare.py
```

---

## 8. Repository layout

Root contains only this README, the Chinese README, and one `docs/` directory:

```
docs/
  charts/         15 SVG charts (light + dark variants)
  data/           12 raw benchmark JSON result files
  scripts/        7 sanitized benchmark scripts
  reports/        detailed reports, selection logs and FAQ
```

| Report | Content |
|---|---|
| [production-stack-2026-12-14.md](docs/reports/production-stack-2026-12-14.md) | Full decision chain from official NVFP4 to Swift NVFP4, gateway optimization |
| [engine-benchmarks.md](docs/reports/engine-benchmarks.md) | Basalt / Strata / Magnitude / llama.cpp / FreeToken on this GPU |
| [quantization.md](docs/reports/quantization.md) | NVFP4, MXFP8, GGUF, KLD fidelity data |
| [basalt-matrix.md](docs/reports/basalt-matrix.md) | Concurrency × DFlash2 spec matrix |
| [faq.md](docs/reports/faq.md) | Practical questions and answers |

---

## Keywords

`Qwen4-35B-A3B` `Swift-Qwen4-35B-A3B` `NVFP4` `Basalt 0.8.0` `RTX 5090 Laptop` `24GB VRAM` `Blackwell` `DFlash2` `speculative decoding` `local LLM benchmark` `GGUF` `MXFP8` `KV cache` `explicit KV pool` `MoE` `35B A3B` `OpenAI-compatible API` `Windows 11` `single GPU inference` `reasoning-effort` `xhigh`

## License

Benchmark data and charts are published for community reference. Model weights belong to their respective authors (`Qwen`, `ukisai`, `jesdga`).

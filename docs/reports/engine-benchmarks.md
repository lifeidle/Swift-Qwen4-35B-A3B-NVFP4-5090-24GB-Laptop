# 2026-12-09 四引擎同机横评 / Four-engine benchmark on the same laptop

同一台机器，同一个 `benchmarks/run_bench.py`，同一套提示词与 reasoning 档位。  
Same laptop, same benchmark script, same prompts and reasoning levels.

所有引擎均使用 32K context。数字为单次运行，短输出场景受启动和草稿窗口影响较大。  
All engines used 32K context. Single runs; short-output scenarios are sensitive to startup and draft-window ramp-up.

## 1. 最终结论 / Final result

| 目标 / Goal | 推荐 / Winner | 原因 / Why |
|---|---|---|
| **不换模型 / Keep existing UD-IQ4_XS** | **Strata 0.2.29 + q4-lite 0.1.77** | 代码 265 tok/s；30K prefill 5,926 tok/s；无需转换或换量化 |
| **最高速度 / Maximum speed** | **Basalt 0.7.2 + NVFP4** | 代码 344 tok/s；16K prefill 15,736 tok/s；4 并发 326 tok/s |
| **稳定通用 / Simple and stable** | **llama.cpp b12973 + UD-IQ4_XS** | 157 tok/s；OpenAI API 与 Jinja reasoning 控制成熟 |
| **不推荐本机 / Not recommended here** | Magnitude 0.3.23 + NVFP4 | 代码最高 137 tok/s；官方估算约 192 tok/s 未复现 |

**一句话**：换权重包选 Basalt；保留现有 UD-IQ4_XS 选 Strata；要最省事选 llama.cpp。  
**One line**: switch packs → Basalt; keep UD-IQ4_XS → Strata; want simplicity → llama.cpp.

## 2. 测试组合 / Tested combinations

| 引擎 | 权重 | 量化 | 草稿器 | 端口 |
|---|---|---|---|---|
| llama.cpp b12973 | Unsloth GGUF | UD-IQ4_XS | embedded MTP depth 1 | `8082/v1` |
| Strata 0.2.29 | same Unsloth GGUF directory | UD-IQ4_XS | MTP sidecar | `8080/v1` |
| Basalt 0.7.2 | `Qwen4-35B-A3B-NVFP4.basalt` | calibrated NVFP4 + int8 dense | DFlash2 | `8080/v1` |
| Magnitude 0.3.23 | Magnitude NVFP4 GGUF | NVFP4 experts + Q8_0 core | DFlash2 | `10100/inference/v1` |

> 注意：Basalt / Magnitude 使用不同量化包，因此速度差异是“引擎 + 权重方案”的组合结果，不是纯引擎 A/B。  
> Note: Basalt / Magnitude use different quant packs; differences are engine + weight recipe, not pure engine A/B.

## 3. 解码速度 / Decode throughput

| 场景 | llama.cpp | Strata | Basalt | Magnitude |
|---|---:|---:|---:|---:|
| 短问冷启动 | 89.8 | 173.7 | **261.4** | 68.6 |
| 短问热启动 | 84.2 | **214.4** | 181.6 | 66.9 |
| Reasoning off | 133.4 | 258.7 | **344.0** | 105.9 |
| Reasoning low | 148.6 | 262.2 | **304.2** | 130.5 |
| Reasoning high | 157.3 | 265.0 | **335.5** | 137.0 |

短问热启动输出只有 23–31 tokens，统计噪声很大；代码任务更适合比较引擎。  
Short warm chat emits only 23–31 tokens; code tasks are a better comparison.

## 4. Prefill / 提示词处理

| Prompt tokens | llama.cpp | Strata | Basalt | Magnitude |
|---:|---:|---:|---:|---:|
| 2K | 3,391 | 4,960 | **8,549** | 1,331 |
| 8K | 4,033 | 5,699 | **15,706** | 3,566 |
| 16K | 4,009 | 5,819 | **15,736** | 2,795 |
| 30K | 3,766 | 5,926 | **15,661** | 1,782 |

Basalt 的 NVFP4 prompt path 优势非常大；Magnitude 官网 14,696 tok/s 的 5090 成绩未在本机复现。  
Basalt's NVFP4 prompt path is far ahead; Magnitude's published 14,696 tok/s 5090 result was not reproduced locally.

## 5. 并发 / Concurrency

| 并发 | llama.cpp | Strata | Basalt | Magnitude |
|---:|---:|---:|---:|---:|
| 1 | 122.7 | 149.2 | **163.2** | 57.7 |
| 2 | 146.5 | 174.8 | **244.3** | 76.5 |
| 4 | 156.3 | 190.8 | **325.7** | 90.8 |

Basalt 的连续批处理与 DFlash2 在高并发下优势最大。  
Basalt's continuous batching and DFlash2 scale best.

## 6. 显存与包大小 / VRAM and pack size

| 组合 | 磁盘 | 峰值显存 | 备注 |
|---|---:|---:|---|
| llama.cpp UD-IQ4_XS | 32.0 GB | 20,960 MiB | 20.5 GB 权重；PLE 在 RAM |
| Strata UD-IQ4_XS | 32.0 GB | 22,024 MiB | 原始 GGUF 目录；无转换 |
| Basalt NVFP4 | 34.4 GB | 22,214 MiB | 19.1 GB GPU + 10.7 GB PLE in RAM |
| Magnitude NVFP4 | 44.8 GB | 22,290 MiB | 22.1 GB shard 1 + 21.8 GB shard 2 |

## 7. 质量证据 / Quality evidence

不同来源使用的测试集不同，**下面的百分比不能直接横向比较**。  
Different sources use different suites; **the percentages below are not directly comparable**.

| 权重 | 质量数据 | 说明 |
|---|---|---|
| UD-IQ4_XS | Unsloth 300 题：95.2%；BF16 95.3%；KLD 0.0532；Top-1 91.83% | 24GB GGUF 的稳健默认 |
| Basalt NVFP4 | 417 段对话：KLD 0.0711；Top-1 93.67%；代码 97.62%；推理 97.79%；聊天 91.36% | 代码/推理强，聊天/多语言弱一些 |
| Basalt MXFP8 | KLD 0.0390 ± 0.0020；Top-1 95.37% | 更接近 BF16，但 61.9 GB，24GB 机器不实用 |
| Magnitude NVFP4 | GSM8K 98.5% vs BF16 99.0%；AIME 2025 88.33% = BF16 | RadixArk 上游任务分数；未给同口径 KLD |

实际回答检查：四个引擎在 2K–30K 长上下文瓶颈题上都给出正确答案；代码题均生成了可用的 `judge_prime(n)`。  
Answer check: all four engines answered the 2K–30K bottleneck questions correctly and produced usable `judge_prime(n)` code.

## 8. 原始数据 / Raw data

- [`benchmarks/results.json`](../data/results.json) — llama.cpp baseline
- [`benchmarks/results-strata-iq4xs.json`](../data/results-strata-iq4xs.json) — Strata 0.2.29
- [`benchmarks/results-basalt-nvfp4.json`](../data/results-basalt-nvfp4.json) — Basalt 0.7.2 NVFP4
- [`benchmarks/results-magnitude-nvfp4.json`](../data/results-magnitude-nvfp4.json) — Magnitude 0.3.23 NVFP4

## 9. 后续全矩阵 / Follow-up matrix

2026-12-10 对 Basalt NVFP4 做了完整 **8 并发 × 9 spec = 72 组**矩阵，每组 5 轮：

- 8 并发 / DFlash2 spec 6：**829.5 tok/s** 聚合，5 轮范围 719.3–844.3
- 单请求 / DFlash2 spec 8：**374.4 tok/s** 聚合；引擎内 decode 中位数 **438.6 tok/s**
- MTP 对照：单请求 315.8、8 并发 527.0 tok/s，均低于 DFlash2
- 长上下文：32K / 64K / 128K / 256K / 512K 全部通过；1,048,446 token 请求 TTFT 117.6 s、prefill 8,912 tok/s、decode 113.9 tok/s

完整数据、矩阵表、稳定性指标和图表见 [`basalt-matrix.md`](basalt-matrix.md)。

## 10. 复现命令 / Reproduce

Benchmark script supports `BENCH_URL`, `BENCH_HEALTH_URL`, `BENCH_MODEL`, `BENCH_ENGINE`, and `BENCH_OUT`:

```bash
BENCH_URL=http://127.0.0.1:8080 \
BENCH_MODEL=Qwen4-35B-A3B \
BENCH_ENGINE="Basalt 0.7.2 NVFP4" \
BENCH_OUT=benchmarks/results-basalt-nvfp4.json \
python benchmarks/run_bench.py
```

For Magnitude, health and API live at different paths:

```bash
BENCH_URL=http://127.0.0.1:10100/inference \
BENCH_HEALTH_URL=http://127.0.0.1:10100/health \
BENCH_MODEL=local:qwen4-35b-a3b-nvfp4:fd999b59d985 \
BENCH_ENGINE="Magnitude 0.3.23 NVFP4" \
BENCH_OUT=benchmarks/results-magnitude-nvfp4.json \
python benchmarks/run_bench.py
```

Regenerate all light/dark charts with:

```bash
python tools/generate_charts.py
```

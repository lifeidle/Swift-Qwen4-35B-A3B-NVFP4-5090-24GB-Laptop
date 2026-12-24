# Basalt NVFP4 速度与配置矩阵 / Speed and configuration matrix

本报告只针对同一台机器上的 Basalt 0.7.2 + NVFP4 包。全部 72 组均成功完成，每组在 1 次预热后测 5 轮，表中为主指标中位数。

This report covers Basalt 0.7.2 + the NVFP4 pack on one machine. All 72 combinations completed; each had one warm-up round followed by five measured rounds. Values are medians.

## 1. 测试方法 / Method

- Model: `<MODEL_DIR>\basalt\Qwen4-35B-A3B-NVFP4.basalt`
- Config: `kv=int8`, `ple-io=ram`, `max-context=1048576`, `vision=off`
- Drafter: DFlash2, `spec=0..8` (`0/1` = drafting off)
- Concurrency: `1..8`, each with matching `max-running`
- Workload: `写一个 Python 函数 judge_prime(n) 判断质数，并给出时间复杂度。直接给代码。`
- Output cap: `512` tokens
- Rounds: `5` measured rounds per combination
- Aggregate throughput = sum(completion tokens) / full round wall time
- Engine per-request decode comes from Basalt `timings.predicted_per_second`, so it excludes prompt/HTTP overhead and can be higher than wall-based aggregate.

Raw data: [`basalt-matrix.json`](../data/basalt-matrix.json), [`basalt-matrix.csv`](../scripts/basalt-matrix.csv), [`basalt-matrix-rounds.csv`](../scripts/basalt-matrix-rounds.csv).

## 2. 最终推荐 / Recommendation

| Goal | Best config | Result |
|---|---|---|
| Single request, API wall throughput | concurrency 1, spec 8 | **374.4 tok/s** aggregate; 438.6 tok/s engine decode |
| Balanced low concurrency | concurrency 2–4, spec 6 | 486.7–645.8 tok/s aggregate |
| Most stable mid concurrency | concurrency 6, spec 7 | 733.5 tok/s, CV only 1.37% |
| Maximum aggregate throughput | concurrency 8, spec 6 | **829.5 tok/s** aggregate |
| Do not use | spec 0/1 | Drafting off; 150–346 tok/s aggregate |

**Practical conclusion**: use `spec=8` for one user, `spec=6` for high concurrency, and `spec=7` if you want the most stable six-stream result. DFlash2 accepted about 75–78% of drafted tokens in the useful configs.

## 3. Full matrix — aggregate decode tok/s, median of 5 rounds

| 并发 \ spec | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 167.2 | 157.3 | 310.6 | 329.0 | 340.6 | 338.7 | 342.5 | 349.5 | **374.4** |
| 2 | 200.3 | 219.2 | 392.5 | 390.0 | 403.3 | 444.5 | **486.7** | 428.7 | 456.2 |
| 3 | 228.3 | 218.6 | 455.1 | 501.3 | 511.7 | 557.3 | **561.1** | 550.5 | 557.9 |
| 4 | 292.3 | 262.8 | 503.4 | 539.8 | 570.9 | 595.2 | **645.8** | 609.4 | 639.7 |
| 5 | 287.9 | 289.9 | 560.1 | 557.6 | 606.8 | 639.3 | 633.0 | 639.0 | **650.8** |
| 6 | 323.6 | 290.3 | 565.1 | 570.7 | 613.7 | 702.3 | 708.7 | **733.5** | 703.9 |
| 7 | 314.2 | 295.9 | 605.4 | 600.9 | 687.8 | 713.5 | 753.5 | 750.6 | **760.4** |
| 8 | 334.1 | 346.2 | 619.2 | 672.6 | 719.8 | 765.0 | **829.5** | 754.5 | 777.4 |

Bold = best spec for that concurrency.

## 4. Best config at each concurrency

| Concurrency | Best spec | Aggregate median | Engine decode median | Aggregate mean | Aggregate min–max | CV | Draft accept | VRAM MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 374.4 | 438.6 | 356.1 | 306.6–392.4 | 9.98% | 0.761 | 20948 |
| 2 | 6 | 486.7 | 311.2 | 493.1 | 436.4–532.8 | 8.19% | 0.762 | 21188 |
| 3 | 6 | 561.1 | 258.2 | 552.5 | 518.3–587.3 | 4.95% | 0.768 | 21394 |
| 4 | 6 | 645.8 | 207.8 | 633.4 | 571.3–697.7 | 8.80% | 0.757 | 21602 |
| 5 | 8 | 650.8 | 191.7 | 659.2 | 611.1–734.7 | 7.09% | 0.761 | 21782 |
| 6 | 7 | 733.5 | 180.9 | 727.7 | 715.0–736.4 | 1.37% | 0.781 | 21966 |
| 7 | 8 | 760.4 | 157.8 | 751.4 | 712.7–789.1 | 4.57% | 0.756 | 22146 |
| 8 | 6 | 829.5 | 153.4 | 798.0 | 719.3–844.3 | 6.96% | 0.763 | 22332 |

## 5. MTP reference / MTP 对照

MTP was only run at the two most useful deployment shapes. It is slower than DFlash2 on both.

| Concurrency | DFlash2 aggregate | MTP aggregate | MTP delta | MTP draft accept |
|---:|---:|---:|---:|---:|
| 1 | 374.4 | 315.8 | -15.7% | 0.719 |
| 8 | 829.5 | 527.0 | -36.5% | 0.739 |

Full data: [`basalt-mtp-reference.json`](../data/basalt-mtp-reference.json).

## 6. Long context / 长上下文

Tested with the best single-request shape: concurrency 1, DFlash2 spec 8, `max-context=1048576`, int8 KV, PLE in RAM.

| Actual prompt tokens | Prefill tok/s | TTFT s | Decode tok/s | Wall s | VRAM MiB |
|---:|---:|---:|---:|---:|---:|
| 32,808 | 15,442 | 2.1 | 466.9 | 3.1 | 21284 |
| 65,561 | 14,902 | 4.4 | 413.7 | 4.6 | 21664 |
| 131,121 | 14,383 | 9.1 | 277.7 | 9.5 | 22424 |
| 262,193 | 13,322 | 19.7 | 255.0 | 19.9 | 23350 |
| 524,325 | 11,436 | 45.8 | 284.0 | 46.4 | 23328 |
| 1,048,446 | 8,912 | 117.6 | 113.9 | 120.2 | 23332 |

The exact 1,048,576-token target overshot by 31 tokens and was rejected with HTTP 400 once the 64-token output allowance was added. A retry targeting 1,048,400 produced 1,048,446 actual prompt tokens and passed: **117.6 s TTFT, 8,912 tok/s prefill, 113.9 tok/s decode**.

## 7. Charts / 图表

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../charts/dark/basalt-matrix-heatmap.svg">
  <img src="../charts/basalt-matrix-heatmap.svg" alt="Concurrency and spec matrix heatmap">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../charts/dark/basalt-best-per-concurrency.svg">
  <img src="../charts/basalt-best-per-concurrency.svg" alt="Best spec per concurrency">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../charts/dark/basalt-spec-sweep.svg">
  <img src="../charts/basalt-spec-sweep.svg" alt="Spec sweep at concurrency 1 and 8">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../charts/dark/basalt-mtp-reference.svg">
  <img src="../charts/basalt-mtp-reference.svg" alt="DFlash2 versus MTP">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../charts/dark/basalt-long-context.svg">
  <img src="../charts/basalt-long-context.svg" alt="Long context prefill and decode">
</picture>

## 8. Reproduce / 复现

```bash
python benchmarks/basalt_matrix.py --mode matrix --rounds 5 --max-tokens 512
python benchmarks/basalt_matrix.py --mode mtp --rounds 5 --max-tokens 512
python benchmarks/basalt_matrix.py --mode long --concurrency 1 --spec 8 --drafter dflash2 \
  --long-targets 32768,65536,131072,262144,524288,1048400
python tools/generate_charts.py
```

The script records every round, not just the median, so outliers and stability can be checked.

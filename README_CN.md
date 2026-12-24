# Swift-Qwen4-35B-A3B NVFP4 在 RTX 5090 Laptop 24GB 上的实测与选型

English · [简体中文](README_CN.md)

在单张 **RTX 5090 Laptop 24GB** 上，用 **Basalt 0.8.0** 运行 **Swift-Qwen4-35B-A3B-NVFP4** 的完整实测、对比与最终选择。以下所有数字都是本机实测，不是模型卡上的引用值。

> **最终选择：** Basalt **0.8.0** + `Swift-Qwen4-35B-A3B-NVFP4.basalt`（34.4 GB）+ DFlash2 + int8 KV + 1M 上下文 + 4 槽 + 默认 `xhigh` 思考。

---

## 图表总览

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/swift-xhigh-impact.svg">
  <img src="docs/charts/swift-xhigh-impact.svg" alt="Swift 与官方 NVFP4 在 300K xhigh 下的对比">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/v080-slots-1to8.svg">
  <img src="docs/charts/v080-slots-1to8.svg" alt="Basalt 0.8.0 从 1 到 8 并发的墙钟时间">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/v080-vs-v073.svg">
  <img src="docs/charts/v080-vs-v073.svg" alt="同一 Swift 模型下 Basalt 0.8.0 与 0.7.3 对比">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/single-stream-peak.svg">
  <img src="docs/charts/single-stream-peak.svg" alt="默认配置下单流峰值输出速度">
</picture>

---

## 一句话结论

| 问题 | 答案 |
|---|---|
| 这张卡上最佳引擎 | **Basalt 0.8.0**（Windows x64 原生，Blackwell NVFP4） |
| 最佳模型包 | **Swift-Qwen4-35B-A3B-NVFP4.basalt** |
| 为什么选 Swift 而不是官方 NVFP4 | 量化配方相同、底座后训练更省思考：300K xhigh 下**输出 token −41%、墙钟 −12%** |
| 为什么升 0.8.0 | 同模型同配置：**墙钟快 4.5–5.6%、首字延迟低 8–10%**、prefill 高 5–6% |
| 单流峰值输出速度 | 出厂默认配置下 **361 tok/s 峰值**、**284 tok/s 中位**、**57 ms 首字延迟** |
| 并发甜点 | **4 槽 × 200–300K**；1–8 槽全部验证稳定 |
| KV 池 | 弹性池、无固定预留；闲置 0.25 GiB，单个 200K 请求约涨 3.2 GiB，专家缓存 10240→约 9500 槽（命中率 90–96%） |

---

## 1. 为什么选 Swift NVFP4 而不是官方 NVFP4

两个 `.basalt` 包的**量化配方完全一致**（NVFP4，Top-1 93.7%，PPL ≈ 1.046），差异在**后训练底座**：Swift 是 reasoning-efficient 衍生版，用更少的思考 token 达到相当的答案质量。

**300K 上下文 · 4 槽 · xhigh · 3 轮中位（Basalt 0.7.3）：**

| 指标 | 官方 NVFP4 | Swift NVFP4 | 变化 |
|---|---:|---:|---:|
| 输出 token | 1295 | 763 | **−41.1%** |
| 单轮墙钟 | 131.0 s | 115.4 s | **−11.9%** |
| 首字延迟 | 31,435 ms | 27,890 ms | −11.3% |
| 解码 tok/s | 60.15 | 61.30 | +1.9% |
| 草稿接受率 | 0.724 | 0.729 | 基本持平 |

单 token 解码速度没有变，收益完全来自**少生成 token**。

**200K 上下文 · 关闭思考 · 3 轮中位**（prefill 主导）：

| 槽位 | 官方墙钟 | Swift 墙钟 | 官方 prompt tok/s | Swift prompt tok/s |
|---:|---:|---:|---:|---:|
| 4 | 66.8 s | 67.2 s | 12,262 | 12,196 |
| 5 | 82.7 s | 84.3 s | 12,394 | 12,158 |
| 6 | 98.8 s | 101.7 s | 12,439 | 12,094 |

关闭思考、prefill 主导时两者基本同速（Swift 慢 1–3%，在抖动范围内）。**Swift 的优势只在重推理任务上兑现**——这与我们生产的真实负载正好吻合。

---

## 2. 质量对比

| 量化包 | 相对各自 BF16 底座的保真度 | 说明 |
|---|---|---|
| 官方 Basalt NVFP4 | KLD 0.0711、Top-1 93.67%（417 段对话）；代码 97.62%、推理 97.79%、聊天 91.36% | 有 150K–900K 长上下文 needle 证据 |
| **Swift NVFP4** | KLD 0.06564 ± 0.00346、Top-1 ≈ 93.7%、PPL ≈ 1.046 | KLD 仅在 ≤5120 tokens 测得 |
| Basalt MXFP8 | KLD 0.0390 ± 0.0020、Top-1 95.37% | 61.9 GB，24GB 卡不实用 |
| UD-IQ4_XS（GGUF） | KLD 0.0532、Top-1 91.83%、300 题 95.2% vs BF16 95.3% | 常驻 20.5 GB |
| Magnitude NVFP4 | GSM8K 98.5% vs BF16 99.0%；AIME 2025 88.33% = BF16 | 上游任务分数，无同口径 KLD |

**重要口径说明：** 两个 NVFP4 包的 KLD **参考对象不同**（官方参考原始 Qwen4 BF16，Swift 参考 Swift BF16），因此 0.06564 **不能**解读为"Swift 更接近原始 Qwen4"，只能说明两者的量化损耗在同一量级。真正的差异在底座模型的思考行为。Swift 公开基准里 MMLU-Pro 略低于底座，其余多数项提升。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dark/quant-fidelity.svg">
  <img src="docs/charts/quant-fidelity.svg" alt="量化保真度总览">
</picture>

---

## 3. 引擎升级：Basalt 0.8.0 vs 0.7.3

同一 Swift 模型、同 200K 上下文、关闭思考、3 轮中位：

| 槽位 | 0.7.3 墙钟 | 0.8.0 墙钟 | 变化 | 0.7.3 首字 | 0.8.0 首字 | 变化 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 67.2 s | 64.16 s | **−4.5%** | 16,510 ms | 15,080 ms | **−8.7%** |
| 5 | 84.3 s | 79.73 s | **−5.4%** | 16,465 ms | 15,162 ms | −7.9% |
| 6 | 101.7 s | 95.99 s | **−5.6%** | 16,559 ms | 14,954 ms | **−9.7%** |

稳定、一致的小幅提升，无退化。早期引擎横评（Basalt / llama.cpp / Strata / Magnitude / FreeToken）见 [`docs/reports/engine-benchmarks.md`](docs/reports/engine-benchmarks.md)。

---

## 4. 完整并发矩阵 — Basalt 0.8.0、200K 上下文

1–8 槽 × 3 轮全部成功、零错误：

| 槽位 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 墙钟（s） | 15.07 | 29.65 | 44.93 | 64.16 | 79.73 | 95.99 | 111.15 | 127.10 |
| 首字延迟（ms） | 14,939 | 14,722 | 14,827 | 15,080 | 15,162 | 14,954 | 14,962 | 15,134 |
| Prefill tok/s | 13,596 | 13,825 | 13,684 | 12,778 | 12,853 | 12,811 | 12,908 | 12,900 |

---

## 5. 单流峰值（出厂默认配置）

直接 `basalt serve MODEL.basalt` 启动，**不套任何调优参数**：spec 8、8K 上下文、1 槽、视觉关闭。输入约 37 token，输出上限 1024，各跑 8 轮：

| 模式 | 解码中位 | 解码峰值 | 首字延迟 |
|---|---:|---:|---:|
| 关闭思考 | **283.6 tok/s** | **361.5 tok/s** | 56.5 ms |
| 默认思考 | 274.0 tok/s（可见输出） | 331.2 tok/s | 57.2 ms |

速度呈双峰，且与草稿接受率强相关：代码/算法类 prompt 草稿接受 58–64% → 330–361 tok/s；散文/论述类接受 31–42% → 188–250 tok/s。默认思考下 1024 token 中约一半是推理 token。

---

## 6. 生产配置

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

- **思考档位：** `/v1/models` 暴露 `max/xhigh/high/medium/low/none`，内部实际 4 档。配置里把 `xhigh` 设为**默认值**，客户端显式指定仍会覆盖。
- **KV 池：** 弹性池、无固定预留。启动日志 `0.1/18.3GiB` 中的 18.3 GiB 是**上限**而非预留（1,622,016 token 是 4 槽合计能装下的天花板）。日常从 0.25 GiB 按需增长；闲置会话停到主机内存，把显存还给专家缓存。
- **双机网关：** 两台相同节点挂在一个加权最小活跃调度网关后，会话亲和持久化（2 小时 TTL），让对话始终落在热 KV 缓存的节点上。

---

## 7. 复现

```bash
# 0.8.0 完整 1-8 槽矩阵（200K、关闭思考）
python docs/scripts/basalt080_ctx1m_200k_slots.py

# 出厂默认单流峰值
basalt serve <MODEL_DIR>/Swift-Qwen4-35B-A3B-NVFP4.basalt
python docs/scripts/basalt080_default_single_stream.py

# 官方 vs Swift，300K xhigh
python docs/scripts/basalt_xhigh_compare.py
```

---

## 8. 仓库结构

根目录仅保留本 README、英文 README 和一个 `docs/` 目录：

```
docs/
  charts/         15 张 SVG 图表（浅色 + 深色双版）
  data/           12 份原始基准 JSON 数据
  scripts/        7 份脱敏后的压测脚本
  reports/        详细报告、选型记录与 FAQ
```

| 报告 | 内容 |
|---|---|
| [production-stack-2026-12-14.md](docs/reports/production-stack-2026-12-14.md) | 从官方 NVFP4 切到 Swift NVFP4 的完整判断链与网关优化 |
| [engine-benchmarks.md](docs/reports/engine-benchmarks.md) | 本机引擎横评：Basalt / Strata / Magnitude / llama.cpp / FreeToken |
| [quantization.md](docs/reports/quantization.md) | NVFP4、MXFP8、GGUF 与 KLD 保真度数据 |
| [basalt-matrix.md](docs/reports/basalt-matrix.md) | 并发 × DFlash2 spec 全矩阵 |
| [faq.md](docs/reports/faq.md) | 常见问题与使用建议 |

---

## 关键词

`Qwen4-35B-A3B` `Swift-Qwen4-35B-A3B` `NVFP4` `Basalt 0.8.0` `RTX 5090 Laptop` `24GB 显存` `Blackwell` `DFlash2` `投机解码` `本地大模型测速` `GGUF` `MXFP8` `KV 缓存` `MoE` `35B A3B` `OpenAI 兼容 API` `Windows 11` `单卡推理` `xhigh`

## 许可

基准数据与图表供社区参考。模型权重归各自作者所有（`Qwen`、`ukisai`、`jesdga`）。

# 2026-12-14 生产栈选型：Swift NVFP4 + Basalt 0.7.3 双机网关
# Production stack decision 2026-12-14: Swift NVFP4 + Basalt 0.7.3 dual-node gateway

> 本文记录从「官方 NVFP4」切换到「Swift NVFP4」的完整判断链、两组本机实测，以及双机网关的调度优化。
> This page documents the full decision chain from the official NVFP4 pack to Swift NVFP4, two rounds of on-machine benchmarks, and the dual-node gateway scheduling fix.

## 0. 最终选择 / Final choice

| 项目 / Item | 选择 / Choice |
|---|---|
| 模型 / Model | **Swift-Qwen4-35B-A3B-NVFP4.basalt**（34.4 GB，SHA256 `e8b3afdd…e307052`） |
| 推理引擎 / Engine | **Basalt 0.7.3 windows-x64**（官方 x64 包，SHA256 `7da2e73c…11fbb`） |
| 服务参数 / Serve flags | `--request-lines --health-loading 503` |
| 模型配置 / Model config | `kv int8` · `max-context 1048576` · `ple-io ram` · `drafter dflash2` · `spec 6` · `max-running 4` · `vision dynamic` · **`reasoning-effort xhigh`** |
| 拓扑 / Topology | 两台同配机器，前面一台加权最小活跃网关，会话亲和 + 落盘持久化 |
| 节点标识 / Node identity | 两节点均对外显示 `Qwen4-35B-A3B` |

**一句话**：换的是权重底座（Swift 的后训练让思考更省），不是量化配方或引擎；在重思考任务上实测快约 12%，在思考关闭的超长 prompt 场景与原版持平。
**One line**: the change is the weight base (Swift's post-training makes reasoning cheaper), not the quant recipe or engine; ~12% faster on reasoning-heavy work, on par with the original when thinking is off.

## 1. 为什么重新选型 / Why revisit the choice

2026-12-09 的横评结论是 Basalt 0.7.2 + 官方 NVFP4 最快（见 [`engine-benchmarks.md`](engine-benchmarks.md)）。本次重新评估的触发点：

- GitHub / Hugging Face 上出现了新的推理引擎与量化包（QEngine 2.3.0、Swift 系列）。
- 生产流量出现排队，怀疑是双机调度导致 KV 缓存反复失效。
- 目标是「同样速度更高质量」或「同样质量更快」，且必须适配本机 RTX 5090 Laptop 24 GB + 63 GB RAM。

排查结果：QEngine 2.3.0 提速约 11%，但需要 QEngine 格式 checkpoint，与现有 `.basalt` 不兼容；Strata / llama.cpp / Magnitude 本机无适用更新。真正值得评估的是 Swift NVFP4。

## 2. 口径修正：不能拿 base 对比 Swift / Fixing the comparison

最初的对比用了「原始 Qwen4 base 的 benchmark」对「Swift benchmark」，这是错的——它比较的是两个模型的能力，不是两个**量化包**的差异。修正后的对比对象：

| 对比项 | 当前包 | Swift 包 |
|---|---|---|
| 文件 | `Qwen4-35B-A3B-NVFP4.basalt` | `Swift-Qwen4-35B-A3B-NVFP4.basalt` |
| SHA256 | `09bc931b…` | `e8b3afdd…` |
| 量化配方 | NVFP4 experts / dense int8 / PLE IQ4_NL / head int8 / hyper FP8 | 完全相同 |
| 投机解码 | MTP + DFlash2 | 完全相同 |
| 视觉 / 硬件 | vision tower / Blackwell sm_120 | 完全相同 |
| 底座 BF16 | 原始 `Qwen/Qwen4-35B-A3B` | `ukisai/Swift-Qwen4-35B-A3B`（reasoning-efficient 后训练衍生） |
| KLD mean | 0.0711 | 0.06564 ± 0.00346 |
| Top-1 | 93.67% | 93.71% |
| PPL ratio | 1.047 | 1.0457 |
| 质量测试上下文 | 417 段对话；另有 ≤5120 表 + 150K/250K/500K/900K needle 全深度通过 | ≤5120 tokens，`--spec 0` |

**关键口径**：两个包的 KLD 参考对象不同——当前包参考原始 Qwen4 BF16，Swift 包参考 Swift BF16。因此 0.06564 **不能**解读为「Swift 更接近原始 Qwen4」，只能说明「Swift 包相对自身底座的量化保真度同量级」。两者 top-1 都是 93.7%、PPL 都约 1.046，说明**量化损耗不是主要差异来源**，真正的差异在底座行为。

仓库地址：
- 官方包 `jesdga/Qwen4-35B-A3B-Basalt`
- Swift 包 `ukisai/Swift-Qwen4-35B-A3B-Basalt`
- Swift 底座 `ukisai/Swift-Qwen4-35B-A3B`

## 3. 实测 A：200K prompt，思考关闭 / Benchmark A: 200K, thinking off

Basalt 0.7.3、spec 6 / DFlash2 / kv int8 / ple-io ram / vision dynamic、`reasoning_effort=off`、每请求约 204,800 tokens、每档 3 轮。同脚本对比原版基线。

| 并发 | 墙钟/轮（原版 → Swift） | 首字延迟（原版 → Swift） | Prompt 吞吐 |
|---:|---:|---:|---:|
| 4 | 66.8 → 67.2 s（+0.6%） | 16,076 → 16,510 ms | 约 12.2K tok/s |
| 5 | 82.7 → 84.3 s（+1.9%） | 16,137 → 16,465 ms | 约 12.2K tok/s |
| 6 | 98.8 → 101.7 s（+2.9%） | 16,308 → 16,559 ms | 约 12.1K tok/s |

显存均为 23,304 MiB。**结论**：prefill 主导场景下两者基本同速，Swift 慢 1–3%（落在采样抖动内）。这组测试量不出 Swift 的优势，因为输出侧几乎没干活。

## 4. 实测 B：300K prompt，xhigh 思考 / Benchmark B: 300K, xhigh

同样的引擎与参数，仅把 `reasoning_effort` 固定为 `xhigh`，`max_tokens=16384`，4 并发，同一道需要推理的嵌套循环计数题，每模型 3 轮。输出全部自然停止（未触顶）。

| 指标 / Metric | 原版 NVFP4 | Swift NVFP4 | 变化 / Delta |
|---|---:|---:|---:|
| 单请求输出 token（中位） | 1,295 | 763 | **−41%** |
| 墙钟时间/轮（中位） | 131.0 s | 115.4 s | **−12%** |
| 首字延迟（中位） | 31.4 s | 27.9 s | −11% |
| 单 token 解码速度 | 60.2 tok/s | 61.3 tok/s | 持平 |
| DFlash2 接受率 | 0.724 | 0.729 | 持平 |
| 显存 | 23,260 MiB | 23,260 MiB | 持平 |

**结论**：Swift 的「少思考 token」在 xhigh 下真实兑现，直接转化为约 12% 的墙钟下降。解码速度和 draft 接受率不变，说明收益来自**少生成 token**，不是单 token 变快。首字延迟差异主要来自 prompt 缓存复用的随机性。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../charts/dark/swift-xhigh-ab.svg">
  <img src="../charts/swift-xhigh-ab.svg" alt="xhigh 下原版与 Swift 的输出 token、墙钟、首字延迟和解码速度对比">
</picture>

原始脚本与数据：[`benchmarks/basalt_xhigh_compare.py`](../scripts/basalt_xhigh_compare.py) · [`benchmarks/basalt-xhigh-300k-compare.json`](../data/basalt-xhigh-300k-compare.json) · [`benchmarks/basalt_swift_200k_slots.py`](../scripts/basalt_swift_200k_slots.py) · [`benchmarks/swift-200k-slots-summary.json`](../data/swift-200k-slots-summary.json)

## 5. 双机网关优化 / Dual-node gateway fix

诊断来自近 24 小时的 10,256 条网关请求日志：

- 539 个会话中 104 个跨节点（19.3%），但这 104 个承载了 **81% 的请求**，共发生 **890 次切换**。
- 其中只有 6% 是并发挤走、1.7% 是 TTL 过期，**93% 发生在正常请求间隔**（中位 34 秒）。
- 根因是旧的逃逸条件 `pinned.active <= min_other + 1`：pinned 节点只要比另一台多 1 个在途请求就强制迁移。每次迁移都会让对端重新读取 300K–600K token 的 KV 缓存，代价几十秒。KV 本身从来没有耗尽（`preempted=0`、`queued=0`）。

修改（`qwen4_lb_gateway.py` + `qwen4-lb-config.json`）：

1. 会话亲和改为：pinned 节点只要还有服务槽位（active < max-running）就无条件留住；仅在饱和且对端确实更空时才 spill，且**保留绑定**，空闲后自动回到热缓存节点。
2. 亲和表落盘持久化（原子写，健康检查循环刷盘），网关重启不再打散全部会话。
3. 亲和 TTL 1800 → 7200 秒，表容量 1024 → 2048，健康检查 5 → 3 秒。
4. 模型加载等待从 6 分钟延长到 14 分钟（大包加载留余量）。

验证：A=2/B=0 粘 A；A=4/B=1 spill 到 B 但绑定仍 A；A=4/B=4 粘 A。

## 6. 思考档位 / Reasoning effort tiers

Basalt 的 `/v1/models` 实测返回 `supported_efforts: [max, xhigh, high, medium, low, none]`。Qwen4 包走自带 encoder（不是兼容 Jinja 模板），内部只有 4 个真实档位，前端有别名映射：

| 客户端写法 | 实际档位 |
|---|---|
| `max` / `xhigh` / `high` | xhigh（最高档） |
| `medium` | high |
| `low` | low |
| `none` / `off` | 关闭思考 |

**默认值原本是 `high`**（Qwen4 encoder 的默认），本次在模型配置中加入 `reasoning-effort: xhigh`，让不指定档位的请求也走最高档。

注意语义：这是**默认值**而非强制锁——客户端若显式传 `low`/`none` 仍会覆盖。优先级为：`none` 开关 > 客户端 `reasoning_effort` > budget 推算 > 配置默认。档位实测脚本：[`benchmarks/basalt_effort_probe.py`](../scripts/basalt_effort_probe.py) · [`benchmarks/basalt-effort-probe.json`](../data/basalt-effort-probe.json)

## 7. 生效配置 / Effective configuration

```json
{
  "version": 2,
  "models": [{
    "model": "D:\\models\\Qwen4-35B-A3B\\basalt\\Swift-Qwen4-35B-A3B-NVFP4.basalt",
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
  }],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

两节点使用同一份配置与同一权重，对外模型名一致；网关在两节点间做加权最小活跃调度 + 会话亲和，健康检查间隔 3 秒，会话亲和 2 小时并持久化。

## 8. 取舍与边界 / Trade-offs and limits

- Swift 是 reasoning-efficient 后训练衍生模型，不是单纯的量化；其公开 benchmark 是「原始 Qwen4 vs Swift」的能力对比，不能直接套用到本打包好的 NVFP4 上。
- 质量测试上下文口径不同：Swift 的 KLD 只在 ≤5120 tokens 测得；原版有 150K–900K needle 通过证据。生产若跑超长上下文，建议自行做 needle 验证。
- 本次实测用的是单道题、每模型 3 轮；xhigh 输出受采样影响有波动，12% 的提速应视为量级结论，不是精确承诺。
- 上线时务必两节点同时切换。若只换一台，会话 spill 到另一台会中途改变模型行为。

## 9. 复现 / Reproduce

```bash
# 300K xhigh A/B（自动依次启停两模型，需 8080 空闲）
PYTHONUTF8=1 PYTHONPATH="<workspace>/basalt/serve-venv/Lib/site-packages" \
  python docs/benchmarks/basalt_xhigh_compare.py

# 200K 思考关闭的三槽测试
python docs/benchmarks/basalt_swift_200k_slots.py 4,5,6

# 思考档位探测
python docs/benchmarks/basalt_effort_probe.py
```

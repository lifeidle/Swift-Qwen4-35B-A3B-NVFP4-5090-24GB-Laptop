# Quantization notes: why `UD-IQ4_XS`

## What is actually inside the GGUF

Parsing the GGUF header of shard 1 locally gives:

```text
general.architecture              qwen4exp
general.name                      Qwen4-35B-A3B
general.size_label                256x23B
qwen4exp.block_count              41
qwen4exp.expert_count             256
qwen4exp.expert_used_count        8
qwen4exp.context_length           1048576
qwen4exp.nextn_predict_layers     1
qwen4exp.ple.ngram_size           3
qwen4exp.ple.head_vocab_sizes     ~10,000,000 x 40 heads
```

The public model card states:

- **35B parameters, 3B active** per token (MoE: 256 experts, 8 routed + 1 shared).
- A **~20B-parameter n-gram embedding table** (10M bigram/trigram rows at layer 2). Unsloth calls it the **engram**; Hugging Face calls it PLE / per-layer embedding.
- A **~2B multi-token prediction (MTP) head** that drafts several tokens per verification step.
- Native context of 1,048,576 tokens.

So the "35B" name understates the file size: the GGUF pair is ~30 GB. But the 20B engram is a lookup table: each token reads 16 rows, so it can live in host RAM or on SSD and be read on demand. That is the whole trick that lets a 24 GB GPU run this model.

## Unsloth Dynamic v3.1 quants

`UD-IQ4_XS` is a *Dynamic* quant:

- MoE experts are stored at IQ4_XS quality.
- The engram table inside the quant is **IQ4_NL, ~11.5 GB**.
- Dense/non-native projections are dequantized to BF16 by llama.cpp when needed (`--compat-bf16` in Strata's tooling, automatic in llama.cpp's Qwen4 path).
- The MTP head is packed into shard 1 (~0.59 GB, Q5_K for IQ4 quants).

## Size / quality trade-off

From Unsloth's published table (their 300-question eval; BF16 = 95.3%):

| Quant | Download | Weights with engram on disk | Accuracy |
|---|---:|---:|---:|
| UD-IQ1_S | 21.3 GB | 9.8 GB | 89.6% |
| UD-IQ2_XS | 24.5 GB | 13.0 GB | 93.8% |
| UD-IQ3_XXS | 28.7 GB | 17.2 GB | 94.8% |
| **UD-IQ4_XS** | **32.0 GB** | **20.5 GB** | **95.2%** |
| UD-Q4_K_XL | 36.2 GB | 24.7 GB | 95.0% |
| UD-Q5_K_S | 41.3 GB | 25.9 GB | 95.3% |
| UD-Q6_K | 50.9 GB | 29.2 GB | 95.3% |
| UD-Q8_K_XL | 62.3 GB | 40.5 GB | 94.8% |

`UD-IQ4_XS` sits at the sweet spot: essentially BF16 accuracy, fits a 24 GB device with ~3.4 GiB headroom, and is the smallest quant Unsloth recommends for image input. `UD-Q4_K_XL` needs 24.7 GB of weights before KV cache — not viable on a 24,463 MiB laptop GPU. Lower quants save little VRAM here (the experts are only ~17.7 GB at IQ4_XS) while costing ~0.5–5 points of accuracy.

## VRAM budget in this run

```text
total VRAM                  24,463 MiB
measured used               20,960 MiB  (85.7%)
headroom                     3,503 MiB
engram (host RAM)           ~11.5 GB
KV cache (Q8_0, 32K)        ~1.3 GB (included in measured used)
```

The engram override is:

```bat
--load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
```

With 63.4 GiB RAM, keeping the table resident in memory is cheap and avoids first-token SSD stalls after warm-up. On a machine with less RAM, drop `-ot per_layer_token_embd=CPU` and let `--lazy-mode` read rows from disk instead (slower prompt processing, lower RAM).

## MTP head

`qwen4exp.nextn_predict_layers = 1` means shard 1 contains a draft layer. llama.cpp exposes it through:

```bat
--spec-type draft-mtp --spec-draft-n-max 1
```

Measured gain on the code task: **148.6 vs 121.3 tok/s (+22.5%)**. Depth 2 may be faster on a 32 GB card; depth 1 was chosen here to keep VRAM headroom. Without MTP, llama.cpp logs `unused tensor blk.40.*` — expected, because that block is the draft layer.

## Quality observed locally

- Chinese self-introduction and arithmetic: correct.
- 30K-token technical prompt: correct summary, no context degradation.
- `judge_prime(n)` code task: correct `6k±1` trial division, `O(√n)` time / `O(1)` space.
- Higher reasoning effort produced more thorough code, not slower per-token decoding.

No formal perplexity or benchmark suite (GSM8K / BFCL) was run locally; the accuracy column above is Unsloth's published evaluation, not our measurement.

## NVFP4 packs vs UD-IQ4_XS — quality evidence

The 2026-12-09 engine benchmark also tested two third-party NVFP4 packs. Their quality metrics use different suites; do not compare the raw percentages directly.

| Weight recipe | Published fidelity evidence | Practical note |
|---|---|---|
| **UD-IQ4_XS** | Unsloth 300-question eval 95.2%; BF16 95.3%; KLD 0.0532; Top-1 91.83% | 20.5 GB resident, best 24GB GGUF balance |
| **Basalt NVFP4** | 417 conversations vs vLLM BF16: KLD 0.0711, Top-1 93.67%; code 97.62%, reasoning 97.79%, chat 91.36% | Fastest measured engine; code/reasoning fidelity is strong, chat/multilingual weaker |
| **Basalt MXFP8** | KLD 0.0390 ± 0.0020, Top-1 95.37% | Closer to BF16, but 61.9 GB and not practical for 24GB |
| **Magnitude NVFP4** | GSM8K 98.5% vs BF16 99.0%; AIME 2025 88.33% = BF16 | RadixArk task scores; no same-suite KLD published |

Full cross-engine data: [`engine-benchmarks.md`](engine-benchmarks.md).

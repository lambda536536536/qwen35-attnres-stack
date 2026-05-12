# Qwen3.5 4B/9B AttnRes Nested Text Training Report

- Generated: 2026-05-12T06:42:11+00:00
- Dataset: `/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl`
- Method: LLaMA-Factory SFT, LoRA rank 8 on all linear targets, `additional_target: attn_res` to train/save AttnRes `pseudo_query` tensors.
- Model variant: nested text-only `Qwen3_5AttnResNestedForCausalLM`, `attn_res_n_blocks=8`.
- Comparison note: the old 2B full-dataset run has no validation split; the 2B block-sweep rows used the same 90/10 split style as this run.

## Metrics

| run | train_loss | eval_loss | runtime_s | steps/s | pseudo_query nonzero layers | note |
|---|---:|---:|---:|---:|---|---|
| 2B full-dataset pseudo_query | 1.4628 | - | 768.09 | 0.247 | 17 layers: [7, 8, 9, 10]...[20, 21, 22, 23] | full dataset run; no validation split, eval_loss not comparable |
| 2B block sweep nblocks=8 | 1.4764 | 1.3907 | 714.87 | 0.239 | 20 layers: [4, 5, 6, 7]...[20, 21, 22, 23] | 90/10 split; directly comparable to the new 4B/9B configs |
| 2B block sweep nblocks=24 | 1.4701 | 1.3902 | 729.93 | 0.234 | 22 layers: [2, 3, 4, 5]...[20, 21, 22, 23] | 90/10 split; directly comparable to the new 4B/9B configs |
| 4b nested text | 1.3250 | 1.2400 | 918.29 | 0.186 | 27 layers: [5, 6, 7, 8]...[28, 29, 30, 31] |  |
| 9b nested text | 1.2569 | 1.1630 | 940.41 | 0.182 | 27 layers: [5, 6, 7, 8]...[28, 29, 30, 31] |  |

## AttnRes Parameter Check

### 4b nested text

- Adapter: `/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-4b/lora/nested_text_self_cognition`
- Expected zero/no-gradient layers: no-call `[0]`, single-source `[1, 2, 3, 4]`.
- Expected multi-source pseudo-query trainable layers: `[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]`.
- Saved pseudo_query tensors: 32; nonzero tensors: 27; global L2: 0.207797.
- Observed nonzero layers: `[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]`.

### 9b nested text

- Adapter: `/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-9b/lora/nested_text_self_cognition`
- Expected zero/no-gradient layers: no-call `[0]`, single-source `[1, 2, 3, 4]`.
- Expected multi-source pseudo-query trainable layers: `[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]`.
- Saved pseudo_query tensors: 32; nonzero tensors: 27; global L2: 0.262783.
- Observed nonzero layers: `[5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]`.

## Conclusion

- Best new eval_loss is `1.1630` from `9b`; best comparable 2B eval_loss is `1.3902` from `2B block sweep nblocks=24`. The new best is `0.2272` lower.
- AttnRes participation is judged by saved nonzero `pseudo_query` tensors on multi-source layers plus LoRA adapter metrics; this report intentionally does not require merged models.

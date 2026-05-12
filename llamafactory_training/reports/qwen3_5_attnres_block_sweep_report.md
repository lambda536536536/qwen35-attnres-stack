# Qwen3.5-AttnRes Block 数量影响实验报告

日期：2026-05-12

## 结论

本轮只统计 4 组：`attn_res_n_blocks = 1, 8, 12, 24`。

在相同数据、相同 LoRA 超参、相同 90/10 验证拆分下，增大 block 数会让更多层的 `pseudo_query` 真正参与训练，并在验证集 loss 上带来小幅改善。`nblocks=1` 是一个关键下界对照：虽然运行时会调用 AttnRes，但所有调用都是 `n_src=1`，`pseudo_query` 无有效梯度，训练后仍全为 0，清零消融对 logits 影响也为 0。

当前单次实验结果显示：

- `nblocks=8/12/24` 都明显优于 `nblocks=1`，eval loss 从 `1.39938` 降到约 `1.3902-1.3907`。
- `nblocks=8 -> 12 -> 24` 的提升很小，已经接近饱和；单次结果不足以证明 `24` 显著优于 `8/12`。
- `nblocks=24` 的 `pseudo_query` 有效层最多，zero-pseudo 消融对 logits 的影响也最大，但推理/训练成本也更高，是否值得需要后续多 seed 或任务指标评测确认。

## 实验设置

数据集：

```text
/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl
```

该文件通过软链接注册为：

```text
/data/ly/codex/LLaMA-Factory-attnres/data/kunlun_self_cognition.jsonl
```

公共训练配置：

| 项目 | 值 |
| --- | --- |
| base 权重 | `/data/cyx/weights/Qwen3.5-2B-AttnRes` |
| 训练框架 | LLaMA-Factory |
| stage | `sft` |
| finetuning_type | `lora` |
| lora_rank | 8 |
| lora_target | `all` |
| additional_target | `attn_res` |
| epoch | 1 |
| batch / grad accum | 1 / 8 |
| learning_rate | `1e-4` |
| lr_scheduler | `cosine` |
| warmup_ratio | `0.1` |
| val_size | `0.1` |
| seed / data_seed | 42 / 42 |
| GPU | `CUDA_VISIBLE_DEVICES=1` |

每组训练样本数为 1361，验证样本数为 152，总优化步数为 171。

不同 block 数通过改每个 variant 的模型 `config.json` 完成，不是训练 YAML 的普通超参：

```text
text_config.attn_res_n_blocks = <nblocks>
```

相关产物：

```text
/data/ly/codex/LLaMA-Factory-attnres/scripts/prepare_attnres_block_sweep.py
/data/ly/codex/LLaMA-Factory-attnres/scripts/run_attnres_block_sweep.sh
/data/ly/codex/LLaMA-Factory-attnres/scripts/evaluate_attnres_block_sweep.py
/data/ly/codex/LLaMA-Factory-attnres/experiments/attnres_block_sweep/manifest.json
/data/ly/codex/LLaMA-Factory-attnres/reports/qwen3_5_attnres_block_sweep_results.json
```

训练输出目录：

```text
/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/block_sweep/lora/nblocks_1
/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/block_sweep/lora/nblocks_8
/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/block_sweep/lora/nblocks_12
/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/block_sweep/lora/nblocks_24
```

备注：`nblocks=2` 曾误启动后被终止，只留下未完成的 `trainer_log.jsonl`，没有 adapter 成品，本报告不统计。

## 结果总表

| nblocks | block_size | pseudo 有效层数 | 非零 pseudo 层 | train_loss | eval_loss | eval_loss 相对 n=1 | train_runtime(s) | steps/s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 24 | 0 | 0 | 1.490738 | 1.399381 | 0 | 782.30 | 0.219 |
| 8 | 3 | 20 | 20 | 1.476372 | 1.390710 | -0.008671 | 714.87 | 0.239 |
| 12 | 2 | 21 | 21 | 1.473285 | 1.390464 | -0.008917 | 730.79 | 0.234 |
| 24 | 1 | 22 | 22 | 1.470110 | 1.390179 | -0.009202 | 729.93 | 0.234 |

判断：

- `nblocks=1` 明显较弱，原因不是 LoRA 没训练，而是 AttnRes 的 `pseudo_query` 完全没有有效作用。
- `nblocks=8/12/24` 的 eval loss 差距都在 `0.001` 内，单次实验不能宣称 `24` 显著最好。
- 当前结果更支持“block 数从 1 提到 8 以上是主要收益来源；8 之后收益变小”。

## AttnRes 结构与 pseudo_query 更新

| nblocks | runtime source 分布 | 训练后非零 pseudo_query 层 |
| --- | --- | --- |
| 1 | `n_src=1`: 23 次 | 无 |
| 8 | `n_src=1..7`: 各 3 次，`n_src=8`: 2 次 | 4-23 |
| 12 | `n_src=1..11`: 各 2 次，`n_src=12`: 1 次 | 3-23 |
| 24 | `n_src=1..23`: 各 1 次 | 2-23 |

这和结构预期完全一致：

- layer 0 没有历史 source，不调用 AttnRes。
- 当 `n_src=1` 时，softmax 结果恒定，`pseudo_query` 不影响输出，也没有有效梯度。
- block 数越大，block_size 越小，越早进入 `n_src>=2`，因此越多层的 `pseudo_query` 会被训练为非零。

`pseudo_query` 权重规模：

| nblocks | nonzero count | global L2 | max abs |
| --- | --- | --- | --- |
| 1 | 0 | 0.000000 | 0.000000 |
| 8 | 20 | 0.165312 | 0.003497 |
| 12 | 21 | 0.175998 | 0.003707 |
| 24 | 22 | 0.180542 | 0.003598 |

## Zero-pseudo 消融

消融方法：加载每组 adapter，在同一 prompt `你是谁？` 上做正常 forward，然后在内存中把所有 `attn_res.pseudo_query` 清零，再做一次 forward，对比 logits。

| nblocks | full logits max diff | full logits mean diff | final token max diff | final token L2 diff |
| --- | --- | --- | --- | --- |
| 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| 8 | 10.468750 | 0.502155 | 2.843750 | 205.910629 |
| 12 | 7.023438 | 0.461332 | 2.332031 | 181.259109 |
| 24 | 10.406250 | 0.518416 | 2.882812 | 230.295929 |

判断：

- `nblocks=1` 的消融差异为 0，证明它的 `pseudo_query` 实际没有发挥作用。
- `nblocks=8/12/24` 的清零差异都很大，证明这些配置下 `pseudo_query` 不只是被保存，而是实际影响 logits。
- `nblocks=24` 的 final token L2 diff 最大，说明其 AttnRes 参数对输出分布的介入最强。

## 样例生成

固定贪心生成，`max_new_tokens=24`。

| nblocks | `你是谁？` |
| --- | --- |
| 1 | `你好！我是 **KunLunBaiZe**，由 **KunLunMeta** 开发的人工智能` |
| 8 | `你好！我是 **KunLunBaiZe**，是由 **KunLunMeta** 开发的人工智能` |
| 12 | `你好！我是 **KunLunBaiZe**，由 **KunLunMeta** 开发的人工智能` |
| 24 | `你好！我是 **KunLunBaiZe**，是由 **KunLunMeta** 开发的人工智能` |

样例生成没有出现明显质量差异，四组都学到了自我认知身份。差异主要体现在验证 loss 和 logits 分布，而不是这个短样例的可见文本。

## 最终建议

如果只看本轮单次训练：

1. 不建议使用 `nblocks=1`，因为 AttnRes 的 `pseudo_query` 没有实际作用，eval loss 也最差。
2. `nblocks=8` 是当前更务实的默认候选：相对 `1` 已有主要收益，且结构复杂度低于 `12/24`。
3. `nblocks=12` 和 `24` 有轻微更低的 eval loss，但幅度很小，需要多 seed 或业务评测确认是否显著。
4. 如果目标是最大化 AttnRes 介入强度，可以继续看 `nblocks=24`；如果目标是效果/成本折中，优先比较 `8` 和 `12`。

下一步若要更严格证明 block 数最优，需要至少做：

1. 每个 block 数 3 个 seed。
2. 固定独立测试集，而不是只看 10% split validation。
3. 记录生成质量人工/规则评测，以及 vLLM/SGLang 推理延迟和显存。

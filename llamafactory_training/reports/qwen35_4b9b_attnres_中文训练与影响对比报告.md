# Qwen3.5 4B/9B AttnRes 训练与影响对比报告

生成时间：2026-05-12

## 任务设置

- 初始权重：`/data/ly/weights/Qwen/Qwen3___5-4B`、`/data/ly/weights/Qwen/Qwen3___5-9B`
- 训练数据：`/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl`
- 训练框架：`/data/ly/codex/LLaMA-Factory-attnres`
- 模型形式：nested 版纯文本 `Qwen3_5AttnResNestedForCausalLM`
- AttnRes 配置：32 层，`attn_res_n_blocks=8`，每个 block 4 层
- 微调方式：SFT + LoRA，`lora_rank=8`，`lora_target=all`，`additional_target=attn_res`
- 数据切分：`val_size=0.1`，训练集 1361 条，验证集 152 条
- 训练输出不做 merge，直接保留 LoRA adapter

原始 4B/9B 权重是 multimodal 外壳，语言模型权重在 `model.language_model.*` 下。为了使用 nested 纯文本模型，已转换为纯文本基座：

- 4B 纯文本基座：`/data/ly/codex/LLaMA-Factory-attnres/experiments/qwen35_4b9b_nested_text/base_models/qwen3_5_4b_attnres_nested_text`
- 9B 纯文本基座：`/data/ly/codex/LLaMA-Factory-attnres/experiments/qwen35_4b9b_nested_text/base_models/qwen3_5_9b_attnres_nested_text`

## 训练结果

| 模型 | train_loss | eval_loss | 训练耗时 | steps/s | 可训练参数 | Adapter 路径 |
|---|---:|---:|---:|---:|---:|---|
| 4B nested text | 1.3250 | 1.2400 | 918.29s | 0.186 | 16,314,368 | `/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-4b/lora/nested_text_self_cognition` |
| 9B nested text | 1.2569 | 1.1630 | 940.41s | 0.182 | 21,770,240 | `/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-9b/lora/nested_text_self_cognition` |

结论：

- 9B 的 `eval_loss=1.1630`，优于 4B 的 `1.2400`，低 `0.0771`。
- 9B 的训练耗时与 4B 接近，但验证 loss 明显更低，说明在当前数据和配置下，9B 的容量收益是稳定存在的。
- 训练过程中 wandb 已记录两个 run：`qwen35-attnres-nested-text-4b-self-cognition` 和 `qwen35-attnres-nested-text-9b-self-cognition`。

## 与之前 2B 结果对比

| 模型 / 实验 | train_loss | eval_loss | 备注 |
|---|---:|---:|---|
| 2B full-dataset pseudo_query | 1.4628 | - | 全量训练，无验证集，不能直接比较 eval_loss |
| 2B block sweep nblocks=8 | 1.4764 | 1.3907 | 90/10 切分，可与本次对比 |
| 2B block sweep nblocks=24 | 1.4701 | 1.3902 | 2B sweep 中 eval_loss 最优 |
| 4B nested text nblocks=8 | 1.3250 | 1.2400 | 本次训练 |
| 9B nested text nblocks=8 | 1.2569 | 1.1630 | 本次训练 |

结论：

- 4B 相比 2B 最优可比结果，eval_loss 从 `1.3902` 降到 `1.2400`，降低 `0.1501`。
- 9B 相比 2B 最优可比结果，eval_loss 从 `1.3902` 降到 `1.1630`，降低 `0.2272`。
- 9B 是当前三档模型中效果最好的配置。

## AttnRes 参数参与情况

4B 和 9B 的 adapter 中都保存了 32 个 `attn_res.pseudo_query` 参数，其中 27 层变为非零：

| 模型 | pseudo_query 数量 | 非零数量 | 非零层 | 保持零的层 | global L2 | max abs |
|---|---:|---:|---|---|---:|---:|
| 4B | 32 | 27 | 5-31 | 0-4 | 0.207797 | 0.003083 |
| 9B | 32 | 27 | 5-31 | 0-4 | 0.262783 | 0.003295 |

为什么 0-4 层保持零：

- layer 0 没有 AttnRes source，不会调用 AttnRes。
- layer 1-4 只有单一 source，softmax 在单 source 情况下恒为 1，`pseudo_query` 对输出没有有效梯度。
- layer 5-31 有多个 source，`pseudo_query` 会参与 source 重加权，因此训练后变为非零。

这说明本次 4B/9B 训练中，AttnRes 专属参数确实进入 adapter 并发生了预期变化。

## 4B 与 9B 的 AttnRes 影响大小

为了比较 AttnRes 本身的影响，而不是模型变大带来的整体收益，做了后验消融：

- 保持同一个 base model 和 LoRA adapter 不变。
- 正常评估一次。
- 将所有 `attn_res.pseudo_query` 置零后再评估一次。
- `zero_pseudo_loss - normal_loss` 越大，表示 learned `pseudo_query` 对降低 loss 的贡献越大。

注意：这里的消融评估是独立脚本的 direct eval，loss 绝对值与 LLaMA-Factory 训练日志中的 `eval_loss` 不完全同尺度；同一张表内部 4B/9B 的相对差异可比较。

| 模型 | global L2 | 归一化 global RMS | 正常 loss | 置零 pseudo_query loss | loss 变差 | 相对变差 |
|---|---:|---:|---:|---:|---:|---:|
| 4B | 0.207797 | 0.00072601 | 1.415559 | 1.427202 | +0.011643 | +0.822% |
| 9B | 0.262783 | 0.00072584 | 1.349527 | 1.354451 | +0.004924 | +0.365% |

结论：

- 从原始 L2 看，9B 的 `pseudo_query` 变化更大，约为 4B 的 `1.265x`。
- 但 9B hidden size 更大；按 hidden size 和层数归一化后，4B 与 9B 的 AttnRes 参数强度几乎一致。
- 从 zero-pseudo 消融看，4B 置零后 loss 变差 `0.011643`，9B 置零后 loss 变差 `0.004924`。
- 因此按当前消融指标，4B 对 learned AttnRes reweighting 的依赖更强，约为 9B 的 `2.36x`。
- 9B 总体效果更好，但它对 AttnRes 的边际依赖更小，说明更大模型本体和 LoRA 已经吸收了更多能力；AttnRes 仍然有效，但相对贡献降低。

## 总结

本次 4B/9B 训练链路已完成，两个模型均使用 nested 纯文本 AttnRes 架构，并通过 `additional_target=attn_res` 保存了 AttnRes 专属 `pseudo_query` 参数。训练结果上，9B 最优，验证 loss 达到 `1.1630`；4B 次之，验证 loss 为 `1.2400`，均明显优于之前 2B 的最优可比结果。

AttnRes 影响对比显示，4B 和 9B 的 `pseudo_query` 参数归一化变化强度基本一致，但在 zero-pseudo 消融中，4B 的 loss 变差更明显。这说明 AttnRes 在两个模型中都发挥了正向作用，但 4B 对 AttnRes 的相对依赖更强，9B 则更多依赖模型规模本身带来的能力提升。

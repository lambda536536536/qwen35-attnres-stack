# Qwen3.5-AttnRes Self-Cognition SFT 训练报告

## 结论

本次已在完整数据集 `/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl` 上完成 `/data/cyx/weights/Qwen3.5-2B-AttnRes` 的 LLaMA-Factory SFT 训练。训练 1 epoch，共 190 steps，最终训练 loss 为 `1.4628`，训练产物保存到：

`/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/lora/self_cognition_attnres_pseudo_query`

本轮已经让 AttnRes 的 `pseudo_query` 参与训练并保存：最终 adapter 中包含 24 个 `pseudo_query` 参数 key，共 49,152 个参数，其中 17 个 layer 的 `pseudo_query` 为非零；从 `checkpoint-100` 到 `checkpoint-190` 有 17 个 `pseudo_query` key 发生变化，L2 delta 为 `0.035224`。

需要注意：`pseudo_query` 是裸 `nn.Parameter`，不是线性层，不能按常规 LoRA 方式直接挂低秩矩阵。本次采用 `additional_target: attn_res`，让 PEFT 将 `attn_res` 模块作为 `modules_to_save` 参与训练和保存。这个结果能证明 `pseudo_query` 已被优化器更新，并能证明 AttnRes 分支在训练图中有效参与；但若要证明“效果提升来自 AttnRes”，还需要相同配置下的无 AttnRes 或冻结 `pseudo_query` 对照评测。

## 训练配置

- LLaMA-Factory 目录：`/data/ly/codex/LLaMA-Factory-attnres`
- AttnRes 源码目录：`/data/ly/codex/qwen3_5-attn-res`
- 基座模型：`/data/cyx/weights/Qwen3.5-2B-AttnRes`
- 数据文件：`/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl`
- 数据量：1513 条 jsonl
- 数据集注册名：`kunlun_self_cognition`
- 训练配置：`/data/ly/codex/LLaMA-Factory-attnres/examples/train_lora/kunlun_self_cognition_attnres_pseudo_query.yaml`
- 模型类：`Qwen3_5AttnResNestedForConditionalGeneration`
- 训练方法：LoRA SFT + `additional_target: attn_res`
- LoRA rank：8
- LoRA target：`all`
- cutoff：1024
- epoch：1
- batch：`per_device_train_batch_size=1`，`gradient_accumulation_steps=8`，有效 batch size 8
- 学习率：`1.0e-4`
- scheduler：cosine，`warmup_ratio=0.1`
- 精度：bf16
- 日志间隔：10 steps
- 保存间隔：100 steps

关键配置片段：

```yaml
finetuning_type: lora
lora_rank: 8
lora_target: all
additional_target: attn_res
num_train_epochs: 1.0
learning_rate: 1.0e-4
bf16: true
report_to: none
```

## 训练结果

最终 `train_results.json`：

```json
{
  "epoch": 1.0,
  "total_flos": 2056605060132864.0,
  "train_loss": 1.4627972151103772,
  "train_runtime": 768.0902,
  "train_samples_per_second": 1.97,
  "train_steps_per_second": 0.247
}
```

训练 loss 走势：

| step | loss |
| ---: | ---: |
| 10 | 2.3559 |
| 20 | 1.8670 |
| 30 | 1.5029 |
| 40 | 1.4273 |
| 50 | 1.4685 |
| 60 | 1.4170 |
| 70 | 1.4042 |
| 80 | 1.4693 |
| 90 | 1.3850 |
| 100 | 1.3783 |
| 110 | 1.3967 |
| 120 | 1.4345 |
| 130 | 1.3822 |
| 140 | 1.2598 |
| 150 | 1.3598 |
| 160 | 1.2823 |
| 170 | 1.2904 |
| 180 | 1.3719 |
| 190 | 1.3402 |

loss 从前期 `2.3559` 降到后期约 `1.34`，训练链路和参数更新正常。

## AttnRes 与 pseudo_query 核查

源码结构上，nested AttnRes 在每层 decoder layer 内包含：

```python
self.attn_res = AttnResOperator(config.hidden_size)
```

`AttnResOperator` 的可学习参数为：

```python
self.pseudo_query = nn.Parameter(torch.zeros(hidden_size))
```

本次最终 adapter 核查结果：

- adapter key 数：594
- adapter 参数量：11,739,648
- `pseudo_query` key 数：24
- `pseudo_query` 参数量：49,152
- `pseudo_query` 全局 L2 norm：0.158040
- 非零 `pseudo_query` key 数：17 / 24
- 非零 layer：7-23

从 `checkpoint-100` 到 `checkpoint-190` 的变化：

- 对比的 `pseudo_query` key 数：24
- 发生变化的 `pseudo_query` key 数：17
- `pseudo_query` L2 delta：0.035224
- `pseudo_query` 最大绝对 delta：0.000768

判断：

- `pseudo_query` 已经参与训练，因为它出现在最终 adapter 中，并且 checkpoint 间存在数值变化。
- 前 7 层仍为零是符合 nested AttnRes 的前向结构预期：早期层尚未形成可用于 AttnRes 聚合的历史 residual source，因此对应 `pseudo_query` 没有有效梯度更新。
- 当前证据能证明 AttnRes 参数被训练和保存，但不能单独证明效果优于不训练 AttnRes。要证明效果贡献，需要增加固定随机种子、相同数据和相同超参下的对照实验。

## 导出模型

已完成 adapter 合并导出。当前保留的最终 merged 目录为：

`/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed`

此前第一次导出的 `self_cognition_attnres_pseudo_query` 目录存在过深的 `language_model` 前缀问题，已废弃并清理。后续导出配置也已指向修正版 `fixed` 目录。

修正版模型权重核查：

- `model.safetensors` key 数：641
- `pseudo_query` key 数：24
- visual 权重 key 数：297
- Transformers `AutoModelForImageTextToText` 加载：missing keys 0，unexpected keys 0
- tokenizer 元信息已改为可被 Transformers/vLLM 识别的 `Qwen2Tokenizer`

后续推理部署只应使用修正版 merged 目录。

## 主要产物

- 训练配置：`/data/ly/codex/LLaMA-Factory-attnres/examples/train_lora/kunlun_self_cognition_attnres_pseudo_query.yaml`
- LoRA + AttnRes adapter：`/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/lora/self_cognition_attnres_pseudo_query`
- checkpoint：`checkpoint-100/`、`checkpoint-190/`
- 训练结果：`train_results.json`
- 训练日志：`trainer_log.jsonl`
- loss 图：`training_loss.png`
- 修正版 merged 模型：`/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed`

## 后续验证建议

1. 跑一组冻结 `attn_res` / 不包含 `additional_target: attn_res` 的同配置对照，用同一评测集比较输出质量。
2. 跑一组将训练后 `pseudo_query` 清零的推理对照，直接观察同一 prompt 下 logits 或生成结果差异。
3. 在 vLLM 和 SGLang 中分别加载修正版 merged 模型完成服务化推理验证。

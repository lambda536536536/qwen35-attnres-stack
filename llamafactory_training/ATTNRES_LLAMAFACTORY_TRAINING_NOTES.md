# Qwen3.5 AttnRes + LLaMA-Factory 接入记录

## 目标

在不修改原始 `/data/cyx/projects/LLaMA-Factory-main` 的前提下，使用：

- `Transformers`
- `LLaMA-Factory`
- `/data/ly/codex/qwen3_5-attn-res`

跑通 `Qwen3.5-2B-AttnRes` 的训练链路。

本次只覆盖训练，不覆盖推理。

最新自我认知训练、AttnRes 使用验证、推理部署验证和 block sweep 实验
已整理到本目录的 `reports/` 下：

- `reports/qwen3_5_attnres_self_cognition_training_report.md`
- `reports/qwen3_5_attnres_inference_deployment_report.md`
- `reports/qwen3_5_attnres_usage_validation_report.md`
- `reports/qwen3_5_attnres_block_sweep_report.md`
- `reports/qwen35_4b9b_attnres_nested_text_training_report.md`
- `reports/qwen35_4b9b_attnres_impact_comparison.md`
- `reports/qwen35_4b9b_attnres_中文训练与影响对比报告.md`

本目录的 `scripts/` 下包含复现实验脚本：

- `prepare_attnres_block_sweep.py`
- `run_attnres_block_sweep.sh`
- `evaluate_attnres_block_sweep.py`
- `prepare_qwen35_4b9b_nested_text.py`
- `run_qwen35_4b9b_nested_text_wandb.sh`
- `evaluate_qwen35_4b9b_nested_text.py`
- `compare_qwen35_4b9b_attnres_impact.py`

## 2026-05-12：Qwen3.5 4B/9B nested 纯文本训练

本次新增了 Qwen3.5 4B 和 9B 的 nested 纯文本 AttnRes 训练链路。原始
4B/9B 权重是 multimodal 外壳，语言模型权重在 `model.language_model.*`
下，因此先转换为纯文本基座：

- 4B：`experiments/qwen35_4b9b_nested_text/base_models/qwen3_5_4b_attnres_nested_text`
- 9B：`experiments/qwen35_4b9b_nested_text/base_models/qwen3_5_9b_attnres_nested_text`

这些转换后的基座和 LoRA adapter 不进入本仓库；仓库只保留复现脚本、YAML、
manifest 和报告。

训练配置：

- 数据：`/data/cyx/dataset/self-cognition/questions2_merged_random_system.jsonl`
- 模型类：`Qwen3_5AttnResNestedForCausalLM`
- `attn_res_n_blocks=8`
- SFT + LoRA rank 8
- `additional_target: attn_res`
- `val_size=0.1`
- wandb 在线记录

训练结果：

| 模型 | train_loss | eval_loss | 输出 |
|---|---:|---:|---|
| 4B nested text | 1.3250 | 1.2400 | `saves/qwen3_5-attn-res-4b/lora/nested_text_self_cognition` |
| 9B nested text | 1.2569 | 1.1630 | `saves/qwen3_5-attn-res-9b/lora/nested_text_self_cognition` |

AttnRes 参数核查：

- 4B/9B adapter 均保存 32 个 `attn_res.pseudo_query`。
- 预期参与训练的 layer `5-31` 均为非零。
- layer `0-4` 保持零符合 32 层、8 block 的调用结构：0 层无 source，
  1-4 层只有单 source，`pseudo_query` 无有效梯度。

影响对比：

- 9B 总体效果最好，`eval_loss=1.1630`。
- zero-pseudo-query 消融显示 4B 的 loss 变差 `0.011643`，9B 变差
  `0.004924`。
- 因此 4B 对 learned AttnRes reweighting 的相对依赖更强，但 9B 依靠更大
  模型容量取得更低整体 loss。

## 目录布局

- LLaMA-Factory 副本：`/data/ly/codex/LLaMA-Factory-attnres`
- AttnRes 源码：`/data/ly/codex/qwen3_5-attn-res`
- 虚拟环境：`/data/ly/codex/venvs/llamafactory-attnres`
- 模型权重：`/data/cyx/weights/Qwen3.5-2B-AttnRes`
- 训练配置：`/data/ly/codex/LLaMA-Factory-attnres/examples/train_lora/qwen3_5_attn_res_lora_sft.yaml`

## 为什么用副本

原因很直接：

- 不污染原始 `LLaMA-Factory-main`
- 可以按 AttnRes 需要改 LLaMA-Factory 源码
- 后续要重装依赖、切分支、回滚时边界清楚

副本目录放源码，venv 只放 Python 运行环境和依赖。

## 训练入口

实际训练命令：

```bash
DISABLE_VERSION_CHECK=1 \
PYTHONPYCACHEPREFIX=/tmp/qwen3_5_attnres_pycache \
CUDA_VISIBLE_DEVICES=0 \
/data/ly/codex/venvs/llamafactory-attnres/bin/llamafactory-cli \
train examples/train_lora/qwen3_5_attn_res_lora_sft.yaml
```

执行目录：

```bash
/data/ly/codex/LLaMA-Factory-attnres
```

## 这次实际使用的数据

本次是 smoke test，不是正式业务训练。

YAML 中配置的是：

```yaml
dataset: identity,alpaca_en_demo
max_samples: 100
```

对应数据：

- `identity` -> `data/identity.json`
- `alpaca_en_demo` -> `alpaca_en_demo.json`

这次实际训练样本数为 `191`：

- `identity` 91 条
- `alpaca_en_demo` 截断取 100 条

目的只是验证 AttnRes 模型能否被 LLaMA-Factory 正常加载、挂 LoRA、完成前向反向和保存 checkpoint。

## 模型加载链路

训练主入口是 `llamafactory-cli train`，然后进入：

1. `src/llamafactory/train/tuner.py`
2. `src/llamafactory/train/sft/workflow.py`
3. `src/llamafactory/model/loader.py`

关键点在模型加载阶段：

1. LLaMA-Factory 先调用运行时注册函数
2. AttnRes 把自己的模型类注册到 Transformers 的 `AutoModel` 映射里
3. `AutoConfig.from_pretrained("/data/cyx/weights/Qwen3.5-2B-AttnRes")` 读取 checkpoint 配置
4. Transformers 根据 `architectures` 选择实际模型类
5. 本次实际落到的类是 `Qwen3_5AttnResNestedForConditionalGeneration`
6. LLaMA-Factory 再在该模型上挂 LoRA adapter

因此这次训练不是普通 Qwen3.5，而是 AttnRes 自定义模型类通过 Transformers 运行时注册后，被 LLaMA-Factory 当作标准 HF 模型训练。

## 为了跑通做过的代码修改

### 1. 给 LLaMA-Factory 增加 AttnRes 注册入口

新增文件：

- `src/llamafactory/model/model_utils/qwen3_5_attn_res.py`

作用：

- 尝试导入 `qwen3_5_attn_res.transformers.registration`
- 调用 `register_attn_res_auto_models()`
- 让 AttnRes 模型类进入 Transformers `AutoModel` 映射

### 2. 修改模型加载器

修改文件：

- `src/llamafactory/model/loader.py`

改动点：

- 在 `load_model()` 开始处调用 `register_qwen3_5_attn_res()`
- 兼容 `transformers==5.5.0` 下缺失的 `AutoModelForVision2Seq`
- 把 `trl.AutoModelForCausalLMWithValueHead` 延迟到 `add_valuehead=True` 时再导入

作用：

- 训练 SFT 时不再因为 PPO/RM 依赖链提前导入而炸掉
- AttnRes 模型可以被正确选中

### 3. 修掉参数解析器里的本地硬编码

修改文件：

- `src/llamafactory/hparams/parser.py`

清理内容：

- 去掉了把 `sys.argv` 强行改成 `kimi_vl_a3b.yaml` 的本地调试代码

作用：

- 保证 `llamafactory-cli train examples/train_lora/qwen3_5_attn_res_lora_sft.yaml` 真正读取的是 AttnRes 训练配置

### 4. 兼容 tokenizer 缺少 `additional_special_tokens_ids`

修改文件：

- `src/llamafactory/train/sft/workflow.py`

改动点：

- `tokenizer.additional_special_tokens_ids` 改成 `getattr(tokenizer, "additional_special_tokens_ids", [])`

作用：

- 兼容当前 tokenizer backend

### 5. 给 Qwen3.5 rope index 补 `mm_token_type_ids`

修改文件：

- `src/llamafactory/data/collator.py`

改动点：

- 当 `model_type` 是 `qwen3_5` 或 `qwen3_5_moe` 时，向 `get_rope_index()` 传入 `mm_token_type_ids`

作用：

- 修复 `Qwen3_5Model.get_rope_index()` 缺少参数导致的报错

### 6. 训练 YAML 增加禁用 gradient checkpointing

修改文件：

- `examples/train_lora/qwen3_5_attn_res_lora_sft.yaml`

关键字段：

```yaml
disable_gradient_checkpointing: true
```

作用：

- 避免训练时出现 `Trying to backward through the graph a second time`

## 环境兼容处理

本次没有再做大规模安装，但为了让当前组合能工作，确认过以下兼容关系：

- `transformers==5.5.0`
- PyTorch 能见到 GPU
- venv 为 `/data/ly/codex/venvs/llamafactory-attnres`

另外，对 venv 内 `peft` 做过一处兼容修补：

- 文件：`/data/ly/codex/venvs/llamafactory-attnres/lib/python3.11/site-packages/peft/peft_model.py`
- 原因：`peft` 期望 `transformers` 提供 `HybridCache`
- 处理：在缺少 `HybridCache` 时回退到 `DynamicCache`

这是环境级补丁，不在 LLaMA-Factory 副本源码里。

## 本次训练结果

训练成功完成，退出码 `0`。

关键指标：

- 设备：`cuda:0`
- 训练步数：`24`
- 训练 epoch：`1.0`
- `train_loss`: `1.3009833792845409`
- `train_runtime`: `99.7877s`
- `train_samples_per_second`: `1.914`

输出目录：

- `saves/qwen3_5-attn-res-2b/lora/sft`

主要产物：

- `adapter_model.safetensors`
- `adapter_config.json`
- `trainer_state.json`
- `train_results.json`
- `training_loss.png`
- `checkpoint-24/`

最终输出目录大小约为 `193M`。

## 结果含义

这次结果说明下面这条链路已经打通：

- LLaMA-Factory 读取 AttnRes 训练 YAML
- Transformers 正确识别 AttnRes checkpoint
- AttnRes 自定义模型类完成注册并被选中
- LoRA 成功挂载到 AttnRes 模型
- 数据可以完成 collate、前向、反向、保存

但这不等于正式训练配置已经完成。

本次只说明：

- 接口层打通了
- 基础兼容问题已经收敛
- 可以开始切换到正式数据集

## 正式训练前还要做的事

### 1. 替换数据集

把 YAML 中的：

```yaml
dataset: identity,alpaca_en_demo
max_samples: 100
```

替换成你的正式数据集配置，并在 LLaMA-Factory 数据配置里登记数据集映射。

### 2. 确认模板是否合适

当前用的是：

```yaml
template: qwen3
```

如果正式训练样本格式和当前 template 不匹配，需要调整 template 或 converter。

### 3. 重新评估训练参数

当前参数是 smoke test 级别：

- `per_device_train_batch_size: 1`
- `gradient_accumulation_steps: 8`
- `num_train_epochs: 1.0`
- `lora_rank: 8`

正式训练应按数据规模、显存和目标效果重新设置。

### 4. 评估是否保留环境补丁

如果后续升级 `transformers / peft / trl`，需要重新验证：

- `HybridCache` 兼容
- `AutoModelForVision2Seq` 兼容
- tokenizer 行为兼容

## 建议

当前最合理的下一步是：

1. 固化正式数据集路径和映射
2. 复制一份正式训练 YAML
3. 只改数据和训练超参，不动已跑通的加载链路
4. 先做一次小规模正式数据抽样训练
5. 确认 loss、显存、保存逻辑正常后再开完整训练

## 相关路径

- LLaMA-Factory 副本：`/data/ly/codex/LLaMA-Factory-attnres`
- AttnRes 源码：`/data/ly/codex/qwen3_5-attn-res`
- venv：`/data/ly/codex/venvs/llamafactory-attnres`
- 训练输出：`/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/lora/sft`

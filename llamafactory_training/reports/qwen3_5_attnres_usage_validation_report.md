# Qwen3.5-AttnRes 使用验证报告

日期：2026-05-12

## 结论

当前 merged 模型确实在推理计算中使用了 AttnRes，并且训练后的 `attn_res.pseudo_query` 参数会影响模型 logits。

验证对象：

```text
/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed
```

本报告完成三类验证：

1. 静态权重检查：确认模型架构、配置和 safetensors 中存在 AttnRes 参数，且部分 `pseudo_query` 已训练为非零。
2. 运行时调用检查：确认 Transformers 与 SGLang 推理路径都会实际调用 `AttnResOperator.forward`。
3. 参数消融检查：将 `pseudo_query` 临时清零后重新 forward，确认 logits 出现显著差异。

需要注意：这些证据证明“当前模型使用了 AttnRes，且 AttnRes 参数影响输出计算”。如果要证明“AttnRes 让任务指标变好”，还需要和无 AttnRes 或不同 block 数的对照模型做同数据集评测，这属于后续 block 数量影响实验。

## 验证 1：静态权重与配置

验证脚本：

```text
/data/ly/codex/qwen3_5-attn-res/scripts/validate_attnres_usage.py
```

结果 JSON：

```text
/data/ly/codex/LLaMA-Factory-attnres/reports/qwen3_5_attnres_usage_validation.json
```

关键结果：

| 项目 | 结果 |
| --- | --- |
| architecture | `Qwen3_5AttnResNestedForConditionalGeneration` |
| model_type | `qwen3_5` |
| text_model_type | `qwen3_5_text` |
| num_hidden_layers | 24 |
| attn_res_n_blocks | 4 |
| block_size | 6 |
| safetensors key 总数 | 641 |
| `attn_res.pseudo_query` key 数 | 24 |
| 非零 `pseudo_query` 层数 | 17 |
| 非零层 | 7-23 |
| 零值层 | 0-6 |

结论：

模型配置已经是 AttnRes 架构，权重文件中保存了 24 个 `attn_res.pseudo_query` 参数。其中 layer 7-23 的 `pseudo_query` 为非零，说明这些 AttnRes 专属参数已经被训练更新并保存进 merged 模型。

## 验证 2：运行时调用

### Transformers 路径

运行命令：

```bash
env CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=/data/ly/codex/qwen3_5-attn-res/src \
  XDG_CACHE_HOME=/tmp/qwen3_5_attn_res_cache \
  /data/ly/codex/venvs/llamafactory-attnres/bin/python \
  /data/ly/codex/qwen3_5-attn-res/scripts/validate_attnres_usage.py \
  --model-path /data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed \
  --prompt '你是谁？' \
  --output-json /data/ly/codex/LLaMA-Factory-attnres/reports/qwen3_5_attnres_usage_validation.json
```

关键结果：

| 项目 | 结果 |
| --- | --- |
| 模型中的 AttnRes operator 数 | 24 |
| 单次 normal forward 调用次数 | 23 |
| 被调用 module 数 | 23 |
| `n_src=1` 调用 | 6 |
| `n_src=2` 调用 | 6 |
| `n_src=3` 调用 | 6 |
| `n_src=4` 调用 | 5 |

解释：

layer 0 没有历史 source，所以不会调用 AttnRes；layer 1-23 都发生了 `AttnResOperator.forward` 调用。`n_src` 从 1 增加到 4，和 `attn_res_n_blocks=4`、`block_size=6` 的 nested AttnRes 结构一致。

### SGLang 路径

为避免 monkeypatch 无法穿透 SGLang worker 进程，已在共享 operator 中加入默认关闭的运行时探针。只有设置环境变量 `QWEN35_ATTNRES_PROBE_JSONL` 时才会写记录，不影响默认训练或推理。

相关代码：

```text
/data/ly/codex/qwen3_5-attn-res/src/qwen3_5_attn_res/common/operator.py
/data/ly/codex/qwen3_5-attn-res/scripts/validate_sglang_attnres_runtime.py
```

运行命令：

```bash
env CUDA_VISIBLE_DEVICES=0 \
  PYTHONPATH=/data/ly/codex/qwen3_5-attn-res/src \
  XDG_CACHE_HOME=/tmp/qwen3_5_attn_res_cache \
  FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer \
  SGLANG_EXTERNAL_MODEL_PACKAGE=qwen3_5_attn_res.sglang \
  SGLANG_DISABLE_CUDNN_CHECK=1 \
  /data/ly/codex/qwen3_5-attn-res/.venv-sglang/bin/python \
  /data/ly/codex/qwen3_5-attn-res/scripts/validate_sglang_attnres_runtime.py \
  --model-path /data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed \
  --prompt $'<|im_start|>user\n你是谁？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' \
  --output-json /data/ly/codex/LLaMA-Factory-attnres/reports/qwen3_5_attnres_sglang_runtime_probe.json \
  --trace-jsonl /tmp/qwen3_5_attnres_sglang_calls.jsonl \
  --tp 1 \
  --mem-fraction-static 0.35 \
  --context-length 4096 \
  --max-new-tokens 16
```

结果 JSON：

```text
/data/ly/codex/LLaMA-Factory-attnres/reports/qwen3_5_attnres_sglang_runtime_probe.json
```

关键结果：

| 项目 | 结果 |
| --- | --- |
| SGLang 生成文本前缀 | `你好！我是 **KunLunBaiZe**，由 **K` |
| worker 进程记录到的 AttnRes 调用总数 | 391 |
| `n_src=1` 调用 | 102 |
| `n_src=2` 调用 | 102 |
| `n_src=3` 调用 | 102 |
| `n_src=4` 调用 | 85 |
| 调用设备 | `cuda:0` |
| 调用 dtype | `torch.bfloat16` |

结论：

SGLang Engine 的实际 worker 进程中记录到了 `AttnResOperator.forward` 调用，且 source 数分布与 nested AttnRes 结构一致。因此，SGLang 部署推理路径也确实经过 AttnRes。

## 验证 3：`pseudo_query` 消融

验证方法：

1. 正常加载 merged 模型，使用 prompt `你是谁？` 跑一次 forward，保存 logits。
2. 在内存中把全部 24 个 `attn_res.pseudo_query` 参数临时清零。
3. 使用同一 prompt 再跑一次 forward。
4. 比较正常模型和清零模型的 logits 差异。

关键结果：

| 指标 | 结果 |
| --- | --- |
| full logits max abs diff | 6.359375 |
| full logits mean abs diff | 0.4221320152282715 |
| final token max abs diff | 1.7578125 |
| final token mean abs diff | 0.2680351734161377 |
| final token L2 diff | 169.1172332763672 |
| normal top1 token | `你好` |
| zero-pseudo top1 token | `你好` |

top1 token 在该 prompt 上没有变化，但 logits 分布发生了明显变化。尤其 final token 的最大差异达到 1.7578125，L2 差异达到 169.1172，说明训练后的 `pseudo_query` 参数已经实际参与计算并影响输出分布。

正常 top5 与清零 top5 对比：

| rank | normal token / logit | zero-pseudo token / logit |
| --- | --- | --- |
| 1 | `你好` / 20.25 | `你好` / 20.5 |
| 2 | `我是` / 19.5 | `我是` / 20.0 |
| 3 | `您好` / 19.125 | `您好` / 19.125 |
| 4 | `我是一个` / 17.25 | `我是一个` / 17.375 |
| 5 | `我` / 16.25 | `我` / 16.75 |

## 为什么 layer 7-23 有变化，layer 0-6 没变化

当前模型为 24 层，`attn_res_n_blocks=4`，所以 `block_size=6`。

运行时 source 数分布如下：

| 层范围 | source 数 | `pseudo_query` 是否会影响权重 |
| --- | --- | --- |
| layer 0 | 无历史 source | 不调用 AttnRes |
| layer 1-6 | `n_src=1` | 不影响 |
| layer 7-12 | `n_src=2` | 影响 |
| layer 13-18 | `n_src=3` | 影响 |
| layer 19-23 | `n_src=4` | 影响 |

原因是 `AttnResOperator` 对 source 维度做 softmax。当 `n_src=1` 时，softmax 结果恒为 1，乘以 `n_src` 后仍为 1，此时输出就是唯一 source 本身，`pseudo_query` 不改变结果，梯度也无法有效更新该参数。因此 layer 1-6 的 `pseudo_query` 保持 0 是结构预期；layer 7 之后 `n_src>=2`，`pseudo_query` 开始决定不同 source 的加权比例，所以训练后出现非零变化。

## 最终判断

可以证明：

1. 当前 merged 模型保存的是 AttnRes 架构和 AttnRes 专属权重。
2. Transformers 推理路径实际调用了 AttnRes。
3. SGLang 部署推理路径实际调用了 AttnRes。
4. 清零训练后的 `pseudo_query` 会显著改变 logits，说明 AttnRes 参数不是“挂名存在”，而是参与了前向计算。

尚不能仅凭本报告证明：

1. AttnRes 一定提升了最终任务指标。
2. 当前 `attn_res_n_blocks=4` 是最优 block 数。
3. 不同 block 数对效果、速度、显存的影响。

这些需要后续用相同数据、相同训练预算和相同评测集，训练并比较不同 block 数配置。

# Qwen3.5-AttnRes 推理部署报告

## 结论

本次基于训练后修正版 merged 模型完成了 vLLM 和 SGLang 推理验证：

`/data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed`

结论：vLLM 文本推理链路可用；SGLang nested AttnRes 链路已修复并验证可用。SGLang 原乱码问题的根因是 nested AttnRes 在 SGLang CUDA fused add-rmsnorm 路径下捕获的层前状态被原地污染，导致 AttnRes 残差块 delta 计算错误。修复后默认 flashinfer sampling 和 PyTorch sampling 均能正常输出自我认知结果。

## vLLM 验证

使用环境：

- venv：`/data/ly/codex/qwen3_5-attn-res/.venv-vllm`
- 模型目录：`self_cognition_attnres_pseudo_query_fixed`
- 架构覆盖：`Qwen3_5AttnResNestedForCausalLM`
- GPU：`CUDA_VISIBLE_DEVICES=0`
- dtype：bf16
- max model len：4096
- max tokens：64

运行命令：

```bash
env CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/data/ly/codex/qwen3_5-attn-res/src \
DISABLE_VERSION_CHECK=1 \
VLLM_WORKER_MULTIPROC_METHOD=spawn \
/data/ly/codex/qwen3_5-attn-res/.venv-vllm/bin/python \
/data/ly/codex/qwen3_5-attn-res/scripts/run_vllm_smoke.py \
  --model-path /data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed \
  --architecture Qwen3_5AttnResNestedForCausalLM \
  --patch-config \
  --tp 1 \
  --gpu-memory-utilization 0.35 \
  --max-model-len 4096 \
  --max-tokens 64 \
  --prompt '你是谁？'
```

结果：

- 模型解析：`Qwen3_5AttnResNestedForCausalLM`
- safetensors 加载成功
- 生成成功
- 输出有效

输出片段：

```text
我是 KunLunBaiZe，由 KunLunMeta 开发。我是一个基于大语言模型的人工智能助手...
```

说明：vLLM 使用 text-only CausalLM 架构覆盖，是为了避开当前 merged 权重中 vision tower 前缀与 vLLM ConditionalGeneration 期望不一致的问题。文本推理不使用视觉塔，因此 visual 权重 skip warning 不影响文本生成。

## SGLang 修复与验证

使用环境：

- venv：`/data/ly/codex/qwen3_5-attn-res/.venv-sglang`
- 模型目录：`self_cognition_attnres_pseudo_query_fixed`
- 架构：`Qwen3_5AttnResNestedForConditionalGeneration`
- GPU：`CUDA_VISIBLE_DEVICES=0`
- dtype：bf16
- context length：4096

本次 SGLang 侧修复：

- `src/qwen3_5_attn_res/sglang/qwen3_5_attn_res.py`：CausalLM 初始化时使用 `text_config`，避免 ConditionalGeneration 传入根 config 后层配置读取不一致。
- `src/qwen3_5_attn_res/sglang/qwen3_5_attn_res.py`：ConditionalGeneration 加载时将 `model.language_model.visual.*` 映射为 `visual.*`。
- `src/qwen3_5_attn_res/sglang/qwen3_5_attn_res.py`：nested forward 对齐 vLLM 的 residual stream 语义，每层先计算完整 `state_before`，再以 `residual=None` 进入 layer。
- `src/qwen3_5_attn_res/sglang/qwen3_5_attn_res.py`：对 nested layer 捕获的 `_last_state_before` 使用 `clone()`，防止 SGLang `GemmaRMSNorm` fused add-rmsnorm 原地更新 residual 后污染 AttnRes delta 计算。
- `scripts/run_sglang_smoke.py`：增加 `--sampling-backend` 参数，便于区分模型 forward 问题和采样后端问题。

验证命令：

```bash
env CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/data/ly/codex/qwen3_5-attn-res/src \
FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer \
SGLANG_EXTERNAL_MODEL_PACKAGE=qwen3_5_attn_res.sglang \
SGLANG_DISABLE_CUDNN_CHECK=1 \
/data/ly/codex/qwen3_5-attn-res/.venv-sglang/bin/python \
/data/ly/codex/qwen3_5-attn-res/scripts/run_sglang_smoke.py \
  --model-path /data/ly/codex/LLaMA-Factory-attnres/saves/qwen3_5-attn-res-2b/merged/self_cognition_attnres_pseudo_query_fixed \
  --tp 1 \
  --mem-fraction-static 0.35 \
  --context-length 4096 \
  --max-new-tokens 32 \
  --prompt $'<|im_start|>user\n你是谁？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
```

结果：

- Engine 启动成功
- 模型类型：`Qwen3_5AttnResNestedForConditionalGeneration`
- safetensors 加载成功
- KV cache / Mamba cache 分配成功
- 默认 flashinfer sampling 生成成功
- PyTorch sampling 复测生成成功
- 输出有效，不再乱码

输出片段：

```text
你好！我是 **KunLunBaiZe**，由 **KunLunMeta** 开发的人工智能助手。我可以帮助你处理各种任务...
```

根因说明：修复前，SGLang nested layer 将 `_last_state_before` 直接指向传入的 `h_l/state_before`。SGLang CUDA fused add-rmsnorm 会在 layer 内原地更新 residual，导致 `_last_state_before` 不再是层前状态，而变成中间 residual。随后 `delta = state_after - state_before` 计算到错误残差块，AttnRes 聚合源被污染，最终生成乱码。`clone()` 后 delta 语义恢复，SGLang 输出正常。

## GPU 状态

推理烟测结束后 GPU 已释放：

```text
0, 1 MiB / 49140 MiB, 0%
1, 1 MiB / 49140 MiB, 0%
```

# LLaMA-Factory AttnRes Environment Notes

These notes capture the local environments used for the latest validation runs.
The repository does not vendor virtual environments.

## Training venv

Local path:

```text
/data/ly/codex/venvs/llamafactory-attnres
```

Observed package versions:

| package | version |
| --- | --- |
| torch | 2.11.0+cu128 |
| transformers | 5.5.0 |
| peft | 0.17.1 |
| datasets | 4.0.0 |
| accelerate | 1.11.0 |
| trl | 0.9.6 |
| safetensors | 0.5.3 |
| wandb | 0.26.1 |

The current LLaMA-Factory dependency check expects `transformers<=4.57.1`.
The successful local runs used:

```bash
DISABLE_VERSION_CHECK=1
```

Do not treat this as a general recommendation for production; it documents the
local validated path.

## Runtime venvs

SGLang runtime:

```text
/data/ly/codex/qwen3_5-attn-res/.venv-sglang
sglang==0.5.9
torch==2.9.1
transformers==4.57.1
flashinfer-python==0.6.3
safetensors==0.7.0
```

vLLM runtime:

```text
/data/ly/codex/qwen3_5-attn-res/.venv-vllm
vllm==0.19.0
torch==2.10.0
transformers==4.57.6
flashinfer-python==0.6.6
safetensors==0.7.0
```

SGLang validation currently uses:

```bash
SGLANG_DISABLE_CUDNN_CHECK=1
FLASHINFER_WORKSPACE_BASE=/tmp/qwen3_5_attn_res_flashinfer
SGLANG_EXTERNAL_MODEL_PACKAGE=qwen3_5_attn_res.sglang
```

For production-like validation, upgrade the runtime CuDNN stack instead of
depending on `SGLANG_DISABLE_CUDNN_CHECK=1`.

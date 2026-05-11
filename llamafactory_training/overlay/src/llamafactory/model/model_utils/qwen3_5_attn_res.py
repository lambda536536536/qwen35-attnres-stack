# Copyright 2025 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from ...extras import logging


logger = logging.get_logger(__name__)


def register_qwen3_5_attn_res() -> None:
    r"""Register external Qwen3.5 AttnRes model classes when available."""
    try:
        from qwen3_5_attn_res.transformers.registration import register_attn_res_auto_models
    except ImportError:
        return

    try:
        register_attn_res_auto_models()
    except ModuleNotFoundError as err:
        logger.warning_rank0(f"Qwen3.5 AttnRes registration skipped: {err}.")
        return

    logger.info_rank0("Registered Qwen3.5 AttnRes Transformers model classes.")

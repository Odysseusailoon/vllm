# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.activation_monitor import load_activation_monitor
from vllm.model_executor.models.interfaces import supports_eagle3
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import InputBatch


class ActivationMonitorRunner:
    def __init__(self, model: nn.Module, vllm_config: VllmConfig, device: torch.device):
        assert (cfg := vllm_config.activation_monitor_config) is not None
        if not supports_eagle3(model):
            raise ValueError(f"{type(model).__name__} does not expose aux states")
        hf = vllm_config.model_config.hf_text_config
        self.monitor = load_activation_monitor(
            cfg, hf.hidden_size, hf.num_hidden_layers, device
        )
        model.set_aux_hidden_state_layers(self.monitor.aux_layers)
        self.scored_req_ids: set[str] = set()

    def add_request(self, req_id: str, params: SamplingParams | None) -> None:
        if params and params.return_activation_scores:
            self.scored_req_ids.add(req_id)

    def remove_request(self, req_id: str) -> None:
        self.scored_req_ids.discard(req_id)

    def score(
        self, aux_hidden_states: list[torch.Tensor] | None, batch: InputBatch
    ) -> tuple[torch.Tensor, np.ndarray] | None:
        assert aux_hidden_states is not None
        if not self.scored_req_ids or self.scored_req_ids.isdisjoint(batch.req_ids):
            return None
        taps = [h[batch.logits_indices] for h in aux_hidden_states]
        return self.monitor(taps), batch.cu_num_logits_np

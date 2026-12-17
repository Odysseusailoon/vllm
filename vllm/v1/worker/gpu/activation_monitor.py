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
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    resolve_eagle3_aux_layers,
)


class ActivationMonitorRunner:
    def __init__(self, model: nn.Module, vllm_config: VllmConfig, device: torch.device):
        cfg = vllm_config.activation_monitor_config
        assert cfg is not None
        if not supports_eagle3(model):
            raise ValueError(f"{type(model).__name__} does not expose aux states")
        hf = vllm_config.model_config.hf_text_config
        self.monitor = load_activation_monitor(
            cfg, hf.hidden_size, hf.num_hidden_layers, device
        )
        layers = self.monitor.aux_layers
        drafter: list[int] | None = None
        spec_cfg = vllm_config.speculative_config
        if spec_cfg is not None and spec_cfg.uses_aux_hidden_states:
            drafter = sorted(set(resolve_eagle3_aux_layers(model, spec_cfg)))
            layers = tuple(sorted(set(layers) | set(drafter)))
        model.set_aux_hidden_state_layers(layers)
        idx = {layer: i for i, layer in enumerate(layers)}
        self.aux_layers = layers
        self.aux_indices = [idx[layer] for layer in self.monitor.aux_layers]
        self.drafter_aux_indices = (
            None if drafter is None else [idx[layer] for layer in drafter]
        )
        self.scored_req_ids: set[str] = set()

    def add_request(self, req_id: str, params: SamplingParams | None) -> None:
        if params and params.return_activation_scores:
            self.scored_req_ids.add(req_id)

    def remove_request(self, req_id: str) -> None:
        self.scored_req_ids.discard(req_id)

    def drafter_aux_hidden_states(
        self, aux_hidden_states: list[torch.Tensor] | None
    ) -> list[torch.Tensor] | None:
        if aux_hidden_states is None or self.drafter_aux_indices is None:
            return None
        return [aux_hidden_states[i] for i in self.drafter_aux_indices]

    def score(
        self, aux_hidden_states: list[torch.Tensor], input_batch: InputBatch
    ) -> tuple[torch.Tensor, np.ndarray] | None:
        if not self.scored_req_ids or not any(
            r in self.scored_req_ids for r in input_batch.req_ids
        ):
            return None
        idx = input_batch.logits_indices
        taps = [aux_hidden_states[i][idx] for i in self.aux_indices]
        return self.monitor(taps), input_batch.cu_num_logits_np

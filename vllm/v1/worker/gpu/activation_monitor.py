# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers import activation_monitor as am_layers
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.models.interfaces import supports_eagle3
from vllm.sampling_params import SamplingParams
from vllm.v1 import kv_cache_interface as kvi
from vllm.v1.attention import backend as attn_backend
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    resolve_eagle3_aux_layers,
    verify_supports_aux_hidden_states_over_pp,
)


def set_activation_monitor_aux_layers(
    model: nn.Module, vllm_config: VllmConfig
) -> tuple[list[int], list[int] | None]:
    assert (cfg := vllm_config.activation_monitor_config) is not None
    if not supports_eagle3(model):
        raise ValueError(f"{type(model).__name__} does not expose aux states")
    num_layers = vllm_config.model_config.hf_text_config.num_hidden_layers
    monitor_layers = tuple(sorted(cfg.spec.tap_layers(num_layers)))
    drafter: list[int] | None = None
    spec_cfg = vllm_config.speculative_config
    if spec_cfg is not None and spec_cfg.uses_aux_hidden_states:
        drafter = sorted(set(resolve_eagle3_aux_layers(model, spec_cfg)))
    layers = (
        monitor_layers
        if drafter is None
        else tuple(sorted(set(monitor_layers) | set(drafter)))
    )
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        verify_supports_aux_hidden_states_over_pp(model, "activation_monitor")
    model.set_aux_hidden_state_layers(layers)
    idx = {layer: i for i, layer in enumerate(layers)}
    return (
        [idx[layer] for layer in monitor_layers],
        None if drafter is None else [idx[layer] for layer in drafter],
    )


class _TokenStateBackend(attn_backend.AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "TOKEN_STATE"

    @staticmethod
    def get_impl_cls() -> type[attn_backend.AttentionImpl]:
        return attn_backend.AttentionImpl

    @staticmethod
    def get_builder_cls() -> type[attn_backend.AttentionMetadataBuilder]:
        return attn_backend.AttentionMetadataBuilder

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True


class TokenStateCacheLayer(AttentionLayerBase):
    def __init__(self, mem_size: int, prefix: str, cfg: VllmConfig) -> None:
        self.mem_size, self.prefix, self.block_size = mem_size, prefix, 0
        self.kv_cache = self.bt = self.slots = torch.tensor([])
        sfc = cfg.compilation_config.static_forward_context
        if prefix in sfc:
            raise ValueError(f"Duplicate layer name: {prefix}")
        sfc[prefix] = self

    def get_attn_backend(self) -> type[attn_backend.AttentionBackend]:
        return _TokenStateBackend

    def get_kv_cache_config(
        self, vllm_config: VllmConfig
    ) -> kvi.KVCacheLayerConfig:
        return FullAttentionManager.layer_config(kvi.TokenStateCacheSpec(
            block_size=vllm_config.cache_config.block_size, num_kv_heads=1,
            max_tp_shards=1, head_size=self.mem_size, dtype=torch.float32,
        ))

    def initialize(self, cfg: kvi.KVCacheConfig, tables: BlockTables) -> None:
        gid = next(i for i, g in enumerate(cfg.kv_cache_groups)
                   if self.prefix in g.kv_cache_specs)
        self.bt, self.slots = tables.input_block_tables[gid], tables.slot_mappings[gid]
        self.block_size = cfg.kv_cache_groups[gid].block_size


class ActivationMonitorRunner:
    def __init__(self, model: nn.Module, vllm_config: VllmConfig, device: torch.device):
        assert (cfg := vllm_config.activation_monitor_config) is not None
        self.aux_indices, self.drafter_aux_indices = set_activation_monitor_aux_layers(
            model, vllm_config
        )
        hf = vllm_config.model_config.hf_text_config
        self.monitor = am_layers.load_activation_monitor(
            cfg, hf.hidden_size, hf.num_hidden_layers, device
        )
        self.scored_req_ids: set[str] = set()
        self.state_layer = (
            TokenStateCacheLayer(self.monitor.memory_size, name, vllm_config)
            if isinstance(self.monitor, am_layers.MinGRUProbe)
            and (name := cfg.state_layer_name)
            else None
        )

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
        self, aux_hidden_states: list[torch.Tensor] | None, batch: InputBatch
    ) -> tuple[torch.Tensor, np.ndarray] | None:
        assert aux_hidden_states is not None
        ids = self.scored_req_ids
        want = bool(ids) and not ids.isdisjoint(batch.req_ids)
        if isinstance(self.monitor, am_layers.MinGRUProbe) and self.state_layer:
            st = self.state_layer
            assert st.block_size > 0
            out = self.monitor(
                aux_hidden_states[self.aux_indices[0]][: batch.num_tokens],
                st.kv_cache, st.bt, st.slots, batch.positions, batch.query_start_loc,
                batch.num_reqs, st.block_size, batch.logits_indices if want else None,
            )
            return None if out is None else (out, batch.cu_num_logits_np)
        if not want:
            return None
        taps = [aux_hidden_states[i][batch.logits_indices] for i in self.aux_indices]
        return self.monitor(taps), batch.cu_num_logits_np

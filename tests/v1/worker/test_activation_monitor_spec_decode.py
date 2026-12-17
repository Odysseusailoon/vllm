# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from vllm.config import ActivationMonitorConfig
from vllm.model_executor.models.interfaces import SupportsEagle3
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.activation_monitor import ActivationMonitorRunner


class _DummyModel(nn.Module, SupportsEagle3):
    def __init__(self, drafter_layers: tuple[int, ...]) -> None:
        super().__init__()
        self.drafter_layers = drafter_layers
        self.configured_layers: tuple[int, ...] = ()

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.configured_layers = layers

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.drafter_layers


def test_shared_aux_hidden_states_with_drafter(tmp_path):
    w1, w4 = torch.randn(1, 8), torch.randn(1, 8)
    save_file({"layers.1.weight": w1, "layers.4.weight": w4}, str(tmp_path / "p.st"))
    spec = {
        "weights": "p.st",
        "tap_ids": ["layer.4.input", "layer.1.input"],
        "outputs": [{"name": "a", "score_type": "logit"}],
    }
    (tmp_path / "config.json").write_text(json.dumps(spec))
    am_cfg = ActivationMonitorConfig(model=str(tmp_path))
    model = _DummyModel(drafter_layers=(6, 4, 2))
    vllm_cfg = SimpleNamespace(
        activation_monitor_config=am_cfg,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hidden_size=8, num_hidden_layers=8)
        ),
        speculative_config=SimpleNamespace(
            uses_aux_hidden_states=True, draft_model_config=None
        ),
    )
    runner = ActivationMonitorRunner(model, vllm_cfg, torch.device("cpu"))
    assert model.configured_layers == (1, 2, 4, 6)

    aux = [torch.randn(3, 8) for _ in range(4)]
    drafter_aux = runner.drafter_aux_hidden_states(aux)
    assert drafter_aux is not None and len(drafter_aux) == 3
    assert all(a is b for a, b in zip(drafter_aux, aux[1:]))
    batch = SimpleNamespace(
        req_ids=["r0"],
        logits_indices=torch.tensor([0, 2]),
        cu_num_logits_np=np.array([0, 2], dtype=np.int32),
    )
    assert runner.score(aux, batch) is None
    runner.add_request("r0", SamplingParams(return_activation_scores=True))
    out = runner.score(aux, batch)
    assert out is not None
    expected = aux[0][batch.logits_indices] @ w1.T + aux[2][batch.logits_indices] @ w4.T
    torch.testing.assert_close(out[0], expected)

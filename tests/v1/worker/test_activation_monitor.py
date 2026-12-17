# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
import torch
from safetensors.torch import save_file

from vllm.config import ActivationMonitorConfig
from vllm.model_executor.layers.activation_monitor import load_activation_monitor


def test_linear_probe_and_validation(tmp_path):
    torch.manual_seed(0)
    w1, w4, b = torch.randn(1, 8), torch.randn(1, 8), torch.randn(1)
    tensors = {"layers.1.weight": w1, "layers.4.weight": w4, "bias": b}
    save_file(tensors, str(tmp_path / "probe.safetensors"))
    cpu = torch.device("cpu")

    def make_config(tap_ids):
        data = {
            "weights": "probe.safetensors",
            "tap_ids": tap_ids,
            "outputs": [{"name": "a", "score_type": "logit"}],
        }
        (tmp_path / "config.json").write_text(json.dumps(data))
        return ActivationMonitorConfig(model=str(tmp_path))

    cfg = make_config(["model.final_residual", "layer.1.input"])
    monitor = load_activation_monitor(cfg, 8, 4, cpu)
    assert monitor.aux_layers == (1, 4)
    x1, x4 = torch.randn(3, 8), torch.randn(3, 8)
    torch.testing.assert_close(monitor([x1, x4]), x1 @ w1.T + x4 @ w4.T + b)
    assert cfg.compile_factors() != make_config(["layer.2.input"]).compile_factors()
    with pytest.raises(ValueError):
        load_activation_monitor(cfg, 16, 4, cpu)
    with pytest.raises(ValueError):
        load_activation_monitor(make_config(["layer.4.input"]), 8, 4, cpu)

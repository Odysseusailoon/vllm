# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from vllm.config import ActivationMonitorConfig
from vllm.model_executor.layers.activation_monitor import load_activation_monitor
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.activation_monitor import (
    ActivationMonitorRunner,
    set_activation_monitor_aux_layers,
)


class _DummyEagle3Model(EagleModelMixin, nn.Module, SupportsEagle3):
    def __init__(
        self, drafter_layers: tuple[int, ...], supports_pp: bool = False
    ) -> None:
        super().__init__()
        self.drafter_layers = drafter_layers
        self.configured_layers: tuple[int, ...] = ()
        self.supports_aux_hidden_states_over_pp = supports_pp

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        self.configured_layers = layers

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        return self.drafter_layers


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


def test_shared_aux_hidden_states_with_drafter_and_pp(tmp_path):
    w1, w4 = torch.randn(1, 8), torch.randn(1, 8)
    save_file({"layers.1.weight": w1, "layers.4.weight": w4}, str(tmp_path / "p.st"))
    spec = {
        "weights": "p.st",
        "tap_ids": ["layer.4.input", "layer.1.input"],
        "outputs": [{"name": "a", "score_type": "logit"}],
    }
    (tmp_path / "config.json").write_text(json.dumps(spec))
    vllm_cfg = SimpleNamespace(
        activation_monitor_config=ActivationMonitorConfig(model=str(tmp_path)),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(hidden_size=8, num_hidden_layers=8)
        ),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=SimpleNamespace(
            uses_aux_hidden_states=True, draft_model_config=None
        ),
    )
    model = _DummyEagle3Model(drafter_layers=(6, 4, 2))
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

    vllm_cfg.speculative_config.uses_aux_hidden_states = False
    no_aux_runner = ActivationMonitorRunner(model, vllm_cfg, torch.device("cpu"))
    assert no_aux_runner.drafter_aux_hidden_states(aux) is None

    vllm_cfg.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="pipeline parallelism"):
        set_activation_monitor_aux_layers(model, vllm_cfg)
    pp_model = _DummyEagle3Model(drafter_layers=(6, 4, 2), supports_pp=True)
    set_activation_monitor_aux_layers(pp_model, vllm_cfg)
    assert pp_model.configured_layers == (1, 4)


def test_mingru_probe_planning_and_same_step_hit(tmp_path):
    from torch.nn import functional as F

    from vllm.platforms import current_platform
    from vllm.v1 import kv_cache_interface as kvi
    from vllm.v1.core import kv_cache_planning as kcp
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager, MambaManager, SlidingWindowManager,
    )

    torch.manual_seed(0)
    h, f, m = 8, 4, 6
    w = {
        "input_norm.weight": torch.ones(h), "gru_norm.weight": torch.ones(f),
        "feature.weight": torch.randn(f, h), "feature.bias": torch.randn(f),
        "gate.weight": torch.randn(m, f),
        "gate.bias": torch.tensor([0.0, 0.0, 0.0, -20.0, -20.0, -20.0]),
        "candidate.weight": torch.randn(m, f), "candidate.bias": torch.randn(m),
        "readout.weight": torch.randn(2, m), "readout.bias": torch.randn(2),
    }
    save_file(w, str(tmp_path / "mg.st"))
    (tmp_path / "config.json").write_text(json.dumps({
        "architecture": "mingru", "weights": "mg.st", "tap_ids": ["layer.1.input"],
        "outputs": [{"name": f"s{i}", "score_type": "logit"} for i in range(2)],
    }))
    cfg = ActivationMonitorConfig(model=str(tmp_path))
    assert (cfg.state_layer_name or "").startswith("activation_monitor.state.")
    probe = load_activation_monitor(cfg, h, 4, torch.device("cpu"))
    assert probe.memory_size == m
    with pytest.raises(ValueError):
        load_activation_monitor(cfg, h + 1, 4, torch.device("cpu"))

    vcfg = SimpleNamespace(
        model_config=SimpleNamespace(supports_kv_cache_grouping=False),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: kvi.KVCacheLayout.BLNHC
        ),
    )
    b = kcp.DefaultKVCacheConfigBuilder()
    fs = kvi.AttentionSpec(
        block_size=4, num_kv_heads=2, head_size=8, dtype=torch.bfloat16
    )
    flc = FullAttentionManager.layer_config(fs)
    slc = FullAttentionManager.layer_config(kvi.TokenStateCacheSpec(
        block_size=4, num_kv_heads=1, head_size=m, dtype=torch.float32
    ))
    swa = SlidingWindowManager.layer_config(fs, sliding_window=8)
    mamba = MambaManager.layer_config(
        kvi.MambaSpec(shapes=((4, 4),), dtypes=(torch.float32,), block_size=4)
    )
    def plan(cfgs):
        return kcp.get_kv_cache_groups_from_builder(b, vcfg, cfgs)
    g1, g2 = plan({"f": flc, "st": slc}), plan({"f": flc, "s": swa, "st": slc})
    assert len(g1) == 1 and "st" in g1[0].kv_cache_specs
    assert len(g2) == 2 and "st" in g2[0].kv_cache_specs
    # PP: state layer lives only on the last stage after global grouping.
    g_pp = plan({"f0": flc, "f1": flc, "st": slc})
    assert "st" not in g_pp[0].for_layers(frozenset({"f0"})).kv_cache_specs
    assert "st" in g_pp[0].for_layers(frozenset({"f1", "st"})).kv_cache_specs
    with pytest.raises(ValueError):
        plan({"s": swa, "st": slc})
    with pytest.raises(NotImplementedError):
        plan({"f": flc, "m": mamba, "st": slc})

    pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=4)
    mgr = FullAttentionManager(
        g1[0], block_pool=pool, enable_caching=True,
        kv_cache_group_id=0, scheduler_block_size=4,
    )
    blk = pool.blocks[1]
    pool._unmaterialized_block_ids.add(blk.block_id)
    assert mgr.has_unmaterialized_hit([blk], 4)
    pool.new_step_starts()
    assert not mgr.has_unmaterialized_hit([blk], 4)

    if not current_platform.is_cuda_alike():
        return
    dev = torch.device("cuda")
    probe, x = probe.to(dev), torch.randn(6, h, device=dev)
    wd = {k: v.to(dev) for k, v in w.items()}
    u = F.rms_norm(
        F.gelu(F.linear(
            F.rms_norm(x, (h,), wd["input_norm.weight"], 1e-6),
            wd["feature.weight"], wd["feature.bias"],
        )),
        (f,), wd["gru_norm.weight"], 1e-6,
    )
    g = F.linear(u, wd["gate.weight"], wd["gate.bias"])
    c = F.linear(u, wd["candidate.weight"], wd["candidate.bias"])
    st, hs = torch.zeros(m, device=dev), []
    for t in range(6):
        z = torch.sigmoid(g[t])
        st = st + z * (torch.where(c[t] >= 0, c[t] + 0.5, torch.sigmoid(c[t])) - st)
        hs.append(st)
    exp = F.linear(torch.stack(hs), wd["readout.weight"], wd["readout.bias"])
    cache = torch.zeros(4, 2, 4, m, device=dev, dtype=torch.float32)[:, :1]
    bt = torch.tensor([[1, 2]], dtype=torch.int32, device=dev)
    q1 = torch.tensor([0, 5], dtype=torch.int32, device=dev)
    q2 = torch.tensor([0, 2], dtype=torch.int32, device=dev)
    # Step 1 updates state without readout and writes a rejected draft at slot 8.
    assert probe(
        torch.cat([x[:4], torch.full((1, h), 9.0, device=dev)]),
        cache, bt, torch.tensor([4, 5, 6, 7, 8], device=dev),
        torch.arange(5, device=dev), q1, 1, 4, None,
    ) is None
    # Step 2 resumes from slot(3)=7 across blocks and overwrites slot 8.
    out = probe(
        x[4:], cache, bt, torch.tensor([8, 9], device=dev),
        torch.tensor([4, 5], device=dev), q2, 1, 4, torch.arange(2, device=dev),
    )
    assert out is not None
    torch.testing.assert_close(out, exp[4:], atol=1e-5, rtol=1e-5)

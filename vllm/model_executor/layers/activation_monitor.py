# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import safetensors.torch
import torch
import torch.nn.functional as F
from torch import nn

from vllm.config.activation_monitor import ActivationMonitorConfig, ProbeSpec
from vllm.triton_utils import tl, triton


@triton.jit
def _mingru_scan_kernel(
    gc_ptr, st_ptr, slot_ptr, pos_ptr, qsl_ptr, bt_ptr,
    gc_st, blk_st, bt_st,
    mbs: tl.constexpr, cbs: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    start, end = tl.load(qsl_ptr + req), tl.load(qsl_ptr + req + 1)
    if start >= end or tl.load(slot_ptr + start) < 0:
        return
    d, s = tl.arange(0, BD), tl.load(pos_ptr + start).to(tl.int64)
    mask = d < D
    h = tl.zeros((BD,), dtype=tl.float32)
    if s > 0:
        p = s - 1
        ps = tl.load(bt_ptr + req * bt_st + p // mbs).to(tl.int64) * mbs + p % mbs
        po = (ps // cbs) * blk_st + (ps % cbs) * D + d
        h = tl.load(st_ptr + po, mask=mask, other=0.0).to(tl.float32)
    for row in range(start, end):
        slot = tl.load(slot_ptr + row).to(tl.int64)
        if slot >= 0:
            b = gc_ptr + row.to(tl.int64) * gc_st
            z = tl.sigmoid(tl.load(b + d, mask=mask, other=0.0).to(tl.float32))
            c = tl.load(b + D + d, mask=mask, other=0.0).to(tl.float32)
            h = h + z * (tl.where(c >= 0.0, c + 0.5, tl.sigmoid(c)) - h)
            tl.store(st_ptr + (slot // cbs) * blk_st + (slot % cbs) * D + d, h, mask)


class ActivationMonitor(nn.Module):
    def __init__(
        self,
        spec: ProbeSpec,
        weight: torch.Tensor,
        bias: torch.Tensor,
        aux_layers: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.spec = spec
        self.aux_layers = aux_layers
        self.register_buffer("weight", weight.float(), persistent=False)
        self.register_buffer("bias", bias.float(), persistent=False)

    @torch.inference_mode()
    def forward(self, aux_hidden_states: list[torch.Tensor]) -> torch.Tensor:
        with torch.autocast(aux_hidden_states[0].device.type, enabled=False):
            x = torch.stack(aux_hidden_states, dim=1).flatten(1).float()
            return torch.addmm(self.bias, x, self.weight)


class MinGRUProbe(nn.Module):
    def __init__(
        self, spec: ProbeSpec, tensors: dict[str, torch.Tensor],
        aux_layers: tuple[int, ...], hidden_size: int,
    ) -> None:
        super().__init__()
        self.spec, self.aux_layers = spec, aux_layers
        fw, gw = tensors.get("feature.weight"), tensors.get("gate.weight")
        fs = fw.shape[0] if fw is not None and fw.ndim == 2 else 0
        ms = gw.shape[0] if gw is not None and gw.ndim == 2 else 0
        no = len(spec.outputs)
        self.memory_size = ms
        req = {
            "input_norm.weight": (hidden_size,), "gru_norm.weight": (fs,),
            "feature.weight": (fs, hidden_size), "feature.bias": (fs,),
            "gate.weight": (ms, fs), "gate.bias": (ms,),
            "candidate.weight": (ms, fs), "candidate.bias": (ms,),
            "readout.weight": (no, ms), "readout.bias": (no,),
        }
        if not (fs and ms) or any(
            (t := tensors.get(k)) is None or tuple(t.shape) != s for k, s in req.items()
        ):
            raise ValueError("Invalid minGRU probe weights")
        for k in req:
            if not k.startswith(("gate.", "candidate.")):
                self.register_buffer(k.replace(".", "_"), tensors[k].float(), False)
        for p in ("weight", "bias"):
            cat = torch.cat([tensors[f"gate.{p}"], tensors[f"candidate.{p}"]])
            self.register_buffer(f"gru_{p}", cat.float(), False)

    @torch.inference_mode()
    def forward(
        self, x: torch.Tensor, cache: torch.Tensor, bt: torch.Tensor,
        slots: torch.Tensor, pos: torch.Tensor, qsl: torch.Tensor,
        num_reqs: int, block_size: int, logits_idx: torch.Tensor | None,
    ) -> torch.Tensor | None:
        cbs, d, eps = cache.shape[2], self.memory_size, self.spec.norm_eps
        assert cache.dtype == torch.float32 and cache.stride()[2:] == (d, 1)
        with torch.autocast(x.device.type, enabled=False):
            if num_reqs > 0:
                xf = F.rms_norm(x.float(), (x.shape[-1],), self.input_norm_weight, eps)
                f = F.gelu(F.linear(xf, self.feature_weight, self.feature_bias))
                u = F.rms_norm(f, (f.shape[-1],), self.gru_norm_weight, eps)
                gc = F.linear(u, self.gru_weight, self.gru_bias)
                _mingru_scan_kernel[(num_reqs,)](
                    gc, cache, slots, pos, qsl, bt,
                    gc.stride(0), cache.stride(0), bt.stride(0),
                    mbs=block_size, cbs=cbs, D=d, BD=triton.next_power_of_2(d),
                )
            if logits_idx is None:
                return None
            s = slots[logits_idx]
            return F.linear(
                cache[s // cbs, 0, s % cbs], self.readout_weight, self.readout_bias
            )


def load_activation_monitor(
    config: ActivationMonitorConfig,
    hidden_size: int,
    num_hidden_layers: int,
    device: torch.device,
) -> ActivationMonitor | MinGRUProbe:
    spec = config.spec
    aux_layers = tuple(sorted(spec.tap_layers(num_hidden_layers)))
    path = Path(config.model).expanduser() / spec.weights
    tensors = safetensors.torch.load_file(str(path))
    if spec.architecture == "mingru":
        return MinGRUProbe(spec, tensors, aux_layers, hidden_size).to(device)
    n_out = len(spec.outputs)
    bias = tensors.get("bias", torch.zeros(n_out, dtype=torch.float32))
    weights = [tensors.get(f"layers.{layer}.weight") for layer in aux_layers]
    if tuple(bias.shape) != (n_out,) or any(
        w is None or tuple(w.shape) != (n_out, hidden_size) for w in weights
    ):
        raise ValueError("Activation monitor weights do not match config or model")
    weight = torch.cat([w.t() for w in weights if w is not None])
    return ActivationMonitor(spec, weight, bias, aux_layers).to(device)

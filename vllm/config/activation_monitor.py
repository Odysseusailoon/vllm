# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
from pathlib import Path
from typing import Any, Literal

import msgspec
import pydantic
import regex as re

from vllm.config.utils import CompileFactors, config, get_compile_factors

_LAYER_TAP = re.compile(r"layer\.(\d+)\.input")


class ProbeOutput(msgspec.Struct, frozen=True):
    name: str
    score_type: str


class ProbeSpec(msgspec.Struct, frozen=True, kw_only=True):
    weights: str
    tap_ids: tuple[str, ...]
    outputs: tuple[ProbeOutput, ...]
    architecture: Literal["linear", "mingru"] = "linear"
    norm_eps: float = 1e-6

    def tap_layers(self, num_hidden_layers: int) -> tuple[int, ...]:
        layers: list[int] = []
        for tap in self.tap_ids:
            if tap == "model.final_residual":
                layers.append(num_hidden_layers)
            elif (m := _LAYER_TAP.fullmatch(tap)) and int(m[1]) < num_hidden_layers:
                layers.append(int(m[1]))
            else:
                raise ValueError(f"Invalid activation monitor tap: {tap!r}")
        if not layers or len(set(layers)) != len(layers):
            raise ValueError(f"Invalid activation monitor taps: {self.tap_ids}")
        return tuple(layers)


@config
class ActivationMonitorConfig:
    model: str = pydantic.Field(min_length=1)
    """Local probe directory containing `config.json` and safetensors weights."""

    def __post_init__(self) -> None:
        root = Path(self.model).expanduser()
        raw = (root / "config.json").read_bytes()
        self._spec = msgspec.json.decode(raw, type=ProbeSpec)
        if not self._spec.outputs:
            raise ValueError("Activation monitor needs at least one output")
        self._state_layer_name: str | None = None
        if self._spec.architecture == "mingru":
            if len(self._spec.tap_ids) != 1 or self._spec.norm_eps <= 0:
                raise ValueError("minGRU probe needs one tap and positive norm_eps")
            h = hashlib.sha256(raw + b"\0" + (root / self._spec.weights).read_bytes())
            self._state_layer_name = f"activation_monitor.state.{h.hexdigest()[:16]}"

    @property
    def spec(self) -> ProbeSpec:
        return self._spec

    @property
    def state_layer_name(self) -> str | None:
        return self._state_layer_name

    def verify_with_model_config(self, model_config: Any) -> None:
        self._spec.tap_layers(model_config.hf_text_config.num_hidden_layers)

    def compile_factors(self) -> CompileFactors:
        factors = get_compile_factors(self, {"model"})
        factors["tap_ids"] = list(self._spec.tap_ids)
        return factors

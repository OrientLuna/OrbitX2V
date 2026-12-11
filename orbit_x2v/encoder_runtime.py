"""Unified tight-VRAM transformer encoder runtime (`auto` / `nf4` / `int8` / `bf16` + layer streaming)."""

from __future__ import annotations

import importlib
import importlib.util
import logging
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

EncoderQuantMode = Literal["auto", "bf16", "int8", "nf4"]
ResolvedQuantMode = Literal["bf16", "int8", "nf4"]


@dataclass(frozen=True)
class QuantBackendStatus:
    """Availability report for external 4-bit quantization backends (`bitsandbytes` + `accelerate`)."""

    bnb_available: bool
    accelerate_available: bool
    reason: str = ""

    @property
    def nf4_ready(self) -> bool:
        return bool(self.bnb_available and self.accelerate_available)


def probe_bitsandbytes_support() -> QuantBackendStatus:
    """Safely inspect whether `accelerate`, `bitsandbytes`, and `BitsAndBytesConfig` work cleanly."""
    has_acc = importlib.util.find_spec("accelerate") is not None
    if importlib.util.find_spec("bitsandbytes") is None:
        return QuantBackendStatus(
            bnb_available=False,
            accelerate_available=has_acc,
            reason="bitsandbytes package not installed",
        )
    try:
        bnb = importlib.import_module("bitsandbytes")
        _ = getattr(bnb, "__version__", "unknown")
        transformers_mod = importlib.import_module("transformers")
        if getattr(transformers_mod, "BitsAndBytesConfig", None) is None:
            return QuantBackendStatus(
                bnb_available=False,
                accelerate_available=has_acc,
                reason="transformers.BitsAndBytesConfig missing",
            )
    except (ImportError, RuntimeError, OSError, AttributeError) as exc:
        return QuantBackendStatus(
            bnb_available=False,
            accelerate_available=has_acc,
            reason=f"bitsandbytes import/init failed: {exc}",
        )
    if not has_acc:
        return QuantBackendStatus(
            bnb_available=True,
            accelerate_available=False,
            reason="accelerate package not installed (required for bitsandbytes device_map)",
        )
    return QuantBackendStatus(bnb_available=True, accelerate_available=True, reason="ok")


def resolve_encoder_quant_mode(
    requested: EncoderQuantMode | str,
    *,
    vram_budget_gib: float,
    ram_budget_gib: float | None = None,
    device_type: str = "cuda",
    status: QuantBackendStatus | None = None,
) -> tuple[ResolvedQuantMode, str]:
    """Resolve effective encoder weight quantization mode with deterministic fallback."""
    req = str(requested or "auto").strip().lower()
    if req not in ("auto", "bf16", "int8", "nf4"):
        raise ValueError(f"Unsupported encoder quantization mode {requested!r}; expected 'auto', 'bf16', 'int8', or 'nf4'.")

    st = status if status is not None else probe_bitsandbytes_support()
    if req == "bf16":
        return "bf16", "explicit bf16 requested"
    if req == "int8":
        return "int8", "explicit zero-dependency INT8 weight-only requested"
    if req == "nf4":
        if device_type == "cuda" and st.nf4_ready:
            return "nf4", "explicit bitsandbytes NF4 4-bit requested"
        note = st.reason or ("CUDA required for NF4" if device_type != "cuda" else "nf4 unavailable")
        logger.warning("Requested NF4 quantization unavailable (%s); falling back to INT8 weight-only.", note)
        return "int8", f"fallback from nf4 ({note}) -> zero-dependency INT8 weight-only"

    # auto policy: prefer NF4 when tight CUDA VRAM + bnb ready, else zero-dep INT8 when VRAM/RAM constrained
    tight_vram_nf4 = device_type == "cuda" and float(vram_budget_gib) <= 10.5
    tight_vram_or_ram = float(vram_budget_gib) <= 12.0 or (ram_budget_gib is not None and float(ram_budget_gib) <= 24.0)
    if tight_vram_nf4 and st.nf4_ready:
        return "nf4", f"auto selected bitsandbytes NF4 for tight VRAM budget ({float(vram_budget_gib):.1f} GiB)"
    if tight_vram_or_ram:
        extra = f" (NF4 unavailable: {st.reason})" if tight_vram_nf4 and st.reason else ""
        return "int8", f"auto selected zero-dependency INT8 weight-only{extra}"
    return "bf16", "auto selected native BF16"


class Int8WeightOnlyLinear(nn.Module):
    """Zero-dependency per-output-channel symmetric INT8 weight-only Linear wrapper."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_q: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("weight_q", weight_q.to(dtype=torch.int8).contiguous())
        self.register_buffer("weight_scale", weight_scale.contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        scale_dtype: torch.dtype = torch.float16,
    ) -> "Int8WeightOnlyLinear":
        """Quantize an `nn.Linear` weight symmetrically per output channel to INT8."""
        w = linear.weight.detach()
        w_f = w.float()
        scale = (w_f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0).to(dtype=scale_dtype)
        q = torch.clamp((w_f / scale.float()).round(), -127, 127).to(dtype=torch.int8)
        bias = linear.bias.detach() if linear.bias is not None else None
        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            weight_q=q,
            weight_scale=scale,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_q.to(dtype=x.dtype) * self.weight_scale.to(dtype=x.dtype)
        b = self.bias.to(dtype=x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, dtype=int8"


def _tensor_nbytes(t: torch.Tensor | None) -> int:
    return int(t.numel() * t.element_size()) if t is not None else 0


def quantize_module_int8_weight_only(
    module: nn.Module,
    *,
    min_elements: int = 4096,
    skip_names: Sequence[str] = ("lm_head",),
    scale_dtype: torch.dtype = torch.float16,
) -> tuple[int, int]:
    """Recursively replace large `nn.Linear` children with `Int8WeightOnlyLinear` in-place."""
    replaced = 0
    bytes_saved = 0
    skip_set = set(skip_names)

    def _walk(parent: nn.Module, prefix: str) -> None:
        nonlocal replaced, bytes_saved
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if name in skip_set or full_name in skip_set:
                continue
            if isinstance(child, nn.Linear):
                if child.weight.numel() >= int(min_elements):
                    orig_b = _tensor_nbytes(child.weight)
                    qmod = Int8WeightOnlyLinear.from_linear(child, scale_dtype=scale_dtype)
                    new_b = _tensor_nbytes(qmod.weight_q) + _tensor_nbytes(qmod.weight_scale)
                    setattr(parent, name, qmod)
                    replaced += 1
                    bytes_saved += max(0, orig_b - new_b)
                continue
            _walk(child, full_name)

    _walk(module, "")
    return replaced, bytes_saved


@dataclass(frozen=True)
class EncoderStructure:
    """Resolved module hierarchy for generic transformer text/vision encoders."""

    layers: Sequence[nn.Module] | None
    resident_aux: tuple[nn.Module, ...]
    offload_aux: tuple[nn.Module, ...]
    embed_module: nn.Module | None
    inner_model: nn.Module
    family_hint: str


def resolve_transformer_encoder_parts(model: nn.Module) -> EncoderStructure:
    """Inspect VLM, decoder-only LLM, or encoder-only (T5/UMT5) layouts cleanly."""
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        lm = getattr(inner, "language_model", None)
        visual = getattr(inner, "visual", None)
        if isinstance(lm, nn.Module) and getattr(lm, "layers", None) is not None:
            res = tuple(
                m
                for attr in ("embed_tokens", "rotary_emb", "norm")
                if isinstance((m := getattr(lm, attr, None)), nn.Module)
            )
            off = (visual,) if isinstance(visual, nn.Module) else ()
            emb = getattr(lm, "embed_tokens", None)
            return EncoderStructure(
                layers=lm.layers,
                resident_aux=res,
                offload_aux=off,
                embed_module=emb if isinstance(emb, nn.Module) else inner,
                inner_model=inner,
                family_hint="multimodal_vlm",
            )
        if getattr(inner, "layers", None) is not None:
            res = tuple(
                m
                for attr in ("embed_tokens", "rotary_emb", "norm")
                if isinstance((m := getattr(inner, attr, None)), nn.Module)
            )
            off = (visual,) if isinstance(visual, nn.Module) else ()
            emb = getattr(inner, "embed_tokens", None)
            return EncoderStructure(
                layers=inner.layers,
                resident_aux=res,
                offload_aux=off,
                embed_module=emb if isinstance(emb, nn.Module) else inner,
                inner_model=inner,
                family_hint="decoder_lm",
            )

    enc = getattr(model, "encoder", None)
    if isinstance(enc, nn.Module) and getattr(enc, "block", None) is not None:
        res = tuple(
            m
            for m in (
                getattr(model, "shared", None),
                getattr(enc, "embed_tokens", None),
                getattr(enc, "final_layer_norm", None),
            )
            if isinstance(m, nn.Module)
        )
        emb = getattr(enc, "embed_tokens", None) or getattr(model, "shared", None) or enc
        return EncoderStructure(
            layers=enc.block,
            resident_aux=res,
            offload_aux=(),
            embed_module=emb if isinstance(emb, nn.Module) else enc,
            inner_model=enc,
            family_hint="seq2seq_encoder",
        )

    if getattr(model, "layers", None) is not None:
        res = tuple(
            m
            for attr in ("embed_tokens", "rotary_emb", "norm")
            if isinstance((m := getattr(model, attr, None)), nn.Module)
        )
        emb = getattr(model, "embed_tokens", None) or model
        return EncoderStructure(
            layers=model.layers,
            resident_aux=res,
            offload_aux=(),
            embed_module=emb if isinstance(emb, nn.Module) else model,
            inner_model=model,
            family_hint="decoder_lm",
        )

    if getattr(model, "block", None) is not None:
        res = tuple(
            m
            for attr in ("embed_tokens", "final_layer_norm")
            if isinstance((m := getattr(model, attr, None)), nn.Module)
        )
        emb = getattr(model, "embed_tokens", None) or model
        return EncoderStructure(
            layers=model.block,
            resident_aux=res,
            offload_aux=(),
            embed_module=emb if isinstance(emb, nn.Module) else model,
            inner_model=model,
            family_hint="seq2seq_encoder",
        )

    return EncoderStructure(
        layers=None,
        resident_aux=(),
        offload_aux=(),
        embed_module=model,
        inner_model=model,
        family_hint="generic",
    )


def _module_nbytes(mod: nn.Module) -> int:
    total = 0
    for p in mod.parameters():
        total += _tensor_nbytes(p)
    for b in mod.buffers():
        total += _tensor_nbytes(b)
    return total


class TightVramEncoderStreamer:
    """Accelerate-free layer-wise forward streamer for dense encoders/VLMs under tight VRAM."""

    def __init__(
        self,
        model: nn.Module,
        *,
        device: str | torch.device,
        vram_budget_gib: float,
        keep_layers: int | None = None,
        reserve_gib: float = 3.2,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.vram_budget_gib = float(vram_budget_gib)
        self.reserve_gib = float(reserve_gib)
        self.structure = resolve_transformer_encoder_parts(model)
        self._hook_handles: list[Any] = []
        self.keep_layers = 0
        self.streamed_layers = 0
        self._attached = False

        if keep_layers is not None:
            self._requested_keep_layers: int | None = max(0, int(keep_layers))
        else:
            self._requested_keep_layers = None

    def __enter__(self) -> "TightVramEncoderStreamer":
        self.attach()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def attach(self) -> None:
        if self._attached:
            return
        if self.device.type == "cpu":
            self._attached = True
            return

        layers = self.structure.layers
        if layers is None or len(layers) == 0:
            self.model.to(self.device)
            self._attached = True
            return

        for aux in self.structure.resident_aux:
            aux.to(self.device)

        n_layers = len(layers)
        if self._requested_keep_layers is not None:
            keep = min(n_layers, self._requested_keep_layers)
        else:
            layer_b = _module_nbytes(layers[0])
            per_layer_gib = max(0.05, float(layer_b) / (1024.0**3) * 1.05) if layer_b > 0 else 0.45
            usable_gib = max(0.0, self.vram_budget_gib - self.reserve_gib)
            min_keep = 2 if (n_layers >= 2 and self.vram_budget_gib >= 6.0) else 0
            keep = max(min_keep, min(n_layers, int(usable_gib / per_layer_gib)))

        self.keep_layers = int(keep)
        self.streamed_layers = max(0, n_layers - self.keep_layers)

        for i in range(self.keep_layers):
            layers[i].to(self.device)

        for i in range(self.keep_layers, n_layers):
            self._attach_offload_hooks(layers[i])

        for aux in self.structure.offload_aux:
            self._attach_offload_hooks(aux)

        self._attached = True

    def _attach_offload_hooks(self, mod: nn.Module) -> None:
        mod.to("cpu")

        def _pre(_m: nn.Module, _inputs: Any, *, _dev: torch.device = self.device) -> None:
            _m.to(_dev)

        def _post(_m: nn.Module, _inputs: Any, _output: Any) -> None:
            _m.to("cpu")

        self._hook_handles.append(mod.register_forward_pre_hook(_pre))
        self._hook_handles.append(mod.register_forward_hook(_post))

    def close(self) -> None:
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles.clear()
        self._attached = False


def build_bnb_nf4_kwargs(
    device_index: int = 0,
    *,
    vram_budget_gib: float = 8.0,
    ram_budget_gib: float | None = None,
) -> dict[str, Any]:
    """Build clean `from_pretrained` kwargs for `bitsandbytes` NF4 4-bit tight-VRAM loading."""
    from transformers import BitsAndBytesConfig

    cap_vram_gib = max(3, int(max(3.0, float(vram_budget_gib) - 1.5)))
    max_mem: dict[int | str, str] = {int(device_index): f"{cap_vram_gib}GiB"}
    if ram_budget_gib is not None and float(ram_budget_gib) > 0:
        max_mem["cpu"] = f"{max(4, int(float(ram_budget_gib) - 2.0))}GiB"

    return {
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        ),
        "device_map": {"": int(device_index)},
        "max_memory": max_mem,
        "low_cpu_mem_usage": True,
        "dtype": torch.bfloat16,
    }

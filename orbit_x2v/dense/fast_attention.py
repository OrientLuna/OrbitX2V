"""Zero-copy Triton SageAttention-FP8 runtime hook for Dense MiniMax-H3 DiT blocks."""

from __future__ import annotations

from contextlib import nullcontext
import types
from typing import Any

import torch


class DenseSageFP8Handle:
    """Reversible handle for Attention patches installed on a MiniMax-H3 diffusion model."""

    def __init__(self, patched: list[tuple[Any, Any]], *, min_seq_len: int) -> None:
        self._patched = patched
        self.min_seq_len = int(min_seq_len)

    @property
    def num_blocks(self) -> int:
        return len(self._patched)

    def uninstall(self) -> int:
        restored = 0
        for attn_mod, orig_forward in self._patched:
            if hasattr(attn_mod, "_orbit_sage_orig_forward"):
                delattr(attn_mod, "_orbit_sage_orig_forward")
            attn_mod.forward = orig_forward
            restored += 1
        self._patched.clear()
        return restored

    def __enter__(self) -> "DenseSageFP8Handle":
        return self

    def __exit__(self, *_: Any) -> None:
        self.uninstall()


def _supports_sage_fp8(device: torch.device, dtype: torch.dtype, head_dim: int) -> bool:
    if dtype != torch.bfloat16 or head_dim not in (64, 128):
        return False
    from ..backends.runtime import KernelDispatcher

    return KernelDispatcher.supports_sage_fp8(device)


def install_dense_sage_fp8(model_patcher: Any, *, min_seq_len: int = 512) -> DenseSageFP8Handle:
    """Install zero-copy Triton SageAttention-FP8 on `dm.blocks` without altering ComfyUI sources."""
    import comfy.model_management
    from ..fusion_kernels import triton_sage_fp8_full_attn

    ck_ops = None
    try:
        import comfy.quant_ops

        ck_ops = getattr(comfy.quant_ops, "ck", None)
    except Exception:
        ck_ops = None

    dm = model_patcher.model.diffusion_model if hasattr(model_patcher, "model") else model_patcher
    blocks = getattr(dm, "blocks", None)
    if blocks is None:
        return DenseSageFP8Handle([], min_seq_len=min_seq_len)

    patched: list[tuple[Any, Any]] = []
    min_s = max(0, int(min_seq_len))

    for blk in blocks:
        attn_mod = getattr(blk, "attn", None)
        if attn_mod is None or hasattr(attn_mod, "_orbit_sage_orig_forward"):
            continue
        if not all(hasattr(attn_mod, attr) for attr in ("qkv_proj", "q_norm", "k_norm", "out_proj", "heads", "head_dim")):
            continue
        orig_forward = attn_mod.forward

        def _make_forward(mod: Any, orig_fn: Any):
            def _sage_forward(self_attn: Any, x: torch.Tensor, rope_freqs: Any = None, transformer_options: dict[str, Any] = {}):
                s = int(x.shape[0])
                # Preserve gate_compress (Ref2VA), short sequences, non-NVIDIA/ROCm, and attn1 patches via original forward.
                if (
                    getattr(self_attn, "to_gate_compress", None) is not None
                    or s < min_s
                    or comfy.model_management.in_training
                    or (rope_freqs is not None and (ck_ops is None or not hasattr(ck_ops, "rms_rope_split_half_")))
                    or not _supports_sage_fp8(x.device, x.dtype, int(self_attn.head_dim))
                ):
                    return orig_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                patches_replace = transformer_options.get("patches_replace", {}) if isinstance(transformer_options, dict) else {}
                if patches_replace.get("attn1"):
                    return orig_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)

                from ..backends.runtime import get_device_runtime

                rt = get_device_runtime(x.device)
                with rt.device_context(x.device):
                    h = int(self_attn.heads)
                    d = int(self_attn.head_dim)
                    qkv = self_attn.qkv_proj(x)
                    q, k, v = qkv.split(h * d, dim=-1)
                    v_bshd = v.view(1, s, h, d)
                    if rope_freqs is not None:
                        q_bshd = q.view(1, s, h, d)
                        k_bshd = k.view(1, s, h, d)
                        qw = comfy.model_management.cast_to(self_attn.q_norm.weight, device=x.device)
                        kw = comfy.model_management.cast_to(self_attn.k_norm.weight, device=x.device)
                        rot = int(rope_freqs.shape[-3]) * 2
                        ck_ops.rms_rope_split_half_(
                            q_bshd, k_bshd, rope_freqs, qw, kw, epsilon=self_attn.q_norm.eps, rot_dim=rot
                        )
                    else:
                        q_bshd = self_attn.q_norm(q.view(1, s, h, d))
                        k_bshd = self_attn.k_norm(k.view(1, s, h, d))

                    out_bshd = triton_sage_fp8_full_attn(q_bshd, k_bshd, v_bshd)
                    return self_attn.out_proj(out_bshd.view(s, h * d))

            return types.MethodType(_sage_forward, mod)

        attn_mod._orbit_sage_orig_forward = orig_forward
        attn_mod.forward = _make_forward(attn_mod, orig_forward)
        patched.append((attn_mod, orig_forward))

    return DenseSageFP8Handle(patched, min_seq_len=min_s)

"""Cross-family Triton SageAttention-FP8 & Block-Sparse attention hook with structured telemetry."""

from __future__ import annotations

import time
import types
from typing import Any

import torch


def _cuda_peak_gib_for(device: torch.device | None) -> float:
    if not torch.cuda.is_available() or device is None or getattr(device, "type", None) != "cuda":
        return 0.0
    try:
        return round(max(torch.cuda.max_memory_allocated(device), torch.cuda.memory_allocated(device)) / float(1024**3), 3)
    except Exception:
        return 0.0


def _supports_sage_fp8(device: torch.device, dtype: torch.dtype, head_dim: int) -> bool:
    if dtype != torch.bfloat16 or head_dim not in (64, 128):
        return False
    from ..backends.runtime import KernelDispatcher

    return KernelDispatcher.supports_sage_fp8(device)


class DenseSageFP8Handle:
    """Reversible handle for fast attention patches (`optimized_attention_override` or `dm.blocks.attn`)."""

    def __init__(
        self,
        patched: list[tuple[Any, Any]] | None = None,
        *,
        min_seq_len: int = 512,
        backend: str = "sage_fp8",
        keep_ratio: float = 0.5,
        override_target: dict[str, Any] | None = None,
        prev_override: Any = None,
        override_fn: Any = None,
        patched_block_count: int = 0,
        static_fallback: str = "none",
    ) -> None:
        self._patched = patched if patched is not None else []
        self.min_seq_len = int(min_seq_len)
        self.backend = str(backend)
        self.keep_ratio = float(keep_ratio)
        self._override_target = override_target
        self._prev_override = prev_override
        self._override_fn = override_fn
        self._patched_block_count = int(patched_block_count or len(self._patched))
        self.static_fallback = str(static_fallback or "none")
        self.fast_calls: int = 0
        self.fallback_calls: int = 0
        self.fallback_reasons: dict[str, int] = {}
        self._t0 = time.perf_counter()
        self._device: torch.device | None = None
        self._perf_emitted = False
        self.last_perf_line: str = ""

    @property
    def num_blocks(self) -> int:
        return self._patched_block_count

    def _record_fast(self, device: torch.device | None) -> None:
        self.fast_calls += 1
        if self._device is None and getattr(device, "type", None) == "cuda":
            self._device = device

    def _record_fallback(self, reason: str, device: torch.device | None = None) -> None:
        self.fallback_calls += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        if self._device is None and getattr(device, "type", None) == "cuda":
            self._device = device

    def emit_perf_summary(self, *, stdout: bool | None = None) -> str:
        from ..perf_telemetry import emit_perf_line

        fast_path = self.fast_calls > 0 and self.static_fallback == "none"
        if self.static_fallback != "none":
            fb = self.static_fallback
        elif self.fast_calls > 0 and self.fallback_reasons:
            dominant = max(self.fallback_reasons.items(), key=lambda kv: kv[1])[0]
            fb = f"partial:{dominant}"
        elif self.fast_calls == 0 and self.fallback_reasons:
            fb = max(self.fallback_reasons.items(), key=lambda kv: kv[1])[0]
        elif self.fast_calls == 0:
            fb = "no_calls_recorded"
        else:
            fb = "none"

        elapsed_s = round(max(0.0, time.perf_counter() - self._t0), 3)
        peak_gib = _cuda_peak_gib_for(self._device)
        line = emit_perf_line(
            "attention",
            fast_path=fast_path,
            backend=self.backend if fast_path else f"{self.backend}->exact_sdpa",
            fallback=fb,
            patched_blocks=self.num_blocks,
            fast_calls=self.fast_calls,
            fallback_calls=self.fallback_calls,
            peak_vram_gib=peak_gib,
            elapsed_s=elapsed_s,
            stdout=stdout,
        )
        self.last_perf_line = line
        self._perf_emitted = True
        return line

    def uninstall(self) -> int:
        restored = 0
        try:
            if not self._perf_emitted and (
                self.fast_calls > 0 or self.fallback_calls > 0 or self.static_fallback != "none"
            ):
                self.emit_perf_summary()
        finally:
            if self._override_target is not None:
                cur = self._override_target.get("optimized_attention_override")
                if cur is self._override_fn:
                    if self._prev_override is not None:
                        self._override_target["optimized_attention_override"] = self._prev_override
                    else:
                        self._override_target.pop("optimized_attention_override", None)
                    restored += max(1, self._patched_block_count)
                self._override_target = None
                self._override_fn = None
            self._prev_override = None
            self._device = None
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


DenseFastAttentionHandle = DenseSageFP8Handle


def _count_attention_blocks(dm: Any) -> int:
    total = 0
    for attr in ("blocks", "transformer_blocks", "double_blocks", "single_blocks"):
        c = getattr(dm, attr, None)
        if c is not None and hasattr(c, "__len__"):
            total += len(c)
    return total


def _has_vsa_gate_compress(dm: Any) -> bool:
    blocks = getattr(dm, "blocks", None)
    if blocks is None:
        return False
    for blk in blocks:
        attn = getattr(blk, "attn", None)
        if attn is not None and (
            getattr(attn, "to_gate_compress", None) is not None
            or getattr(attn, "vsa_gate", None) is not None
        ):
            return True
    return False


def _has_comfy_preferred_attention(dm: Any) -> bool:
    for attr in ("blocks", "transformer_blocks", "double_blocks", "single_blocks"):
        c = getattr(dm, attr, None)
        if c is None:
            continue
        for blk in c:
            for sub_name in ("attn", "attn1", "self_attn"):
                sub = getattr(blk, sub_name, None)
                ca = getattr(sub, "comfy_attention", None)
                if getattr(ca, "function", None) is not None:
                    return True
    return False


def _run_fast_attn_op(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    v_bshd: torch.Tensor,
    *,
    backend: str,
    keep_ratio: float,
) -> torch.Tensor:
    from ..fusion_kernels import triton_block_sparse_bf16_attn, triton_sage_fp8_full_attn

    if backend == "block_sparse":
        return triton_block_sparse_bf16_attn(q_bshd, k_bshd, v_bshd, keep_ratio=keep_ratio)
    return triton_sage_fp8_full_attn(q_bshd, k_bshd, v_bshd)


def install_dense_sage_fp8(
    model_patcher: Any,
    *,
    min_seq_len: int = 512,
    backend: str = "sage_fp8",
    keep_ratio: float = 0.5,
    skip_vsa_distilled: bool = True,
) -> DenseSageFP8Handle:
    """Install cross-family Triton fast attention (`sage_fp8` or opt-in `block_sparse`) on ComfyUI models."""
    if backend not in ("sage_fp8", "block_sparse"):
        raise ValueError(f"Unsupported attention backend {backend!r}; expected 'sage_fp8' or 'block_sparse'")

    min_s = max(0, int(min_seq_len))
    kr = float(keep_ratio)
    dm = model_patcher.model.diffusion_model if hasattr(model_patcher, "model") else model_patcher
    n_blocks = _count_attention_blocks(dm)

    # Path 1: Cross-family ComfyUI ModelPatcher override (covers MiniMax-H3, LTX-2.5, Wan2.2).
    model_options = getattr(model_patcher, "model_options", None)
    if isinstance(model_options, dict):
        prior_handle = getattr(model_patcher, "_orbit_sage_handle", None)
        if prior_handle is not None and callable(getattr(prior_handle, "uninstall", None)):
            prior_handle.uninstall()
        if skip_vsa_distilled and backend == "sage_fp8" and _has_vsa_gate_compress(dm):
            h_vsa = DenseSageFP8Handle(
                min_seq_len=min_s,
                backend=backend,
                keep_ratio=kr,
                patched_block_count=n_blocks,
                static_fallback="vsa_gate_active",
            )
            model_patcher._orbit_sage_handle = h_vsa
            return h_vsa
        if _has_comfy_preferred_attention(dm):
            return DenseSageFP8Handle(
                min_seq_len=min_s,
                backend=backend,
                keep_ratio=kr,
                patched_block_count=n_blocks,
                static_fallback="comfy_attention_active",
            )
        t_opts = model_options.setdefault("transformer_options", {})
        prev_override = t_opts.get("optimized_attention_override")
        handle = DenseSageFP8Handle(
            min_seq_len=min_s,
            backend=backend,
            keep_ratio=kr,
            override_target=t_opts,
            prev_override=prev_override,
            patched_block_count=n_blocks,
        )

        def _orbit_attn_override(
            orig_func: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            heads: int,
            mask: Any = None,
            attn_precision: Any = None,
            skip_reshape: bool = False,
            skip_output_reshape: bool = False,
            **kwargs: Any,
        ) -> torch.Tensor:
            if callable(prev_override):
                handle._record_fallback("prev_override_chained", q.device if isinstance(q, torch.Tensor) else None)
                return prev_override(
                    orig_func,
                    q,
                    k,
                    v,
                    heads,
                    mask=mask,
                    attn_precision=attn_precision,
                    skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )

            def _delegate(reason: str) -> torch.Tensor:
                handle._record_fallback(reason, q.device if isinstance(q, torch.Tensor) else None)
                return orig_func(
                    q,
                    k,
                    v,
                    heads,
                    mask=mask,
                    attn_precision=attn_precision,
                    skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape,
                    **kwargs,
                )

            topts = kwargs.get("transformer_options")
            if isinstance(topts, dict):
                pr = topts.get("patches_replace")
                if isinstance(pr, dict) and pr.get("attn1"):
                    return _delegate("patches_replace")
            if mask is not None:
                return _delegate("masked_attn")
            if kwargs.get("is_causal", False):
                return _delegate("causal_attn")
            if kwargs.get("enable_gqa", False) or kwargs.get("scale") is not None:
                return _delegate("custom_scale_or_gqa")
            if not isinstance(q, torch.Tensor) or not isinstance(k, torch.Tensor) or not isinstance(v, torch.Tensor):
                return _delegate("non_tensor_qkv")
            if q.shape != k.shape or q.shape != v.shape:
                return _delegate("cross_attn")

            h_int = int(heads)
            if skip_reshape:
                if q.ndim != 4:
                    return _delegate("unexpected_ndim")
                b_int, q_heads, seq_len, d_int = (int(x) for x in q.shape)
                if q_heads != h_int:
                    return _delegate("head_mismatch")
                q_bshd = q.transpose(1, 2)
                k_bshd = k.transpose(1, 2)
                v_bshd = v.transpose(1, 2)
            else:
                if q.ndim != 3:
                    return _delegate("unexpected_ndim")
                b_int, seq_len, inner = (int(x) for x in q.shape)
                if h_int <= 0 or inner % h_int != 0:
                    return _delegate("head_mismatch")
                d_int = inner // h_int
                q_bshd = q.view(b_int, seq_len, h_int, d_int)
                k_bshd = k.view(b_int, seq_len, h_int, d_int)
                v_bshd = v.view(b_int, seq_len, h_int, d_int)

            if seq_len < min_s:
                return _delegate("short_seq")
            if d_int not in (64, 128):
                return _delegate("unsupported_head_dim")
            if q.dtype != torch.bfloat16 or not _supports_sage_fp8(q.device, q.dtype, d_int):
                return _delegate("unsupported_device_or_dtype")

            from ..backends.runtime import get_device_runtime

            rt = get_device_runtime(q.device)
            with rt.device_context(q.device):
                out_bshd = _run_fast_attn_op(q_bshd, k_bshd, v_bshd, backend=backend, keep_ratio=kr)
                handle._record_fast(q.device)
            if skip_output_reshape:
                return out_bshd.transpose(1, 2).contiguous()
            return out_bshd.reshape(b_int, seq_len, h_int * d_int)

        handle._override_fn = _orbit_attn_override
        t_opts["optimized_attention_override"] = _orbit_attn_override
        model_patcher._orbit_sage_handle = handle
        return handle

    # Path 2: Legacy dm.blocks[i].attn hook fallback for raw module objects without ModelPatcher.model_options.
    try:
        import comfy.model_management as mm  # type: ignore
    except ImportError:
        mm = None

    ck_ops = None
    try:
        import comfy.quant_ops  # type: ignore

        ck_ops = getattr(comfy.quant_ops, "ck", None)
    except Exception:
        ck_ops = None

    blocks = getattr(dm, "blocks", None)
    if blocks is None:
        return DenseSageFP8Handle([], min_seq_len=min_s, backend=backend, keep_ratio=kr, static_fallback="no_blocks")

    patched: list[tuple[Any, Any]] = []
    handle = DenseSageFP8Handle(patched, min_seq_len=min_s, backend=backend, keep_ratio=kr)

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
                has_vsa_gate = (
                    getattr(self_attn, "to_gate_compress", None) is not None
                    or getattr(self_attn, "vsa_gate", None) is not None
                )
                if has_vsa_gate and (skip_vsa_distilled or backend == "block_sparse"):
                    handle._record_fallback("vsa_gate_active", x.device)
                    return orig_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                if s < min_s:
                    handle._record_fallback("short_seq", x.device)
                    return orig_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                in_training = bool(getattr(mm, "in_training", False)) if mm is not None else False
                if in_training or (
                    rope_freqs is not None and (ck_ops is None or not hasattr(ck_ops, "rms_rope_split_half_"))
                ):
                    handle._record_fallback("rope_or_training_guard", x.device)
                    return orig_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                if not _supports_sage_fp8(x.device, x.dtype, int(self_attn.head_dim)):
                    handle._record_fallback("unsupported_device_or_dtype", x.device)
                    return orig_fn(x, rope_freqs=rope_freqs, transformer_options=transformer_options)
                patches_replace = transformer_options.get("patches_replace", {}) if isinstance(transformer_options, dict) else {}
                if patches_replace.get("attn1"):
                    handle._record_fallback("patches_replace", x.device)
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
                        qw = mm.cast_to(self_attn.q_norm.weight, device=x.device) if mm is not None else self_attn.q_norm.weight.to(x.device)
                        kw = mm.cast_to(self_attn.k_norm.weight, device=x.device) if mm is not None else self_attn.k_norm.weight.to(x.device)
                        rot = int(rope_freqs.shape[-3]) * 2
                        ck_ops.rms_rope_split_half_(
                            q_bshd, k_bshd, rope_freqs, qw, kw, epsilon=self_attn.q_norm.eps, rot_dim=rot
                        )
                    else:
                        q_bshd = self_attn.q_norm(q.view(1, s, h, d))
                        k_bshd = self_attn.k_norm(k.view(1, s, h, d))

                    out_bshd = _run_fast_attn_op(q_bshd, k_bshd, v_bshd, backend=backend, keep_ratio=kr)
                    handle._record_fast(x.device)
                    return self_attn.out_proj(out_bshd.view(s, h * d))

            return types.MethodType(_sage_forward, mod)

        attn_mod._orbit_sage_orig_forward = orig_forward
        attn_mod.forward = _make_forward(attn_mod, orig_forward)
        patched.append((attn_mod, orig_forward))

    handle._patched_block_count = len(patched)
    return handle

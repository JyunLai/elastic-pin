"""Static KV Cache + CUDA Graph single-token decode engine for full-resident models.

Eliminates per-layer Python and HuggingFace framework launch overhead during
autoregressive decoding while preserving bit-exact logits against eager DynamicCache.
Designed to pair with ``MoEExpertSlabCache`` in full-resident NF4 mode (or any
CUDA-resident HuggingFace CausalLM supporting ``StaticCache``).
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn


@dataclass
class CUDAGraphDecodeResult:
    """Timing and token output summary from ``CUDAGraphDecoder.generate``."""

    token_ids: List[int]
    prompt_tokens: int
    generated_tokens: int
    ttft_ms: float
    decode_ms: float
    tok_per_s: float


def reset_static_cache(static_cache) -> None:
    """Reset a HuggingFace StaticCache in-place without changing tensor addresses."""
    if hasattr(static_cache, "reset") and callable(static_cache.reset):
        static_cache.reset()
        return
    layers = getattr(static_cache, "layers", None)
    if layers is not None:
        for layer in layers:
            if hasattr(layer, "reset") and callable(layer.reset):
                layer.reset()
            else:
                if getattr(layer, "is_initialized", False):
                    layer.keys.zero_()
                    layer.values.zero_()
                if hasattr(layer, "cumulative_length"):
                    if isinstance(layer.cumulative_length, int):
                        layer.cumulative_length = 0
                    else:
                        layer.cumulative_length.zero_()
    elif hasattr(static_cache, "key_cache"):
        for k, v in zip(static_cache.key_cache, static_cache.value_cache):
            k.zero_()
            v.zero_()


def _sample_next_token(logits_2d: torch.Tensor, temperature: float, top_p: float) -> torch.Tensor:
    """Sample a single token id of shape (1, 1) on GPU from (1, vocab) logits."""
    scaled = logits_2d.float() / max(temperature, 1e-6)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        remove = cumprobs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        picked = torch.multinomial(probs, num_samples=1)
        return sorted_indices.gather(-1, picked)
    probs = torch.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class CUDAGraphDecoder:
    """Reusable CUDA Graph single-token decoder backed by HuggingFace ``StaticCache``.

    Captures the decode step once (at a fixed ``max_cache_len``) and can serve
    arbitrary prompts of varying lengths without re-capturing by resetting the
    StaticCache in-place before each eager prefill.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        max_cache_len: int = 512,
        moe_cache: Optional[object] = None,
        device: Optional[str | torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        warmup_steps: int = 3,
    ):
        if max_cache_len < 4:
            raise ValueError(f"max_cache_len must be >= 4, got {max_cache_len}")

        if moe_cache is not None:
            is_preloaded = bool(getattr(moe_cache, "_is_fully_preloaded", False))
            is_contig = bool(getattr(moe_cache, "_is_contiguous_vram", False))
            if not (is_preloaded and is_contig):
                raise ValueError(
                    "CUDAGraphDecoder requires a fully preloaded contiguous VRAM MoE cache "
                    "(preload_if_fits=True); 3-tier dynamic offloading cannot be captured in a static CUDA graph."
                )

        first_param = next(model.parameters())
        self.device = torch.device(device) if device is not None else first_param.device
        if self.device.type != "cuda":
            raise ValueError(f"CUDAGraphDecoder requires a CUDA device, got {self.device}")
        self.dtype = dtype if dtype is not None else first_param.dtype

        self.model = model
        self.model.eval()
        self.moe_cache = moe_cache
        self.max_cache_len = int(max_cache_len)
        self._warmup_steps = max(2, int(warmup_steps))
        self._closed = False
        self._cur_pos = 0
        self.total_replays = 0

        # Detect HuggingFace transformers 5.x (`cache=`) vs 4.x (`past_key_values=`)
        inner = getattr(model, "model", model)
        inner_params = inspect.signature(inner.forward).parameters
        self._cache_kwarg = "cache" if "cache" in inner_params else "past_key_values"

        # Allocate StaticCache compatible with both transformers 4.x and 5.x
        from transformers.cache_utils import StaticCache

        sc_params = inspect.signature(StaticCache.__init__).parameters
        if "max_batch_size" in sc_params:
            self.static_cache = StaticCache(
                config=model.config,
                max_batch_size=1,
                max_cache_len=self.max_cache_len,
                device=self.device,
                dtype=self.dtype,
            )
        else:
            self.static_cache = StaticCache(
                config=model.config,
                max_cache_len=self.max_cache_len,
            )

        # Static GPU I/O buffers preserved across graph replays
        self._static_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._static_pos = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        self._kv_arange = torch.arange(
            self.max_cache_len, dtype=torch.long, device=self.device
        ).view(1, 1, 1, self.max_cache_len)

        attn_impl = getattr(model.config, "_attn_implementation", "sdpa")
        self._use_additive_mask = attn_impl == "eager"
        if self._use_additive_mask:
            self._mask_zero = torch.zeros((), dtype=self.dtype, device=self.device)
            self._mask_neg_inf = torch.tensor(
                torch.finfo(self.dtype).min, dtype=self.dtype, device=self.device
            )
            self._static_mask = torch.zeros(
                (1, 1, 1, self.max_cache_len), dtype=self.dtype, device=self.device
            )
            self._static_mask_bool = torch.zeros(
                (1, 1, 1, self.max_cache_len), dtype=torch.bool, device=self.device
            )
        else:
            self._static_mask = torch.zeros(
                (1, 1, 1, self.max_cache_len), dtype=torch.bool, device=self.device
            )

        # Per-replay expert call accounting for MoEExpertSlabCache telemetry
        self._experts_per_step = 0
        if self.moe_cache is not None:
            n_layers = int(getattr(model.config, "num_hidden_layers", 0))
            top_k = int(getattr(model.config, "num_experts_per_tok", 0))
            self._experts_per_step = n_layers * top_k

        self._needs_cache_pos_kwarg = False
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._g_logits: Optional[torch.Tensor] = None
        self._g_next: Optional[torch.Tensor] = None
        self._capture()

    def _call_model(self, **kwargs):
        cache_obj = kwargs.pop("cache_obj")
        kwargs[self._cache_kwarg] = cache_obj
        return self.model(**kwargs)

    def _graph_step_body(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._use_additive_mask:
            torch.le(self._kv_arange, self._static_pos.view(1, 1, 1, 1), out=self._static_mask_bool)
            torch.where(
                self._static_mask_bool,
                self._mask_zero,
                self._mask_neg_inf,
                out=self._static_mask,
            )
        else:
            torch.le(self._kv_arange, self._static_pos.view(1, 1, 1, 1), out=self._static_mask)

        call_kw = dict(
            input_ids=self._static_tok,
            position_ids=self._static_pos,
            attention_mask=self._static_mask,
            cache_obj=self.static_cache,
            use_cache=True,
        )
        if self._needs_cache_pos_kwarg:
            call_kw["cache_position"] = self._static_pos.view(-1)

        out = self._call_model(**call_kw)
        self._static_pos.add_(1)
        logits = out.logits
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        return logits, next_tok

    def _snapshot_moe_stats(self):
        if self.moe_cache is None:
            return None
        return (
            self.moe_cache._stat_total_calls,
            self.moe_cache._stat_tier1_hits,
        )

    def _restore_moe_stats(self, snap) -> None:
        if self.moe_cache is None or snap is None:
            return
        self.moe_cache._stat_total_calls, self.moe_cache._stat_tier1_hits = snap

    def _capture(self) -> None:
        snap = self._snapshot_moe_stats()
        try:
            # 1. Lazy-initialize StaticCache tensors & Triton JIT on default stream before capture
            self._static_tok.zero_()
            self._static_pos.zero_()
            with torch.no_grad():
                _ = self._call_model(
                    input_ids=self._static_tok,
                    position_ids=self._static_pos,
                    cache_obj=self.static_cache,
                    use_cache=True,
                )
            layers = getattr(self.static_cache, "layers", None)
            if layers:
                self._needs_cache_pos_kwarg = not hasattr(layers[0], "cumulative_length")
            else:
                self._needs_cache_pos_kwarg = True

            # 2. Warmup on side stream (required by PyTorch CUDA Graph capture rules)
            reset_static_cache(self.static_cache)
            self._static_pos.zero_()
            cap_stream = torch.cuda.Stream(device=self.device)
            cap_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(cap_stream), torch.no_grad():
                for _ in range(self._warmup_steps):
                    _ = self._graph_step_body()
            torch.cuda.current_stream(self.device).wait_stream(cap_stream)
            torch.cuda.synchronize(self.device)

            # 3. Capture static decode graph
            reset_static_cache(self.static_cache)
            self._static_pos.zero_()
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph), torch.no_grad():
                self._g_logits, self._g_next = self._graph_step_body()
            torch.cuda.synchronize(self.device)

            # 4. Leave cache clean and ready for first real prefill
            reset_static_cache(self.static_cache)
            self._cur_pos = 0
        finally:
            self._restore_moe_stats(snap)

    def reset(self) -> None:
        """Reset KV cache state in-place for a new prompt (no graph recapture needed)."""
        if self._closed:
            raise RuntimeError("CUDAGraphDecoder is closed")
        reset_static_cache(self.static_cache)
        self._cur_pos = 0

    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Reset cache, run eager prefill for a prompt of shape (1, L), and return last-token logits."""
        if self._closed:
            raise RuntimeError("CUDAGraphDecoder is closed")
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"Expected input_ids shape (1, seq_len), got {tuple(input_ids.shape)}")
        prompt_len = int(input_ids.shape[1])
        if prompt_len < 1 or prompt_len >= self.max_cache_len:
            raise ValueError(
                f"Prompt length {prompt_len} out of bounds for max_cache_len={self.max_cache_len}"
            )
        if input_ids.device != self.device:
            input_ids = input_ids.to(self.device)

        self.reset()
        call_kw = dict(input_ids=input_ids, cache_obj=self.static_cache, use_cache=True)
        if self._needs_cache_pos_kwarg:
            call_kw["cache_position"] = torch.arange(prompt_len, dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self._call_model(**call_kw)
        self._cur_pos = prompt_len
        self._static_pos.fill_(prompt_len)
        return out.logits[:, -1:, :]

    def step(self, token_id: torch.Tensor) -> torch.Tensor:
        """Replay the captured decode graph for one token and return static logits view (1, 1, vocab)."""
        if self._closed or self._graph is None:
            raise RuntimeError("CUDAGraphDecoder is closed")
        if self._cur_pos >= self.max_cache_len:
            raise ValueError(
                f"Sequence length reached max_cache_len={self.max_cache_len}"
            )
        self._static_tok.copy_(token_id.view(1, 1))
        self._graph.replay()
        self._cur_pos += 1
        self.total_replays += 1
        if self.moe_cache is not None and self._experts_per_step > 0:
            self.moe_cache._stat_total_calls += self._experts_per_step
            self.moe_cache._stat_tier1_hits += self._experts_per_step
        return self._g_logits

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        eos_token_id: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        sync_per_step: bool = True,
    ) -> CUDAGraphDecodeResult:
        """Run eager prefill + CUDA Graph autoregressive decode for ``max_new_tokens``."""
        if max_new_tokens <= 0:
            return CUDAGraphDecodeResult([], int(input_ids.shape[1]), 0, 0.0, 0.0, 0.0)
        prompt_len = int(input_ids.shape[1])
        if prompt_len + max_new_tokens > self.max_cache_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) "
                f"exceeds max_cache_len ({self.max_cache_len})"
            )

        torch.cuda.synchronize(self.device)
        t_pre = time.perf_counter()
        last_logits = self.prefill(input_ids)
        if temperature <= 0.0:
            first_tok = last_logits.argmax(dim=-1)
        else:
            first_tok = _sample_next_token(last_logits[:, -1, :], temperature, top_p)
        self._static_tok.copy_(first_tok)
        torch.cuda.synchronize(self.device)
        ttft_ms = (time.perf_counter() - t_pre) * 1000.0

        greedy = temperature <= 0.0
        n_decode_steps = max_new_tokens - 1

        if n_decode_steps == 0:
            return CUDAGraphDecodeResult(
                token_ids=[int(first_tok.item())],
                prompt_tokens=prompt_len,
                generated_tokens=1,
                ttft_ms=ttft_ms,
                decode_ms=0.0,
                tok_per_s=0.0,
            )

        if sync_per_step or eos_token_id is not None:
            first_id = int(first_tok.item())
            gen_ids = [first_id]
            if eos_token_id is not None and first_id == eos_token_id:
                return CUDAGraphDecodeResult(gen_ids, prompt_len, 1, ttft_ms, 0.0, 0.0)

            torch.cuda.synchronize(self.device)
            t_dec = time.perf_counter()
            steps_done = 0
            for _ in range(n_decode_steps):
                self._graph.replay()
                self._cur_pos += 1
                self.total_replays += 1
                steps_done += 1
                if greedy:
                    self._static_tok.copy_(self._g_next)
                else:
                    sampled = _sample_next_token(self._g_logits[:, -1, :], temperature, top_p)
                    self._static_tok.copy_(sampled)
                tid = int(self._static_tok.item())
                gen_ids.append(tid)
                if eos_token_id is not None and tid == eos_token_id:
                    break
            torch.cuda.synchronize(self.device)
            dec_s = time.perf_counter() - t_dec
        else:
            out_gpu = torch.empty((max_new_tokens,), dtype=torch.long, device=self.device)
            out_gpu[0].copy_(first_tok.view(()))
            torch.cuda.synchronize(self.device)
            t_dec = time.perf_counter()
            steps_done = n_decode_steps
            for i in range(n_decode_steps):
                self._graph.replay()
                self._cur_pos += 1
                self.total_replays += 1
                if greedy:
                    self._static_tok.copy_(self._g_next)
                else:
                    sampled = _sample_next_token(self._g_logits[:, -1, :], temperature, top_p)
                    self._static_tok.copy_(sampled)
                out_gpu[i + 1].copy_(self._static_tok.view(()))
            torch.cuda.synchronize(self.device)
            dec_s = time.perf_counter() - t_dec
            gen_ids = out_gpu.tolist()

        if self.moe_cache is not None and self._experts_per_step > 0 and steps_done > 0:
            inc = steps_done * self._experts_per_step
            self.moe_cache._stat_total_calls += inc
            self.moe_cache._stat_tier1_hits += inc

        dec_ms = dec_s * 1000.0
        tok_s = (steps_done / dec_s) if dec_s > 0 else 0.0
        return CUDAGraphDecodeResult(
            token_ids=gen_ids,
            prompt_tokens=prompt_len,
            generated_tokens=len(gen_ids),
            ttft_ms=ttft_ms,
            decode_ms=dec_ms,
            tok_per_s=tok_s,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._graph = None
        self._g_logits = None
        self._g_next = None
        self.static_cache = None

    def __enter__(self) -> "CUDAGraphDecoder":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

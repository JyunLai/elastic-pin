"""Architecture adapters for generic Mixture-of-Experts (MoE) checkpoints.

Supports OLMoE, Qwen2-MoE (with Shared Experts & hybrid dense/sparse layers),
Qwen3-MoE (dense and AutoAWQ GEMM), Mixtral (legacy w1/w2/w3 and transformers 5.x),
and generic HuggingFace MoE models following the SparseMoeBlock pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch


@dataclass(frozen=True)
class MoEArchSpec:
    """Normalized structural specification for a HuggingFace MoE CausalLM."""

    model_type: str
    num_hidden_layers: int
    moe_layer_indices: Tuple[int, ...]
    num_experts: int
    num_experts_per_tok: int
    hidden_dim: int
    moe_intermediate_size: int
    has_shared_expert: bool = False
    shared_expert_intermediate_size: int = 0
    mlp_attr: str = "mlp"
    experts_attr: str = "experts"
    is_awq_checkpoint: bool = False
    awq_group_size: int = 128
    awq_bits: int = 4

    @property
    def num_moe_layers(self) -> int:
        return len(self.moe_layer_indices)


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def detect_moe_arch(
    config: Any,
    weight_keys: Optional[Iterable[str]] = None,
) -> MoEArchSpec:
    """Inspect a HF config dict/PretrainedConfig (+ optional weight keys) into a MoEArchSpec."""
    model_type = str(_cfg_get(config, "model_type", "") or "").lower()
    num_hidden_layers = int(_cfg_get(config, "num_hidden_layers"))
    hidden_dim = int(_cfg_get(config, "hidden_size"))

    num_experts_raw = _cfg_get(config, "num_experts", None)
    if num_experts_raw is None:
        num_experts_raw = _cfg_get(config, "num_local_experts", None)
    if num_experts_raw is None:
        raise ValueError(f"Config for model_type={model_type!r} missing num_experts / num_local_experts")
    num_experts = int(num_experts_raw)

    top_k = int(_cfg_get(config, "num_experts_per_tok", 2))

    # Expert FFN intermediate width: Qwen2/3-MoE use moe_intermediate_size; OLMoE/Mixtral use intermediate_size
    moe_inter_raw = _cfg_get(config, "moe_intermediate_size", None)
    if moe_inter_raw is None:
        moe_inter_raw = _cfg_get(config, "intermediate_size", None)
    if moe_inter_raw is None:
        raise ValueError(f"Config for model_type={model_type!r} missing moe_intermediate_size / intermediate_size")
    moe_inter = int(moe_inter_raw)

    # Sparse/dense hybrid layer schedule (Qwen2Moe / Qwen3Moe)
    decoder_sparse_step = int(_cfg_get(config, "decoder_sparse_step", 1) or 1)
    mlp_only_layers = set(int(x) for x in (_cfg_get(config, "mlp_only_layers", None) or []))
    if model_type in ("qwen2_moe", "qwen3_moe") or _cfg_get(config, "decoder_sparse_step", None) is not None:
        moe_layers = tuple(
            l
            for l in range(num_hidden_layers)
            if (l not in mlp_only_layers) and (num_experts > 0) and ((l + 1) % decoder_sparse_step == 0)
        )
    else:
        moe_layers = tuple(l for l in range(num_hidden_layers) if l not in mlp_only_layers)

    shared_inter = int(_cfg_get(config, "shared_expert_intermediate_size", 0) or 0)
    has_shared = shared_inter > 0

    # Quantization detection (AutoAWQ GEMM)
    qcfg = _cfg_get(config, "quantization_config", None)
    is_awq = False
    awq_gs = 128
    awq_bits = 4
    if isinstance(qcfg, dict):
        qmethod = str(qcfg.get("quant_method", "")).lower()
        if qmethod == "awq":
            is_awq = True
            awq_gs = int(qcfg.get("group_size", 128))
            awq_bits = int(qcfg.get("bits", 4))

    # Detect mlp_attr if weight_keys are available (e.g. legacy Mixtral block_sparse_moe vs transformers 5.x mlp)
    mlp_attr = "mlp"
    if weight_keys is not None:
        wset = set(weight_keys)
        if any(".block_sparse_moe." in k for k in wset) and not any(".mlp.experts." in k for k in wset):
            mlp_attr = "block_sparse_moe"

    return MoEArchSpec(
        model_type=model_type,
        num_hidden_layers=num_hidden_layers,
        moe_layer_indices=moe_layers,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        hidden_dim=hidden_dim,
        moe_intermediate_size=moe_inter,
        has_shared_expert=has_shared,
        shared_expert_intermediate_size=shared_inter,
        mlp_attr=mlp_attr,
        experts_attr="experts",
        is_awq_checkpoint=is_awq,
        awq_group_size=awq_gs,
        awq_bits=awq_bits,
    )


def get_layer_mlp_module(layer: torch.nn.Module, spec: MoEArchSpec) -> Optional[torch.nn.Module]:
    """Return the MoE block on a decoder layer (handles transformers 5.x .mlp and legacy .block_sparse_moe)."""
    if hasattr(layer, spec.mlp_attr):
        return getattr(layer, spec.mlp_attr)
    for attr in ("mlp", "block_sparse_moe"):
        if hasattr(layer, attr):
            return getattr(layer, attr)
    return None


def is_expert_weight_key(key: str, spec: Optional[MoEArchSpec] = None) -> bool:
    """True iff `key` belongs to routed MoE experts (never matches shared_expert, router gate, or dense MLP)."""
    if ".mlp.experts." in key or ".block_sparse_moe.experts." in key:
        return True
    if spec is not None and f".{spec.mlp_attr}.{spec.experts_attr}." in key:
        return True
    return False


def remap_non_expert_key(key: str, model: torch.nn.Module) -> str:
    """Remap legacy checkpoint parameter names to match the instantiated transformers skeleton."""
    if ".block_sparse_moe." in key:
        cand = key.replace(".block_sparse_moe.", ".mlp.")
        # Check whether the model's decoder layer uses `.mlp` instead of `.block_sparse_moe`
        if hasattr(model, "model") and hasattr(model.model, "layers") and len(model.model.layers) > 0:
            if hasattr(model.model.layers[0], "mlp") and not hasattr(model.model.layers[0], "block_sparse_moe"):
                return cand
    return key


def _find_layer_expert_prefix(weight_keys: Set[str], layer_idx: int) -> Tuple[str, str]:
    """Detect (mlp_container, layout) for a given layer in a safetensors weight_map.

    layout is one of:
      - 'per_expert_gate_up': {prefix}.experts.{e}.{gate_proj,up_proj,down_proj}.weight
      - 'per_expert_w123':    {prefix}.experts.{e}.{w1,w3,w2}.weight
      - 'fused_3d':           {prefix}.experts.{gate_up_proj,down_proj}
      - 'awq_gate_up':        {prefix}.experts.{e}.{gate_proj,up_proj,down_proj}.qweight
      - 'awq_w123':           {prefix}.experts.{e}.{w1,w3,w2}.qweight
    """
    for container in ("mlp", "block_sparse_moe"):
        base = f"model.layers.{layer_idx}.{container}.experts"
        if f"{base}.0.gate_proj.qweight" in weight_keys:
            return base, "awq_gate_up"
        if f"{base}.0.w1.qweight" in weight_keys:
            return base, "awq_w123"
        if f"{base}.0.gate_proj.weight" in weight_keys:
            return base, "per_expert_gate_up"
        if f"{base}.0.w1.weight" in weight_keys:
            return base, "per_expert_w123"
        if f"{base}.gate_up_proj" in weight_keys and f"{base}.down_proj" in weight_keys:
            return base, "fused_3d"
    raise KeyError(f"Could not detect MoE expert weight layout for layer {layer_idx}")


def extract_expert_dense_tensors(
    get_tensor: Callable[[str], torch.Tensor],
    weight_keys: Set[str],
    layer_idx: int,
    expert_idx: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    fused_cache: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load (gate_up [2*I, H], down [H, I]) for one routed expert across all HF checkpoint layouts."""
    base, layout = _find_layer_expert_prefix(weight_keys, layer_idx)
    if layout == "per_expert_gate_up":
        p = f"{base}.{expert_idx}"
        gate = get_tensor(f"{p}.gate_proj.weight").to(device=device, dtype=dtype)
        up = get_tensor(f"{p}.up_proj.weight").to(device=device, dtype=dtype)
        down = get_tensor(f"{p}.down_proj.weight").to(device=device, dtype=dtype)
        return torch.cat([gate, up], dim=0).contiguous(), down.contiguous()
    if layout == "per_expert_w123":
        p = f"{base}.{expert_idx}"
        gate = get_tensor(f"{p}.w1.weight").to(device=device, dtype=dtype)
        up = get_tensor(f"{p}.w3.weight").to(device=device, dtype=dtype)
        down = get_tensor(f"{p}.w2.weight").to(device=device, dtype=dtype)
        return torch.cat([gate, up], dim=0).contiguous(), down.contiguous()
    if layout == "fused_3d":
        if fused_cache is not None and layer_idx in fused_cache:
            gu_all, dn_all = fused_cache[layer_idx]
        else:
            gu_all = get_tensor(f"{base}.gate_up_proj")
            dn_all = get_tensor(f"{base}.down_proj")
            if fused_cache is not None:
                fused_cache.clear()
                fused_cache[layer_idx] = (gu_all, dn_all)
        gu = gu_all[expert_idx].to(device=device, dtype=dtype).contiguous()
        dn = dn_all[expert_idx].to(device=device, dtype=dtype).contiguous()
        return gu, dn
    raise ValueError(f"Expected dense expert layout for layer {layer_idx}, found {layout!r}")


def extract_expert_awq_tensors(
    get_tensor: Callable[[str], torch.Tensor],
    weight_keys: Set[str],
    layer_idx: int,
    expert_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load zero-repack AutoAWQ GEMM tensors for one routed expert:
    (gu_qweight, gu_qzeros, gu_scales, dn_qweight, dn_qzeros, dn_scales).

    Concatenates gate_proj and up_proj along dim=1 (out_features) without any bit repacking.
    """
    base, layout = _find_layer_expert_prefix(weight_keys, layer_idx)
    if layout == "awq_gate_up":
        g_name, u_name, d_name = "gate_proj", "up_proj", "down_proj"
    elif layout == "awq_w123":
        g_name, u_name, d_name = "w1", "w3", "w2"
    else:
        raise ValueError(f"Expected AWQ expert layout for layer {layer_idx}, found {layout!r}")

    p = f"{base}.{expert_idx}"
    g_qw = get_tensor(f"{p}.{g_name}.qweight").to(dtype=torch.int32)
    u_qw = get_tensor(f"{p}.{u_name}.qweight").to(dtype=torch.int32)
    g_qz = get_tensor(f"{p}.{g_name}.qzeros").to(dtype=torch.int32)
    u_qz = get_tensor(f"{p}.{u_name}.qzeros").to(dtype=torch.int32)
    g_sc = get_tensor(f"{p}.{g_name}.scales").to(dtype=torch.float16)
    u_sc = get_tensor(f"{p}.{u_name}.scales").to(dtype=torch.float16)

    gu_qw = torch.cat([g_qw, u_qw], dim=1).contiguous()
    gu_qz = torch.cat([g_qz, u_qz], dim=1).contiguous()
    gu_sc = torch.cat([g_sc, u_sc], dim=1).contiguous()

    dn_qw = get_tensor(f"{p}.{d_name}.qweight").to(dtype=torch.int32).contiguous()
    dn_qz = get_tensor(f"{p}.{d_name}.qzeros").to(dtype=torch.int32).contiguous()
    dn_sc = get_tensor(f"{p}.{d_name}.scales").to(dtype=torch.float16).contiguous()
    return gu_qw, gu_qz, gu_sc, dn_qw, dn_qz, dn_sc

"""Group-wise 4-bit NormalFloat (NF4) WeightCodec."""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..quant4 import ElasticNF4Linear, quantize_nf4_groupwise
from .base import DenseLayerBinding, LayerBinding, TensorWriter, WeightCodec, resolve_submodule


class NF4LayerBinding:
    """Zero-copy binding for NF4 quantized linears plus dense norms/biases."""

    __slots__ = ("_nf4_entries", "_dense_binding")

    def __init__(
        self,
        nf4_entries: List[Tuple[ElasticNF4Linear, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]],
        dense_binding: DenseLayerBinding,
    ):
        self._nf4_entries = nf4_entries
        self._dense_binding = dense_binding

    def apply(self) -> None:
        for mod, qw_v, sc_v, b_v in self._nf4_entries:
            mod.qweight = qw_v
            mod.scales = sc_v
            mod.bias = b_v
        self._dense_binding.apply()


class NF4Codec(WeightCodec):
    """On-the-fly group-wise NF4 quantization codec (uint8 nibbles + FP16 scales)."""

    format_name = "nf4"

    def __init__(
        self,
        compute_dtype: torch.dtype,
        group_size: int = 64,
        quant_device: str = "cuda:0",
    ):
        super().__init__(compute_dtype=compute_dtype)
        self.group_size = int(group_size)
        self.quant_device = quant_device

    @property
    def cache_tag(self) -> str:
        return f"nf4_g{self.group_size}"

    @property
    def display_name(self) -> str:
        return f"nf4(g{self.group_size})"

    def _effective_quant_device(self) -> torch.device:
        return torch.device(self.quant_device if torch.cuda.is_available() else "cpu")

    def format_pack_banner(self, num_layers: int) -> str:
        qdev = self._effective_quant_device()
        return (
            f"[elastic-pin] Packing {num_layers} layers ({self.cache_tag}, "
            f"compute={self.compute_name}, quant_device={qdev}) into 2 MiB-aligned arena..."
        )

    def pack_layer(
        self,
        layer_idx: int,
        layer_prefix: str,
        layer_keys: List[str],
        get_raw_tensor: Callable[[str], torch.Tensor],
        writer: TensorWriter,
        pack_state: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        qdev = pack_state.setdefault("qdev", self._effective_quant_device())
        total_fp16 = pack_state.get("total_fp16_equiv_bytes", 0)
        q_count = pack_state.get("quantized_matrices", 0)

        tensors_meta: List[Dict[str, Any]] = []
        strip_prefix = f"{layer_prefix}.{layer_idx}."

        for full_name in layer_keys:
            t = get_raw_tensor(full_name)
            rel_name = full_name[len(strip_prefix):]
            total_fp16 += t.numel() * 2

            should_quant = (
                rel_name.endswith(".weight")
                and t.ndim == 2
                and t.is_floating_point()
                and t.numel() >= 4096
                and (t.shape[1] % self.group_size == 0)
            )

            if should_quant:
                t_dev = (
                    t.to(device=qdev, dtype=torch.float32)
                    if t.dtype != torch.float32
                    else t.to(device=qdev)
                )
                qw_dev, sc_dev = quantize_nf4_groupwise(t_dev, group_size=self.group_size)
                qw_cpu = qw_dev.cpu().contiguous()
                sc_cpu = sc_dev.cpu().contiguous()
                del t_dev, qw_dev, sc_dev, t

                linear_name = rel_name[:-len(".weight")]
                out_f, k_bytes = qw_cpu.shape
                in_f = k_bytes * 2

                qw_off, qw_nb = writer.write(qw_cpu)
                tensors_meta.append({
                    "format": "nf4_qweight",
                    "linear_name": linear_name,
                    "name": rel_name,
                    "offset": qw_off,
                    "nbytes": qw_nb,
                    "dtype": "uint8",
                    "shape": list(qw_cpu.shape),
                    "orig_shape": [out_f, in_f],
                    "group_size": self.group_size,
                })

                sc_off, sc_nb = writer.write(sc_cpu)
                tensors_meta.append({
                    "format": "nf4_scales",
                    "linear_name": linear_name,
                    "name": f"{linear_name}.__nf4_scales__",
                    "offset": sc_off,
                    "nbytes": sc_nb,
                    "dtype": "float16",
                    "shape": list(sc_cpu.shape),
                    "group_size": self.group_size,
                })
                del qw_cpu, sc_cpu
                q_count += 1
            else:
                if t.is_floating_point() and t.dtype != self.compute_dtype:
                    t = t.to(dtype=self.compute_dtype)
                t_off, nbytes = writer.write(t)
                tensors_meta.append({
                    "format": "dense",
                    "name": rel_name,
                    "offset": t_off,
                    "nbytes": nbytes,
                    "dtype": str(t.dtype).replace("torch.", ""),
                    "shape": list(t.shape),
                })
                del t

        pack_state["total_fp16_equiv_bytes"] = total_fp16
        pack_state["quantized_matrices"] = q_count
        return tensors_meta

    def finalize_pack(
        self,
        pack_state: Dict[str, Any],
        total_arena_bytes: int,
    ) -> Dict[str, Any]:
        qdev = pack_state.get("qdev")
        if qdev is not None and qdev.type == "cuda":
            torch.cuda.empty_cache()

        total_fp16 = int(pack_state.get("total_fp16_equiv_bytes", 0))
        q_count = int(pack_state.get("quantized_matrices", 0))
        ratio = total_fp16 / max(total_arena_bytes, 1)
        return {
            "group_size": self.group_size,
            "compute_dtype": self.compute_name,
            "quantized_matrices": q_count,
            "fp16_equiv_bytes": total_fp16,
            "compression_ratio": round(ratio, 3),
        }

    def format_pack_summary(
        self,
        arena_path: Path,
        total_arena_bytes: int,
        manifest: Dict[str, Any],
    ) -> str:
        ratio = manifest.get("compression_ratio", 1.0)
        q_count = manifest.get("quantized_matrices", 0)
        return (
            f"[elastic-pin] NF4 arena ready: {arena_path} ({total_arena_bytes / (1024**3):.2f} GiB, "
            f"{ratio:.2f}x smaller than FP16, {q_count} matrices quantized)"
        )

    def build_layer_bindings(
        self,
        layer_mod: nn.Module,
        layer_meta: Dict[str, Any],
        backing_buf: torch.Tensor,
        scratch_holder: List[Optional[torch.Tensor]],
    ) -> LayerBinding:
        by_linear: Dict[str, Dict[str, Dict[str, Any]]] = {}
        dense_by_name: Dict[str, Dict[str, Any]] = {}

        for tm in layer_meta["tensors"]:
            fmt = tm.get("format", "dense")
            if fmt == "nf4_qweight":
                by_linear.setdefault(tm["linear_name"], {})["qweight"] = tm
            elif fmt == "nf4_scales":
                by_linear.setdefault(tm["linear_name"], {})["scales"] = tm
            else:
                dense_by_name[tm["name"]] = tm

        nf4_entries = []
        dense_entries = []
        consumed_biases = set()

        for lin_name, entry in by_linear.items():
            qw_tm = entry["qweight"]
            sc_tm = entry["scales"]
            out_f, in_f = qw_tm["orig_shape"]
            bias_name = f"{lin_name}.bias"
            has_bias = bias_name in dense_by_name
            if has_bias:
                consumed_biases.add(bias_name)

            parent, attr = resolve_submodule(layer_mod, lin_name)
            mod = getattr(parent, attr)
            if not isinstance(mod, ElasticNF4Linear):
                mod = ElasticNF4Linear(
                    in_features=in_f,
                    out_features=out_f,
                    has_bias=has_bias,
                    group_size=int(qw_tm["group_size"]),
                    scratch_holder=scratch_holder,
                )
                setattr(parent, attr, mod)

            qw_v = (
                backing_buf[int(qw_tm["offset"]) : int(qw_tm["offset"]) + int(qw_tm["nbytes"])]
                .view(torch.uint8)
                .view(tuple(qw_tm["shape"]))
            )
            sc_v = (
                backing_buf[int(sc_tm["offset"]) : int(sc_tm["offset"]) + int(sc_tm["nbytes"])]
                .view(torch.float16)
                .view(tuple(sc_tm["shape"]))
            )
            b_v = None
            if has_bias:
                btm = dense_by_name[bias_name]
                bdtype = getattr(torch, btm["dtype"])
                b_v = (
                    backing_buf[int(btm["offset"]) : int(btm["offset"]) + int(btm["nbytes"])]
                    .view(bdtype)
                    .view(tuple(btm["shape"]))
                )
            nf4_entries.append((mod, qw_v, sc_v, b_v))

        for dname, tm in dense_by_name.items():
            if dname in consumed_biases:
                continue
            parent, attr = resolve_submodule(layer_mod, dname)
            is_buf = attr in parent._buffers
            tdtype = getattr(torch, tm["dtype"])
            tshape = tuple(tm["shape"])
            v = (
                backing_buf[int(tm["offset"]) : int(tm["offset"]) + int(tm["nbytes"])]
                .view(tdtype)
                .view(tshape)
            )
            obj = v if is_buf else nn.Parameter(v, requires_grad=False)
            dense_entries.append((parent, attr, is_buf, obj))

        return NF4LayerBinding(nf4_entries, DenseLayerBinding(dense_entries))

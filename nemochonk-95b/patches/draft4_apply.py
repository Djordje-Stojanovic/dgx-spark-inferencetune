#!/usr/bin/env python3
"""Scoped, reversible overlay letting stock vLLM build an NVFP4 draft lm_head
copy (e.g. via humming W4A16) when the target lm_head already uses online
FP8 per-channel W8A8 (`precision.py --head w8a8`).

Pinned baseline:
  dedene/NemoChonk-Nano-95B-A7B-DGX-Spark  8245b36188618aa11c3f30ad8553a2bff9423b27
  mistral/Mistral5-NemoChonk-Preview       16916ca8d880553d3fa46e40715654c1b6d2f2c3
  vllm-project/vllm                        5443de9e975463966b139b7d0432f074b3f0cfc2
  humming-kernels                          0.1.20

Usage:
  python3 apply.py <site-packages>/vllm           # apply (idempotent)
  python3 apply.py <site-packages>/vllm --check   # verify anchors / state
  python3 apply.py <site-packages>/vllm --revert  # restore exact original file

Runtime gate (after applying):
  - Triggers only when quantization == "nvfp4", target lm_head uses
    Fp8PtpcOnlineLinearMethod with kFp8DynamicTokenSym (W8A8),
    VLLM_SPARK_DRAFT_HEAD_QUANT=1, and LA95_DRAFT_NVFP4_FROM_FP8 != "0".
  - Otherwise falls straight through to stock `_quantize_copy`.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

TARGET_REL = "model_executor/layers/quantization/online/lm_head.py"
PREREQ_EAGLE_CFG = "v1/worker/gpu/spec_decode/eagle/config.py"
PREREQ_LOGITS = "model_executor/layers/logits_processor.py"

# Exact SHA-256 of vllm/model_executor/layers/quantization/online/lm_head.py
# in both mistral/Mistral5-NemoChonk-Preview@16916ca8 and vllm@5443de9e.
EXPECTED_BASE_SHA256 = (
    "5ee8c8dcd77a947f6fddcc0e06d9474c1de047b27350b4ea8281de3db32567fa"
)

OVERLAY_MARKER = "LA95_DRAFT_NVFP4_FROM_FP8"

OLD_IMPORT_ANCHOR = """drafters (`draft_lm_head_quantization`).\"\"\"

from abc import abstractmethod
from itertools import chain
"""

NEW_IMPORT_ANCHOR = """drafters (`draft_lm_head_quantization`).\"\"\"

import os
from abc import abstractmethod
from itertools import chain
"""

OLD_QUANT_UTILS_ANCHOR = (
    "from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey\n"
)

NEW_QUANT_UTILS_ANCHOR = """from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
)
from vllm.platforms import current_platform
"""

OLD_QUANTIZE_COPY_ANCHOR = """def _quantize_copy(lm_head: ParallelLMHead, quantization: str) -> ParallelLMHead:
    if (
        not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        )
        or getattr(lm_head, "bias", None) is not None
        or lm_head.weight.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError(
            "Quantizing an lm_head copy needs an unquantized fp16/bf16 lm_head "
            "without bias."
        )
    # Online methods take their output dtype from the default dtype, which is
    # only the model dtype while the model itself is being built.
    dtype = lm_head.weight.dtype
    with set_default_torch_dtype(dtype):
        head = ParallelLMHead(
            lm_head.num_embeddings,
            lm_head.embedding_dim,
            params_dtype=dtype,
            org_num_embeddings=lm_head.org_vocab_size,
            padding_size=lm_head.padding_size,
            prefix=lm_head.prefix,
            disable_tp=lm_head.disable_tp,
            quant_method=_LM_HEAD_METHODS[quantization](),
        )
    # Never loaded: a new param sharing the source storage, never a copy of it.
    head.weight = torch.nn.Parameter(lm_head.weight.data, requires_grad=False)
    head.quant_method.process_weights_after_loading(head)
    # The copy is never loaded. The online loader wrapper captures the layer,
    # so keeping it would leave each copy to the cycle collector.
    for param in head.parameters(recurse=False):
        if hasattr(param, "weight_loader"):
            del param.weight_loader
    return head
"""

NEW_QUANTIZE_COPY_ANCHOR = """_ALLOWED_FP8_PTPC_DRAFT_KERNELS = (
    "CutlassFp8LinearKernel",
    "ChannelWiseTorchFp8LinearKernel",
    "RowWiseTorchFp8LinearKernel",
    "TritonFp8LinearKernel",
)


@torch.no_grad()
def _dequantize_fp8_ptpc_lm_head(
    lm_head: ParallelLMHead, chunk_rows: int = 8192
) -> torch.Tensor:
    \"\"\"Materialize a temporary fp16/bf16 [N, K] tensor from an online
    FP8 per-channel W8A8 ParallelLMHead without mutating the source.\"\"\"
    if getattr(lm_head, "bias", None) is not None:
        raise ValueError("Quantizing an lm_head copy needs an lm_head without bias.")
    fp8_linear = getattr(lm_head.quant_method, "fp8_linear", None)
    kernel_name = type(fp8_linear).__name__
    if kernel_name not in _ALLOWED_FP8_PTPC_DRAFT_KERNELS:
        raise ValueError(
            "Unsupported FP8 per-channel kernel for draft nvfp4 lm_head "
            f"requantization: {kernel_name}."
        )
    orig_dtype = getattr(lm_head, "orig_dtype", None)
    params_dtype = getattr(lm_head, "params_dtype", None)
    dtype = orig_dtype if orig_dtype is not None else params_dtype
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "Quantizing an lm_head copy from FP8 per-channel needs an "
            f"fp16/bf16 orig_dtype/params_dtype, got {dtype}."
        )
    if (
        orig_dtype is not None
        and params_dtype is not None
        and orig_dtype != params_dtype
    ):
        raise ValueError(
            f"Target lm_head orig_dtype ({orig_dtype}) != params_dtype ({params_dtype})."
        )
    weight = lm_head.weight
    weight_scale = getattr(lm_head, "weight_scale", None)
    if not isinstance(weight_scale, torch.Tensor):
        raise ValueError("Target FP8 per-channel lm_head is missing weight_scale.")
    expected_fp8 = current_platform.fp8_dtype()
    if weight.dtype != expected_fp8:
        raise ValueError(
            f"Expected {expected_fp8} weight on target lm_head, got {weight.dtype}."
        )
    if weight.ndim != 2:
        raise ValueError(
            f"Expected 2D [K_pad, N_pad] FP8 lm_head weight, got {tuple(weight.shape)}."
        )
    logical_n = lm_head.output_size_per_partition
    logical_k = lm_head.input_size_per_partition
    if hasattr(fp8_linear, "logical_output_size"):
        if fp8_linear.logical_output_size != logical_n:
            raise ValueError(
                "Target lm_head logical_output_size mismatch: "
                f"{fp8_linear.logical_output_size} != {logical_n}."
            )
    k_pad, n_pad = weight.shape
    if k_pad < logical_k or n_pad < logical_n:
        raise ValueError(
            f"Target FP8 lm_head shape {(k_pad, n_pad)} is smaller than "
            f"logical ({logical_k}, {logical_n})."
        )
    if weight_scale.dtype != torch.float32:
        raise ValueError(
            f"Expected float32 weight_scale on target lm_head, got {weight_scale.dtype}."
        )
    if weight_scale.device != weight.device:
        raise ValueError(
            "Target lm_head weight and weight_scale must be on the same device."
        )
    if weight_scale.ndim not in (1, 2) or weight_scale.numel() != n_pad:
        raise ValueError(
            f"Unexpected FP8 lm_head weight_scale shape {tuple(weight_scale.shape)} "
            f"for n_pad={n_pad}."
        )
    if weight_scale.ndim == 2 and weight_scale.shape != (n_pad, 1):
        raise ValueError(
            f"Expected 2D weight_scale shape ({n_pad}, 1), got {tuple(weight_scale.shape)}."
        )
    # Fp8PtpcOnlineLinearMethod stores qweight.t() as column-major [K_pad, N_pad].
    w_row = weight.t()
    if not w_row.is_contiguous():
        raise ValueError(
            f"Expected column-major [K, N] FP8 lm_head weight, got stride {weight.stride()}."
        )
    w_row = w_row[:logical_n, :logical_k]
    s_row = weight_scale.reshape(n_pad, 1)[:logical_n, :]
    if not torch.isfinite(s_row).all():
        raise ValueError("Target FP8 lm_head weight_scale contains non-finite values.")
    out = torch.empty((logical_n, logical_k), dtype=dtype, device=weight.device)
    for start in range(0, logical_n, chunk_rows):
        end = min(start + chunk_rows, logical_n)
        out[start:end] = (
            w_row[start:end].to(torch.float32) * s_row[start:end]
        ).to(dtype)
    return out


def _quantize_copy(lm_head: ParallelLMHead, quantization: str) -> ParallelLMHead:
    # Opt-in bridge (draft4): allow an NVFP4 draft copy when the target lm_head
    # is already online FP8 per-channel W8A8, via a temporary fp16/bf16 tensor.
    is_fp8_ptpc = (
        quantization == "nvfp4"
        and isinstance(lm_head.quant_method, Fp8PtpcOnlineLinearMethod)
        and lm_head.quant_method.activation_quant_key == kFp8DynamicTokenSym
        and os.environ.get("VLLM_SPARK_DRAFT_HEAD_QUANT") == "1"
        and os.environ.get("LA95_DRAFT_NVFP4_FROM_FP8", "1") == "1"
    )
    temp_weight: torch.Tensor | None = None
    temp_storage_ptr = 0
    if is_fp8_ptpc:
        temp_weight = _dequantize_fp8_ptpc_lm_head(lm_head)
        dtype = temp_weight.dtype
        temp_storage_ptr = temp_weight.untyped_storage().data_ptr()
        logger.info(
            "Materialized temporary %s (%d x %d, %.2f GiB) from online FP8 "
            "per-channel target lm_head to build draft %s copy.",
            dtype,
            temp_weight.shape[0],
            temp_weight.shape[1],
            temp_weight.nbytes / 2**30,
            quantization,
        )
    elif (
        not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        )
        or getattr(lm_head, "bias", None) is not None
        or lm_head.weight.dtype not in (torch.float16, torch.bfloat16)
    ):
        raise ValueError(
            "Quantizing an lm_head copy needs an unquantized fp16/bf16 lm_head "
            "without bias."
        )
    else:
        # Online methods take their output dtype from the default dtype, which is
        # only the model dtype while the model itself is being built.
        dtype = lm_head.weight.dtype
    try:
        with set_default_torch_dtype(dtype):
            head = ParallelLMHead(
                lm_head.num_embeddings,
                lm_head.embedding_dim,
                params_dtype=dtype,
                org_num_embeddings=lm_head.org_vocab_size,
                padding_size=lm_head.padding_size,
                prefix=lm_head.prefix,
                disable_tp=lm_head.disable_tp,
                quant_method=_LM_HEAD_METHODS[quantization](),
            )
        src_weight = temp_weight if temp_weight is not None else lm_head.weight.data
        # Never loaded: a new param sharing the source storage, never a copy of it.
        head.weight = torch.nn.Parameter(src_weight, requires_grad=False)
        del src_weight
        head.quant_method.process_weights_after_loading(head)
        if temp_storage_ptr:
            for name, tensor in chain(
                head.named_parameters(), head.named_buffers()
            ):
                if (
                    tensor.numel() > 0
                    and tensor.untyped_storage().data_ptr() == temp_storage_ptr
                ):
                    raise RuntimeError(
                        f"Draft lm_head retained temporary {dtype} storage in {name}."
                    )
            if head.weight.dtype in (torch.float16, torch.bfloat16):
                raise RuntimeError(
                    "Draft lm_head retained an unquantized floating-point weight "
                    f"({head.weight.dtype})."
                )
    finally:
        if temp_weight is not None:
            del temp_weight
    if temp_storage_ptr:
        logger.info(
            "Draft %s lm_head initialized (%s, weight=%s %s); temporary %s released.",
            quantization,
            type(getattr(head.quant_method, "kernel", None)).__name__,
            tuple(head.weight.shape),
            head.weight.dtype,
            dtype,
        )
    # The copy is never loaded. The online loader wrapper captures the layer,
    # so keeping it would leave each copy to the cycle collector.
    for param in head.parameters(recurse=False):
        if hasattr(param, "weight_loader"):
            del param.weight_loader
    return head
"""

EDITS = (
    (OLD_IMPORT_ANCHOR, NEW_IMPORT_ANCHOR),
    (OLD_QUANT_UTILS_ANCHOR, NEW_QUANT_UTILS_ANCHOR),
    (OLD_QUANTIZE_COPY_ANCHOR, NEW_QUANTIZE_COPY_ANCHOR),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_prereqs(root: Path) -> None:
    for rel in (PREREQ_EAGLE_CFG, PREREQ_LOGITS):
        path = root / rel
        if not path.is_file():
            raise ValueError(f"Missing prerequisite file: {path}")
        txt = path.read_text(encoding="utf-8")
        if "VLLM_SPARK_DRAFT_HEAD_QUANT" not in txt:
            raise ValueError(
                f"{path} is missing dedene sm121.py edit 8 "
                "(VLLM_SPARK_DRAFT_HEAD_QUANT). Apply sm121.py first."
            )


def _state(text: str) -> str:
    has_old = [text.count(old) for old, _ in EDITS]
    has_new = [text.count(new) for _, new in EDITS]
    if all(c == 1 for c in has_new) and all(c == 0 for c in has_old):
        return "patched"
    if all(c == 1 for c in has_old) and all(c == 0 for c in has_new):
        return "unpatched"
    raise ValueError(
        f"Anchor drift or partial patch detected: old_counts={has_old}, new_counts={has_new}"
    )


def apply_overlay(root: Path, *, check_only: bool = False, revert: bool = False) -> str:
    if check_only and revert:
        raise ValueError("Cannot pass both --check and --revert.")
    _check_prereqs(root)
    target = root / TARGET_REL
    if not target.is_file():
        raise ValueError(f"Missing target file: {target}")
    raw = target.read_bytes()
    text = raw.decode("utf-8")
    current_state = _state(text)
    sha = _sha256_bytes(raw)

    if check_only:
        print(f"state={current_state} sha256={sha} target={target}")
        if current_state == "unpatched" and sha != EXPECTED_BASE_SHA256:
            print(
                f"WARNING: unpatched sha256 differs from pinned {EXPECTED_BASE_SHA256}",
                file=sys.stderr,
            )
        return current_state

    if revert:
        if current_state == "unpatched":
            print(f"Already unpatched: {target} (sha256={sha})")
            return "unpatched"
        restored = text
        for old, new in reversed(EDITS):
            if restored.count(new) != 1:
                raise ValueError(f"Expected single patched anchor during revert: {new[:60]!r}")
            restored = restored.replace(new, old, 1)
        compile(restored, str(target), "exec")
        restored_bytes = restored.encode("utf-8")
        target.write_bytes(restored_bytes)
        rsha = _sha256_bytes(restored_bytes)
        note = " (matches pinned base)" if rsha == EXPECTED_BASE_SHA256 else ""
        print(f"Reverted {target} (sha256={rsha}){note}")
        return "reverted"

    if current_state == "patched":
        print(f"Already patched: {target} (sha256={sha})")
        return "patched"

    if sha != EXPECTED_BASE_SHA256:
        print(
            f"WARNING: base sha256 {sha} differs from pinned {EXPECTED_BASE_SHA256}; "
            "all anchors matched uniquely.",
            file=sys.stderr,
        )

    patched = text
    for old, new in EDITS:
        if patched.count(old) != 1:
            raise ValueError(f"Expected single anchor in {target}: {old[:60]!r}")
        patched = patched.replace(old, new, 1)
    compile(patched, str(target), "exec")
    patched_bytes = patched.encode("utf-8")
    target.write_bytes(patched_bytes)
    psha = _sha256_bytes(patched_bytes)
    print(
        f"Patched {target} (sha256={psha}). "
        "Active with VLLM_SPARK_DRAFT_HEAD_QUANT=1 and draft_lm_head_quantization=nvfp4. "
        "Disable at runtime with LA95_DRAFT_NVFP4_FROM_FP8=0 or undo with --revert."
    )
    return "patched"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vllm_root", type=Path, help="Path to <site-packages>/vllm")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check anchors and state only")
    mode.add_argument("--revert", action="store_true", help="Revert overlay cleanly")
    args = parser.parse_args(argv)
    apply_overlay(args.vllm_root, check_only=args.check, revert=args.revert)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

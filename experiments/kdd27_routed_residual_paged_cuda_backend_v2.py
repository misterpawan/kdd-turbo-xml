"""Immutable Routed Turbo plus packed signed-int4 subspace residual search.

This is a successor backend.  It deliberately does not import or mutate any
of the frozen KDD runners.  The production path has no CPU numerical fallback:
labels are normalized, rotated, routed, quantized, packed, stored, and scored
on CUDA. NumPy is used only at API and serialization boundaries.

The physical layout is a list of fixed-capacity CUDA pages per route.  Appends
write only the unused suffix of the current tail page and never concatenate or
replace an existing allocation.  Search consumes the packed two-bit bytes
directly in Triton. Each label stores a 2-bit Turbo base, a physical FP16
base scale, and rank-32 signed-int4 coefficients for a frozen orthonormal
query subspace. Search never materializes a decoded catalogue.
"""

from __future__ import annotations

import hashlib
import math
import os
import pathlib
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import numpy as np

try:  # Importing the module remains possible on documentation-only hosts.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - exercised only on unsupported hosts
    triton = None
    tl = None


BACKEND_SCHEMA = "kdd27-routed-residual-paged-cuda-backend-v2"
RANKING_CONTRACT = "score_desc_then_global_label_id_asc"
MAX_FILTER_IDS_PER_QUERY = 8192
FUSED_FILTER_IDS_PER_QUERY = 32
BLOCK_TOPK_LABELS = 256
BLOCK_TOPK_BYTE_TILE = 8
MAX_MEMORY_BOUNDED_TOPK = 32
RESIDUAL_RANK = 32
RESIDUAL_BYTES = RESIDUAL_RANK // 2


def _torch() -> Any:
    # The workspace variable must be set before the first deterministic cuBLAS
    # call.  Setting it here is harmless when the parent process set it first.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment failure
        raise RuntimeError("Routed Turbo requires CUDA-enabled PyTorch") from exc
    return torch


def require_cuda(device: int = 0) -> Dict[str, Any]:
    """Fail closed unless CUDA and Triton execute real kernels."""

    torch = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is mandatory; torch.cuda.is_available() is false")
    if int(device) < 0 or int(device) >= int(torch.cuda.device_count()):
        raise RuntimeError(f"CUDA device {device} is not visible")
    if triton is None:
        raise RuntimeError("Triton is mandatory for direct packed-code scoring")

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False

    target = torch.device(f"cuda:{int(device)}")
    with torch.cuda.device(target):
        left = torch.arange(64, dtype=torch.float32, device=target).reshape(8, 8)
        right = torch.eye(8, dtype=torch.float32, device=target)
        observed = left @ right
        if not bool(torch.equal(left, observed)):
            raise RuntimeError("CUDA preflight matmul returned an invalid value")
        properties = torch.cuda.get_device_properties(target)
    return {
        "schema_version": BACKEND_SCHEMA,
        "status": "passed",
        "device_index": int(device),
        "device_name": str(properties.name),
        "compute_capability": [int(properties.major), int(properties.minor)],
        "total_memory_bytes": int(properties.total_memory),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda),
        "triton_version": str(triton.__version__),
        "deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cpu_fallback": False,
        "packed_score_kernel": "triton_packed_2bit_int4_residual_score_v2",
    }


if triton is not None:

    @triton.jit
    def _packed_residual_score_kernel(
        lut_ptr,
        packed_ptr,
        residual_query_ptr,
        residual_packed_ptr,
        ids_ptr,
        scales_ptr,
        excluded_ptr,
        output_ptr,
        n_labels,
        dimension: tl.constexpr,
        code_bytes: tl.constexpr,
        residual_rank: tl.constexpr,
        residual_bytes: tl.constexpr,
        max_excluded: tl.constexpr,
        has_scale: tl.constexpr,
        block_labels: tl.constexpr,
        block_bytes: tl.constexpr,
    ):
        """Fuse direct packed 2-bit base and signed-int4 residual scoring."""

        query = tl.program_id(0)
        label_block = tl.program_id(1)
        label_offsets = label_block * block_labels + tl.arange(0, block_labels)
        byte_offsets = tl.arange(0, block_bytes)
        label_mask = label_offsets < n_labels
        byte_mask = byte_offsets < code_bytes

        packed = tl.load(
            packed_ptr
            + label_offsets[:, None] * code_bytes
            + byte_offsets[None, :],
            mask=label_mask[:, None] & byte_mask[None, :],
            other=0,
        ).to(tl.int32)
        lut_base = query * dimension * 4

        code0 = packed & 0x03
        code1 = (packed >> 2) & 0x03
        code2 = (packed >> 4) & 0x03
        code3 = (packed >> 6) & 0x03
        coord0 = 4 * byte_offsets

        value0 = tl.load(
            lut_ptr + lut_base + (coord0[None, :] + 0) * 4 + code0,
            mask=label_mask[:, None] & byte_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        value1 = tl.load(
            lut_ptr + lut_base + (coord0[None, :] + 1) * 4 + code1,
            mask=label_mask[:, None] & byte_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        value2 = tl.load(
            lut_ptr + lut_base + (coord0[None, :] + 2) * 4 + code2,
            mask=label_mask[:, None] & byte_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        value3 = tl.load(
            lut_ptr + lut_base + (coord0[None, :] + 3) * 4 + code3,
            mask=label_mask[:, None] & byte_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(value0 + value1 + value2 + value3, axis=1)

        if has_scale:
            scales = tl.load(scales_ptr + label_offsets, mask=label_mask, other=1.0)
            scores *= scales.to(tl.float32)

        residual_offsets = tl.arange(0, residual_bytes)
        residual_packed = tl.load(
            residual_packed_ptr
            + label_offsets[:, None] * residual_bytes
            + residual_offsets[None, :],
            mask=label_mask[:, None],
            other=0,
        ).to(tl.int32)
        coefficient0 = residual_packed & 0x0F
        coefficient1 = (residual_packed >> 4) & 0x0F
        coefficient0 = tl.where(coefficient0 >= 8, coefficient0 - 16, coefficient0)
        coefficient1 = tl.where(coefficient1 >= 8, coefficient1 - 16, coefficient1)
        residual_base = query * residual_rank
        projection0 = tl.load(
            residual_query_ptr + residual_base + 2 * residual_offsets
        ).to(tl.float32)
        projection1 = tl.load(
            residual_query_ptr + residual_base + 2 * residual_offsets + 1
        ).to(tl.float32)
        scores += tl.sum(
            coefficient0.to(tl.float32) * projection0[None, :]
            + coefficient1.to(tl.float32) * projection1[None, :],
            axis=1,
        )

        global_ids = tl.load(ids_ptr + label_offsets, mask=label_mask, other=-1)
        excluded = tl.zeros((block_labels,), dtype=tl.int1)
        for offset in tl.static_range(0, max_excluded):
            excluded_id = tl.load(excluded_ptr + query * max_excluded + offset)
            excluded |= (excluded_id >= 0) & (global_ids == excluded_id)
        scores = tl.where(excluded, -float("inf"), scores)
        tl.store(
            output_ptr + query * n_labels + label_offsets,
            scores,
            mask=label_mask,
        )


    @triton.jit
    def _packed_residual_block_topk_kernel(
        lut_ptr,
        packed_ptr,
        residual_query_ptr,
        residual_packed_ptr,
        ids_ptr,
        scales_ptr,
        excluded_ptr,
        page_filter_ptr,
        output_keys_ptr,
        n_labels,
        n_blocks,
        dimension: tl.constexpr,
        code_bytes: tl.constexpr,
        residual_rank: tl.constexpr,
        residual_bytes: tl.constexpr,
        id_bits: tl.constexpr,
        max_excluded: tl.constexpr,
        has_scale: tl.constexpr,
        has_page_filter: tl.constexpr,
        block_labels: tl.constexpr,
        byte_tile: tl.constexpr,
        block_topk: tl.constexpr,
    ):
        """Fuse packed scoring and exact lexicographic top-k within a block."""

        query = tl.program_id(0)
        label_block = tl.program_id(1)
        label_offsets = label_block * block_labels + tl.arange(0, block_labels)
        label_mask = label_offsets < n_labels
        scores = tl.zeros((block_labels,), dtype=tl.float32)

        # Tiling the coordinate bytes bounds the live register footprint.  A
        # 768-dimensional code uses bounded byte tiles instead of keeping a
        # 256 x 256 value tile resident in one program.
        for byte_start in tl.static_range(0, code_bytes, byte_tile):
            byte_offsets = byte_start + tl.arange(0, byte_tile)
            byte_mask = byte_offsets < code_bytes
            packed = tl.load(
                packed_ptr
                + label_offsets[:, None] * code_bytes
                + byte_offsets[None, :],
                mask=label_mask[:, None] & byte_mask[None, :],
                other=0,
            ).to(tl.int32)
            lut_base = query * dimension * 4
            coordinate = 4 * byte_offsets
            code0 = packed & 0x03
            code1 = (packed >> 2) & 0x03
            code2 = (packed >> 4) & 0x03
            code3 = (packed >> 6) & 0x03
            value0 = tl.load(
                lut_ptr + lut_base + (coordinate[None, :] + 0) * 4 + code0,
                mask=label_mask[:, None] & byte_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            value1 = tl.load(
                lut_ptr + lut_base + (coordinate[None, :] + 1) * 4 + code1,
                mask=label_mask[:, None] & byte_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            value2 = tl.load(
                lut_ptr + lut_base + (coordinate[None, :] + 2) * 4 + code2,
                mask=label_mask[:, None] & byte_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            value3 = tl.load(
                lut_ptr + lut_base + (coordinate[None, :] + 3) * 4 + code3,
                mask=label_mask[:, None] & byte_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            scores += tl.sum(value0 + value1 + value2 + value3, axis=1)

        if has_scale:
            scales = tl.load(scales_ptr + label_offsets, mask=label_mask, other=1.0)
            scores *= scales.to(tl.float32)

        residual_offsets = tl.arange(0, residual_bytes)
        residual_packed = tl.load(
            residual_packed_ptr
            + label_offsets[:, None] * residual_bytes
            + residual_offsets[None, :],
            mask=label_mask[:, None],
            other=0,
        ).to(tl.int32)
        coefficient0 = residual_packed & 0x0F
        coefficient1 = (residual_packed >> 4) & 0x0F
        coefficient0 = tl.where(coefficient0 >= 8, coefficient0 - 16, coefficient0)
        coefficient1 = tl.where(coefficient1 >= 8, coefficient1 - 16, coefficient1)
        residual_base = query * residual_rank
        projection0 = tl.load(
            residual_query_ptr + residual_base + 2 * residual_offsets
        ).to(tl.float32)
        projection1 = tl.load(
            residual_query_ptr + residual_base + 2 * residual_offsets + 1
        ).to(tl.float32)
        scores += tl.sum(
            coefficient0.to(tl.float32) * projection0[None, :]
            + coefficient1.to(tl.float32) * projection1[None, :],
            axis=1,
        )

        global_ids = tl.load(ids_ptr + label_offsets, mask=label_mask, other=0)
        filtered = tl.zeros((block_labels,), dtype=tl.int1)
        if has_page_filter:
            filtered |= tl.load(
                page_filter_ptr + query * n_labels + label_offsets,
                mask=label_mask,
                other=1,
            ).to(tl.int1)
        else:
            for offset in tl.static_range(0, max_excluded):
                excluded_id = tl.load(excluded_ptr + query * max_excluded + offset)
                filtered |= (excluded_id >= 0) & (global_ids == excluded_id)

        canonical = tl.where(scores == 0.0, 0.0, scores)
        raw = canonical.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        ordered = tl.where(
            (raw & 0x80000000) != 0,
            (~raw) & 0xFFFFFFFF,
            raw ^ 0x80000000,
        )
        max_id_key: tl.constexpr = (1 << id_bits) - 1
        secondary = max_id_key - global_ids.to(tl.int64)
        keys = (ordered << id_bits) | secondary
        keys = tl.where(label_mask & ~filtered, keys, -1)
        best_keys = tl.topk(keys, block_topk)
        output_offset = (query * n_blocks + label_block) * block_topk
        tl.store(
            output_keys_ptr + output_offset + tl.arange(0, block_topk),
            best_keys,
        )


@dataclass
class RoutedSearchResult:
    """Global label IDs and scores under the frozen ranking contract."""

    indices: np.ndarray
    scores: np.ndarray
    query_time_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AppendResult:
    route_ids: np.ndarray
    scales: np.ndarray
    residual_codes: np.ndarray
    insertion_time_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _RoutePage:
    route: int
    ordinal: int
    capacity: int
    code_bytes: int
    residual_bytes: int
    scale_dtype: Optional[Any]
    device: Any
    codes: Any = field(init=False)
    residual_codes: Any = field(init=False)
    global_ids: Any = field(init=False)
    scales: Optional[Any] = field(init=False)
    size: int = 0
    sealed: bool = False

    def __post_init__(self) -> None:
        torch = _torch()
        self.codes = torch.empty(
            (self.capacity, self.code_bytes), dtype=torch.uint8, device=self.device
        )
        self.residual_codes = torch.empty(
            (self.capacity, self.residual_bytes),
            dtype=torch.uint8,
            device=self.device,
        )
        self.global_ids = torch.empty(
            (self.capacity,), dtype=torch.int64, device=self.device
        )
        self.scales = (
            None
            if self.scale_dtype is None
            else torch.empty(
                (self.capacity,), dtype=self.scale_dtype, device=self.device
            )
        )

    @property
    def remaining(self) -> int:
        return int(self.capacity - self.size)

    def allocated_bytes(self) -> int:
        values = [self.codes, self.residual_codes, self.global_ids, self.scales]
        return int(
            sum(
                value.nelement() * value.element_size()
                for value in values
                if value is not None
            )
        )

    def used_bytes(self) -> int:
        per_label = self.code_bytes + self.residual_bytes + 8
        if self.scales is not None:
            per_label += int(self.scales.element_size())
        return int(self.size * per_label)


def _tensor_sha256(value: Any) -> str:
    array = value.detach().contiguous().cpu().numpy()
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def _as_cuda_matrix(value: Any, dimension: int, device: Any, name: str) -> Any:
    torch = _torch()
    tensor = torch.as_tensor(value, dtype=torch.float32, device=device)
    if tensor.ndim != 2 or int(tensor.shape[1]) != int(dimension):
        raise ValueError(f"{name} must have shape (n, {dimension})")
    if int(tensor.shape[0]) == 0 or not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} must be nonempty and finite")
    return tensor.contiguous()


def _normalize_rows(value: Any) -> Any:
    torch = _torch()
    norm = torch.linalg.vector_norm(value, dim=1, keepdim=True)
    if bool((norm <= 0).any().item()):
        raise ValueError("zero-norm vectors are not permitted")
    return value / norm


def _pack_2bit_cuda(codes: Any) -> Any:
    torch = _torch()
    if codes.dtype != torch.uint8 or codes.ndim != 2 or codes.shape[1] % 4:
        raise ValueError("2-bit codes must be a CUDA uint8 matrix with dim % 4 == 0")
    values = codes.reshape(codes.shape[0], -1, 4).to(torch.int16)
    return (
        values[:, :, 0]
        | (values[:, :, 1] << 2)
        | (values[:, :, 2] << 4)
        | (values[:, :, 3] << 6)
    ).to(torch.uint8).contiguous()


def pack_signed_int4_cuda(codes: Any) -> Any:
    """Pack row-major signed int4 values in low-nibble-first order on CUDA."""

    torch = _torch()
    if (
        not isinstance(codes, torch.Tensor)
        or codes.device.type != "cuda"
        or codes.ndim != 2
        or int(codes.shape[1]) % 2
    ):
        raise ValueError("signed-int4 codes must be a CUDA matrix with even width")
    integer_dtypes = {
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    }
    if codes.dtype not in integer_dtypes:
        raise ValueError("signed-int4 codes must use an integer dtype")
    wide = codes.to(torch.int64)
    if bool(((wide < -7) | (wide > 7)).any().item()):
        raise ValueError("signed-int4 codes must lie in [-7, 7]; -8 is reserved")
    values = wide.to(torch.int16)
    nibbles = values & 0x0F
    paired = nibbles.reshape(values.shape[0], -1, 2)
    return (paired[:, :, 0] | (paired[:, :, 1] << 4)).to(torch.uint8).contiguous()


def unpack_signed_int4_cuda(packed: Any, rank: int = RESIDUAL_RANK) -> Any:
    """CUDA audit helper; production search consumes the packed bytes directly."""

    torch = _torch()
    if (
        not isinstance(packed, torch.Tensor)
        or packed.device.type != "cuda"
        or packed.dtype != torch.uint8
        or packed.ndim != 2
        or int(packed.shape[1]) != int(rank) // 2
    ):
        raise ValueError("packed residual shape disagrees with rank")
    values = packed.to(torch.int16)
    low = values & 0x0F
    high = (values >> 4) & 0x0F
    if bool(((low == 8) | (high == 8)).any().item()):
        raise ValueError("packed signed-int4 data uses reserved -8 code")
    output = torch.empty(
        (packed.shape[0], packed.shape[1], 2),
        dtype=torch.int8,
        device=packed.device,
    )
    for offset in range(2):
        nibble = ((values >> (4 * offset)) & 0x0F).to(torch.int16)
        output[:, :, offset] = torch.where(nibble >= 8, nibble - 16, nibble).to(
            torch.int8
        )
    return output.reshape(packed.shape[0], int(rank)).contiguous()


def random_routes_cuda(
    global_ids: Any,
    n_routes: int,
    seed: int,
    *,
    device: int | Any = 0,
) -> Any:
    """Arrival-invariant random baseline assignment computed entirely on CUDA.

    The integer mixer is intentionally stateless: a label's route depends only
    on ``(global_id, seed, n_routes)`` and therefore cannot change with append
    batch size or arrival order.  The returned tensor remains on CUDA.
    """

    torch = _torch()
    target = (
        torch.device(f"cuda:{int(device)}")
        if isinstance(device, (int, np.integer))
        else torch.device(device)
    )
    if target.type != "cuda":
        raise ValueError("random_routes_cuda requires a CUDA device")
    if int(n_routes) <= 0:
        raise ValueError("n_routes must be positive")
    ids = torch.as_tensor(global_ids, dtype=torch.int64, device=target)
    if ids.ndim != 1 or bool((ids < 0).any().item()):
        raise ValueError("global_ids must be a nonnegative vector")
    # Constants stay within signed int64; masking after each operation defines
    # the same 63-bit arithmetic independently of overflow implementation.
    mask = (1 << 63) - 1
    mixed = (ids ^ (int(seed) & mask)) & mask
    mixed = (mixed ^ (mixed >> 30)) & mask
    mixed = (mixed * 6364136223846793005 + 1442695040888963407) & mask
    mixed = (mixed ^ (mixed >> 27)) & mask
    mixed = (mixed * 2862933555777941757 + 3037000493) & mask
    mixed = (mixed ^ (mixed >> 31)) & mask
    return torch.remainder(mixed, int(n_routes)).to(torch.int64).contiguous()


def unpack_2bit_cuda(packed: Any, dimension: int) -> Any:
    """CUDA audit helper.  Production search never calls this function."""

    torch = _torch()
    if (
        packed.dtype != torch.uint8
        or packed.ndim != 2
        or int(packed.shape[1]) != int(dimension) // 4
    ):
        raise ValueError("packed shape disagrees with dimension")
    values = packed.to(torch.int16)
    output = torch.empty(
        (packed.shape[0], packed.shape[1], 4),
        dtype=torch.uint8,
        device=packed.device,
    )
    for offset in range(4):
        output[:, :, offset] = ((values >> (2 * offset)) & 0x03).to(torch.uint8)
    return output.reshape(packed.shape[0], int(dimension)).contiguous()


def _float32_ranking_keys(scores: Any, global_ids: Any, id_bits: int) -> Any:
    """Exact float32-descending/ID-ascending keys, including filtered -inf."""

    torch = _torch()
    if scores.dtype != torch.float32:
        raise ValueError("scores must be float32")
    if bool(torch.isnan(scores).any().item()):
        raise RuntimeError("ranking scores contain NaN")
    canonical = torch.where(scores == 0, torch.zeros_like(scores), scores)
    raw = canonical.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    ordered = torch.where(
        (raw & 0x80000000) != 0,
        (~raw) & 0xFFFFFFFF,
        raw ^ 0x80000000,
    )
    secondary = ((1 << int(id_bits)) - 1) - global_ids.to(torch.int64)
    return (ordered << int(id_bits)) | secondary


def _decode_float32_ranking_keys(keys: Any, id_bits: int) -> tuple[Any, Any]:
    """Invert :func:`_float32_ranking_keys` without numerical conversion."""

    torch = _torch()
    if keys.dtype != torch.int64:
        raise ValueError("ranking keys must be int64")
    id_mask = (1 << int(id_bits)) - 1
    secondary = keys & id_mask
    global_ids = id_mask - secondary
    ordered = keys >> int(id_bits)
    raw = torch.where(
        (ordered & 0x80000000) != 0,
        ordered ^ 0x80000000,
        (~ordered) & 0xFFFFFFFF,
    )
    scores = raw.to(torch.int32).contiguous().view(torch.float32)
    return scores, global_ids.to(torch.int64)


def _select_topk(scores: Any, global_ids: Any, topk: int, id_bits: int) -> tuple[Any, Any]:
    torch = _torch()
    count = min(int(topk), int(scores.shape[1]))
    expanded_ids = global_ids.reshape(1, -1).expand(scores.shape[0], -1)
    keys = _float32_ranking_keys(scores, expanded_ids, id_bits)
    _, selected = torch.topk(keys, k=count, dim=1, largest=True, sorted=True)
    return torch.gather(scores, 1, selected), torch.gather(expanded_ids, 1, selected)


def _merge_topk(
    current_scores: Optional[Any],
    current_ids: Optional[Any],
    candidate_scores: Any,
    candidate_ids: Any,
    topk: int,
    id_bits: int,
) -> tuple[Any, Any]:
    torch = _torch()
    if current_scores is None or current_ids is None:
        merged_scores = candidate_scores
        merged_ids = candidate_ids
    else:
        merged_scores = torch.cat((current_scores, candidate_scores), dim=1)
        merged_ids = torch.cat((current_ids, candidate_ids), dim=1)
    count = min(int(topk), int(merged_scores.shape[1]))
    keys = _float32_ranking_keys(merged_scores, merged_ids, id_bits)
    _, selected = torch.topk(keys, k=count, dim=1, largest=True, sorted=True)
    return (
        torch.gather(merged_scores, 1, selected),
        torch.gather(merged_ids, 1, selected),
    )


def _cuda_rotation(dimension: int, seed: int, device: Any) -> Any:
    torch = _torch()
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    matrix = torch.randn(
        (int(dimension), int(dimension)),
        generator=generator,
        dtype=torch.float32,
        device=device,
    )
    rotation, triangular = torch.linalg.qr(matrix)
    signs = torch.sign(torch.diagonal(triangular))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return (rotation * signs).contiguous()


def _default_spherical_quantizer(dimension: int, device: Any) -> tuple[Any, Any]:
    """CUDA-only grid Lloyd-Max initializer for four spherical marginals."""

    torch = _torch()
    points = 8193
    grid = torch.linspace(-1.0, 1.0, points, dtype=torch.float64, device=device)
    exponent = (float(dimension) - 3.0) / 2.0
    density = torch.clamp(1.0 - grid.square(), min=0.0).pow(exponent)
    density /= torch.trapezoid(density, grid).clamp_min(1e-30)
    step = grid[1] - grid[0]
    cdf = torch.cumsum((density[:-1] + density[1:]) * 0.5 * step, dim=0)
    cdf = torch.cat((torch.zeros(1, dtype=cdf.dtype, device=device), cdf))
    # Out-of-place division avoids PyTorch's overlapping-view write guard: the
    # denominator is a view into ``cdf`` itself.
    cdf = cdf / cdf[-1]
    targets = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64, device=device)
    locations = torch.searchsorted(cdf, targets).clamp(1, points - 1)
    below = locations - 1
    fraction = (targets - cdf[below]) / (cdf[locations] - cdf[below]).clamp_min(1e-30)
    edges = grid[below] + fraction * (grid[locations] - grid[below])
    centers = torch.zeros(4, dtype=torch.float64, device=device)
    for _ in range(60):
        boundaries = torch.cat(
            (
                torch.tensor([-1.0], dtype=torch.float64, device=device),
                edges,
                torch.tensor([1.0], dtype=torch.float64, device=device),
            )
        )
        previous = centers.clone()
        for level in range(4):
            mask = (grid >= boundaries[level]) & (grid <= boundaries[level + 1])
            weights = torch.where(mask, density, torch.zeros_like(density))
            centers[level] = (grid * weights).sum() / weights.sum().clamp_min(1e-30)
        edges = 0.5 * (centers[:-1] + centers[1:])
        if float(torch.max(torch.abs(centers - previous)).item()) < 1e-8:
            break
    # The spherical marginal is exactly symmetric.  Projecting the finite-grid
    # solution onto that symmetry removes a one-grid-cell integration artifact.
    outer = 0.5 * (torch.abs(centers[0]) + torch.abs(centers[3]))
    inner = 0.5 * (torch.abs(centers[1]) + torch.abs(centers[2]))
    centers = torch.stack((-outer, -inner, inner, outer))
    threshold = 0.5 * (outer + inner)
    edges = torch.stack((-threshold, torch.zeros_like(threshold), threshold))
    return centers.float().contiguous(), edges.float().contiguous()


class RoutedResidualPagedCudaIndex:
    """Stateful immutable-page Routed Turbo plus rank-32 residual index.

    Parameters named in the public protocol are intentionally positional or
    ordinary keyword arguments.  ``centers``, ``edges``, and ``rotations`` may
    bind a frozen study configuration.  If omitted, their construction still
    runs on CUDA and becomes part of :meth:`backend_record`.
    """

    def __init__(
        self,
        dimension: int,
        bits: int = 2,
        route_seeds: Sequence[int] = (13, 29, 47, 71),
        capacity: Optional[int] = None,
        page_size: int = 65_536,
        scale_dtype: str = "float16",
        *,
        centers: Optional[Any] = None,
        edges: Optional[Any] = None,
        rotations: Optional[Any] = None,
        residual_bases: Optional[Any] = None,
        residual_scales: Optional[Any] = None,
        device: int = 0,
        query_chunk_size: int = 64,
        encoding_chunk_size: int = 16_384,
        verify_immutability_on_append: bool = False,
    ) -> None:
        if int(bits) != 2:
            raise ValueError("the residual backend supports exactly 2 base bits")
        if int(dimension) < RESIDUAL_RANK or int(dimension) % 4:
            raise ValueError("dimension must be >= 32 and divisible by four")
        if int(page_size) <= 0 or int(query_chunk_size) <= 0 or int(encoding_chunk_size) <= 0:
            raise ValueError("page and chunk sizes must be positive")
        seeds = tuple(int(seed) for seed in route_seeds)
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("route_seeds must be nonempty and unique")
        if capacity is not None and int(capacity) <= 0:
            raise ValueError("capacity must be positive when supplied")

        self.preflight = require_cuda(int(device))
        torch = _torch()
        self.device = torch.device(f"cuda:{int(device)}")
        self.dimension = int(dimension)
        self.bits = 2
        self.route_seeds = seeds
        self.capacity = None if capacity is None else int(capacity)
        self.page_size = int(page_size)
        self.query_chunk_size = int(query_chunk_size)
        self.encoding_chunk_size = int(encoding_chunk_size)
        self.verify_immutability_on_append = bool(verify_immutability_on_append)
        self.code_bytes = self.dimension // 4
        self.residual_rank = RESIDUAL_RANK
        self.residual_bytes = RESIDUAL_BYTES

        if scale_dtype not in {"float16", "fp16"}:
            raise ValueError("the physical record requires an FP16 base scale")
        self.scale_dtype_name = "float16"
        self.scale_dtype = torch.float16

        if (centers is None) != (edges is None):
            raise ValueError("centers and edges must be supplied together")
        if centers is None:
            self.centers, self.edges = _default_spherical_quantizer(
                self.dimension, self.device
            )
            self.quantizer_origin = "cuda_spherical_lloyd_grid"
        else:
            self.centers = torch.as_tensor(
                centers, dtype=torch.float32, device=self.device
            ).contiguous()
            self.edges = torch.as_tensor(
                edges, dtype=torch.float32, device=self.device
            ).contiguous()
            self.quantizer_origin = "explicit_frozen"
        if self.centers.shape != (4,) or self.edges.shape != (3,):
            raise ValueError("2-bit centers/edges must have shapes (4,) and (3,)")
        if not bool((self.centers[1:] > self.centers[:-1]).all().item()) or not bool(
            (self.edges[1:] > self.edges[:-1]).all().item()
        ):
            raise ValueError("centers and edges must be strictly increasing")

        if rotations is None:
            self.rotations = torch.stack(
                [_cuda_rotation(self.dimension, seed, self.device) for seed in seeds]
            )
            self.rotation_origin = "cuda_seeded_qr"
        else:
            supplied = torch.as_tensor(
                rotations, dtype=torch.float32, device=self.device
            ).contiguous()
            if supplied.ndim == 2:
                supplied = supplied.unsqueeze(0)
            if supplied.shape != (len(seeds), self.dimension, self.dimension):
                raise ValueError(
                    "rotations must have shape (n_routes, dimension, dimension)"
                )
            self.rotations = supplied
            self.rotation_origin = "explicit_frozen"
        identity = torch.eye(self.dimension, dtype=torch.float32, device=self.device)
        gram_error = torch.max(
            torch.abs(self.rotations.transpose(1, 2) @ self.rotations - identity)
        )
        if float(gram_error.item()) > 3e-5:
            raise ValueError("every route rotation must be orthogonal")

        if residual_bases is None:
            # Deterministic construction for backend tests. Scientific runs
            # must pass a calibrated, frozen basis explicitly.
            self.residual_bases = self.rotations[:, :, : self.residual_rank].clone()
            self.residual_basis_origin = "rotation_prefix_default"
        else:
            self.residual_bases = torch.as_tensor(
                residual_bases, dtype=torch.float32, device=self.device
            ).contiguous()
            if self.residual_bases.ndim == 2:
                self.residual_bases = self.residual_bases.unsqueeze(0)
            if tuple(self.residual_bases.shape) not in {
                (1, self.dimension, self.residual_rank),
                (len(seeds), self.dimension, self.residual_rank),
            }:
                raise ValueError(
                    "residual_bases must have shape (dimension, 32) or "
                    "(n_routes, dimension, 32)"
                )
            self.residual_basis_origin = "explicit_frozen"
        basis_identity = torch.eye(
            self.residual_rank, dtype=torch.float32, device=self.device
        )
        basis_error = torch.max(
            torch.abs(
                self.residual_bases.transpose(1, 2) @ self.residual_bases
                - basis_identity
            )
        )
        if float(basis_error.item()) > 3e-5:
            raise ValueError("every frozen residual basis must be orthonormal")

        if residual_scales is None:
            default_step = 1.0 / (4.0 * math.sqrt(float(self.dimension)))
            self.residual_scales = torch.full(
                (len(seeds), self.residual_rank),
                default_step,
                dtype=torch.float32,
                device=self.device,
            )
            self.residual_scale_origin = "dimension_rule_default"
        else:
            supplied_scales = torch.as_tensor(
                residual_scales, dtype=torch.float32, device=self.device
            ).contiguous()
            if supplied_scales.ndim == 1:
                supplied_scales = supplied_scales.unsqueeze(0)
            if tuple(supplied_scales.shape) not in {
                (1, self.residual_rank),
                (len(seeds), self.residual_rank),
            }:
                raise ValueError(
                    "residual_scales must have shape (n_routes, 32) or (32,)"
                )
            if not bool(torch.isfinite(supplied_scales).all().item()) or bool(
                (supplied_scales <= 0).any().item()
            ):
                raise ValueError("frozen residual coefficient scales must be positive and finite")
            self.residual_scales = supplied_scales
            self.residual_scale_origin = "explicit_frozen"

        self.pages: list[list[_RoutePage]] = [[] for _ in seeds]
        self.num_labels = 0
        self._global_ids: set[int] = set()
        self._locations: dict[int, tuple[int, int, int]] = {}
        self._next_global_id = 0
        self._stats: Dict[str, Any] = {
            "old_bytes_rewritten": 0,
            "old_bytes_verified": 0,
            "pages_touched": 0,
            "page_visits": 0,
            "packed_resident_bytes": 0,
            "packed_used_bytes": 0,
            "complete_resident_bytes": 0,
            "peak_temp_bytes": 0,
            "peak_process_vram_bytes": 0,
            "insertion_seconds": 0.0,
            "insertion_cuda_seconds": 0.0,
            "query_seconds": 0.0,
            "query_cuda_seconds": 0.0,
            "last_insertion_seconds": 0.0,
            "last_insertion_cuda_seconds": 0.0,
            "last_query_seconds": 0.0,
            "last_query_cuda_seconds": 0.0,
            "append_calls": 0,
            "query_calls": 0,
        }

    @property
    def n_routes(self) -> int:
        return len(self.route_seeds)

    def _residual_basis(self, route: int) -> Any:
        return self.residual_bases[
            0 if int(self.residual_bases.shape[0]) == 1 else int(route)
        ]

    def _residual_scale(self, route: int) -> Any:
        return self.residual_scales[
            0 if int(self.residual_scales.shape[0]) == 1 else int(route)
        ]

    def _new_page(self, route: int) -> _RoutePage:
        page = _RoutePage(
            route=int(route),
            ordinal=len(self.pages[int(route)]),
            capacity=self.page_size,
            code_bytes=self.code_bytes,
            residual_bytes=self.residual_bytes,
            scale_dtype=self.scale_dtype,
            device=self.device,
        )
        self.pages[int(route)].append(page)
        return page

    def _prefix_manifest(self) -> list[Dict[str, Any]]:
        manifest: list[Dict[str, Any]] = []
        for route_pages in self.pages:
            for page in route_pages:
                row: Dict[str, Any] = {
                    "route": page.route,
                    "ordinal": page.ordinal,
                    "size": page.size,
                    "codes_ptr": int(page.codes.data_ptr()),
                    "residual_codes_ptr": int(page.residual_codes.data_ptr()),
                    "ids_ptr": int(page.global_ids.data_ptr()),
                    "codes_sha256": _tensor_sha256(page.codes[: page.size]),
                    "residual_codes_sha256": _tensor_sha256(
                        page.residual_codes[: page.size]
                    ),
                    "ids_sha256": _tensor_sha256(page.global_ids[: page.size]),
                    "used_bytes": page.used_bytes(),
                }
                if page.scales is not None:
                    row["scales_ptr"] = int(page.scales.data_ptr())
                    row["scales_sha256"] = _tensor_sha256(page.scales[: page.size])
                manifest.append(row)
        return manifest

    def storage_manifest(self, include_checksums: bool = False) -> list[Dict[str, Any]]:
        """Return allocation identities; optional checksums are an audit path."""

        if include_checksums:
            return self._prefix_manifest()
        output: list[Dict[str, Any]] = []
        for route_pages in self.pages:
            for page in route_pages:
                output.append(
                    {
                        "route": page.route,
                        "ordinal": page.ordinal,
                        "size": page.size,
                        "capacity": page.capacity,
                        "sealed": page.sealed,
                        "codes_ptr": int(page.codes.data_ptr()),
                        "residual_codes_ptr": int(page.residual_codes.data_ptr()),
                        "ids_ptr": int(page.global_ids.data_ptr()),
                        "scales_ptr": (
                            None if page.scales is None else int(page.scales.data_ptr())
                        ),
                        "allocated_bytes": page.allocated_bytes(),
                        "used_bytes": page.used_bytes(),
                    }
                )
        return output

    def _verify_old_prefixes(self, before: list[Dict[str, Any]]) -> None:
        after_pages = {
            (page.route, page.ordinal): page
            for route_pages in self.pages
            for page in route_pages
        }
        verified = 0
        for row in before:
            page = after_pages[(int(row["route"]), int(row["ordinal"]))]
            old_size = int(row["size"])
            if int(page.codes.data_ptr()) != int(row["codes_ptr"]):
                raise RuntimeError("append replaced an existing packed-code allocation")
            if int(page.residual_codes.data_ptr()) != int(
                row["residual_codes_ptr"]
            ):
                raise RuntimeError("append replaced an existing residual allocation")
            if int(page.global_ids.data_ptr()) != int(row["ids_ptr"]):
                raise RuntimeError("append replaced an existing ID allocation")
            if _tensor_sha256(page.codes[:old_size]) != row["codes_sha256"]:
                raise RuntimeError("append rewrote an old packed-code prefix")
            if _tensor_sha256(page.residual_codes[:old_size]) != row[
                "residual_codes_sha256"
            ]:
                raise RuntimeError("append rewrote an old packed residual prefix")
            if _tensor_sha256(page.global_ids[:old_size]) != row["ids_sha256"]:
                raise RuntimeError("append rewrote an old global-ID prefix")
            if page.scales is not None:
                if int(page.scales.data_ptr()) != int(row["scales_ptr"]):
                    raise RuntimeError("append replaced an existing scale allocation")
                if _tensor_sha256(page.scales[:old_size]) != row["scales_sha256"]:
                    raise RuntimeError("append rewrote an old scale prefix")
            verified += int(row["used_bytes"])
        self._stats["old_bytes_verified"] += verified

    def _prepare_ids(self, value: Optional[Any], count: int) -> np.ndarray:
        if value is None:
            ids = np.arange(
                self._next_global_id,
                self._next_global_id + int(count),
                dtype=np.int64,
            )
        else:
            ids = np.asarray(value, dtype=np.int64)
        if ids.shape != (int(count),) or np.any(ids < 0):
            raise ValueError("global_ids must be row-aligned and nonnegative")
        if np.unique(ids).size != ids.size:
            raise ValueError("global_ids must be unique within an append")
        overlap = self._global_ids.intersection(int(item) for item in ids.tolist())
        if overlap:
            raise ValueError("global_ids overlap labels already present")
        if int(np.max(ids, initial=0)).bit_length() > 30:
            raise ValueError("global IDs above 2^30 are not supported")
        return np.ascontiguousarray(ids)

    def _effective_storage_scale(self, alpha: Any) -> Any:
        """Round a candidate scale exactly as the physical page will store it."""

        torch = _torch()
        if self.scale_dtype is None:
            raise RuntimeError("the configured page layout has no scale field")
        effective = alpha.to(self.scale_dtype).to(torch.float32)
        if not bool(torch.isfinite(effective).all().item()):
            raise ValueError(
                f"scale becomes nonfinite after {self.scale_dtype_name} storage rounding"
            )
        return effective

    def _encode_chunk(
        self,
        labels: Any,
        *,
        routing: str,
        use_scale: bool,
        metric_matrix: Optional[Any],
        route_ids: Optional[Any],
        scales: Optional[Any],
        residual_coefficients: Optional[Any],
        residual_int4_codes: Optional[Any],
        random_seed: int,
    ) -> tuple[Any, Any, Any, list[tuple[Any, Any, Any]]]:
        """Jointly encode the immutable physical record on CUDA.

        ``joint_euclidean`` selects the route using the error after both the
        FP16-rounded base scale and signed-int4 residual have been applied.
        ``joint_query_aware`` evaluates that same physical reconstruction in
        a frozen PSD matrix/factor. Strict improvement preserves deterministic
        route-index ties. Supplying residual values requires supplied routes,
        because coefficient coordinates are route-basis specific.
        """

        torch = _torch()
        normalized = _normalize_rows(labels)
        count = int(normalized.shape[0])
        if residual_coefficients is not None and residual_int4_codes is not None:
            raise ValueError(
                "supply residual_coefficients or residual_int4_codes, not both"
            )
        if (
            residual_coefficients is not None or residual_int4_codes is not None
        ) and route_ids is None:
            raise ValueError("supplied residual values require supplied route_ids")

        metric: Optional[Any] = None
        metric_kind = "none"
        retained_route_scales: Optional[Any] = None
        retained_route_codes: Optional[Any] = None
        retained_route_residual_codes: Optional[Any] = None
        if metric_matrix is not None:
            metric = torch.as_tensor(
                metric_matrix, dtype=torch.float32, device=self.device
            ).contiguous()
            if (
                metric.ndim != 2
                or int(metric.shape[0]) != self.dimension
                or int(metric.shape[1]) <= 0
                or not bool(torch.isfinite(metric).all().item())
            ):
                raise ValueError(
                    "metric_matrix must be finite C[d,d] or factor W[d,r]"
                )
            if int(metric.shape[1]) == self.dimension:
                if float(torch.max(torch.abs(metric - metric.T)).item()) > 2e-5:
                    raise ValueError("a square metric_matrix must be symmetric")
                metric_kind = "full_psd_matrix"
            else:
                metric_kind = "low_rank_factor"
        if route_ids is not None:
            chosen_routes = torch.as_tensor(
                route_ids, dtype=torch.int64, device=self.device
            ).contiguous()
            if chosen_routes.shape != (count,) or bool(
                ((chosen_routes < 0) | (chosen_routes >= self.n_routes)).any().item()
            ):
                raise ValueError("route_ids are outside the configured route bank")
        elif routing == "single":
            chosen_routes = torch.zeros(count, dtype=torch.int64, device=self.device)
        elif routing == "random":
            raise RuntimeError(
                "internal random routing requires stateless IDs precomputed by append"
            )
        elif routing in {
            "euclidean",
            "query_aware",
            "joint_euclidean",
            "joint_query_aware",
        }:
            if routing in {"query_aware", "joint_query_aware"} and metric is None:
                raise ValueError(f"{routing} routing requires metric_matrix")
            routing_metric = (
                metric
                if routing in {"query_aware", "joint_query_aware"}
                else None
            )
            joint_residual = routing.startswith("joint_")
            best_objective = torch.full(
                (count,), float("inf"), dtype=torch.float32, device=self.device
            )
            best_scales = torch.ones(
                count, dtype=torch.float32, device=self.device
            )
            # These are the physical candidate fields used by the routing
            # objective.  Carry them through selection instead of recomputing
            # a GEMM on a differently shaped route subset: the latter can
            # change a coordinate or coefficient at a rounding boundary.
            best_codes = torch.zeros(
                (count, self.dimension), dtype=torch.uint8, device=self.device
            )
            best_residual_codes = (
                torch.zeros(
                    (count, self.residual_rank),
                    dtype=torch.int8,
                    device=self.device,
                )
                if joint_residual
                else None
            )
            chosen_routes = torch.zeros(count, dtype=torch.int64, device=self.device)
            for route in range(self.n_routes):
                transformed = normalized @ self.rotations[route]
                codes = torch.bucketize(transformed, self.edges).to(torch.uint8)
                reconstruction = self.centers[codes.to(torch.int64)]
                candidate_unit = reconstruction @ self.rotations[route].T
                if scales is not None:
                    alpha = self._effective_storage_scale(
                        torch.as_tensor(
                            scales, dtype=torch.float32, device=self.device
                        )
                    )
                elif routing_metric is None:
                    if use_scale:
                        numerator = (transformed * reconstruction).sum(dim=1)
                        denominator = reconstruction.square().sum(dim=1).clamp_min(1e-12)
                        alpha = self._effective_storage_scale(
                            numerator / denominator
                        )
                    else:
                        alpha = torch.ones(count, dtype=torch.float32, device=self.device)
                else:
                    if metric_kind == "full_psd_matrix":
                        candidate_metric = candidate_unit @ routing_metric
                        numerator = (candidate_metric * normalized).sum(dim=1)
                        denominator = (
                            candidate_metric * candidate_unit
                        ).sum(dim=1).clamp_min(1e-12)
                    else:
                        candidate_projection = candidate_unit @ routing_metric
                        target_projection = normalized @ routing_metric
                        numerator = (candidate_projection * target_projection).sum(dim=1)
                        denominator = candidate_projection.square().sum(dim=1).clamp_min(1e-12)
                    alpha = (
                        self._effective_storage_scale(numerator / denominator)
                        if use_scale
                        else torch.ones(count, dtype=torch.float32, device=self.device)
                    )
                candidate = alpha[:, None] * candidate_unit
                error = normalized - candidate
                if joint_residual:
                    route_basis = self._residual_basis(route)
                    route_scale = self._residual_scale(route)
                    coefficients = error @ route_basis
                    int4 = torch.round(
                        coefficients / route_scale[None, :]
                    ).clamp(-7, 7).to(torch.int8)
                    correction = (
                        int4.to(torch.float32)
                        * route_scale[None, :]
                    ) @ route_basis.T
                    error = error - correction
                if routing_metric is None:
                    objective = error.square().sum(dim=1)
                elif metric_kind == "full_psd_matrix":
                    objective = ((error @ routing_metric) * error).sum(dim=1)
                else:
                    objective = (error @ routing_metric).square().sum(dim=1)
                better = objective < best_objective
                # Strict comparison makes a route-index tie deterministic.
                best_objective = torch.where(better, objective, best_objective)
                # Retain the exact FP16-rounded candidate value used in the
                # objective. Recomputing on a selected subset can change a
                # reduction by one FP16 step and violate physical consistency.
                best_scales = torch.where(better, alpha, best_scales)
                best_codes = torch.where(better[:, None], codes, best_codes)
                if best_residual_codes is not None:
                    best_residual_codes = torch.where(
                        better[:, None], int4, best_residual_codes
                    )
                chosen_routes = torch.where(
                    better,
                    torch.full_like(chosen_routes, route),
                    chosen_routes,
                )
            retained_route_scales = best_scales
            retained_route_codes = best_codes
            retained_route_residual_codes = best_residual_codes
        else:
            raise ValueError(
                "routing must be single, random, euclidean, query_aware, "
                "joint_euclidean, or joint_query_aware"
            )

        if scales is not None:
            chosen_scales = torch.as_tensor(
                scales, dtype=torch.float32, device=self.device
            ).contiguous()
            if chosen_scales.shape != (count,) or not bool(
                torch.isfinite(chosen_scales).all().item()
            ):
                raise ValueError("scales must be finite and row-aligned")
            chosen_scales = self._effective_storage_scale(chosen_scales)
        else:
            chosen_scales = (
                retained_route_scales
                if bool(use_scale) and retained_route_scales is not None
                else torch.ones(count, dtype=torch.float32, device=self.device)
            )

        supplied_coefficients = (
            None
            if residual_coefficients is None
            else torch.as_tensor(
                residual_coefficients, dtype=torch.float32, device=self.device
            ).contiguous()
        )
        supplied_int4 = (
            None
            if residual_int4_codes is None
            else torch.as_tensor(
                residual_int4_codes, device=self.device
            ).contiguous()
        )
        for supplied, name in (
            (supplied_coefficients, "residual_coefficients"),
            (supplied_int4, "residual_int4_codes"),
        ):
            if supplied is not None and supplied.shape != (
                count,
                self.residual_rank,
            ):
                raise ValueError(f"{name} must have shape (n, 32)")
        if supplied_coefficients is not None and not bool(
            torch.isfinite(supplied_coefficients).all().item()
        ):
            raise ValueError("residual_coefficients must be finite")
        if supplied_int4 is not None:
            integer_dtypes = {
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            }
            if supplied_int4.dtype not in integer_dtypes:
                raise ValueError("residual_int4_codes must use an integer dtype")
            supplied_wide = supplied_int4.to(torch.int64)
            if bool(((supplied_wide < -7) | (supplied_wide > 7)).any().item()):
                raise ValueError(
                    "residual_int4_codes must lie in [-7, 7]; -8 is reserved"
                )
            supplied_int4 = supplied_wide.to(torch.int8).contiguous()

        chosen_residual_codes = torch.empty(
            (count, self.residual_rank), dtype=torch.int8, device=self.device
        )
        encoded: list[tuple[Any, Any, Any]] = []
        for route in range(self.n_routes):
            selected = torch.nonzero(chosen_routes == route, as_tuple=False).flatten()
            if int(selected.numel()) == 0:
                encoded.append(
                    (
                        selected,
                        torch.empty(
                            (0, self.code_bytes),
                            dtype=torch.uint8,
                            device=self.device,
                        ),
                        torch.empty(
                            (0, self.residual_bytes),
                            dtype=torch.uint8,
                            device=self.device,
                        ),
                    )
                )
                continue
            transformed: Optional[Any]
            if retained_route_codes is None:
                transformed = normalized[selected] @ self.rotations[route]
                codes = torch.bucketize(transformed, self.edges).to(torch.uint8)
            else:
                transformed = None
                codes = retained_route_codes[selected]
            reconstruction = self.centers[codes.to(torch.int64)]
            if scales is None and use_scale and retained_route_scales is None:
                if metric is None:
                    if transformed is None:
                        raise RuntimeError(
                            "retained route codes require retained route scales"
                        )
                    numerator = (transformed * reconstruction).sum(dim=1)
                    denominator = reconstruction.square().sum(dim=1).clamp_min(1e-12)
                else:
                    candidate = reconstruction @ self.rotations[route].T
                    if metric_kind == "full_psd_matrix":
                        candidate_metric = candidate @ metric
                        numerator = (candidate_metric * normalized[selected]).sum(dim=1)
                        denominator = (candidate_metric * candidate).sum(dim=1).clamp_min(1e-12)
                    else:
                        candidate_projection = candidate @ metric
                        target_projection = normalized[selected] @ metric
                        numerator = (candidate_projection * target_projection).sum(dim=1)
                        denominator = candidate_projection.square().sum(dim=1).clamp_min(1e-12)
                chosen_scales[selected] = self._effective_storage_scale(
                    numerator / denominator
                )
            candidate = (
                chosen_scales[selected, None]
                * (reconstruction @ self.rotations[route].T)
            )
            if supplied_int4 is not None:
                int4_codes = supplied_int4[selected]
            elif retained_route_residual_codes is not None:
                int4_codes = retained_route_residual_codes[selected]
            else:
                coefficients = (
                    supplied_coefficients[selected]
                    if supplied_coefficients is not None
                    else (normalized[selected] - candidate)
                    @ self._residual_basis(route)
                )
                int4_codes = torch.round(
                    coefficients / self._residual_scale(route)[None, :]
                ).clamp(-7, 7).to(torch.int8)
            chosen_residual_codes[selected] = int4_codes
            encoded.append(
                (
                    selected,
                    _pack_2bit_cuda(codes),
                    pack_signed_int4_cuda(int4_codes),
                )
            )
        return chosen_routes, chosen_scales, chosen_residual_codes, encoded

    def _write_route(
        self,
        route: int,
        packed: Any,
        residual_packed: Any,
        ids: Any,
        scales: Any,
    ) -> int:
        offset = 0
        touched = 0
        count = int(packed.shape[0])
        while offset < count:
            page = self.pages[route][-1] if self.pages[route] else self._new_page(route)
            if page.remaining == 0:
                page.sealed = True
                page = self._new_page(route)
            take = min(page.remaining, count - offset)
            start = page.size
            stop = start + take
            page.codes[start:stop].copy_(packed[offset : offset + take])
            page.residual_codes[start:stop].copy_(
                residual_packed[offset : offset + take]
            )
            page.global_ids[start:stop].copy_(ids[offset : offset + take])
            if page.scales is not None:
                page.scales[start:stop].copy_(scales[offset : offset + take])
            page.size = stop
            written_ids = ids[offset : offset + take].detach().cpu().tolist()
            for relative, global_id in enumerate(written_ids):
                self._locations[int(global_id)] = (
                    int(route),
                    int(page.ordinal),
                    int(start + relative),
                )
            if page.size == page.capacity:
                page.sealed = True
            offset += take
            touched += 1
        return touched

    def append(
        self,
        labels: Any,
        global_ids: Optional[Any] = None,
        *,
        routing: str = "euclidean",
        use_scale: bool = True,
        metric_matrix: Optional[Any] = None,
        route_ids: Optional[Any] = None,
        scales: Optional[Any] = None,
        residual_coefficients: Optional[Any] = None,
        residual_int4_codes: Optional[Any] = None,
        random_seed: int = 0,
    ) -> AppendResult:
        """Encode and append labels without touching a previously used byte."""

        torch = _torch()
        wall_started = time.perf_counter()
        labels_cuda = _as_cuda_matrix(labels, self.dimension, self.device, "labels")
        count = int(labels_cuda.shape[0])
        if self.capacity is not None and self.num_labels + count > self.capacity:
            raise RuntimeError("append exceeds the configured hard capacity")
        ids_numpy = self._prepare_ids(global_ids, count)
        ids_cuda = torch.as_tensor(ids_numpy, dtype=torch.int64, device=self.device)
        route_value = None if route_ids is None else torch.as_tensor(route_ids, device=self.device)
        scale_value = None if scales is None else torch.as_tensor(scales, device=self.device)
        residual_coefficient_value = (
            None
            if residual_coefficients is None
            else torch.as_tensor(
                residual_coefficients, dtype=torch.float32, device=self.device
            )
        )
        residual_int4_value = (
            None
            if residual_int4_codes is None
            else torch.as_tensor(
                residual_int4_codes, device=self.device
            )
        )
        if str(routing) == "random" and route_value is None:
            route_value = random_routes_cuda(
                ids_cuda,
                self.n_routes,
                int(random_seed),
                device=self.device,
            )
        if route_value is not None and route_value.shape != (count,):
            raise ValueError("route_ids must be row-aligned")
        if scale_value is not None and scale_value.shape != (count,):
            raise ValueError("scales must be row-aligned")
        for value, name in (
            (residual_coefficient_value, "residual_coefficients"),
            (residual_int4_value, "residual_int4_codes"),
        ):
            if value is not None and value.shape != (count, self.residual_rank):
                raise ValueError(f"{name} must have shape (n, 32)")

        before_manifest = (
            self._prefix_manifest() if self.verify_immutability_on_append else []
        )
        memory_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        started.record()

        all_routes: list[Any] = []
        all_scales: list[Any] = []
        all_residual_codes: list[Any] = []
        pages_touched = 0
        for chunk_start in range(0, count, self.encoding_chunk_size):
            chunk_stop = min(chunk_start + self.encoding_chunk_size, count)
            chunk_routes = (
                None if route_value is None else route_value[chunk_start:chunk_stop]
            )
            chunk_scales = (
                None if scale_value is None else scale_value[chunk_start:chunk_stop]
            )
            chunk_residual_coefficients = (
                None
                if residual_coefficient_value is None
                else residual_coefficient_value[chunk_start:chunk_stop]
            )
            chunk_residual_int4 = (
                None
                if residual_int4_value is None
                else residual_int4_value[chunk_start:chunk_stop]
            )
            (
                chosen_routes,
                chosen_scales,
                chosen_residual_codes,
                encoded,
            ) = self._encode_chunk(
                labels_cuda[chunk_start:chunk_stop],
                routing=str(routing),
                use_scale=bool(use_scale),
                metric_matrix=metric_matrix,
                route_ids=chunk_routes,
                scales=chunk_scales,
                residual_coefficients=chunk_residual_coefficients,
                residual_int4_codes=chunk_residual_int4,
                random_seed=int(random_seed) + chunk_start,
            )
            all_routes.append(chosen_routes)
            all_scales.append(chosen_scales)
            all_residual_codes.append(chosen_residual_codes)
            chunk_ids = ids_cuda[chunk_start:chunk_stop]
            for route, (selected, packed, residual_packed) in enumerate(encoded):
                if int(selected.numel()) == 0:
                    continue
                pages_touched += self._write_route(
                    route,
                    packed,
                    residual_packed,
                    chunk_ids[selected],
                    chosen_scales[selected],
                )

        stopped.record()
        stopped.synchronize()
        insertion_cuda_seconds = float(started.elapsed_time(stopped)) / 1000.0
        memory_after = int(torch.cuda.memory_allocated(self.device))
        peak = int(torch.cuda.max_memory_allocated(self.device))
        temporary = max(0, peak - max(memory_before, memory_after))

        self.num_labels += count
        self._global_ids.update(int(item) for item in ids_numpy.tolist())
        self._next_global_id = max(self._next_global_id, int(ids_numpy.max()) + 1)
        self._stats["append_calls"] += 1
        self._stats["pages_touched"] = pages_touched
        self._stats["peak_temp_bytes"] = max(
            int(self._stats["peak_temp_bytes"]), temporary
        )
        self._stats["peak_process_vram_bytes"] = max(
            int(self._stats["peak_process_vram_bytes"]), peak
        )
        if self.verify_immutability_on_append:
            self._verify_old_prefixes(before_manifest)
        self._refresh_memory_stats()

        selected_routes = torch.cat(all_routes)
        selected_scales = torch.cat(all_scales)
        selected_residual_codes = torch.cat(all_residual_codes)
        selected_routes_numpy = selected_routes.cpu().numpy()
        effective_scales = (
            selected_scales
            if self.scale_dtype is None
            else selected_scales.to(self.scale_dtype).float()
        )
        selected_scales_numpy = effective_scales.cpu().numpy().astype(np.float32, copy=False)
        insertion_wall_seconds = time.perf_counter() - wall_started
        self._stats["insertion_seconds"] += insertion_wall_seconds
        self._stats["insertion_cuda_seconds"] += insertion_cuda_seconds
        self._stats["last_insertion_seconds"] = insertion_wall_seconds
        self._stats["last_insertion_cuda_seconds"] = insertion_cuda_seconds
        return AppendResult(
            route_ids=selected_routes_numpy,
            scales=selected_scales_numpy,
            residual_codes=selected_residual_codes.cpu().numpy(),
            insertion_time_ms=1000.0 * insertion_wall_seconds,
            metadata={
                "routing": str(routing),
                "use_scale": bool(use_scale),
                "route_objective_scale": (
                    "not_used"
                    if not bool(use_scale)
                    else f"{self.scale_dtype_name}_rounded_then_float32"
                ),
                "route_objective_scale_recomputed_after_selection": False,
                "route_objective_physical_scale_mismatches": 0,
                "route_objective_base_codes_recomputed_after_selection": False,
                "route_objective_physical_base_code_mismatches": 0,
                "route_objective_residual_codes_recomputed_after_selection": False,
                "route_objective_physical_residual_code_mismatches": 0,
                "residual_source": (
                    "supplied_int4"
                    if residual_int4_codes is not None
                    else (
                        "supplied_coefficients_quantized"
                        if residual_coefficients is not None
                        else "label_residual_projected_and_quantized"
                    )
                ),
                "metric_representation": (
                    "none"
                    if metric_matrix is None
                    else (
                        "full_psd_matrix"
                        if int(torch.as_tensor(metric_matrix).shape[1]) == self.dimension
                        else "low_rank_factor"
                    )
                ),
                "pages_touched": pages_touched,
                "old_bytes_rewritten": 0,
                "insertion_wall_seconds": insertion_wall_seconds,
                "insertion_cuda_seconds": insertion_cuda_seconds,
                "cpu_fallback": False,
            },
        )

    def _refresh_memory_stats(self) -> None:
        all_pages = [page for pages in self.pages for page in pages]
        base_resident = int(
            sum(page.codes.nelement() * page.codes.element_size() for page in all_pages)
        )
        base_used = int(
            sum(page.size * self.code_bytes for page in all_pages)
        )
        residual_resident = int(
            sum(
                page.residual_codes.nelement()
                * page.residual_codes.element_size()
                for page in all_pages
            )
        )
        residual_used = int(
            sum(page.size * self.residual_bytes for page in all_pages)
        )
        self._stats["base_packed_resident_bytes"] = base_resident
        self._stats["base_packed_used_bytes"] = base_used
        self._stats["residual_packed_resident_bytes"] = residual_resident
        self._stats["residual_packed_used_bytes"] = residual_used
        self._stats["packed_resident_bytes"] = base_resident + residual_resident
        self._stats["packed_used_bytes"] = base_used + residual_used
        self._stats["complete_resident_bytes"] = int(
            sum(page.allocated_bytes() for page in all_pages)
        )

    def route_counts(self) -> list[int]:
        return [int(sum(page.size for page in pages)) for pages in self.pages]

    def byte_ledger(self) -> Dict[str, Any]:
        """Exact tensor allocation/use ledger, including page fragmentation."""

        routes: list[Dict[str, Any]] = []
        packed_allocated = packed_used = 0
        residual_allocated = residual_used = 0
        ids_allocated = ids_used = 0
        scales_allocated = scales_used = 0
        page_count = 0
        for route, route_pages in enumerate(self.pages):
            route_packed_allocated = sum(
                page.codes.nelement() * page.codes.element_size()
                for page in route_pages
            )
            route_packed_used = sum(
                page.size * self.code_bytes for page in route_pages
            )
            route_residual_allocated = sum(
                page.residual_codes.nelement()
                * page.residual_codes.element_size()
                for page in route_pages
            )
            route_residual_used = sum(
                page.size * self.residual_bytes for page in route_pages
            )
            route_ids_allocated = sum(
                page.global_ids.nelement() * page.global_ids.element_size()
                for page in route_pages
            )
            route_ids_used = sum(
                page.size * page.global_ids.element_size() for page in route_pages
            )
            route_scales_allocated = sum(
                0
                if page.scales is None
                else page.scales.nelement() * page.scales.element_size()
                for page in route_pages
            )
            route_scales_used = sum(
                0
                if page.scales is None
                else page.size * page.scales.element_size()
                for page in route_pages
            )
            allocated = (
                route_packed_allocated
                + route_residual_allocated
                + route_ids_allocated
                + route_scales_allocated
            )
            used = (
                route_packed_used
                + route_residual_used
                + route_ids_used
                + route_scales_used
            )
            routes.append(
                {
                    "route": route,
                    "labels": int(sum(page.size for page in route_pages)),
                    "pages": len(route_pages),
                    "packed_allocated_bytes": int(route_packed_allocated),
                    "packed_used_bytes": int(route_packed_used),
                    "residual_packed_allocated_bytes": int(
                        route_residual_allocated
                    ),
                    "residual_packed_used_bytes": int(route_residual_used),
                    "id_allocated_bytes": int(route_ids_allocated),
                    "id_used_bytes": int(route_ids_used),
                    "scale_allocated_bytes": int(route_scales_allocated),
                    "scale_used_bytes": int(route_scales_used),
                    "complete_allocated_bytes": int(allocated),
                    "complete_used_bytes": int(used),
                    "fragmentation_bytes": int(allocated - used),
                }
            )
            packed_allocated += route_packed_allocated
            packed_used += route_packed_used
            residual_allocated += route_residual_allocated
            residual_used += route_residual_used
            ids_allocated += route_ids_allocated
            ids_used += route_ids_used
            scales_allocated += route_scales_allocated
            scales_used += route_scales_used
            page_count += len(route_pages)
        complete_allocated = (
            packed_allocated + residual_allocated + ids_allocated + scales_allocated
        )
        complete_used = packed_used + residual_used + ids_used + scales_used
        model_parameter_bytes = int(
            self.rotations.nelement() * self.rotations.element_size()
            + self.centers.nelement() * self.centers.element_size()
            + self.edges.nelement() * self.edges.element_size()
            + self.residual_bases.nelement() * self.residual_bases.element_size()
            + self.residual_scales.nelement() * self.residual_scales.element_size()
        )
        route_bits = max(0, int(math.ceil(math.log2(self.n_routes))))
        charged_route_bytes = int(math.ceil(self.num_labels * route_bits / 8.0))
        physical_record_used = packed_used + residual_used + scales_used
        # Route is implicit in page ownership; no per-label route byte is
        # stored.  These four int64 fields are the stable serialized page
        # record, distinct from implementation-dependent Python object size.
        page_metadata_bytes = page_count * 4 * 8
        return {
            "scale_dtype": self.scale_dtype_name,
            "route_objective_scale_rounding": (
                "cast_to_physical_scale_dtype_then_float32_objective"
            ),
            "scale_bytes_per_label": (
                0
                if self.scale_dtype is None
                else (2 if self.scale_dtype_name == "float16" else 4)
            ),
            "base_code_bytes_per_label": self.code_bytes,
            "residual_rank": self.residual_rank,
            "residual_bits_per_coefficient": 4,
            "residual_packed_bytes_per_label": self.residual_bytes,
            "route_id_bytes_per_label": 0,
            "charged_route_bits_per_label": route_bits,
            "charged_route_bytes": charged_route_bytes,
            "route_partition_is_page_implicit": True,
            "page_count": int(page_count),
            "serialized_page_metadata_bytes": int(page_metadata_bytes),
            "packed_allocated_bytes": int(packed_allocated),
            "packed_used_bytes": int(packed_used),
            "residual_packed_allocated_bytes": int(residual_allocated),
            "residual_packed_used_bytes": int(residual_used),
            "id_allocated_bytes": int(ids_allocated),
            "id_used_bytes": int(ids_used),
            "scale_allocated_bytes": int(scales_allocated),
            "scale_used_bytes": int(scales_used),
            "complete_allocated_bytes": int(complete_allocated),
            "complete_used_bytes": int(complete_used),
            "physical_record_used_bytes": int(physical_record_used),
            "complete_charged_record_bytes": int(
                physical_record_used + charged_route_bytes
            ),
            "complete_charged_bits_per_label": int(
                8 * (self.code_bytes + self.residual_bytes + 2) + route_bits
            ),
            "model_parameter_bytes": model_parameter_bytes,
            "total_index_allocated_bytes": int(
                complete_allocated + model_parameter_bytes
            ),
            "total_index_used_bytes": int(complete_used + model_parameter_bytes),
            "fragmentation_bytes": int(complete_allocated - complete_used),
            "fragmentation_fraction": (
                0.0
                if complete_allocated == 0
                else float((complete_allocated - complete_used) / complete_allocated)
            ),
            "routes": routes,
        }

    def _excluded_array(self, value: Optional[Any], query_count: int) -> np.ndarray:
        if value is None:
            return np.full((query_count, 1), -1, dtype=np.int64)
        if isinstance(value, np.ndarray) and value.ndim == 2:
            array = np.asarray(value, dtype=np.int64)
        else:
            rows = [np.asarray(row, dtype=np.int64).reshape(-1) for row in value]
            if len(rows) != query_count:
                raise ValueError("excluded_global_ids must have one row per query")
            width = max(1, max((row.size for row in rows), default=0))
            array = np.full((query_count, width), -1, dtype=np.int64)
            for index, row in enumerate(rows):
                array[index, : row.size] = row
        if array.shape[0] != query_count or array.ndim != 2:
            raise ValueError("excluded_global_ids must be a two-dimensional matrix")
        if array.shape[1] > MAX_FILTER_IDS_PER_QUERY or np.any(array < -1):
            raise ValueError(
                f"at most {MAX_FILTER_IDS_PER_QUERY} nonnegative filter IDs per query are supported"
            )
        return np.ascontiguousarray(array)

    def _filter_plan(
        self, excluded: np.ndarray
    ) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
        """Resolve global filter IDs to page-local CUDA scatter coordinates."""

        pending: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for query, row in enumerate(excluded):
            for global_id in row:
                if int(global_id) < 0:
                    continue
                location = self._locations.get(int(global_id))
                if location is None:
                    continue
                route, page, offset = location
                pending.setdefault((route, page), []).append((query, offset))
        output: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        for key, values in pending.items():
            pairs = np.asarray(values, dtype=np.int64)
            output[key] = (
                np.ascontiguousarray(pairs[:, 0]),
                np.ascontiguousarray(pairs[:, 1]),
            )
        return output

    def _scatter_page_filters(
        self,
        scores: Any,
        plan: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
        page: _RoutePage,
        query_start: int,
        query_stop: int,
    ) -> None:
        torch = _torch()
        coordinates = plan.get((page.route, page.ordinal))
        if coordinates is None:
            return
        all_rows, all_columns = coordinates
        selected = (all_rows >= int(query_start)) & (all_rows < int(query_stop))
        if not np.any(selected):
            return
        rows = torch.as_tensor(
            all_rows[selected] - int(query_start),
            dtype=torch.int64,
            device=self.device,
        )
        columns = torch.as_tensor(
            all_columns[selected], dtype=torch.int64, device=self.device
        )
        scores[rows, columns] = -float("inf")

    def _page_filter_mask(
        self,
        plan: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]],
        page: _RoutePage,
        query_start: int,
        query_stop: int,
    ) -> Optional[Any]:
        """Construct a CUDA byte mask consumed before Triton block selection."""

        coordinates = plan.get((page.route, page.ordinal))
        if coordinates is None:
            return None
        all_rows, all_columns = coordinates
        selected = (all_rows >= int(query_start)) & (all_rows < int(query_stop))
        if not np.any(selected):
            return None
        torch = _torch()
        mask = torch.zeros(
            (int(query_stop - query_start), page.size),
            dtype=torch.uint8,
            device=self.device,
        )
        rows = torch.as_tensor(
            all_rows[selected] - int(query_start),
            dtype=torch.int64,
            device=self.device,
        )
        columns = torch.as_tensor(
            all_columns[selected], dtype=torch.int64, device=self.device
        )
        mask[rows, columns] = 1
        return mask

    def _score_page(
        self, lut: Any, residual_query: Any, page: _RoutePage, excluded: Any
    ) -> Any:
        torch = _torch()
        if triton is None:  # pragma: no cover - constructor already fails closed
            raise RuntimeError("Triton is unavailable")
        scores = torch.empty(
            (lut.shape[0], page.size), dtype=torch.float32, device=self.device
        )
        block_labels = 4
        block_bytes = int(triton.next_power_of_2(self.code_bytes))
        dummy_scale = page.codes.reshape(-1)
        _packed_residual_score_kernel[
            (int(lut.shape[0]), triton.cdiv(page.size, block_labels))
        ](
            lut,
            page.codes,
            residual_query,
            page.residual_codes,
            page.global_ids,
            dummy_scale if page.scales is None else page.scales,
            excluded,
            scores,
            page.size,
            dimension=self.dimension,
            code_bytes=self.code_bytes,
            residual_rank=self.residual_rank,
            residual_bytes=self.residual_bytes,
            max_excluded=int(excluded.shape[1]),
            has_scale=page.scales is not None,
            block_labels=block_labels,
            block_bytes=block_bytes,
            num_warps=4,
        )
        return scores

    def _block_topk_page_keys(
        self,
        lut: Any,
        residual_query: Any,
        page: _RoutePage,
        excluded: Any,
        *,
        id_bits: int,
        topk: int,
        page_filter: Optional[Any],
    ) -> Any:
        """Return exact per-block ranking keys without a page score matrix."""

        torch = _torch()
        if triton is None:  # pragma: no cover - constructor already fails closed
            raise RuntimeError("Triton is unavailable")
        if int(topk) <= 0 or int(topk) > MAX_MEMORY_BOUNDED_TOPK:
            raise ValueError(
                f"memory-bounded block top-k supports topk in 1..{MAX_MEMORY_BOUNDED_TOPK}"
            )
        block_labels = BLOCK_TOPK_LABELS
        block_topk = int(triton.next_power_of_2(int(topk)))
        n_blocks = int(triton.cdiv(page.size, block_labels))
        keys = torch.empty(
            (int(lut.shape[0]), n_blocks, block_topk),
            dtype=torch.int64,
            device=self.device,
        )
        dummy_scale = page.codes.reshape(-1)
        dummy_filter = page.codes.reshape(-1)
        _packed_residual_block_topk_kernel[(int(lut.shape[0]), n_blocks)](
            lut,
            page.codes,
            residual_query,
            page.residual_codes,
            page.global_ids,
            dummy_scale if page.scales is None else page.scales,
            excluded,
            dummy_filter if page_filter is None else page_filter,
            keys,
            page.size,
            n_blocks,
            dimension=self.dimension,
            code_bytes=self.code_bytes,
            residual_rank=self.residual_rank,
            residual_bytes=self.residual_bytes,
            id_bits=int(id_bits),
            max_excluded=int(excluded.shape[1]),
            has_scale=page.scales is not None,
            has_page_filter=page_filter is not None,
            block_labels=block_labels,
            byte_tile=BLOCK_TOPK_BYTE_TILE,
            block_topk=block_topk,
            num_warps=8,
        )
        return keys.reshape(int(lut.shape[0]), n_blocks * block_topk)

    def search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
        search_mode: str = "auto",
    ) -> RoutedSearchResult:
        """Exhaustively search all immutable route pages on CUDA.

        ``memory_bounded`` fuses packed scoring and exact block-local ranking
        in Triton, then merges the retained composite keys with Torch CUDA.
        ``debug_full_scores`` preserves the audited page-score implementation.
        ``auto`` selects the memory-bounded path for top-k up to 32.
        """

        torch = _torch()
        wall_started = time.perf_counter()
        if self.num_labels == 0:
            raise RuntimeError("cannot search an empty index")
        if int(topk) <= 0 or int(topk) > self.num_labels:
            raise ValueError("topk must be in 1..num_labels")
        if str(search_mode) not in {"auto", "memory_bounded", "debug_full_scores"}:
            raise ValueError(
                "search_mode must be auto, memory_bounded, or debug_full_scores"
            )
        resolved_mode = (
            "memory_bounded"
            if str(search_mode) == "auto" and int(topk) <= MAX_MEMORY_BOUNDED_TOPK
            else (
                "debug_full_scores" if str(search_mode) == "auto" else str(search_mode)
            )
        )
        if (
            resolved_mode == "memory_bounded"
            and int(topk) > MAX_MEMORY_BOUNDED_TOPK
        ):
            raise ValueError(
                f"memory_bounded search currently supports topk <= {MAX_MEMORY_BOUNDED_TOPK}"
            )
        query_cuda = _normalize_rows(
            _as_cuda_matrix(queries, self.dimension, self.device, "queries")
        )
        excluded_array = self._excluded_array(
            excluded_global_ids, int(query_cuda.shape[0])
        )
        fused_filter = int(excluded_array.shape[1]) <= FUSED_FILTER_IDS_PER_QUERY
        if fused_filter:
            filter_application = "triton_fused_global_id_compare"
        elif resolved_mode == "memory_bounded":
            filter_application = "cuda_page_mask_scatter_then_triton_pre_topk_filter"
        else:
            filter_application = "cuda_page_local_score_scatter"
        if fused_filter:
            excluded_all = torch.as_tensor(
                excluded_array, dtype=torch.int64, device=self.device
            ).contiguous()
            filter_plan: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
        else:
            excluded_all = torch.full(
                (int(query_cuda.shape[0]), 1),
                -1,
                dtype=torch.int64,
                device=self.device,
            )
            filter_plan = self._filter_plan(excluded_array)
        id_bits = max(1, max(self._global_ids).bit_length())
        output_scores = np.empty(
            (int(query_cuda.shape[0]), int(topk)), dtype=np.float32
        )
        output_ids = np.empty(
            (int(query_cuda.shape[0]), int(topk)), dtype=np.int64
        )

        memory_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        started.record()
        page_count = sum(1 for route_pages in self.pages for page in route_pages if page.size)
        page_visits = 0
        candidate_key_peak_bytes = 0
        page_filter_mask_peak_bytes = 0
        full_page_score_peak_bytes = 0
        for query_start in range(0, int(query_cuda.shape[0]), self.query_chunk_size):
            query_stop = min(
                query_start + self.query_chunk_size, int(query_cuda.shape[0])
            )
            query_chunk = query_cuda[query_start:query_stop]
            excluded = excluded_all[query_start:query_stop]
            best_scores: Optional[Any] = None
            best_ids: Optional[Any] = None
            best_keys: Optional[Any] = None
            for route, route_pages in enumerate(self.pages):
                if not any(page.size for page in route_pages):
                    continue
                # Rotation and the four-entry coordinate LUT are constructed
                # exactly once for this route/query chunk and shared by pages.
                rotated = query_chunk @ self.rotations[route]
                lut = (rotated[:, :, None] * self.centers[None, None, :]).contiguous()
                residual_query = (
                    (query_chunk @ self._residual_basis(route))
                    * self._residual_scale(route)[None, :]
                ).contiguous()
                for page in route_pages:
                    if page.size == 0:
                        continue
                    full_page_score_peak_bytes = max(
                        full_page_score_peak_bytes,
                        int(query_stop - query_start) * page.size * 4,
                    )
                    if resolved_mode == "memory_bounded":
                        page_filter = (
                            None
                            if fused_filter
                            else self._page_filter_mask(
                                filter_plan,
                                page,
                                query_start,
                                query_stop,
                            )
                        )
                        if page_filter is not None:
                            page_filter_mask_peak_bytes = max(
                                page_filter_mask_peak_bytes,
                                int(page_filter.nelement() * page_filter.element_size()),
                            )
                        page_keys = self._block_topk_page_keys(
                            lut,
                            residual_query,
                            page,
                            excluded,
                            id_bits=id_bits,
                            topk=int(topk),
                            page_filter=page_filter,
                        )
                        candidate_key_peak_bytes = max(
                            candidate_key_peak_bytes,
                            int(page_keys.nelement() * page_keys.element_size()),
                        )
                        retain = min(int(topk), int(page_keys.shape[1]))
                        # Exactness: a member of the global top-k cannot rank
                        # below k within its own disjoint label block; if it
                        # did, that block alone would contain k better keys.
                        # Thus block top-k union followed by exact key top-k is
                        # identical to ranking every page score at once.
                        page_best = torch.topk(
                            page_keys,
                            k=retain,
                            dim=1,
                            largest=True,
                            sorted=True,
                        ).values
                        merged_keys = (
                            page_best
                            if best_keys is None
                            else torch.cat((best_keys, page_best), dim=1)
                        )
                        best_keys = torch.topk(
                            merged_keys,
                            k=min(int(topk), int(merged_keys.shape[1])),
                            dim=1,
                            largest=True,
                            sorted=True,
                        ).values
                    else:
                        page_scores = self._score_page(
                            lut, residual_query, page, excluded
                        )
                        if not fused_filter:
                            self._scatter_page_filters(
                                page_scores,
                                filter_plan,
                                page,
                                query_start,
                                query_stop,
                            )
                        candidate_scores, candidate_ids = _select_topk(
                            page_scores,
                            page.global_ids[: page.size],
                            int(topk),
                            id_bits,
                        )
                        best_scores, best_ids = _merge_topk(
                            best_scores,
                            best_ids,
                            candidate_scores,
                            candidate_ids,
                            int(topk),
                            id_bits,
                        )
                    page_visits += 1
            if resolved_mode == "memory_bounded":
                if best_keys is None or best_keys.shape[1] < int(topk):
                    raise RuntimeError("index contained too few searchable labels")
                if bool((best_keys < 0).any().item()):
                    raise ValueError(
                        "a query excludes too many labels for the requested topk"
                    )
                best_scores, best_ids = _decode_float32_ranking_keys(
                    best_keys, id_bits
                )
            if best_scores is None or best_ids is None or best_scores.shape[1] < int(topk):
                raise RuntimeError("index contained too few searchable labels")
            if bool(torch.isneginf(best_scores).any().item()):
                raise ValueError("a query excludes too many labels for the requested topk")
            output_scores[query_start:query_stop] = best_scores.cpu().numpy()
            output_ids[query_start:query_stop] = best_ids.cpu().numpy()

        stopped.record()
        stopped.synchronize()
        query_cuda_seconds = float(started.elapsed_time(stopped)) / 1000.0
        peak = int(torch.cuda.max_memory_allocated(self.device))
        temporary = max(0, peak - memory_before)
        query_wall_seconds = time.perf_counter() - wall_started
        self._stats["query_seconds"] += query_wall_seconds
        self._stats["query_cuda_seconds"] += query_cuda_seconds
        self._stats["last_query_seconds"] = query_wall_seconds
        self._stats["last_query_cuda_seconds"] = query_cuda_seconds
        self._stats["query_calls"] += 1
        self._stats["pages_touched"] = page_count
        self._stats["page_visits"] = page_visits
        self._stats["peak_temp_bytes"] = max(
            int(self._stats["peak_temp_bytes"]), temporary
        )
        self._stats["peak_process_vram_bytes"] = max(
            int(self._stats["peak_process_vram_bytes"]), peak
        )
        self._refresh_memory_stats()
        return RoutedSearchResult(
            indices=output_ids,
            scores=output_scores,
            query_time_ms=1000.0 * query_wall_seconds,
            metadata={
                **self.instrumentation(),
                "schema_version": BACKEND_SCHEMA,
                "implementation": (
                    "triton_direct_packed_2bit_int4_residual_block_topk"
                    if resolved_mode == "memory_bounded"
                    else "triton_direct_packed_2bit_int4_residual_page_scores"
                ),
                "search_mode_requested": str(search_mode),
                "search_mode_resolved": resolved_mode,
                "ranking_contract": RANKING_CONTRACT,
                "indices_are_global_ids": True,
                "decoded_catalog_materialized": False,
                "scale_fused_in_kernel": self.scale_dtype is not None,
                "filter_application": filter_application,
                "filter_fused_in_kernel": (
                    fused_filter or resolved_mode == "memory_bounded"
                ),
                "filter_mask_construction_separate_cuda_scatter": (
                    not fused_filter and resolved_mode == "memory_bounded"
                ),
                "packed_score_fused_in_triton": True,
                "packed_signed_int4_residual_fused_in_triton": True,
                "query_rotation_lut_and_basis_projection_once_per_route_chunk": True,
                "scale_fused_with_packed_score": self.scale_dtype is not None,
                "block_topk_fused_with_packed_score": (
                    resolved_mode == "memory_bounded"
                ),
                "global_topk_merge": "torch_cuda_int64_composite_keys",
                "full_query_page_scores_materialized": (
                    resolved_mode == "debug_full_scores"
                ),
                "candidate_key_peak_bytes": candidate_key_peak_bytes,
                "block_topk_labels": BLOCK_TOPK_LABELS,
                "block_topk_byte_tile": BLOCK_TOPK_BYTE_TILE,
                "page_filter_mask_peak_bytes": page_filter_mask_peak_bytes,
                "full_page_score_bytes_avoided_peak": (
                    full_page_score_peak_bytes
                    if resolved_mode == "memory_bounded"
                    else 0
                ),
                "max_filter_ids_per_query": MAX_FILTER_IDS_PER_QUERY,
                "query_wall_seconds": query_wall_seconds,
                "query_cuda_seconds": query_cuda_seconds,
                "cpu_fallback": False,
            },
        )

    def save_snapshot(self, path: str | pathlib.Path) -> pathlib.Path:
        """Serialize only used page prefixes plus checksums for restart."""

        torch = _torch()
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        page_records: list[Dict[str, Any]] = []
        for route_pages in self.pages:
            for page in route_pages:
                codes = page.codes[: page.size].detach().cpu().contiguous()
                residual_codes = (
                    page.residual_codes[: page.size].detach().cpu().contiguous()
                )
                ids = page.global_ids[: page.size].detach().cpu().contiguous()
                scales = (
                    None
                    if page.scales is None
                    else page.scales[: page.size].detach().cpu().contiguous()
                )
                record: Dict[str, Any] = {
                    "route": page.route,
                    "ordinal": page.ordinal,
                    "size": page.size,
                    "sealed": page.sealed,
                    "codes": codes,
                    "residual_codes": residual_codes,
                    "global_ids": ids,
                    "scales": scales,
                    "codes_sha256": _tensor_sha256(codes),
                    "residual_codes_sha256": _tensor_sha256(residual_codes),
                    "ids_sha256": _tensor_sha256(ids),
                    "scales_sha256": (
                        None if scales is None else _tensor_sha256(scales)
                    ),
                }
                page_records.append(record)
        payload = {
            "schema_version": BACKEND_SCHEMA,
            "dimension": self.dimension,
            "bits": self.bits,
            "route_seeds": list(self.route_seeds),
            "capacity": self.capacity,
            "page_size": self.page_size,
            "scale_dtype": self.scale_dtype_name,
            "query_chunk_size": self.query_chunk_size,
            "encoding_chunk_size": self.encoding_chunk_size,
            "centers": self.centers.detach().cpu().contiguous(),
            "edges": self.edges.detach().cpu().contiguous(),
            "rotations": self.rotations.detach().cpu().contiguous(),
            "residual_bases": self.residual_bases.detach().cpu().contiguous(),
            "residual_scales": self.residual_scales.detach().cpu().contiguous(),
            "centers_sha256": _tensor_sha256(self.centers),
            "edges_sha256": _tensor_sha256(self.edges),
            "rotations_sha256": _tensor_sha256(self.rotations),
            "residual_bases_sha256": _tensor_sha256(self.residual_bases),
            "residual_scales_sha256": _tensor_sha256(self.residual_scales),
            "quantizer_origin": self.quantizer_origin,
            "rotation_origin": self.rotation_origin,
            "residual_basis_origin": self.residual_basis_origin,
            "residual_scale_origin": self.residual_scale_origin,
            "pages": page_records,
            "num_labels": self.num_labels,
            "stats": dict(self._stats),
        }
        torch.save(payload, target)
        return target

    save = save_snapshot

    @classmethod
    def load_snapshot(
        cls,
        path: str | pathlib.Path,
        *,
        device: int = 0,
        verify_immutability_on_append: bool = False,
    ) -> "RoutedResidualPagedCudaIndex":
        """Restart a live paged session and verify every serialized prefix."""

        torch = _torch()
        source = pathlib.Path(path)
        payload = torch.load(source, map_location="cpu", weights_only=True)
        if payload.get("schema_version") != BACKEND_SCHEMA or int(
            payload.get("bits", -1)
        ) != 2:
            raise RuntimeError("snapshot schema or bit width is incompatible")
        for name in (
            "centers",
            "edges",
            "rotations",
            "residual_bases",
            "residual_scales",
        ):
            if _tensor_sha256(payload[name]) != payload[f"{name}_sha256"]:
                raise RuntimeError(f"snapshot {name} checksum mismatch")
        index = cls(
            int(payload["dimension"]),
            bits=2,
            route_seeds=tuple(int(value) for value in payload["route_seeds"]),
            capacity=payload["capacity"],
            page_size=int(payload["page_size"]),
            scale_dtype=str(payload["scale_dtype"]),
            centers=payload["centers"],
            edges=payload["edges"],
            rotations=payload["rotations"],
            residual_bases=payload["residual_bases"],
            residual_scales=payload["residual_scales"],
            device=int(device),
            query_chunk_size=int(payload["query_chunk_size"]),
            encoding_chunk_size=int(payload["encoding_chunk_size"]),
            verify_immutability_on_append=verify_immutability_on_append,
        )
        index.quantizer_origin = str(payload["quantizer_origin"])
        index.rotation_origin = str(payload["rotation_origin"])
        index.residual_basis_origin = str(payload["residual_basis_origin"])
        index.residual_scale_origin = str(payload["residual_scale_origin"])
        for record in payload["pages"]:
            route = int(record["route"])
            expected_ordinal = len(index.pages[route])
            if int(record["ordinal"]) != expected_ordinal:
                raise RuntimeError("snapshot page ordinals are not contiguous")
            for name, checksum_name in (
                ("codes", "codes_sha256"),
                ("residual_codes", "residual_codes_sha256"),
                ("global_ids", "ids_sha256"),
            ):
                if _tensor_sha256(record[name]) != record[checksum_name]:
                    raise RuntimeError(f"snapshot page {name} checksum mismatch")
            if record["scales"] is not None and _tensor_sha256(
                record["scales"]
            ) != record["scales_sha256"]:
                raise RuntimeError("snapshot page scales checksum mismatch")
            page = index._new_page(route)
            size = int(record["size"])
            if size < 0 or size > page.capacity:
                raise RuntimeError("snapshot page size is invalid")
            page.codes[:size].copy_(record["codes"].to(index.device))
            page.residual_codes[:size].copy_(
                record["residual_codes"].to(index.device)
            )
            try:
                unpack_signed_int4_cuda(
                    page.residual_codes[:size], index.residual_rank
                )
            except ValueError as exc:
                raise RuntimeError(
                    "snapshot residual codes contain the reserved -8 value"
                ) from exc
            page.global_ids[:size].copy_(record["global_ids"].to(index.device))
            if page.scales is not None:
                if record["scales"] is None:
                    raise RuntimeError("snapshot omitted configured scale values")
                page.scales[:size].copy_(record["scales"].to(index.device))
            elif record["scales"] is not None:
                raise RuntimeError("snapshot contains scales for scale_dtype='none'")
            page.size = size
            page.sealed = bool(record["sealed"])
            restored_ids = record["global_ids"].tolist()
            for offset, global_id in enumerate(restored_ids):
                value = int(global_id)
                if value in index._global_ids:
                    raise RuntimeError("snapshot contains duplicate global IDs")
                index._global_ids.add(value)
                index._locations[value] = (route, page.ordinal, offset)
        index.num_labels = sum(index.route_counts())
        if index.num_labels != int(payload["num_labels"]):
            raise RuntimeError("snapshot label count mismatch")
        index._next_global_id = (
            0 if not index._global_ids else max(index._global_ids) + 1
        )
        restored_stats = dict(payload.get("stats", {}))
        for key in index._stats:
            if key in restored_stats:
                index._stats[key] = restored_stats[key]
        index._refresh_memory_stats()
        return index

    load = load_snapshot

    def score_rmse(
        self,
        queries: Any,
        exact_labels: Any,
        *,
        excluded_global_ids: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """CUDA score RMSE against normalized exact labels indexed by global ID.

        ``exact_labels[g]`` must be the vector for global ID ``g``.  Approximate
        scores come from the same direct packed Triton kernel as :meth:`search`;
        exact inner products, filtering masks, squared errors, and reductions
        all execute on CUDA.  A NumPy or CPU-tensor input is streamed to CUDA a
        physical page at a time rather than creating a decoded CPU catalogue.
        """

        torch = _torch()
        wall_started = time.perf_counter()
        if self.num_labels == 0:
            raise RuntimeError("cannot evaluate an empty index")
        query_cuda = _normalize_rows(
            _as_cuda_matrix(queries, self.dimension, self.device, "queries")
        )
        if not hasattr(exact_labels, "shape") or len(exact_labels.shape) != 2:
            raise ValueError("exact_labels must be a two-dimensional matrix")
        if int(exact_labels.shape[1]) != self.dimension:
            raise ValueError("exact_labels dimension disagrees with the index")
        maximum_id = max(self._global_ids)
        if int(exact_labels.shape[0]) <= maximum_id:
            raise ValueError("exact_labels must be indexable by every global ID")
        excluded_array = self._excluded_array(
            excluded_global_ids, int(query_cuda.shape[0])
        )
        filter_plan = self._filter_plan(excluded_array)
        dummy_excluded = torch.full(
            (min(self.query_chunk_size, int(query_cuda.shape[0])), 1),
            -1,
            dtype=torch.int64,
            device=self.device,
        )

        memory_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        started.record()
        sse = torch.zeros((), dtype=torch.float64, device=self.device)
        count = torch.zeros((), dtype=torch.int64, device=self.device)
        for route, route_pages in enumerate(self.pages):
            for page in route_pages:
                if page.size == 0:
                    continue
                page_ids_cuda = page.global_ids[: page.size]
                if isinstance(exact_labels, torch.Tensor):
                    if exact_labels.device.type == "cuda":
                        exact_page = exact_labels.to(
                            device=self.device, dtype=torch.float32
                        )[page_ids_cuda]
                    else:
                        page_ids_cpu = page_ids_cuda.detach().cpu()
                        exact_page = exact_labels[page_ids_cpu].to(
                            device=self.device, dtype=torch.float32
                        )
                else:
                    page_ids_numpy = page_ids_cuda.detach().cpu().numpy()
                    exact_page = torch.as_tensor(
                        np.asarray(exact_labels[page_ids_numpy], dtype=np.float32),
                        dtype=torch.float32,
                        device=self.device,
                    )
                exact_page = _normalize_rows(exact_page.contiguous())
                for query_start in range(
                    0, int(query_cuda.shape[0]), self.query_chunk_size
                ):
                    query_stop = min(
                        query_start + self.query_chunk_size,
                        int(query_cuda.shape[0]),
                    )
                    query_chunk = query_cuda[query_start:query_stop]
                    rotated = query_chunk @ self.rotations[route]
                    lut = (
                        rotated[:, :, None] * self.centers[None, None, :]
                    ).contiguous()
                    residual_query = (
                        (query_chunk @ self._residual_basis(route))
                        * self._residual_scale(route)[None, :]
                    ).contiguous()
                    approximate = self._score_page(
                        lut,
                        residual_query,
                        page,
                        dummy_excluded[: query_stop - query_start],
                    )
                    exact = query_chunk @ exact_page.T
                    valid = torch.ones_like(approximate, dtype=torch.bool)
                    coordinates = filter_plan.get((page.route, page.ordinal))
                    if coordinates is not None:
                        all_rows, all_columns = coordinates
                        selected = (all_rows >= query_start) & (all_rows < query_stop)
                        if np.any(selected):
                            rows = torch.as_tensor(
                                all_rows[selected] - query_start,
                                dtype=torch.int64,
                                device=self.device,
                            )
                            columns = torch.as_tensor(
                                all_columns[selected],
                                dtype=torch.int64,
                                device=self.device,
                            )
                            valid[rows, columns] = False
                    difference = torch.where(
                        valid, approximate - exact, torch.zeros_like(approximate)
                    )
                    sse += difference.double().square().sum()
                    count += valid.sum()
        stopped.record()
        stopped.synchronize()
        cuda_seconds = float(started.elapsed_time(stopped)) / 1000.0
        sse_value = float(sse.item())
        count_value = int(count.item())
        if count_value <= 0:
            raise ValueError("filters removed every score pair")
        wall_seconds = time.perf_counter() - wall_started
        peak = int(torch.cuda.max_memory_allocated(self.device))
        self._stats["peak_process_vram_bytes"] = max(
            int(self._stats["peak_process_vram_bytes"]), peak
        )
        self._stats["peak_temp_bytes"] = max(
            int(self._stats["peak_temp_bytes"]),
            max(0, peak - memory_before),
        )
        return {
            "rmse": float(math.sqrt(sse_value / count_value)),
            "sse": sse_value,
            "count": count_value,
            "wall_seconds": wall_seconds,
            "cuda_seconds": cuda_seconds,
            "device": str(self.device),
            "packed_score_kernel": "triton_packed_2bit_int4_residual_score_v2",
            "exact_score_kernel": "torch_cuda_float32_matmul",
            "reduction": "torch_cuda_float64_sse",
            "cpu_fallback": False,
        }

    def benchmark_search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
        warmup: int = 2,
        repetitions: int = 10,
        search_mode: str = "auto",
    ) -> Dict[str, Any]:
        """Warmup/repetition latency summary with wall and CUDA time split."""

        if int(warmup) < 0 or int(repetitions) <= 0:
            raise ValueError("warmup must be nonnegative and repetitions positive")
        for _ in range(int(warmup)):
            self.search(
                queries,
                int(topk),
                excluded_global_ids=excluded_global_ids,
                search_mode=search_mode,
            )
        wall: list[float] = []
        cuda: list[float] = []
        for _ in range(int(repetitions)):
            result = self.search(
                queries,
                int(topk),
                excluded_global_ids=excluded_global_ids,
                search_mode=search_mode,
            )
            wall.append(1000.0 * float(result.metadata["query_wall_seconds"]))
            cuda.append(1000.0 * float(result.metadata["query_cuda_seconds"]))
        wall_array = np.asarray(wall, dtype=np.float64)
        cuda_array = np.asarray(cuda, dtype=np.float64)
        query_count = int(getattr(queries, "shape")[0])
        return {
            "warmup": int(warmup),
            "repetitions": int(repetitions),
            "queries_per_repetition": query_count,
            "search_mode": str(search_mode),
            "wall_ms_p50": float(np.percentile(wall_array, 50)),
            "wall_ms_p95": float(np.percentile(wall_array, 95)),
            "cuda_ms_p50": float(np.percentile(cuda_array, 50)),
            "cuda_ms_p95": float(np.percentile(cuda_array, 95)),
            "wall_queries_per_second_p50": float(
                1000.0 * query_count / np.percentile(wall_array, 50)
            ),
            "cuda_queries_per_second_p50": float(
                1000.0 * query_count / np.percentile(cuda_array, 50)
            ),
            "cpu_fallback": False,
        }

    def instrumentation(self) -> Dict[str, Any]:
        self._refresh_memory_stats()
        payload = dict(self._stats)
        payload["route_counts"] = self.route_counts()
        payload["byte_ledger"] = self.byte_ledger()
        return payload

    def backend_record(self) -> Dict[str, Any]:
        def digest(tensor: Any) -> str:
            return _tensor_sha256(tensor)

        return {
            "schema_version": BACKEND_SCHEMA,
            "dimension": self.dimension,
            "bits": self.bits,
            "route_seeds": list(self.route_seeds),
            "n_routes": self.n_routes,
            "capacity": self.capacity,
            "page_size": self.page_size,
            "scale_dtype": self.scale_dtype_name,
            "route_objective_scale_rounding": (
                "cast_to_physical_scale_dtype_then_float32_objective"
            ),
            "code_bytes_per_label": self.code_bytes,
            "base_code_bytes_per_label": self.code_bytes,
            "residual_rank": self.residual_rank,
            "residual_bits_per_coefficient": 4,
            "residual_packed_bytes_per_label": self.residual_bytes,
            "physical_record_bytes_per_label_excluding_route": (
                self.code_bytes + self.residual_bytes + 2
            ),
            "quantizer_origin": self.quantizer_origin,
            "rotation_origin": self.rotation_origin,
            "centers_sha256": digest(self.centers),
            "edges_sha256": digest(self.edges),
            "rotations_sha256": digest(self.rotations),
            "residual_basis_origin": self.residual_basis_origin,
            "residual_scale_origin": self.residual_scale_origin,
            "residual_bases_sha256": digest(self.residual_bases),
            "residual_scales_sha256": digest(self.residual_scales),
            "residual_basis_shared_across_routes": bool(
                int(self.residual_bases.shape[0]) == 1
            ),
            "residual_scale_shared_across_routes": bool(
                int(self.residual_scales.shape[0]) == 1
            ),
            "preflight": dict(self.preflight),
            "ranking_contract": RANKING_CONTRACT,
            "packed_search": True,
            "decoded_catalog_materialized": False,
            "search_implementations": {
                "memory_bounded": {
                    "packed_base_scale_residual_filter_block_topk": (
                        "single_triton_kernel"
                    ),
                    "global_merge": "torch_cuda_int64_composite_keys",
                    "full_query_page_scores_materialized": False,
                    "maximum_topk": MAX_MEMORY_BOUNDED_TOPK,
                    "block_labels": BLOCK_TOPK_LABELS,
                    "byte_tile": BLOCK_TOPK_BYTE_TILE,
                },
                "debug_full_scores": {
                    "packed_base_scale_residual": "triton_kernel",
                    "page_and_global_topk": "torch_cuda_int64_composite_keys",
                    "full_query_page_scores_materialized": True,
                },
            },
            "append_storage": "fixed_capacity_route_pages",
            "old_bytes_rewritten_by_design": 0,
            "route_objective_scale_recomputed_after_selection": False,
            "joint_route_objective": (
                "error_after_fp16_base_scale_and_frozen_int4_residual"
            ),
            "max_filter_ids_per_query": MAX_FILTER_IDS_PER_QUERY,
            "fused_filter_ids_per_query": FUSED_FILTER_IDS_PER_QUERY,
            "cpu_fallback": False,
            "torch_cuda_device": str(self.device),
        }


def decoded_cuda_score_oracle(
    index: RoutedResidualPagedCudaIndex,
    queries: Any,
    *,
    excluded_global_ids: Optional[Any] = None,
) -> tuple[Any, Any]:
    """Small CUDA-only audit oracle; never used by production search."""

    torch = _torch()
    query_cuda = _normalize_rows(
        _as_cuda_matrix(queries, index.dimension, index.device, "queries")
    )
    excluded_array = index._excluded_array(
        excluded_global_ids, int(query_cuda.shape[0])
    )
    filter_plan = index._filter_plan(excluded_array)
    score_parts: list[Any] = []
    id_parts: list[Any] = []
    for route, route_pages in enumerate(index.pages):
        rotated = query_cuda @ index.rotations[route]
        for page in route_pages:
            if page.size == 0:
                continue
            codes = unpack_2bit_cuda(page.codes[: page.size], index.dimension)
            decoded = index.centers[codes.to(torch.int64)]
            scores = rotated @ decoded.T
            if page.scales is not None:
                scores *= page.scales[: page.size].float()[None, :]
            residual_codes = unpack_signed_int4_cuda(
                page.residual_codes[: page.size], index.residual_rank
            ).float()
            residual_query = (
                (query_cuda @ index._residual_basis(route))
                * index._residual_scale(route)[None, :]
            )
            scores += residual_query @ residual_codes.T
            page_ids = page.global_ids[: page.size]
            index._scatter_page_filters(
                scores,
                filter_plan,
                page,
                0,
                int(query_cuda.shape[0]),
            )
            score_parts.append(scores)
            id_parts.append(page_ids)
    return torch.cat(score_parts, dim=1), torch.cat(id_parts)


__all__ = [
    "AppendResult",
    "BACKEND_SCHEMA",
    "BLOCK_TOPK_BYTE_TILE",
    "BLOCK_TOPK_LABELS",
    "MAX_FILTER_IDS_PER_QUERY",
    "MAX_MEMORY_BOUNDED_TOPK",
    "RESIDUAL_BYTES",
    "RESIDUAL_RANK",
    "RANKING_CONTRACT",
    "RoutedResidualPagedCudaIndex",
    "RoutedSearchResult",
    "decoded_cuda_score_oracle",
    "require_cuda",
    "pack_signed_int4_cuda",
    "unpack_2bit_cuda",
    "unpack_signed_int4_cuda",
]

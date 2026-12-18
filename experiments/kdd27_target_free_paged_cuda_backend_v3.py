#!/usr/bin/env python3
"""Target-free immutable GPU layouts for the KDD systems pivot.

This successor imports the checksum-frozen v2 packed kernels but never mutates
the v2 backend or opens a real query artifact.  Its candidate layout uses two
32,768-record pages per route before switching permanently to 65,536-record
pages.  A separate deterministic synthetic CUDA gate chooses this candidate
or the fixed-65,536 control.

All score, decode, filtering, and ranking arithmetic executes on CUDA.  CPU
work is limited to IDs, pointer/hash audits, snapshots, serialization, byte
ledgers, and final timing summaries.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import time
from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np

from experiments import kdd27_routed_residual_paged_cuda_backend_v2 as frozen


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE_PATH = pathlib.Path(__file__).resolve()
BACKEND_SCHEMA = "kdd27-target-free-tiered-paged-cuda-backend-v3"
INTERLEAVED_SCHEMA = "kdd27-target-free-interleaved-cuda-baseline-v3"
GROWING_CONTIGUOUS_SCHEMA = (
    "kdd27-target-free-growing-contiguous-cuda-baseline-v3"
)
GEOMETRIC_CONTIGUOUS_SCHEMA = (
    "kdd27-target-free-geometric-contiguous-cuda-baseline-v3"
)
RANKING_CONTRACT = frozen.RANKING_CONTRACT

EARLY_PAGE_CAPACITY = 32_768
EARLY_PAGES_PER_ROUTE = 2
STEADY_PAGE_CAPACITY = 65_536
SERIALIZED_TIERED_PAGE_METADATA_BYTES = 5 * 8
SERIALIZED_INTERLEAVED_METADATA_BYTES = 4 * 8
DEFAULT_ROUTE_SEEDS = (101, 211, 307, 401)
ALLOCATOR_FULL_CATALOGS = (131_073, 312_330, 1_305_265)
ALLOCATOR_ACTIVE_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)


class TargetFreeV3Error(RuntimeError):
    """The target-free physical or numerical contract was violated."""


def _torch() -> Any:
    return frozen._torch()


def sha256_file(path: pathlib.Path, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(int(chunk_bytes)), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    ).encode("utf-8")


def record_fingerprint(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def require_cuda(device: int = 0) -> dict[str, Any]:
    record = dict(frozen.require_cuda(int(device)))
    if (
        record.get("status") != "passed"
        or record.get("cpu_fallback") is not False
        or not str(record.get("packed_score_kernel", "")).startswith("triton_")
    ):
        raise TargetFreeV3Error("the frozen direct packed CUDA kernel is unavailable")
    record.update(
        {
            "successor_schema": BACKEND_SCHEMA,
            "successor_source_sha256": sha256_file(SOURCE_PATH),
            "frozen_kernel_source_sha256": sha256_file(
                pathlib.Path(frozen.__file__)
            ),
            "cpu_scientific_fallback": False,
        }
    )
    return record


def page_capacity_for_ordinal(ordinal: int) -> int:
    if int(ordinal) < 0:
        raise ValueError("page ordinal must be nonnegative")
    return (
        EARLY_PAGE_CAPACITY
        if int(ordinal) < EARLY_PAGES_PER_ROUTE
        else STEADY_PAGE_CAPACITY
    )


def allocated_capacities(record_count: int) -> tuple[int, ...]:
    """Return capacities allocated by one route for a used-record count."""

    remaining = int(record_count)
    if remaining < 0:
        raise ValueError("record_count must be nonnegative")
    capacities: list[int] = []
    ordinal = 0
    while remaining > 0:
        capacity = page_capacity_for_ordinal(ordinal)
        capacities.append(capacity)
        remaining -= min(remaining, capacity)
        ordinal += 1
    return tuple(capacities)


def fixed_allocated_capacities(
    record_count: int, *, page_capacity: int = STEADY_PAGE_CAPACITY
) -> tuple[int, ...]:
    if int(record_count) < 0 or int(page_capacity) <= 0:
        raise ValueError("record count/capacity is invalid")
    count = int(math.ceil(int(record_count) / int(page_capacity)))
    return tuple(int(page_capacity) for _ in range(count))


def balanced_route_counts(num_labels: int, routes: int = 4) -> tuple[int, ...]:
    if int(num_labels) < 0 or int(routes) <= 0:
        raise ValueError("num_labels/routes is invalid")
    quotient, remainder = divmod(int(num_labels), int(routes))
    return tuple(quotient + (1 if route < remainder else 0) for route in range(routes))


def allocator_checkpoint_grid() -> tuple[tuple[int, float, int], ...]:
    """Return the exact rounded nested-catalog grid used by the CUDA gate."""

    rows: list[tuple[int, float, int]] = []
    seen: set[tuple[int, float, int]] = set()
    for full_catalog in ALLOCATOR_FULL_CATALOGS:
        for fraction in ALLOCATOR_ACTIVE_FRACTIONS:
            checkpoint = (
                int(full_catalog)
                if float(fraction) == 1.0
                else int(round(int(full_catalog) * float(fraction)))
            )
            row = (int(full_catalog), float(fraction), checkpoint)
            if row not in seen:
                rows.append(row)
                seen.add(row)
    return tuple(rows)


def allocator_comparison(
    *,
    catalog_sizes: Optional[Sequence[int]] = None,
    routes: int = 4,
) -> dict[str, Any]:
    """Outcome-free cardinality analysis that pins the tier schedule."""

    rows: list[dict[str, Any]] = []
    if catalog_sizes is None:
        grid = allocator_checkpoint_grid()
    else:
        grid = tuple((int(value), 1.0, int(value)) for value in catalog_sizes)
    for full_catalog, active_fraction, catalog_size in grid:
        counts = balanced_route_counts(int(catalog_size), int(routes))
        tiered = [allocated_capacities(count) for count in counts]
        fixed = [fixed_allocated_capacities(count) for count in counts]
        tiered_capacity = sum(sum(values) for values in tiered)
        fixed_capacity = sum(sum(values) for values in fixed)
        rows.append(
            {
                "full_catalog_labels": int(full_catalog),
                "active_fraction": float(active_fraction),
                "catalog_labels": int(catalog_size),
                "synthetic_route_counts": list(counts),
                "tiered": {
                    "pages": sum(len(values) for values in tiered),
                    "allocated_records": int(tiered_capacity),
                    "slack_records": int(tiered_capacity - int(catalog_size)),
                    "per_route_capacities": [list(values) for values in tiered],
                },
                "fixed_65536": {
                    "pages": sum(len(values) for values in fixed),
                    "allocated_records": int(fixed_capacity),
                    "slack_records": int(fixed_capacity - int(catalog_size)),
                    "per_route_capacities": [list(values) for values in fixed],
                },
                "tiered_to_fixed_page_visit_ratio": float(
                    sum(len(values) for values in tiered)
                    / max(1, sum(len(values) for values in fixed))
                ),
                "tiered_slack_reduction_records": int(
                    fixed_capacity - tiered_capacity
                ),
            }
        )
    record: dict[str, Any] = {
        "schema_version": "kdd27-target-free-allocator-selection-v3",
        "selection_inputs": "catalog cardinalities and balanced synthetic routes only",
        "real_queries_or_targets_opened": False,
        "selected_schedule": {
            "early_page_capacity": EARLY_PAGE_CAPACITY,
            "early_pages_per_route": EARLY_PAGES_PER_ROUTE,
            "steady_page_capacity": STEADY_PAGE_CAPACITY,
        },
        "comparisons": rows,
        "selection_rule": (
            "describe cardinality-only slack/visit tradeoffs; the separate "
            "deterministic synthetic CUDA gate selects fixed or tiered primary"
        ),
        "cpu_scientific_fallback": False,
    }
    record["selection_pass"] = bool(
        all(
            row["tiered"]["slack_records"]
            <= row["fixed_65536"]["slack_records"]
            for row in rows
        )
        and any(
            row["tiered"]["slack_records"]
            < row["fixed_65536"]["slack_records"]
            for row in rows
        )
    )
    record["record_fingerprint"] = record_fingerprint(record)
    return record


def _model_parameter_bytes(index: Any) -> int:
    tensors = (
        index.rotations,
        index.centers,
        index.edges,
        index.residual_bases,
        index.residual_scales,
    )
    return int(sum(value.nelement() * value.element_size() for value in tensors))


def _header_bytes(payload: Mapping[str, Any]) -> int:
    return 8 + len(canonical_json_bytes(payload))


class TieredRoutedResidualPagedCudaIndex(frozen.RoutedResidualPagedCudaIndex):
    """The primary immutable route-page layout with a pinned two-tier schedule."""

    def __init__(
        self,
        dimension: int,
        bits: int = 2,
        route_seeds: Sequence[int] = DEFAULT_ROUTE_SEEDS,
        capacity: Optional[int] = None,
        page_size: int = STEADY_PAGE_CAPACITY,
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
        if int(page_size) != STEADY_PAGE_CAPACITY:
            raise ValueError("v3 pins the steady page capacity to 65,536")
        super().__init__(
            dimension,
            bits=bits,
            route_seeds=route_seeds,
            capacity=capacity,
            page_size=STEADY_PAGE_CAPACITY,
            scale_dtype=scale_dtype,
            centers=centers,
            edges=edges,
            rotations=rotations,
            residual_bases=residual_bases,
            residual_scales=residual_scales,
            device=int(device),
            query_chunk_size=int(query_chunk_size),
            encoding_chunk_size=int(encoding_chunk_size),
            verify_immutability_on_append=bool(verify_immutability_on_append),
        )
        self._write_range_ledger: list[dict[str, Any]] = []

    @staticmethod
    def _prefix_sha256(value: Any, size: int) -> str:
        if int(size) == 0:
            return hashlib.sha256(b"").hexdigest()
        return frozen._tensor_sha256(value[: int(size)])

    def _prefix_manifest(self) -> list[dict[str, Any]]:
        """Bind allocation geometry as well as pointer and prefix contents."""

        manifest: list[dict[str, Any]] = []
        ledger_length = len(self._write_range_ledger)
        for route_pages in self.pages:
            for page in route_pages:
                row: dict[str, Any] = {
                    "route": int(page.route),
                    "ordinal": int(page.ordinal),
                    "size": int(page.size),
                    "capacity": int(page.capacity),
                    "sealed": bool(page.sealed),
                    "write_ledger_length": ledger_length,
                    "codes_ptr": int(page.codes.data_ptr()),
                    "codes_shape": list(page.codes.shape),
                    "codes_stride": list(page.codes.stride()),
                    "residual_codes_ptr": int(page.residual_codes.data_ptr()),
                    "residual_codes_shape": list(page.residual_codes.shape),
                    "residual_codes_stride": list(page.residual_codes.stride()),
                    "ids_ptr": int(page.global_ids.data_ptr()),
                    "ids_shape": list(page.global_ids.shape),
                    "ids_stride": list(page.global_ids.stride()),
                    "codes_sha256": self._prefix_sha256(page.codes, page.size),
                    "residual_codes_sha256": self._prefix_sha256(
                        page.residual_codes, page.size
                    ),
                    "ids_sha256": self._prefix_sha256(
                        page.global_ids, page.size
                    ),
                    "used_bytes": int(page.used_bytes()),
                }
                if page.scales is not None:
                    row.update(
                        {
                            "scales_ptr": int(page.scales.data_ptr()),
                            "scales_shape": list(page.scales.shape),
                            "scales_stride": list(page.scales.stride()),
                            "scales_sha256": self._prefix_sha256(
                                page.scales, page.size
                            ),
                        }
                    )
                manifest.append(row)
        return manifest

    def storage_manifest(
        self, include_checksums: bool = False
    ) -> list[dict[str, Any]]:
        manifest = self._prefix_manifest()
        if include_checksums:
            return manifest
        checksum_fields = {
            "codes_sha256",
            "residual_codes_sha256",
            "ids_sha256",
            "scales_sha256",
        }
        return [
            {key: value for key, value in row.items() if key not in checksum_fields}
            for row in manifest
        ]

    def _validate_write_ranges(
        self, before: Sequence[Mapping[str, Any]]
    ) -> None:
        start = (
            int(before[0]["write_ledger_length"])
            if before
            else 0
        )
        if start < 0 or start > len(self._write_range_ledger):
            raise TargetFreeV3Error("write-range ledger boundary is invalid")
        expected_sizes = {
            (int(row["route"]), int(row["ordinal"])): int(row["size"])
            for row in before
        }
        for record in self._write_range_ledger[start:]:
            key = (int(record["route"]), int(record["ordinal"]))
            expected = int(expected_sizes.get(key, 0))
            range_start = int(record["range_start"])
            range_stop = int(record["range_stop"])
            if (
                int(record["prior_used_count"]) != expected
                or range_start != expected
                or range_stop < range_start
                or int(record["records_written"]) != range_stop - range_start
                or record.get("destination_is_exact_unused_suffix") is not True
            ):
                raise TargetFreeV3Error(
                    "a physical write did not begin at the prior used count"
                )
            field_ranges = record.get("field_ranges", {})
            if set(field_ranges) != {
                "codes",
                "residual_codes",
                "global_ids",
                "scales",
            } or any(
                value != [range_start, range_stop]
                for value in field_ranges.values()
            ):
                raise TargetFreeV3Error("write-range field ledger differs")
            expected_sizes[key] = range_stop
        actual_sizes = {
            (int(page.route), int(page.ordinal)): int(page.size)
            for pages in self.pages
            for page in pages
        }
        if expected_sizes != actual_sizes:
            raise TargetFreeV3Error(
                "write-range ledger final used counts differ from physical pages"
            )

    def _verify_old_prefixes(
        self, before: list[dict[str, Any]]
    ) -> None:
        self._validate_write_ranges(before)
        after_pages = {
            (int(page.route), int(page.ordinal)): page
            for route_pages in self.pages
            for page in route_pages
        }
        verified = 0
        geometry_fields = (
            ("codes", "codes_ptr", "codes_shape", "codes_stride"),
            (
                "residual_codes",
                "residual_codes_ptr",
                "residual_codes_shape",
                "residual_codes_stride",
            ),
            ("global_ids", "ids_ptr", "ids_shape", "ids_stride"),
        )
        for row in before:
            key = (int(row["route"]), int(row["ordinal"]))
            page = after_pages.get(key)
            if page is None:
                raise TargetFreeV3Error("append removed an existing route page")
            old_size = int(row["size"])
            if (
                int(page.route) != key[0]
                or int(page.ordinal) != key[1]
                or int(page.capacity) != int(row["capacity"])
                or int(page.size) < old_size
            ):
                raise TargetFreeV3Error(
                    "append changed page identity/capacity or decreased used count"
                )
            if bool(row["sealed"]) and (
                int(page.size) != old_size or not bool(page.sealed)
            ):
                raise TargetFreeV3Error("append changed an already sealed page")
            for attribute, pointer, shape, stride in geometry_fields:
                tensor = getattr(page, attribute)
                if (
                    int(tensor.data_ptr()) != int(row[pointer])
                    or list(tensor.shape) != list(row[shape])
                    or list(tensor.stride()) != list(row[stride])
                ):
                    raise TargetFreeV3Error(
                        f"append changed existing allocation geometry: {attribute}"
                    )
            if (
                self._prefix_sha256(page.codes, old_size)
                != row["codes_sha256"]
                or self._prefix_sha256(page.residual_codes, old_size)
                != row["residual_codes_sha256"]
                or self._prefix_sha256(page.global_ids, old_size)
                != row["ids_sha256"]
            ):
                raise TargetFreeV3Error("append changed an old physical prefix")
            if page.scales is not None:
                if (
                    int(page.scales.data_ptr()) != int(row["scales_ptr"])
                    or list(page.scales.shape) != list(row["scales_shape"])
                    or list(page.scales.stride()) != list(row["scales_stride"])
                    or self._prefix_sha256(page.scales, old_size)
                    != row["scales_sha256"]
                ):
                    raise TargetFreeV3Error(
                        "append changed old scale allocation/prefix"
                    )
            verified += int(row["used_bytes"])
        self._stats["old_bytes_verified"] += verified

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
            page = (
                self.pages[int(route)][-1]
                if self.pages[int(route)]
                else self._new_page(int(route))
            )
            if page.remaining == 0:
                page.sealed = True
                page = self._new_page(int(route))
            take = min(int(page.remaining), count - offset)
            start = int(page.size)
            stop = start + take
            self._write_range_ledger.append(
                {
                    "sequence": len(self._write_range_ledger),
                    "route": int(route),
                    "ordinal": int(page.ordinal),
                    "page_capacity": int(page.capacity),
                    "prior_used_count": start,
                    "range_start": start,
                    "range_stop": stop,
                    "records_written": take,
                    "destination_is_exact_unused_suffix": True,
                    "field_ranges": {
                        "codes": [start, stop],
                        "residual_codes": [start, stop],
                        "global_ids": [start, stop],
                        "scales": [start, stop],
                    },
                }
            )
            page.codes[start:stop].copy_(packed[offset : offset + take])
            page.residual_codes[start:stop].copy_(
                residual_packed[offset : offset + take]
            )
            page.global_ids[start:stop].copy_(ids[offset : offset + take])
            if page.scales is not None:
                page.scales[start:stop].copy_(scales[offset : offset + take])
            page.size = stop
            # Optional profiling includes the wait for the GPU ID transfer.
            profile_mapping = hasattr(self, "mapping_wall_ms")
            if profile_mapping:
                mapping_started = time.perf_counter()
            written_ids = ids[offset : offset + take].detach().cpu().tolist()
            for relative, global_id in enumerate(written_ids):
                self._locations[int(global_id)] = (
                    int(route),
                    int(page.ordinal),
                    int(start + relative),
                )
            if profile_mapping:
                self.mapping_wall_ms += (time.perf_counter() - mapping_started) * 1000
            if int(page.size) == int(page.capacity):
                page.sealed = True
            offset += take
            touched += 1
        return touched

    def _new_page(self, route: int) -> Any:
        ordinal = len(self.pages[int(route)])
        page = frozen._RoutePage(
            route=int(route),
            ordinal=ordinal,
            capacity=page_capacity_for_ordinal(ordinal),
            code_bytes=self.code_bytes,
            residual_bytes=self.residual_bytes,
            scale_dtype=self.scale_dtype,
            device=self.device,
        )
        self.pages[int(route)].append(page)
        return page

    def _excluded_array(self, value: Optional[Any], query_count: int) -> Any:
        torch = _torch()
        if isinstance(value, torch.Tensor) and value.is_cuda:
            if (
                value.device != self.device
                or value.dtype != torch.int64
                or value.ndim != 2
                or int(value.shape[0]) != int(query_count)
                or int(value.shape[1]) > frozen.MAX_FILTER_IDS_PER_QUERY
                or bool((value < -1).any().item())
            ):
                raise ValueError(
                    "CUDA exclusions must be contiguous int64 [queries,width] "
                    "on the index device with values >= -1"
                )
            self._v3_cuda_filter_tensor = value.contiguous()
            return self._v3_cuda_filter_tensor
        self._v3_cuda_filter_tensor = None
        return super()._excluded_array(value, int(query_count))

    def _filter_plan(self, excluded: Any) -> Any:
        torch = _torch()
        if isinstance(excluded, torch.Tensor) and excluded.is_cuda:
            self._v3_cuda_filter_tensor = excluded
            return {}
        return super()._filter_plan(excluded)

    def _page_filter_mask(
        self,
        plan: Any,
        page: Any,
        query_start: int,
        query_stop: int,
    ) -> Any:
        torch = _torch()
        staged = getattr(self, "_v3_cuda_filter_tensor", None)
        if isinstance(staged, torch.Tensor) and staged.is_cuda:
            excluded = staged[int(query_start) : int(query_stop)]
            ids = page.global_ids[: page.size]
            mask = torch.zeros(
                (int(query_stop) - int(query_start), int(page.size)),
                dtype=torch.uint8,
                device=self.device,
            )
            for column in range(int(excluded.shape[1])):
                forbidden = excluded[:, column]
                mask |= (
                    (forbidden[:, None] >= 0)
                    & (ids[None, :] == forbidden[:, None])
                ).to(torch.uint8)
            return mask
        return super()._page_filter_mask(
            plan, page, int(query_start), int(query_stop)
        )

    def _scatter_page_filters(
        self,
        scores: Any,
        plan: Any,
        page: Any,
        query_start: int,
        query_stop: int,
    ) -> None:
        torch = _torch()
        staged = getattr(self, "_v3_cuda_filter_tensor", None)
        if isinstance(staged, torch.Tensor) and staged.is_cuda:
            excluded = staged[int(query_start) : int(query_stop)]
            ids = page.global_ids[: page.size]
            mask = torch.zeros_like(scores, dtype=torch.bool)
            for column in range(int(excluded.shape[1])):
                forbidden = excluded[:, column]
                mask |= (
                    (forbidden[:, None] >= 0)
                    & (ids[None, :] == forbidden[:, None])
                )
            scores.masked_fill_(mask, -float("inf"))
            return
        super()._scatter_page_filters(
            scores, plan, page, int(query_start), int(query_stop)
        )

    def tiered_byte_ledger(self) -> dict[str, Any]:
        ledger = dict(super().byte_ledger())
        page_count = int(ledger["page_count"])
        old_metadata = int(ledger["serialized_page_metadata_bytes"])
        metadata = page_count * SERIALIZED_TIERED_PAGE_METADATA_BYTES
        capacities = [
            int(page.capacity) for route_pages in self.pages for page in route_pages
        ]
        histogram = {
            str(capacity): capacities.count(capacity)
            for capacity in sorted(set(capacities))
        }
        ledger.update(
            {
                "tier_policy": {
                    "early_page_capacity": EARLY_PAGE_CAPACITY,
                    "early_pages_per_route": EARLY_PAGES_PER_ROUTE,
                    "steady_page_capacity": STEADY_PAGE_CAPACITY,
                },
                "page_capacity_histogram": histogram,
                "serialized_page_metadata_bytes": metadata,
                "serialized_page_metadata_delta_from_fixed_schema": int(
                    metadata - old_metadata
                ),
                "page_capacity_is_serialized": True,
                "route_slack_records": [
                    int(sum(page.capacity - page.size for page in route_pages))
                    for route_pages in self.pages
                ],
                "slack_records": int(
                    sum(page.capacity - page.size for pages in self.pages for page in pages)
                ),
            }
        )
        return ledger

    def complete_memory_ledger(self) -> dict[str, Any]:
        ledger = self.tiered_byte_ledger()
        header_payload = {
            "schema_version": BACKEND_SCHEMA,
            "dimension": self.dimension,
            "routes": self.n_routes,
            "tier_policy": ledger["tier_policy"],
            "record": "packed_2bit_fp16_signed_int4_global_id",
        }
        headers = _header_bytes(header_payload)
        route_charge = int(ledger["charged_route_bytes"])
        metadata = int(ledger["serialized_page_metadata_bytes"])
        model = int(ledger["model_parameter_bytes"])
        used = int(ledger["complete_used_bytes"])
        allocated = int(ledger["complete_allocated_bytes"])
        return {
            "base_codes": int(ledger["packed_used_bytes"]),
            "residual_codes": int(ledger["residual_packed_used_bytes"]),
            "fp16_scales": int(ledger["scale_used_bytes"]),
            "global_ids": int(ledger["id_used_bytes"]),
            "route_tags_physical": 0,
            "route_bits_fairness_charge": route_charge,
            "model_parameters": model,
            "page_metadata": metadata,
            "headers": headers,
            "fragmentation": int(ledger["fragmentation_bytes"]),
            "physical_index_used_vram_bytes": int(used + model),
            "physical_index_resident_vram_bytes": int(allocated + model),
            "complete_fairness_charged_used_bytes": int(
                used + route_charge + model + metadata + headers
            ),
            "complete_fairness_charged_allocated_bytes": int(
                allocated + route_charge + model + metadata + headers
            ),
            "fairness_charge_is_not_physical_vram": True,
            "route_is_page_implicit": True,
            "route_bits_charged_for_layout_parity": True,
            "slack_records": int(ledger["slack_records"]),
            "page_capacity_histogram": dict(ledger["page_capacity_histogram"]),
        }

    def backend_record(self) -> dict[str, Any]:
        parent = dict(super().backend_record())
        parent.update(
            {
                "schema_version": BACKEND_SCHEMA,
                "source_path": str(SOURCE_PATH.relative_to(REPO_ROOT)),
                "source_sha256": sha256_file(SOURCE_PATH),
                "frozen_kernel_schema": frozen.BACKEND_SCHEMA,
                "frozen_kernel_source_sha256": sha256_file(
                    pathlib.Path(frozen.__file__)
                ),
                "page_schedule": {
                    "early_page_capacity": EARLY_PAGE_CAPACITY,
                    "early_pages_per_route": EARLY_PAGES_PER_ROUTE,
                    "steady_page_capacity": STEADY_PAGE_CAPACITY,
                },
                "variant_id": "tiered_route_paged_direct_packed",
                "allocator_selection_fingerprint": allocator_comparison()[
                    "record_fingerprint"
                ],
                "primary_scorer": (
                    "frozen_triton_direct_packed_2bit_fp16_int4_block_topk"
                ),
                "real_query_or_target_dependency": False,
                "cpu_scientific_fallback": False,
            }
        )
        return parent

    def search(self, *args: Any, **kwargs: Any) -> frozen.RoutedSearchResult:
        torch = _torch()
        queries = args[0] if args else kwargs.get("queries")
        exclusions = kwargs.get("excluded_global_ids")
        query_is_staged = bool(
            isinstance(queries, torch.Tensor)
            and queries.is_cuda
            and queries.device == self.device
            and queries.dtype == torch.float32
            and queries.is_contiguous()
        )
        exclusions_are_staged = bool(
            exclusions is None
            or (
                isinstance(exclusions, torch.Tensor)
                and exclusions.is_cuda
                and exclusions.device == self.device
                and exclusions.dtype == torch.int64
                and exclusions.is_contiguous()
            )
        )
        result = super().search(*args, **kwargs)
        result.metadata = {
            **dict(result.metadata),
            "query_rotation_and_lut_scope": (
                "once per route per query tile, reused across every route page"
            ),
            "filter_execution": (
                "up to 32 IDs consumed by the packed Triton kernel; wider "
                "filters build a CUDA page mask outside the kernel"
            ),
            "topk_execution": (
                "packed score and block top-k fused in Triton; deterministic "
                "global block/page/route merge uses Torch CUDA ranking keys"
            ),
            "cpu_scientific_fallback": False,
            "pre_staged_cuda_query": query_is_staged,
            "pre_staged_cuda_exclusions": exclusions_are_staged,
            "query_input_cuda_pointer": (
                int(queries.data_ptr()) if query_is_staged else None
            ),
            "exclusion_input_cuda_pointer": (
                int(exclusions.data_ptr())
                if exclusions is not None and exclusions_are_staged
                else None
            ),
            "input_H2D_inside_timing": not (
                query_is_staged and exclusions_are_staged
            ),
            "production_qps_eligible": bool(
                query_is_staged and exclusions_are_staged
            ),
        }
        return result

    def save_snapshot(self, path: str | pathlib.Path) -> pathlib.Path:
        target = super().save_snapshot(path)
        torch = _torch()
        payload = torch.load(target, map_location="cpu", weights_only=True)
        payload["v3_schema_version"] = BACKEND_SCHEMA
        payload["v3_source_sha256"] = sha256_file(SOURCE_PATH)
        payload["v3_tier_policy"] = {
            "early_page_capacity": EARLY_PAGE_CAPACITY,
            "early_pages_per_route": EARLY_PAGES_PER_ROUTE,
            "steady_page_capacity": STEADY_PAGE_CAPACITY,
        }
        payload["v3_write_range_ledger"] = list(self._write_range_ledger)
        for record in payload["pages"]:
            record["capacity"] = page_capacity_for_ordinal(int(record["ordinal"]))
        torch.save(payload, target)
        return pathlib.Path(target)

    save = save_snapshot

    @classmethod
    def load_snapshot(
        cls,
        path: str | pathlib.Path,
        *,
        device: int = 0,
        verify_immutability_on_append: bool = False,
    ) -> "TieredRoutedResidualPagedCudaIndex":
        torch = _torch()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        expected = {
            "early_page_capacity": EARLY_PAGE_CAPACITY,
            "early_pages_per_route": EARLY_PAGES_PER_ROUTE,
            "steady_page_capacity": STEADY_PAGE_CAPACITY,
        }
        if (
            payload.get("v3_schema_version") != BACKEND_SCHEMA
            or payload.get("v3_tier_policy") != expected
            or payload.get("v3_source_sha256") != sha256_file(SOURCE_PATH)
        ):
            raise TargetFreeV3Error("snapshot does not bind this v3 tier policy/source")
        for page in payload.get("pages", []):
            if int(page.get("capacity", -1)) != page_capacity_for_ordinal(
                int(page["ordinal"])
            ):
                raise TargetFreeV3Error("snapshot page capacity differs from tier policy")
        by_route: dict[int, list[Mapping[str, Any]]] = {}
        for page in payload.get("pages", []):
            by_route.setdefault(int(page["route"]), []).append(page)
        for route, pages in by_route.items():
            ordered = sorted(pages, key=lambda page: int(page["ordinal"]))
            if [int(page["ordinal"]) for page in ordered] != list(
                range(len(ordered))
            ):
                raise TargetFreeV3Error(
                    f"snapshot route {route} has noncontiguous page ordinals"
                )
            for offset, page in enumerate(ordered):
                size = int(page["size"])
                capacity = int(page["capacity"])
                sealed = bool(page["sealed"])
                if size < 0 or size > capacity:
                    raise TargetFreeV3Error("snapshot tier page size is invalid")
                if offset < len(ordered) - 1 and (
                    size != capacity or not sealed
                ):
                    raise TargetFreeV3Error(
                        "snapshot has a partial/unsealed page before a later page"
                    )
                if offset == len(ordered) - 1 and sealed != (size == capacity):
                    raise TargetFreeV3Error(
                        "snapshot tail sealed state disagrees with its size"
                    )
        restored = super().load_snapshot(
            path,
            device=int(device),
            verify_immutability_on_append=bool(verify_immutability_on_append),
        )
        if not isinstance(restored, cls):
            raise TargetFreeV3Error("snapshot loader returned another index type")
        restored._write_range_ledger = list(
            payload.get("v3_write_range_ledger", [])
        )
        restored._validate_write_ranges([])
        return restored

    load = load_snapshot


class Fixed65536RoutedResidualPagedCudaIndex(TieredRoutedResidualPagedCudaIndex):
    """Uniform-page v3 control over the same frozen encoder and packed scorer."""

    def _new_page(self, route: int) -> Any:
        page = frozen._RoutePage(
            route=int(route),
            ordinal=len(self.pages[int(route)]),
            capacity=STEADY_PAGE_CAPACITY,
            code_bytes=self.code_bytes,
            residual_bytes=self.residual_bytes,
            scale_dtype=self.scale_dtype,
            device=self.device,
        )
        self.pages[int(route)].append(page)
        return page

    def tiered_byte_ledger(self) -> dict[str, Any]:
        ledger = dict(frozen.RoutedResidualPagedCudaIndex.byte_ledger(self))
        capacities = [
            int(page.capacity) for pages in self.pages for page in pages
        ]
        ledger.update(
            {
                "tier_policy": {"fixed_page_capacity": STEADY_PAGE_CAPACITY},
                "page_capacity_histogram": {
                    str(STEADY_PAGE_CAPACITY): len(capacities)
                },
                "page_capacity_is_serialized": False,
                "route_slack_records": [
                    int(sum(page.capacity - page.size for page in pages))
                    for pages in self.pages
                ],
                "slack_records": int(
                    sum(page.capacity - page.size for pages in self.pages for page in pages)
                ),
            }
        )
        return ledger

    def backend_record(self) -> dict[str, Any]:
        parent = dict(frozen.RoutedResidualPagedCudaIndex.backend_record(self))
        parent.update(
            {
                "schema_version": BACKEND_SCHEMA,
                "source_path": str(SOURCE_PATH.relative_to(REPO_ROOT)),
                "source_sha256": sha256_file(SOURCE_PATH),
                "frozen_kernel_schema": frozen.BACKEND_SCHEMA,
                "frozen_kernel_source_sha256": sha256_file(
                    pathlib.Path(frozen.__file__)
                ),
                "page_schedule": {"fixed_page_capacity": STEADY_PAGE_CAPACITY},
                "variant_id": "fixed65536_route_paged_direct_packed",
                "primary_scorer": (
                    "frozen_triton_direct_packed_2bit_fp16_int4_block_topk"
                ),
                "real_query_or_target_dependency": False,
                "cpu_scientific_fallback": False,
            }
        )
        return parent

    def save_snapshot(self, path: str | pathlib.Path) -> pathlib.Path:
        target = frozen.RoutedResidualPagedCudaIndex.save_snapshot(self, path)
        torch = _torch()
        payload = torch.load(target, map_location="cpu", weights_only=True)
        payload["v3_schema_version"] = BACKEND_SCHEMA
        payload["v3_source_sha256"] = sha256_file(SOURCE_PATH)
        payload["v3_fixed_page_capacity"] = STEADY_PAGE_CAPACITY
        payload["v3_write_range_ledger"] = list(self._write_range_ledger)
        torch.save(payload, target)
        return pathlib.Path(target)

    save = save_snapshot

    @classmethod
    def load_snapshot(
        cls,
        path: str | pathlib.Path,
        *,
        device: int = 0,
        verify_immutability_on_append: bool = False,
    ) -> "Fixed65536RoutedResidualPagedCudaIndex":
        torch = _torch()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("v3_schema_version") != BACKEND_SCHEMA
            or payload.get("v3_source_sha256") != sha256_file(SOURCE_PATH)
            or int(payload.get("v3_fixed_page_capacity", -1))
            != STEADY_PAGE_CAPACITY
        ):
            raise TargetFreeV3Error("fixed-page snapshot source/schema differs")
        restored = frozen.RoutedResidualPagedCudaIndex.load_snapshot.__func__(
            cls,
            path,
            device=int(device),
            verify_immutability_on_append=bool(verify_immutability_on_append),
        )
        if not isinstance(restored, cls):
            raise TargetFreeV3Error("fixed snapshot returned another index type")
        restored._write_range_ledger = list(
            payload.get("v3_write_range_ledger", [])
        )
        restored._validate_write_ranges([])
        return restored

    load = load_snapshot


def _validate_exclusions(value: Optional[Any], query_count: int) -> Any:
    torch = _torch()
    if value is None:
        return np.full((int(query_count), 1), -1, dtype=np.int64)
    if isinstance(value, torch.Tensor) and value.is_cuda:
        if (
            value.dtype != torch.int64
            or value.ndim != 2
            or int(value.shape[0]) != int(query_count)
            or int(value.shape[1]) > frozen.MAX_FILTER_IDS_PER_QUERY
            or bool((value < -1).any().item())
        ):
            raise ValueError(
                "CUDA exclusions must be int64 [queries,width], values >= -1"
            )
        return value.contiguous()
    array = np.asarray(value, dtype=np.int64)
    if (
        array.ndim != 2
        or int(array.shape[0]) != int(query_count)
        or int(array.shape[1]) > frozen.MAX_FILTER_IDS_PER_QUERY
        or np.any(array < -1)
    ):
        raise ValueError("exclusions must be query-aligned global IDs padded with -1")
    return np.ascontiguousarray(array)


def _input_staging_metadata(
    queries: Any, exclusions: Optional[Any], device: Any
) -> dict[str, Any]:
    torch = _torch()
    query_staged = bool(
        isinstance(queries, torch.Tensor)
        and queries.is_cuda
        and queries.device == device
        and queries.dtype == torch.float32
        and queries.is_contiguous()
    )
    exclusion_staged = bool(
        exclusions is None
        or (
            isinstance(exclusions, torch.Tensor)
            and exclusions.is_cuda
            and exclusions.device == device
            and exclusions.dtype == torch.int64
            and exclusions.is_contiguous()
        )
    )
    return {
        "pre_staged_cuda_query": query_staged,
        "pre_staged_cuda_exclusions": exclusion_staged,
        "query_input_cuda_pointer": (
            int(queries.data_ptr()) if query_staged else None
        ),
        "exclusion_input_cuda_pointer": (
            int(exclusions.data_ptr())
            if exclusions is not None and exclusion_staged
            else None
        ),
        "input_H2D_inside_timing": not (
            query_staged and exclusion_staged
        ),
        "production_qps_eligible": bool(query_staged and exclusion_staged),
    }


def _launch_materialized_packed_scores(
    *,
    dimension: int,
    lut: Any,
    residual_query: Any,
    codes: Any,
    residual_codes: Any,
    global_ids: Any,
    scales: Any,
    excluded: Any,
) -> Any:
    torch = _torch()
    if frozen.triton is None:
        raise TargetFreeV3Error("Triton is unavailable")
    label_count = int(codes.shape[0])
    code_bytes = int(dimension) // 4
    scores = torch.empty(
        (int(lut.shape[0]), label_count), dtype=torch.float32, device=codes.device
    )
    block_labels = 4
    block_bytes = int(frozen.triton.next_power_of_2(code_bytes))
    frozen._packed_residual_score_kernel[
        (int(lut.shape[0]), frozen.triton.cdiv(label_count, block_labels))
    ](
        lut,
        codes,
        residual_query,
        residual_codes,
        global_ids,
        scales,
        excluded,
        scores,
        label_count,
        dimension=int(dimension),
        code_bytes=code_bytes,
        residual_rank=frozen.RESIDUAL_RANK,
        residual_bytes=frozen.RESIDUAL_BYTES,
        max_excluded=int(excluded.shape[1]),
        has_scale=True,
        block_labels=block_labels,
        block_bytes=block_bytes,
        num_warps=4,
    )
    return scores


def _launch_memory_bounded_packed_keys(
    *,
    dimension: int,
    lut: Any,
    residual_query: Any,
    codes: Any,
    residual_codes: Any,
    global_ids: Any,
    scales: Any,
    excluded: Any,
    page_filter: Optional[Any],
    id_bits: int,
    topk: int,
) -> Any:
    """Reuse the frozen byte-tiled packed-score/block-top-k kernel exactly."""

    torch = _torch()
    if frozen.triton is None:
        raise TargetFreeV3Error("Triton is unavailable")
    label_count = int(codes.shape[0])
    block_topk = int(frozen.triton.next_power_of_2(int(topk)))
    n_blocks = int(frozen.triton.cdiv(label_count, frozen.BLOCK_TOPK_LABELS))
    keys = torch.empty(
        (int(lut.shape[0]), n_blocks, block_topk),
        dtype=torch.int64,
        device=codes.device,
    )
    dummy_filter = codes.reshape(-1)
    frozen._packed_residual_block_topk_kernel[
        (int(lut.shape[0]), n_blocks)
    ](
        lut,
        codes,
        residual_query,
        residual_codes,
        global_ids,
        scales,
        excluded,
        dummy_filter if page_filter is None else page_filter,
        keys,
        label_count,
        n_blocks,
        dimension=int(dimension),
        code_bytes=int(dimension) // 4,
        residual_rank=frozen.RESIDUAL_RANK,
        residual_bytes=frozen.RESIDUAL_BYTES,
        id_bits=int(id_bits),
        max_excluded=int(excluded.shape[1]),
        has_scale=True,
        has_page_filter=page_filter is not None,
        block_labels=frozen.BLOCK_TOPK_LABELS,
        byte_tile=frozen.BLOCK_TOPK_BYTE_TILE,
        block_topk=block_topk,
        num_warps=8,
    )
    return keys.reshape(int(lut.shape[0]), n_blocks * block_topk)


def physical_records_cuda(
    index: TieredRoutedResidualPagedCudaIndex,
    *,
    requested_global_ids: Any,
) -> dict[str, Any]:
    """Gather retained bytes in the exact caller-supplied arrival-ID order."""

    torch = _torch()
    code_parts: list[Any] = []
    residual_parts: list[Any] = []
    id_parts: list[Any] = []
    scale_parts: list[Any] = []
    route_parts: list[Any] = []
    for route, pages in enumerate(index.pages):
        for page in pages:
            if page.size == 0:
                continue
            code_parts.append(page.codes[: page.size])
            residual_parts.append(page.residual_codes[: page.size])
            id_parts.append(page.global_ids[: page.size])
            scale_parts.append(page.scales[: page.size])
            route_parts.append(
                torch.full(
                    (page.size,), route, dtype=torch.uint8, device=index.device
                )
            )
    if not id_parts:
        raise ValueError("cannot export an empty index")
    ids = torch.cat(id_parts)
    codes = torch.cat(code_parts)
    residual = torch.cat(residual_parts)
    scales = torch.cat(scale_parts)
    routes = torch.cat(route_parts)
    requested = torch.as_tensor(
        requested_global_ids, dtype=torch.int64, device=index.device
    )
    if (
        requested.ndim != 1
        or int(torch.unique(requested).numel()) != int(requested.numel())
    ):
        raise ValueError("requested_global_ids must be a unique one-dimensional order")
    sorted_ids, sorted_positions = torch.sort(ids, stable=True)
    locations = torch.searchsorted(sorted_ids, requested)
    if bool((locations >= sorted_ids.numel()).any().item()):
        raise ValueError("a requested global ID is absent")
    bounded = locations.clamp_max(max(0, int(sorted_ids.numel()) - 1))
    if not bool(torch.equal(sorted_ids[bounded], requested)):
        raise ValueError("a requested global ID is absent")
    positions = sorted_positions[bounded]
    ids = ids[positions]
    codes = codes[positions]
    residual = residual[positions]
    scales = scales[positions]
    routes = routes[positions]
    return {
        "codes": codes.contiguous(),
        "residual_codes": residual.contiguous(),
        "global_ids": ids.contiguous(),
        "scales": scales.contiguous(),
        "route_tags": routes.contiguous(),
    }


def append_physical_to_route_pages(
    index: TieredRoutedResidualPagedCudaIndex,
    records: Mapping[str, Any],
    *,
    audit_old_prefix: bool = True,
) -> dict[str, Any]:
    """Append one canonical physical record batch without re-encoding any field."""

    torch = _torch()
    required = {
        "codes",
        "residual_codes",
        "global_ids",
        "scales",
        "route_tags",
    }
    if set(records) != required:
        raise ValueError("physical record fields differ")
    codes = torch.as_tensor(records["codes"], dtype=torch.uint8, device=index.device)
    residual = torch.as_tensor(
        records["residual_codes"], dtype=torch.uint8, device=index.device
    )
    ids = torch.as_tensor(records["global_ids"], dtype=torch.int64, device=index.device)
    scales = torch.as_tensor(records["scales"], dtype=torch.float16, device=index.device)
    routes = torch.as_tensor(records["route_tags"], dtype=torch.uint8, device=index.device)
    count = int(ids.numel())
    if (
        codes.shape != (count, index.code_bytes)
        or residual.shape != (count, index.residual_bytes)
        or scales.shape != (count,)
        or routes.shape != (count,)
        or bool((routes >= index.n_routes).any().item())
        or int(torch.unique(ids).numel()) != count
    ):
        raise ValueError("physical route-page record arrays are misaligned")
    ids_numpy = ids.detach().cpu().numpy().astype(np.int64, copy=False)
    if any(int(value) in index._global_ids for value in ids_numpy.tolist()):
        raise ValueError("physical global IDs overlap the route-page prefix")
    if index.capacity is not None and index.num_labels + count > index.capacity:
        raise ValueError("physical append exceeds route-page capacity")

    audit_before_started = time.perf_counter()
    before = index._prefix_manifest() if audit_old_prefix else []
    audit_before_ms = 1000.0 * (time.perf_counter() - audit_before_started)
    before_sizes = {
        (int(row["route"]), int(row["ordinal"])): int(row["size"])
        for row in before
    }
    allocated_before = int(torch.cuda.memory_allocated(index.device))
    torch.cuda.reset_peak_memory_stats(index.device)
    started = torch.cuda.Event(enable_timing=True)
    stopped = torch.cuda.Event(enable_timing=True)
    operational_wall = time.perf_counter()
    started.record()
    write_visits = 0
    for route in range(index.n_routes):
        selected = torch.where(routes == route)[0]
        if selected.numel() == 0:
            continue
        write_visits += index._write_route(
            route,
            codes[selected].contiguous(),
            residual[selected].contiguous(),
            ids[selected].contiguous(),
            scales[selected].contiguous(),
        )
    stopped.record()
    stopped.synchronize()
    operational_wall_ms = 1000.0 * (time.perf_counter() - operational_wall)
    operational_cuda_ms = float(started.elapsed_time(stopped))

    index.num_labels += count
    index._global_ids.update(int(value) for value in ids_numpy.tolist())
    if count:
        index._next_global_id = max(
            index._next_global_id, int(ids_numpy.max()) + 1
        )
    index._stats["append_calls"] += 1
    index._stats["pages_touched"] = int(write_visits)
    if count:
        del selected
    torch.cuda.synchronize(index.device)
    allocated_after = int(torch.cuda.memory_allocated(index.device))
    operation_peak = int(torch.cuda.max_memory_allocated(index.device))
    peak = max(
        0, operation_peak - max(allocated_before, allocated_after)
    )
    index._stats["peak_temp_bytes"] = max(
        int(index._stats["peak_temp_bytes"]), peak
    )
    audit_after_started = time.perf_counter()
    if audit_old_prefix:
        index._verify_old_prefixes(before)
    audit_after_ms = 1000.0 * (time.perf_counter() - audit_after_started)
    index._refresh_memory_stats()
    after_pages = {
        (page.route, page.ordinal): page
        for pages in index.pages
        for page in pages
    }
    unique_pages_touched = sum(
        1
        for key, page in after_pages.items()
        if int(page.size) != int(before_sizes.get(key, 0))
    )
    return {
        "new_labels": count,
        "active_labels": int(index.num_labels),
        "operational_append_wall_ms": operational_wall_ms,
        "operational_append_cuda_ms": operational_cuda_ms,
        "immutability_audit_before_wall_ms": audit_before_ms,
        "immutability_audit_after_wall_ms": audit_after_ms,
        "immutability_audit_total_wall_ms": audit_before_ms + audit_after_ms,
        "old_prefix_page_count": len(before),
        "old_prefix_bytes_verified": int(
            sum(int(row["used_bytes"]) for row in before)
        ),
        "old_bytes_rewritten": 0,
        "unique_pages_touched": int(unique_pages_touched),
        "page_write_visits": int(write_visits),
        "peak_temporary_vram_bytes": peak,
        "operation_allocated_vram_before_bytes": int(allocated_before),
        "operation_allocated_vram_after_bytes": int(allocated_after),
        "operation_peak_allocated_vram_bytes": int(operation_peak),
        "persistent_allocated_vram_delta_bytes": int(
            allocated_after - allocated_before
        ),
        "operation_workspace_released_before_allocated_after": True,
        "peak_temporary_measurement_status": (
            "exact_peak_above_larger_of_start_and_persistent_end"
        ),
        "peak_temporary_is_lower_bound": False,
        "peak_above_allocated_before_upper_bound_bytes": max(
            0, operation_peak - allocated_before
        ),
        "canonical_physical_fields_copied_bit_for_bit": True,
        "label_encoder_called": False,
        "cpu_scientific_fallback": False,
    }


def append_encoded_audited(
    index: TieredRoutedResidualPagedCudaIndex,
    labels: Any,
    global_ids: Any,
    **append_kwargs: Any,
) -> tuple[frozen.AppendResult, dict[str, Any]]:
    """Time encoding separately from pointer/hash immutability verification."""

    if index.verify_immutability_on_append:
        raise ValueError(
            "append_encoded_audited requires internal verification disabled so "
            "SHA transfers remain outside operational timing"
        )
    audit_before_started = time.perf_counter()
    before = index._prefix_manifest()
    audit_before_ms = 1000.0 * (time.perf_counter() - audit_before_started)
    before_sizes = {
        (int(row["route"]), int(row["ordinal"])): int(row["size"])
        for row in before
    }
    torch = _torch()
    allocated_before = int(torch.cuda.memory_allocated(index.device))
    torch.cuda.reset_peak_memory_stats(index.device)
    operational_started = time.perf_counter()
    result = index.append(labels, global_ids, **append_kwargs)
    operational_outer_wall_ms = 1000.0 * (
        time.perf_counter() - operational_started
    )
    allocated_after = int(torch.cuda.memory_allocated(index.device))
    operation_peak = int(torch.cuda.max_memory_allocated(index.device))
    operation_temporary = max(
        0, operation_peak - max(allocated_before, allocated_after)
    )
    audit_after_started = time.perf_counter()
    index._verify_old_prefixes(before)
    audit_after_ms = 1000.0 * (time.perf_counter() - audit_after_started)
    after_pages = {
        (page.route, page.ordinal): page
        for pages in index.pages
        for page in pages
    }
    unique_pages_touched = sum(
        1
        for key, page in after_pages.items()
        if int(page.size) != int(before_sizes.get(key, 0))
    )
    metadata = dict(result.metadata)
    record = {
        "new_labels": int(result.route_ids.size),
        "active_labels": int(index.num_labels),
        "operational_append_outer_wall_ms": operational_outer_wall_ms,
        "operational_append_backend_wall_ms": 1000.0
        * float(metadata["insertion_wall_seconds"]),
        "operational_append_cuda_ms": 1000.0
        * float(metadata["insertion_cuda_seconds"]),
        "immutability_audit_before_wall_ms": audit_before_ms,
        "immutability_audit_after_wall_ms": audit_after_ms,
        "immutability_audit_total_wall_ms": audit_before_ms + audit_after_ms,
        "operational_timing_excludes_sha_audit": True,
        "old_prefix_page_count": len(before),
        "old_prefix_bytes_verified": int(
            sum(int(row["used_bytes"]) for row in before)
        ),
        "old_bytes_rewritten": 0,
        "unique_pages_touched": int(unique_pages_touched),
        "page_write_visits": int(metadata["pages_touched"]),
        "peak_temporary_vram_bytes": int(operation_temporary),
        "operation_allocated_vram_before_bytes": int(allocated_before),
        "operation_allocated_vram_after_bytes": int(allocated_after),
        "operation_peak_allocated_vram_bytes": int(operation_peak),
        "cumulative_peak_temporary_vram_bytes": int(
            index.instrumentation()["peak_temp_bytes"]
        ),
        "label_encoder_called": True,
        "cpu_scientific_fallback": False,
    }
    return result, record


def encode_physical_records_cuda(
    model_index: TieredRoutedResidualPagedCudaIndex,
    labels: Any,
    global_ids: Any,
    *,
    routing: str = "joint_euclidean",
    use_scale: bool = True,
    metric_matrix: Optional[Any] = None,
    route_ids: Optional[Any] = None,
    scales: Optional[Any] = None,
    residual_coefficients: Optional[Any] = None,
    residual_int4_codes: Optional[Any] = None,
    random_seed: int = 0,
    allow_host_global_ids_for_synthetic_test: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode one canonical CUDA suffix without writing any index allocation.

    Production callers must provide row-aligned, contiguous CUDA ``int64``
    global IDs.  The exact input allocation is retained in the returned
    physical records, so shared layouts and ActiveFP32 can consume one staged
    request without another ID transfer.  Host IDs are accepted only behind
    an explicit synthetic-test opt-in and are never production eligible.
    """

    torch = _torch()
    labels_are_staged = bool(
        isinstance(labels, torch.Tensor)
        and labels.is_cuda
        and labels.device == model_index.device
        and labels.dtype == torch.float32
        and labels.is_contiguous()
    )
    labels_cuda = frozen._as_cuda_matrix(
        labels, model_index.dimension, model_index.device, "labels"
    )
    count = int(labels_cuda.shape[0])
    ids_are_staged = bool(
        isinstance(global_ids, torch.Tensor)
        and global_ids.is_cuda
        and global_ids.device == model_index.device
        and global_ids.dtype == torch.int64
        and global_ids.is_contiguous()
    )
    if ids_are_staged:
        if global_ids.shape != (count,):
            raise ValueError("global_ids must be row-aligned")
        ids_cuda = global_ids
        global_ids_h2d_bytes = 0
    else:
        if not allow_host_global_ids_for_synthetic_test:
            raise TargetFreeV3Error(
                "production encoding requires pre-staged contiguous CUDA int64 "
                "global_ids; host IDs require the explicit synthetic-test opt-in"
            )
        ids_numpy_input = np.asarray(global_ids, dtype=np.int64)
        if ids_numpy_input.shape != (count,):
            raise ValueError("global_ids must be row-aligned")
        ids_numpy_input = np.ascontiguousarray(ids_numpy_input)
        ids_cuda = torch.from_numpy(ids_numpy_input).to(
            device=model_index.device, dtype=torch.int64
        )
        global_ids_h2d_bytes = int(ids_numpy_input.nbytes)
    route_value = (
        None
        if route_ids is None
        else torch.as_tensor(route_ids, device=model_index.device)
    )
    scale_value = (
        None
        if scales is None
        else torch.as_tensor(scales, device=model_index.device)
    )
    coefficient_value = (
        None
        if residual_coefficients is None
        else torch.as_tensor(
            residual_coefficients,
            dtype=torch.float32,
            device=model_index.device,
        )
    )
    int4_value = (
        None
        if residual_int4_codes is None
        else torch.as_tensor(
            residual_int4_codes, device=model_index.device
        )
    )
    if str(routing) == "random" and route_value is None:
        route_value = frozen.random_routes_cuda(
            ids_cuda,
            model_index.n_routes,
            int(random_seed),
            device=model_index.device,
        )
    if route_value is not None and route_value.shape != (count,):
        raise ValueError("route_ids must be row-aligned")
    if scale_value is not None and scale_value.shape != (count,):
        raise ValueError("scales must be row-aligned")
    for value, name in (
        (coefficient_value, "residual_coefficients"),
        (int4_value, "residual_int4_codes"),
    ):
        if value is not None and value.shape != (
            count,
            model_index.residual_rank,
        ):
            raise ValueError(f"{name} must have shape (n, 32)")

    audit_before_started = time.perf_counter()
    manifest_before = model_index._prefix_manifest()
    ledger_length_before = len(model_index._write_range_ledger)
    labels_before = int(model_index.num_labels)
    audit_before_ms = 1000.0 * (
        time.perf_counter() - audit_before_started
    )
    allocated_before = int(torch.cuda.memory_allocated(model_index.device))
    torch.cuda.reset_peak_memory_stats(model_index.device)
    started = torch.cuda.Event(enable_timing=True)
    stopped = torch.cuda.Event(enable_timing=True)
    operational_started = time.perf_counter()
    started.record()
    output_codes = torch.empty(
        (count, model_index.code_bytes),
        dtype=torch.uint8,
        device=model_index.device,
    )
    output_residual = torch.empty(
        (count, model_index.residual_bytes),
        dtype=torch.uint8,
        device=model_index.device,
    )
    output_routes = torch.empty(
        count, dtype=torch.uint8, device=model_index.device
    )
    output_scales = torch.empty(
        count, dtype=torch.float16, device=model_index.device
    )
    for chunk_start in range(0, count, model_index.encoding_chunk_size):
        chunk_stop = min(
            chunk_start + model_index.encoding_chunk_size, count
        )
        (
            chosen_routes,
            chosen_scales,
            _chosen_residual_codes,
            encoded,
        ) = model_index._encode_chunk(
            labels_cuda[chunk_start:chunk_stop],
            routing=str(routing),
            use_scale=bool(use_scale),
            metric_matrix=metric_matrix,
            route_ids=(
                None
                if route_value is None
                else route_value[chunk_start:chunk_stop]
            ),
            scales=(
                None
                if scale_value is None
                else scale_value[chunk_start:chunk_stop]
            ),
            residual_coefficients=(
                None
                if coefficient_value is None
                else coefficient_value[chunk_start:chunk_stop]
            ),
            residual_int4_codes=(
                None
                if int4_value is None
                else int4_value[chunk_start:chunk_stop]
            ),
            random_seed=int(random_seed) + chunk_start,
        )
        output_routes[chunk_start:chunk_stop].copy_(
            chosen_routes.to(torch.uint8)
        )
        output_scales[chunk_start:chunk_stop].copy_(
            chosen_scales.to(torch.float16)
        )
        for selected, packed, residual_packed in encoded:
            if selected.numel() == 0:
                continue
            destinations = selected + int(chunk_start)
            output_codes[destinations] = packed
            output_residual[destinations] = residual_packed
    stopped.record()
    stopped.synchronize()
    operational_cuda_ms = float(started.elapsed_time(stopped))
    operational_wall_ms = 1000.0 * (
        time.perf_counter() - operational_started
    )
    id_audit_started = time.perf_counter()
    ids_numpy = np.ascontiguousarray(ids_cuda.detach().cpu().numpy()).copy()
    validated_ids = model_index._prepare_ids(ids_numpy, count)
    if not np.array_equal(ids_numpy, validated_ids):
        raise TargetFreeV3Error("post-timing global-ID audit changed values")
    global_id_post_timing_audit_wall_ms = 1000.0 * (
        time.perf_counter() - id_audit_started
    )
    if count:
        del chosen_routes
        del chosen_scales
        del _chosen_residual_codes
        del encoded
        del selected
        del packed
        del residual_packed
        del destinations
    torch.cuda.synchronize(model_index.device)
    allocated_after = int(torch.cuda.memory_allocated(model_index.device))
    operation_peak = int(torch.cuda.max_memory_allocated(model_index.device))
    temporary = max(
        0, operation_peak - max(allocated_before, allocated_after)
    )
    audit_after_started = time.perf_counter()
    manifest_after = model_index._prefix_manifest()
    if (
        manifest_before != manifest_after
        or len(model_index._write_range_ledger) != ledger_length_before
        or int(model_index.num_labels) != labels_before
    ):
        raise TargetFreeV3Error("encoding mutated index storage or logical size")
    audit_after_ms = 1000.0 * (
        time.perf_counter() - audit_after_started
    )
    records = {
        "codes": output_codes,
        "residual_codes": output_residual,
        "global_ids": ids_cuda,
        "scales": output_scales,
        "route_tags": output_routes,
    }
    return records, {
        "new_labels": count,
        "routing": str(routing),
        "use_scale": bool(use_scale),
        "pre_staged_cuda_labels": labels_are_staged,
        "pre_staged_cuda_global_ids": ids_are_staged,
        "labels_input_cuda_pointer": (
            int(labels.data_ptr()) if labels_are_staged else None
        ),
        "global_ids_input_cuda_pointer": int(ids_cuda.data_ptr()),
        "returned_global_ids_cuda_pointer": int(records["global_ids"].data_ptr()),
        "global_ids_input_allocation_reused_in_physical_records": bool(
            ids_are_staged
        ),
        "global_ids_h2d_bytes_total": int(global_ids_h2d_bytes),
        "global_ids_h2d_bytes_inside_operational_timing": 0,
        "global_ids_h2d_inside_operational_timing": False,
        "global_ids_host_copy_after_operational_timing": bool(ids_are_staged),
        "global_ids_d2h_bytes_after_operational_timing": int(ids_numpy.nbytes),
        "global_ids_post_timing_audit_wall_ms": float(
            global_id_post_timing_audit_wall_ms
        ),
        "host_global_ids_synthetic_test_opt_in": bool(
            allow_host_global_ids_for_synthetic_test
        ),
        "production_encoding_eligible": bool(
            labels_are_staged and ids_are_staged
        ),
        "operational_encoding_wall_ms": operational_wall_ms,
        "operational_encoding_cuda_ms": operational_cuda_ms,
        "encoding_allocated_vram_before_bytes": allocated_before,
        "encoding_allocated_vram_after_bytes": allocated_after,
        "encoding_peak_allocated_vram_bytes": operation_peak,
        "peak_temporary_vram_bytes": temporary,
        "persistent_allocated_vram_delta_bytes": int(
            allocated_after - allocated_before
        ),
        "operation_workspace_released_before_allocated_after": True,
        "peak_temporary_measurement_status": (
            "exact_peak_above_larger_of_start_and_retained_output_end"
        ),
        "peak_temporary_is_lower_bound": False,
        "peak_above_allocated_before_upper_bound_bytes": max(
            0, operation_peak - allocated_before
        ),
        "retained_output_tensor_bytes": int(
            output_codes.nelement() * output_codes.element_size()
            + output_residual.nelement() * output_residual.element_size()
            + ids_cuda.nelement() * ids_cuda.element_size()
            + output_scales.nelement() * output_scales.element_size()
            + output_routes.nelement() * output_routes.element_size()
        ),
        "storage_pages_written": 0,
        "index_logical_size_before": labels_before,
        "index_logical_size_after": int(model_index.num_labels),
        "write_ledger_entries_added": 0,
        "caller_arrival_order_preserved": True,
        "immutability_audit_before_wall_ms": audit_before_ms,
        "immutability_audit_after_wall_ms": audit_after_ms,
        "operational_timing_excludes_sha_audit": True,
        "end_to_end_layout_latency_definition": (
            "shared encoding latency plus storage-only layout append latency"
        ),
        "cpu_scientific_fallback": False,
    }


class InterleavedRoutedPackedCudaIndex:
    """Full-catalog-preallocated interleaved branch/gather packed baseline."""

    def __init__(
        self,
        source: TieredRoutedResidualPagedCudaIndex,
        *,
        capacity: Optional[int] = None,
        verify_immutability_on_append: bool = True,
    ) -> None:
        torch = _torch()
        self.preflight = require_cuda(source.device.index or 0)
        self.device = source.device
        self.dimension = int(source.dimension)
        self.n_routes = int(source.n_routes)
        self.capacity = int(capacity if capacity is not None else source.capacity or source.num_labels)
        if self.capacity <= 0:
            raise ValueError("interleaved capacity must be positive")
        self.code_bytes = int(source.code_bytes)
        self.residual_bytes = int(source.residual_bytes)
        self.rotations = source.rotations.clone()
        self.centers = source.centers.clone()
        self.edges = source.edges.clone()
        self.residual_bases = source.residual_bases.clone()
        self.residual_scales = source.residual_scales.clone()
        self.codes = torch.empty(
            (self.capacity, self.code_bytes), dtype=torch.uint8, device=self.device
        )
        self.residual_codes = torch.empty(
            (self.capacity, self.residual_bytes), dtype=torch.uint8, device=self.device
        )
        self.global_ids = torch.empty(
            self.capacity, dtype=torch.int64, device=self.device
        )
        self.scales = torch.empty(
            self.capacity, dtype=torch.float16, device=self.device
        )
        self.route_tags = torch.empty(
            self.capacity, dtype=torch.uint8, device=self.device
        )
        self.size = 0
        self.verify_immutability_on_append = bool(verify_immutability_on_append)
        self.old_bytes_rewritten = 0
        self.old_bytes_verified = 0
        self.peak_temporary_vram_bytes = 0

    def _residual_basis(self, route: int) -> Any:
        return self.residual_bases[
            0 if int(self.residual_bases.shape[0]) == 1 else int(route)
        ]

    def _residual_scale(self, route: int) -> Any:
        return self.residual_scales[
            0 if int(self.residual_scales.shape[0]) == 1 else int(route)
        ]

    def _prefix_manifest(self, size: Optional[int] = None) -> dict[str, Any]:
        size = int(self.size if size is None else size)
        if size < 0 or size > self.size:
            raise ValueError("interleaved prefix size is invalid")
        empty_sha256 = hashlib.sha256(b"").hexdigest()

        def prefix_sha(value: Any) -> str:
            return empty_sha256 if size == 0 else frozen._tensor_sha256(value[:size])

        return {
            "size": size,
            "capacity": int(self.capacity),
            "codes_ptr": int(self.codes.data_ptr()),
            "codes_shape": list(self.codes.shape),
            "codes_stride": list(self.codes.stride()),
            "residual_codes_ptr": int(self.residual_codes.data_ptr()),
            "residual_codes_shape": list(self.residual_codes.shape),
            "residual_codes_stride": list(self.residual_codes.stride()),
            "ids_ptr": int(self.global_ids.data_ptr()),
            "ids_shape": list(self.global_ids.shape),
            "ids_stride": list(self.global_ids.stride()),
            "scales_ptr": int(self.scales.data_ptr()),
            "scales_shape": list(self.scales.shape),
            "scales_stride": list(self.scales.stride()),
            "route_tags_ptr": int(self.route_tags.data_ptr()),
            "route_tags_shape": list(self.route_tags.shape),
            "route_tags_stride": list(self.route_tags.stride()),
            "codes_sha256": prefix_sha(self.codes),
            "residual_codes_sha256": prefix_sha(self.residual_codes),
            "ids_sha256": prefix_sha(self.global_ids),
            "scales_sha256": prefix_sha(self.scales),
            "route_tags_sha256": prefix_sha(self.route_tags),
        }

    def append_physical(self, records: Mapping[str, Any]) -> dict[str, Any]:
        torch = _torch()
        required = {
            "codes",
            "residual_codes",
            "global_ids",
            "scales",
            "route_tags",
        }
        if set(records) != required:
            raise ValueError("physical record fields differ")
        codes = torch.as_tensor(records["codes"], dtype=torch.uint8, device=self.device)
        residual = torch.as_tensor(
            records["residual_codes"], dtype=torch.uint8, device=self.device
        )
        ids = torch.as_tensor(records["global_ids"], dtype=torch.int64, device=self.device)
        scales = torch.as_tensor(records["scales"], dtype=torch.float16, device=self.device)
        routes = torch.as_tensor(records["route_tags"], dtype=torch.uint8, device=self.device)
        count = int(ids.numel())
        if (
            codes.shape != (count, self.code_bytes)
            or residual.shape != (count, self.residual_bytes)
            or scales.shape != (count,)
            or routes.shape != (count,)
            or bool((routes >= self.n_routes).any().item())
            or int(torch.unique(ids).numel()) != count
        ):
            raise ValueError("physical record arrays are misaligned")
        if self.size and bool(
            torch.isin(ids, self.global_ids[: self.size]).any().item()
        ):
            raise ValueError("global IDs overlap the interleaved prefix")
        stop = self.size + count
        if stop > self.capacity:
            raise ValueError("interleaved append exceeds capacity")
        audit_before_started = time.perf_counter()
        before = self._prefix_manifest() if self.verify_immutability_on_append else None
        audit_before_ms = 1000.0 * (
            time.perf_counter() - audit_before_started
        )
        allocated_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        wall = time.perf_counter()
        started.record()
        self.codes[self.size : stop].copy_(codes)
        self.residual_codes[self.size : stop].copy_(residual)
        self.global_ids[self.size : stop].copy_(ids)
        self.scales[self.size : stop].copy_(scales)
        self.route_tags[self.size : stop].copy_(routes)
        stopped.record()
        stopped.synchronize()
        cuda_ms = float(started.elapsed_time(stopped))
        self.size = stop
        operational_wall_ms = 1000.0 * (time.perf_counter() - wall)
        allocated_after = int(torch.cuda.memory_allocated(self.device))
        operation_peak = int(torch.cuda.max_memory_allocated(self.device))
        audit_after_started = time.perf_counter()
        if before is not None:
            after = self._prefix_manifest(size=int(before["size"]))
            for key in (
                "capacity",
                "codes_ptr",
                "codes_shape",
                "codes_stride",
                "residual_codes_ptr",
                "residual_codes_shape",
                "residual_codes_stride",
                "ids_ptr",
                "ids_shape",
                "ids_stride",
                "scales_ptr",
                "scales_shape",
                "scales_stride",
                "route_tags_ptr",
                "route_tags_shape",
                "route_tags_stride",
                "codes_sha256",
                "residual_codes_sha256",
                "ids_sha256",
                "scales_sha256",
                "route_tags_sha256",
            ):
                if before[key] != after[key]:
                    raise TargetFreeV3Error(f"interleaved old prefix changed: {key}")
            self.old_bytes_verified += int(
                before["size"]
                * (self.code_bytes + self.residual_bytes + 8 + 2 + 1)
            )
        audit_after_ms = 1000.0 * (
            time.perf_counter() - audit_after_started
        )
        peak = max(
            0, operation_peak - max(allocated_before, allocated_after)
        )
        self.peak_temporary_vram_bytes = max(
            self.peak_temporary_vram_bytes, peak
        )
        return {
            "old_labels": int(stop - count),
            "new_labels": count,
            "active_labels": int(stop),
            "logical_size": int(stop),
            "allocated_capacity": int(self.capacity),
            "slack_records": int(self.capacity - stop),
            "wall_ms": operational_wall_ms,
            "operational_append_wall_ms": operational_wall_ms,
            "operational_append_cuda_ms": cuda_ms,
            "immutability_audit_before_wall_ms": audit_before_ms,
            "immutability_audit_after_wall_ms": audit_after_ms,
            "immutability_audit_total_wall_ms": (
                audit_before_ms + audit_after_ms
            ),
            "operational_timing_excludes_sha_audit": True,
            "cuda_ms": cuda_ms,
            "old_bytes_rewritten": 0,
            "old_bytes_verified": int(self.old_bytes_verified),
            "peak_temporary_vram_bytes": peak,
            "operation_allocated_vram_before_bytes": int(allocated_before),
            "operation_allocated_vram_after_bytes": int(allocated_after),
            "operation_peak_allocated_vram_bytes": int(operation_peak),
            "cpu_scientific_fallback": False,
        }

    def search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
        query_chunk_size: int = 64,
    ) -> frozen.RoutedSearchResult:
        torch = _torch()
        input_staging = _input_staging_metadata(
            queries, excluded_global_ids, self.device
        )
        if self.size < int(topk):
            raise ValueError("interleaved catalog is smaller than top-k")
        wall = time.perf_counter()
        query = frozen._normalize_rows(
            frozen._as_cuda_matrix(queries, self.dimension, self.device, "queries")
        )
        excluded_array = _validate_exclusions(
            excluded_global_ids, int(query.shape[0])
        )
        excluded = torch.as_tensor(
            excluded_array, dtype=torch.int64, device=self.device
        ).contiguous()
        allocated_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        started.record()
        output_ids = np.empty((int(query.shape[0]), int(topk)), dtype=np.int64)
        output_scores = np.empty((int(query.shape[0]), int(topk)), dtype=np.float32)
        id_bits = max(1, int(self.global_ids[: self.size].max().item()).bit_length())
        maximum_gather_bytes = 0
        maximum_candidate_key_bytes = 0
        branch_counts: list[int] = []
        for query_start in range(0, int(query.shape[0]), int(query_chunk_size)):
            query_stop = min(query_start + int(query_chunk_size), int(query.shape[0]))
            query_chunk = query[query_start:query_stop]
            excluded_chunk = excluded[query_start:query_stop]
            best_keys = None
            for route in range(self.n_routes):
                positions = torch.where(self.route_tags[: self.size] == route)[0]
                branch_counts.append(int(positions.numel()))
                if positions.numel() == 0:
                    continue
                codes = self.codes[positions].contiguous()
                residual_codes = self.residual_codes[positions].contiguous()
                ids = self.global_ids[positions].contiguous()
                scales = self.scales[positions].contiguous()
                maximum_gather_bytes = max(
                    maximum_gather_bytes,
                    int(
                        codes.nelement() * codes.element_size()
                        + residual_codes.nelement() * residual_codes.element_size()
                        + ids.nelement() * ids.element_size()
                        + scales.nelement() * scales.element_size()
                        + positions.nelement() * positions.element_size()
                    ),
                )
                rotated = query_chunk @ self.rotations[route]
                lut = (
                    rotated[:, :, None] * self.centers[None, None, :]
                ).contiguous()
                residual_query = (
                    (query_chunk @ self._residual_basis(route))
                    * self._residual_scale(route)[None, :]
                ).contiguous()
                if int(excluded_chunk.shape[1]) <= frozen.FUSED_FILTER_IDS_PER_QUERY:
                    kernel_excluded = excluded_chunk
                    page_filter = None
                else:
                    kernel_excluded = torch.full(
                        (int(query_chunk.shape[0]), 1),
                        -1,
                        dtype=torch.int64,
                        device=self.device,
                    )
                    page_filter = torch.zeros(
                        (int(query_chunk.shape[0]), int(ids.numel())),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    for column in range(int(excluded_chunk.shape[1])):
                        forbidden = excluded_chunk[:, column]
                        page_filter |= (
                            (forbidden[:, None] >= 0)
                            & (ids[None, :] == forbidden[:, None])
                        ).to(torch.uint8)
                route_keys = _launch_memory_bounded_packed_keys(
                    dimension=self.dimension,
                    lut=lut,
                    residual_query=residual_query,
                    codes=codes,
                    residual_codes=residual_codes,
                    global_ids=ids,
                    scales=scales,
                    excluded=kernel_excluded,
                    page_filter=page_filter,
                    id_bits=id_bits,
                    topk=int(topk),
                )
                maximum_candidate_key_bytes = max(
                    maximum_candidate_key_bytes,
                    int(route_keys.nelement() * route_keys.element_size()),
                )
                retain = min(int(topk), int(route_keys.shape[1]))
                route_best = torch.topk(
                    route_keys,
                    k=retain,
                    dim=1,
                    largest=True,
                    sorted=True,
                ).values
                merged = (
                    route_best
                    if best_keys is None
                    else torch.cat((best_keys, route_best), dim=1)
                )
                best_keys = torch.topk(
                    merged,
                    k=min(int(topk), int(merged.shape[1])),
                    dim=1,
                    largest=True,
                    sorted=True,
                ).values
            if best_keys is None or int(best_keys.shape[1]) < int(topk):
                raise TargetFreeV3Error("interleaved scorer found no routed records")
            if bool((best_keys < 0).any().item()):
                raise ValueError("filters leave fewer than top-k interleaved records")
            best_scores, best_ids = frozen._decode_float32_ranking_keys(
                best_keys, id_bits
            )
            output_scores[query_start:query_stop] = best_scores.cpu().numpy()
            output_ids[query_start:query_stop] = best_ids.cpu().numpy()
        stopped.record()
        stopped.synchronize()
        cuda_ms = float(started.elapsed_time(stopped))
        operation_peak = int(torch.cuda.max_memory_allocated(self.device))
        allocated_after = int(torch.cuda.memory_allocated(self.device))
        peak = max(0, operation_peak - allocated_before)
        self.peak_temporary_vram_bytes = max(self.peak_temporary_vram_bytes, peak)
        return frozen.RoutedSearchResult(
            indices=output_ids,
            scores=output_scores,
            query_time_ms=1000.0 * (time.perf_counter() - wall),
            metadata={
                "schema_version": INTERLEAVED_SCHEMA,
                "variant_id": (
                    "preallocated_interleaved_direct_packed_exact_score_equivalent"
                ),
                "implementation": "explicit_route_tag_branch_gather_then_frozen_packed_kernel",
                "query_cuda_seconds": cuda_ms / 1000.0,
                "query_wall_seconds": time.perf_counter() - wall,
                "branch_counts": branch_counts,
                "maximum_gather_temporary_bytes": maximum_gather_bytes,
                "maximum_candidate_key_bytes": maximum_candidate_key_bytes,
                "peak_temporary_vram_bytes": peak,
                "operation_allocated_vram_before_bytes": int(allocated_before),
                "operation_allocated_vram_after_bytes": int(allocated_after),
                "operation_peak_allocated_vram_bytes": int(operation_peak),
                "route_tags_consumed_explicitly": True,
                "decoded_catalog_materialized": False,
                "full_score_matrix_materialized": False,
                "same_byte_tiled_block_topk_kernel_as_primary": True,
                "query_rotation_and_lut_scope": (
                    "once per route per query tile, reused for that gathered route"
                ),
                "filter_execution": (
                    "up to 32 IDs consumed by Triton; wider filters build a "
                    "CUDA route mask outside the packed kernel"
                ),
                "topk_execution": (
                    "packed score and block top-k fused in Triton; deterministic "
                    "global route merge uses Torch CUDA ranking keys"
                ),
                "ranking_contract": RANKING_CONTRACT,
                "cpu_fallback": False,
                **input_staging,
            },
        )

    def byte_ledger(self) -> dict[str, Any]:
        used = int(
            self.size * (self.code_bytes + self.residual_bytes + 8 + 2 + 1)
        )
        allocated = int(
            self.capacity
            * (self.code_bytes + self.residual_bytes + 8 + 2 + 1)
        )
        model = _model_parameter_bytes(self)
        header = _header_bytes(
            {
                "schema_version": INTERLEAVED_SCHEMA,
                "dimension": self.dimension,
                "routes": self.n_routes,
                "record_order": "arrival_interleaved_with_explicit_uint8_route",
            }
        )
        return {
            "logical_size": int(self.size),
            "allocated_capacity": int(self.capacity),
            "slack_records": int(self.capacity - self.size),
            "base_codes": int(self.size * self.code_bytes),
            "residual_codes": int(self.size * self.residual_bytes),
            "fp16_scales": int(self.size * 2),
            "global_ids": int(self.size * 8),
            "route_tags_uint8": int(self.size),
            "route_bits_fairness_charge": 0,
            "model_parameters": model,
            "record_metadata": SERIALIZED_INTERLEAVED_METADATA_BYTES,
            "headers": header,
            "fragmentation": int(allocated - used),
            "physical_index_used_vram_bytes": int(used + model),
            "physical_index_resident_vram_bytes": int(allocated + model),
            "complete_serialized_used_bytes": int(
                used + model + SERIALIZED_INTERLEAVED_METADATA_BYTES + header
            ),
            "complete_serialized_allocated_bytes": int(
                allocated + model + SERIALIZED_INTERLEAVED_METADATA_BYTES + header
            ),
            "physical_route_tag_bytes_per_label": 1,
            "route_tag_is_not_bitpacked": True,
            "variant_id": (
                "preallocated_interleaved_direct_packed_exact_score_equivalent"
            ),
            "full_catalog_capacity_preallocated": True,
            "old_bytes_rewritten": int(self.old_bytes_rewritten),
            "old_bytes_verified": int(self.old_bytes_verified),
        }

    def save_snapshot(self, path: str | pathlib.Path) -> pathlib.Path:
        torch = _torch()
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest = self._prefix_manifest()
        payload = {
            "schema_version": INTERLEAVED_SCHEMA,
            "source_sha256": sha256_file(SOURCE_PATH),
            "dimension": self.dimension,
            "n_routes": self.n_routes,
            "capacity": self.capacity,
            "size": self.size,
            "rotations": self.rotations.detach().cpu(),
            "centers": self.centers.detach().cpu(),
            "edges": self.edges.detach().cpu(),
            "residual_bases": self.residual_bases.detach().cpu(),
            "residual_scales": self.residual_scales.detach().cpu(),
            "codes": self.codes[: self.size].detach().cpu(),
            "residual_codes": self.residual_codes[: self.size].detach().cpu(),
            "global_ids": self.global_ids[: self.size].detach().cpu(),
            "scales": self.scales[: self.size].detach().cpu(),
            "route_tags": self.route_tags[: self.size].detach().cpu(),
            "checksums": {
                key: manifest[key]
                for key in (
                    "codes_sha256",
                    "residual_codes_sha256",
                    "ids_sha256",
                    "scales_sha256",
                    "route_tags_sha256",
                )
            },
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
        verify_immutability_on_append: bool = True,
    ) -> "InterleavedRoutedPackedCudaIndex":
        torch = _torch()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("schema_version") != INTERLEAVED_SCHEMA
            or payload.get("source_sha256") != sha256_file(SOURCE_PATH)
        ):
            raise TargetFreeV3Error("interleaved snapshot source/schema differs")
        # Construct a model-only tiered source for exact shared semantics.
        source = TieredRoutedResidualPagedCudaIndex(
            int(payload["dimension"]),
            route_seeds=tuple(range(1, int(payload["n_routes"]) + 1)),
            capacity=int(payload["capacity"]),
            centers=payload["centers"],
            edges=payload["edges"],
            rotations=payload["rotations"],
            residual_bases=payload["residual_bases"],
            residual_scales=payload["residual_scales"],
            device=int(device),
        )
        index = cls(
            source,
            capacity=int(payload["capacity"]),
            verify_immutability_on_append=bool(verify_immutability_on_append),
        )
        records = {
            "codes": payload["codes"],
            "residual_codes": payload["residual_codes"],
            "global_ids": payload["global_ids"],
            "scales": payload["scales"],
            "route_tags": payload["route_tags"],
        }
        index.append_physical(records)
        observed = index._prefix_manifest()
        for key, expected in payload["checksums"].items():
            if observed.get(key) != expected:
                raise TargetFreeV3Error(f"interleaved snapshot checksum differs: {key}")
        return index

    load = load_snapshot


class GrowingContiguousRoutedPackedCudaIndex(InterleavedRoutedPackedCudaIndex):
    """Exact-active-size rewrite control over the same packed route scorer.

    Every append allocates five enlarged GPU arrays, copies all old physical
    fields and the arriving records, then releases the old arrays.  The class
    therefore measures physical rewrite amplification and allocation overlap;
    it is deliberately not an immutable implementation.
    """

    def __init__(
        self,
        source: TieredRoutedResidualPagedCudaIndex,
        *,
        verify_rewrite_copy: bool = True,
    ) -> None:
        torch = _torch()
        super().__init__(
            source,
            capacity=1,
            verify_immutability_on_append=False,
        )
        self.codes = torch.empty(
            (0, self.code_bytes), dtype=torch.uint8, device=self.device
        )
        self.residual_codes = torch.empty(
            (0, self.residual_bytes), dtype=torch.uint8, device=self.device
        )
        self.global_ids = torch.empty(0, dtype=torch.int64, device=self.device)
        self.scales = torch.empty(0, dtype=torch.float16, device=self.device)
        self.route_tags = torch.empty(0, dtype=torch.uint8, device=self.device)
        self.capacity = 0
        self.size = 0
        self.verify_rewrite_copy = bool(verify_rewrite_copy)
        self.old_bytes_rewritten = 0
        self.old_bytes_verified = 0
        self.peak_allocation_overlap_vram_bytes = 0

    def append_physical(self, records: Mapping[str, Any]) -> dict[str, Any]:
        torch = _torch()
        required = {
            "codes",
            "residual_codes",
            "global_ids",
            "scales",
            "route_tags",
        }
        if set(records) != required:
            raise ValueError("physical record fields differ")
        codes = torch.as_tensor(
            records["codes"], dtype=torch.uint8, device=self.device
        )
        residual = torch.as_tensor(
            records["residual_codes"], dtype=torch.uint8, device=self.device
        )
        ids = torch.as_tensor(
            records["global_ids"], dtype=torch.int64, device=self.device
        )
        scales = torch.as_tensor(
            records["scales"], dtype=torch.float16, device=self.device
        )
        routes = torch.as_tensor(
            records["route_tags"], dtype=torch.uint8, device=self.device
        )
        count = int(ids.numel())
        if (
            codes.shape != (count, self.code_bytes)
            or residual.shape != (count, self.residual_bytes)
            or scales.shape != (count,)
            or routes.shape != (count,)
            or bool((routes >= self.n_routes).any().item())
            or int(torch.unique(ids).numel()) != count
        ):
            raise ValueError("growing physical record arrays are misaligned")
        if self.size and bool(
            torch.isin(ids, self.global_ids[: self.size]).any().item()
        ):
            raise ValueError("global IDs overlap the growing prefix")

        old_size = int(self.size)
        stop = old_size + count
        physical_record_bytes = (
            self.code_bytes + self.residual_bytes + 8 + 2 + 1
        )
        audit_before_started = time.perf_counter()
        before = self._prefix_manifest() if self.verify_rewrite_copy else None
        audit_before_ms = 1000.0 * (
            time.perf_counter() - audit_before_started
        )

        old_codes = self.codes
        old_residual = self.residual_codes
        old_ids = self.global_ids
        old_scales = self.scales
        old_routes = self.route_tags
        allocated_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        operational_started = time.perf_counter()
        started.record()
        new_codes = torch.empty(
            (stop, self.code_bytes), dtype=torch.uint8, device=self.device
        )
        new_residual = torch.empty(
            (stop, self.residual_bytes), dtype=torch.uint8, device=self.device
        )
        new_ids = torch.empty(stop, dtype=torch.int64, device=self.device)
        new_scales = torch.empty(stop, dtype=torch.float16, device=self.device)
        new_routes = torch.empty(stop, dtype=torch.uint8, device=self.device)
        if old_size:
            new_codes[:old_size].copy_(old_codes)
            new_residual[:old_size].copy_(old_residual)
            new_ids[:old_size].copy_(old_ids)
            new_scales[:old_size].copy_(old_scales)
            new_routes[:old_size].copy_(old_routes)
        new_codes[old_size:stop].copy_(codes)
        new_residual[old_size:stop].copy_(residual)
        new_ids[old_size:stop].copy_(ids)
        new_scales[old_size:stop].copy_(scales)
        new_routes[old_size:stop].copy_(routes)
        stopped.record()
        stopped.synchronize()
        operational_cuda_ms = float(started.elapsed_time(stopped))
        self.codes = new_codes
        self.residual_codes = new_residual
        self.global_ids = new_ids
        self.scales = new_scales
        self.route_tags = new_routes
        self.size = stop
        self.capacity = stop
        operational_wall_ms = 1000.0 * (
            time.perf_counter() - operational_started
        )
        operation_peak = int(torch.cuda.max_memory_allocated(self.device))

        audit_after_started = time.perf_counter()
        if before is not None:
            after = self._prefix_manifest(size=old_size)
            for key in (
                "codes_sha256",
                "residual_codes_sha256",
                "ids_sha256",
                "scales_sha256",
                "route_tags_sha256",
            ):
                if before[key] != after[key]:
                    raise TargetFreeV3Error(
                        f"growing rewrite copy changed old values: {key}"
                    )
            self.old_bytes_verified += int(old_size * physical_record_bytes)
        audit_after_ms = 1000.0 * (
            time.perf_counter() - audit_after_started
        )

        del old_codes, old_residual, old_ids, old_scales, old_routes
        torch.cuda.synchronize(self.device)
        allocated_after = int(torch.cuda.memory_allocated(self.device))
        overlap = max(
            0,
            operation_peak - max(allocated_before, allocated_after),
        )
        rewritten = int(old_size * physical_record_bytes)
        self.old_bytes_rewritten += rewritten
        self.peak_allocation_overlap_vram_bytes = max(
            int(self.peak_allocation_overlap_vram_bytes), overlap
        )
        return {
            "old_labels": old_size,
            "new_labels": count,
            "active_labels": stop,
            "logical_size": stop,
            "allocated_capacity": stop,
            "slack_records": 0,
            "operational_append_wall_ms": operational_wall_ms,
            "operational_append_cuda_ms": operational_cuda_ms,
            "immutability_audit_before_wall_ms": audit_before_ms,
            "immutability_audit_after_wall_ms": audit_after_ms,
            "immutability_audit_total_wall_ms": (
                audit_before_ms + audit_after_ms
            ),
            "operational_timing_excludes_sha_audit": True,
            "old_bytes_rewritten_this_append": rewritten,
            "old_bytes_rewritten": int(self.old_bytes_rewritten),
            "old_bytes_verified": int(self.old_bytes_verified),
            "allocation_overlap_temporary_vram_bytes": overlap,
            "operation_allocated_vram_before_bytes": allocated_before,
            "operation_allocated_vram_after_bytes": allocated_after,
            "operation_peak_allocated_vram_bytes": operation_peak,
                "exact_active_size_after_append": True,
            "all_five_old_physical_fields_copied": True,
            "cpu_scientific_fallback": False,
        }

    def search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
        query_chunk_size: int = 64,
    ) -> frozen.RoutedSearchResult:
        result = super().search(
            queries,
            topk=int(topk),
            excluded_global_ids=excluded_global_ids,
            query_chunk_size=int(query_chunk_size),
        )
        result.metadata = {
            **dict(result.metadata),
            "schema_version": GROWING_CONTIGUOUS_SCHEMA,
            "variant_id": "growing_contiguous_direct_packed_rewrite_control",
            "exact_active_size_contiguous_arrays": True,
        }
        return result

    def byte_ledger(self) -> dict[str, Any]:
        ledger = dict(super().byte_ledger())
        ledger.update(
            {
                "schema_version": GROWING_CONTIGUOUS_SCHEMA,
                "variant_id": (
                    "growing_contiguous_direct_packed_rewrite_control"
                ),
                "full_catalog_capacity_preallocated": False,
                "exact_active_size_contiguous_arrays": True,
                "fragmentation": 0,
                "old_bytes_rewritten": int(self.old_bytes_rewritten),
                "old_bytes_verified": int(self.old_bytes_verified),
                "peak_allocation_overlap_vram_bytes": int(
                    self.peak_allocation_overlap_vram_bytes
                ),
            }
        )
        return ledger

    def save_snapshot(self, path: str | pathlib.Path) -> pathlib.Path:
        torch = _torch()
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest = self._prefix_manifest()
        payload = {
            "schema_version": GROWING_CONTIGUOUS_SCHEMA,
            "source_sha256": sha256_file(SOURCE_PATH),
            "dimension": self.dimension,
            "n_routes": self.n_routes,
            "size": self.size,
            "rotations": self.rotations.detach().cpu(),
            "centers": self.centers.detach().cpu(),
            "edges": self.edges.detach().cpu(),
            "residual_bases": self.residual_bases.detach().cpu(),
            "residual_scales": self.residual_scales.detach().cpu(),
            "codes": self.codes.detach().cpu(),
            "residual_codes": self.residual_codes.detach().cpu(),
            "global_ids": self.global_ids.detach().cpu(),
            "scales": self.scales.detach().cpu(),
            "route_tags": self.route_tags.detach().cpu(),
            "old_bytes_rewritten": int(self.old_bytes_rewritten),
            "old_bytes_verified": int(self.old_bytes_verified),
            "peak_allocation_overlap_vram_bytes": int(
                self.peak_allocation_overlap_vram_bytes
            ),
            "checksums": {
                key: manifest[key]
                for key in (
                    "codes_sha256",
                    "residual_codes_sha256",
                    "ids_sha256",
                    "scales_sha256",
                    "route_tags_sha256",
                )
            },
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
        verify_rewrite_copy: bool = True,
    ) -> "GrowingContiguousRoutedPackedCudaIndex":
        torch = _torch()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("schema_version") != GROWING_CONTIGUOUS_SCHEMA
            or payload.get("source_sha256") != sha256_file(SOURCE_PATH)
            or int(payload.get("size", -1))
            != int(payload["global_ids"].numel())
        ):
            raise TargetFreeV3Error("growing snapshot source/schema differs")
        source = TieredRoutedResidualPagedCudaIndex(
            int(payload["dimension"]),
            route_seeds=tuple(range(1, int(payload["n_routes"]) + 1)),
            capacity=max(1, int(payload["size"])),
            centers=payload["centers"],
            edges=payload["edges"],
            rotations=payload["rotations"],
            residual_bases=payload["residual_bases"],
            residual_scales=payload["residual_scales"],
            device=int(device),
        )
        index = cls(source, verify_rewrite_copy=bool(verify_rewrite_copy))
        index.append_physical(
            {
                "codes": payload["codes"],
                "residual_codes": payload["residual_codes"],
                "global_ids": payload["global_ids"],
                "scales": payload["scales"],
                "route_tags": payload["route_tags"],
            }
        )
        observed = index._prefix_manifest()
        for key, expected in payload["checksums"].items():
            if observed.get(key) != expected:
                raise TargetFreeV3Error(
                    f"growing snapshot checksum differs: {key}"
                )
        index.old_bytes_rewritten = int(payload["old_bytes_rewritten"])
        index.old_bytes_verified = int(payload["old_bytes_verified"])
        index.peak_allocation_overlap_vram_bytes = int(
            payload["peak_allocation_overlap_vram_bytes"]
        )
        return index

    load = load_snapshot


class GeometricContiguousRoutedPackedCudaIndex(
    GrowingContiguousRoutedPackedCudaIndex
):
    """Common 2x contiguous growth control with suffix writes between growths."""

    def append_physical(self, records: Mapping[str, Any]) -> dict[str, Any]:
        torch = _torch()
        required_fields = {
            "codes",
            "residual_codes",
            "global_ids",
            "scales",
            "route_tags",
        }
        if set(records) != required_fields:
            raise ValueError("physical record fields differ")
        codes = torch.as_tensor(
            records["codes"], dtype=torch.uint8, device=self.device
        )
        residual = torch.as_tensor(
            records["residual_codes"], dtype=torch.uint8, device=self.device
        )
        ids = torch.as_tensor(
            records["global_ids"], dtype=torch.int64, device=self.device
        )
        scales = torch.as_tensor(
            records["scales"], dtype=torch.float16, device=self.device
        )
        routes = torch.as_tensor(
            records["route_tags"], dtype=torch.uint8, device=self.device
        )
        count = int(ids.numel())
        if (
            codes.shape != (count, self.code_bytes)
            or residual.shape != (count, self.residual_bytes)
            or scales.shape != (count,)
            or routes.shape != (count,)
            or bool((routes >= self.n_routes).any().item())
            or int(torch.unique(ids).numel()) != count
        ):
            raise ValueError("geometric physical record arrays are misaligned")
        if self.size and bool(
            torch.isin(ids, self.global_ids[: self.size]).any().item()
        ):
            raise ValueError("global IDs overlap the geometric prefix")

        old_size = int(self.size)
        old_capacity = int(self.capacity)
        stop = old_size + count
        grew = stop > old_capacity
        new_capacity = (
            max(stop, max(1, 2 * old_capacity)) if grew else old_capacity
        )
        record_bytes = self.code_bytes + self.residual_bytes + 8 + 2 + 1
        audit_before_started = time.perf_counter()
        before = self._prefix_manifest() if self.verify_rewrite_copy else None
        audit_before_ms = 1000.0 * (
            time.perf_counter() - audit_before_started
        )
        pointers_before = {
            "codes": int(self.codes.data_ptr()),
            "residual_codes": int(self.residual_codes.data_ptr()),
            "global_ids": int(self.global_ids.data_ptr()),
            "scales": int(self.scales.data_ptr()),
            "route_tags": int(self.route_tags.data_ptr()),
        }
        allocated_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        operational_started = time.perf_counter()
        started.record()
        old_arrays: Optional[tuple[Any, ...]] = None
        if grew:
            old_arrays = (
                self.codes,
                self.residual_codes,
                self.global_ids,
                self.scales,
                self.route_tags,
            )
            new_codes = torch.empty(
                (new_capacity, self.code_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            new_residual = torch.empty(
                (new_capacity, self.residual_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
            new_ids = torch.empty(
                new_capacity, dtype=torch.int64, device=self.device
            )
            new_scales = torch.empty(
                new_capacity, dtype=torch.float16, device=self.device
            )
            new_routes = torch.empty(
                new_capacity, dtype=torch.uint8, device=self.device
            )
            if old_size:
                new_codes[:old_size].copy_(self.codes[:old_size])
                new_residual[:old_size].copy_(self.residual_codes[:old_size])
                new_ids[:old_size].copy_(self.global_ids[:old_size])
                new_scales[:old_size].copy_(self.scales[:old_size])
                new_routes[:old_size].copy_(self.route_tags[:old_size])
            self.codes = new_codes
            self.residual_codes = new_residual
            self.global_ids = new_ids
            self.scales = new_scales
            self.route_tags = new_routes
            self.capacity = int(new_capacity)
        self.codes[old_size:stop].copy_(codes)
        self.residual_codes[old_size:stop].copy_(residual)
        self.global_ids[old_size:stop].copy_(ids)
        self.scales[old_size:stop].copy_(scales)
        self.route_tags[old_size:stop].copy_(routes)
        stopped.record()
        stopped.synchronize()
        operational_cuda_ms = float(started.elapsed_time(stopped))
        self.size = stop
        operational_wall_ms = 1000.0 * (
            time.perf_counter() - operational_started
        )
        operation_peak = int(torch.cuda.max_memory_allocated(self.device))
        pointers_after = {
            "codes": int(self.codes.data_ptr()),
            "residual_codes": int(self.residual_codes.data_ptr()),
            "global_ids": int(self.global_ids.data_ptr()),
            "scales": int(self.scales.data_ptr()),
            "route_tags": int(self.route_tags.data_ptr()),
        }

        audit_after_started = time.perf_counter()
        if before is not None:
            after = self._prefix_manifest(size=old_size)
            for key in (
                "codes_sha256",
                "residual_codes_sha256",
                "ids_sha256",
                "scales_sha256",
                "route_tags_sha256",
            ):
                if before[key] != after[key]:
                    raise TargetFreeV3Error(
                        f"geometric append changed old values: {key}"
                    )
            if not grew:
                pointer_keys = {
                    "codes_ptr": "codes",
                    "residual_codes_ptr": "residual_codes",
                    "ids_ptr": "global_ids",
                    "scales_ptr": "scales",
                    "route_tags_ptr": "route_tags",
                }
                for manifest_key, pointer_key in pointer_keys.items():
                    if int(before[manifest_key]) != pointers_after[pointer_key]:
                        raise TargetFreeV3Error(
                            "geometric suffix append replaced an allocation"
                        )
            self.old_bytes_verified += int(old_size * record_bytes)
        audit_after_ms = 1000.0 * (
            time.perf_counter() - audit_after_started
        )

        if old_arrays is not None:
            del old_arrays
        torch.cuda.synchronize(self.device)
        allocated_after = int(torch.cuda.memory_allocated(self.device))
        overlap = max(
            0, operation_peak - max(allocated_before, allocated_after)
        )
        rewritten = int(old_size * record_bytes) if grew else 0
        self.old_bytes_rewritten += rewritten
        self.peak_allocation_overlap_vram_bytes = max(
            int(self.peak_allocation_overlap_vram_bytes), overlap
        )
        appended_bytes = int(count * record_bytes)
        return {
            "old_labels": old_size,
            "new_labels": count,
            "active_labels": stop,
            "logical_size": stop,
            "allocated_capacity": int(self.capacity),
            "capacity_before": old_capacity,
            "capacity_after": int(self.capacity),
            "slack_records_after": int(self.capacity - self.size),
            "grew_this_append": bool(grew),
            "growth_rule": "new_capacity=max(required,2*old_capacity)",
            "operational_append_wall_ms": operational_wall_ms,
            "operational_append_cuda_ms": operational_cuda_ms,
            "immutability_audit_before_wall_ms": audit_before_ms,
            "immutability_audit_after_wall_ms": audit_after_ms,
            "immutability_audit_total_wall_ms": (
                audit_before_ms + audit_after_ms
            ),
            "operational_timing_excludes_sha_audit": True,
            "old_bytes_rewritten_this_append": rewritten,
            "old_bytes_rewritten": int(self.old_bytes_rewritten),
            "old_bytes_verified": int(self.old_bytes_verified),
            "rewrite_amplification_this_append": float(
                rewritten / max(1, appended_bytes)
            ),
            "allocation_overlap_temporary_vram_bytes": overlap,
            "operation_allocated_vram_before_bytes": allocated_before,
            "operation_allocated_vram_after_bytes": allocated_after,
            "operation_peak_allocated_vram_bytes": operation_peak,
            "pointers_before": pointers_before,
            "pointers_after": pointers_after,
            "all_five_old_physical_fields_copied_on_growth": bool(grew),
            "suffix_only_write_without_growth": not bool(grew),
            "cpu_scientific_fallback": False,
        }

    def search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
        query_chunk_size: int = 64,
    ) -> frozen.RoutedSearchResult:
        result = InterleavedRoutedPackedCudaIndex.search(
            self,
            queries,
            topk=int(topk),
            excluded_global_ids=excluded_global_ids,
            query_chunk_size=int(query_chunk_size),
        )
        result.metadata = {
            **dict(result.metadata),
            "schema_version": GEOMETRIC_CONTIGUOUS_SCHEMA,
            "variant_id": "geometric_contiguous_direct_packed_rewrite_control",
            "growth_factor": 2,
        }
        return result

    def byte_ledger(self) -> dict[str, Any]:
        ledger = dict(InterleavedRoutedPackedCudaIndex.byte_ledger(self))
        ledger.update(
            {
                "schema_version": GEOMETRIC_CONTIGUOUS_SCHEMA,
                "variant_id": (
                    "geometric_contiguous_direct_packed_rewrite_control"
                ),
                "full_catalog_capacity_preallocated": False,
                "exact_active_size_contiguous_arrays": self.capacity == self.size,
                "growth_factor": 2,
                "slack_records": int(self.capacity - self.size),
                "old_bytes_rewritten": int(self.old_bytes_rewritten),
                "old_bytes_verified": int(self.old_bytes_verified),
                "peak_allocation_overlap_vram_bytes": int(
                    self.peak_allocation_overlap_vram_bytes
                ),
            }
        )
        return ledger

    def save_snapshot(self, path: str | pathlib.Path) -> pathlib.Path:
        torch = _torch()
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest = self._prefix_manifest()
        payload = {
            "schema_version": GEOMETRIC_CONTIGUOUS_SCHEMA,
            "source_sha256": sha256_file(SOURCE_PATH),
            "dimension": self.dimension,
            "n_routes": self.n_routes,
            "size": self.size,
            "capacity": self.capacity,
            "rotations": self.rotations.detach().cpu(),
            "centers": self.centers.detach().cpu(),
            "edges": self.edges.detach().cpu(),
            "residual_bases": self.residual_bases.detach().cpu(),
            "residual_scales": self.residual_scales.detach().cpu(),
            "codes": self.codes[: self.size].detach().cpu(),
            "residual_codes": self.residual_codes[: self.size].detach().cpu(),
            "global_ids": self.global_ids[: self.size].detach().cpu(),
            "scales": self.scales[: self.size].detach().cpu(),
            "route_tags": self.route_tags[: self.size].detach().cpu(),
            "old_bytes_rewritten": int(self.old_bytes_rewritten),
            "old_bytes_verified": int(self.old_bytes_verified),
            "peak_allocation_overlap_vram_bytes": int(
                self.peak_allocation_overlap_vram_bytes
            ),
            "checksums": {
                key: manifest[key]
                for key in (
                    "codes_sha256",
                    "residual_codes_sha256",
                    "ids_sha256",
                    "scales_sha256",
                    "route_tags_sha256",
                )
            },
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
        verify_rewrite_copy: bool = True,
    ) -> "GeometricContiguousRoutedPackedCudaIndex":
        torch = _torch()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        size = int(payload.get("size", -1))
        capacity = int(payload.get("capacity", -1))
        if (
            payload.get("schema_version") != GEOMETRIC_CONTIGUOUS_SCHEMA
            or payload.get("source_sha256") != sha256_file(SOURCE_PATH)
            or size < 0
            or capacity < size
            or size != int(payload["global_ids"].numel())
        ):
            raise TargetFreeV3Error("geometric snapshot source/schema differs")
        source = TieredRoutedResidualPagedCudaIndex(
            int(payload["dimension"]),
            route_seeds=tuple(range(1, int(payload["n_routes"]) + 1)),
            capacity=max(1, capacity),
            centers=payload["centers"],
            edges=payload["edges"],
            rotations=payload["rotations"],
            residual_bases=payload["residual_bases"],
            residual_scales=payload["residual_scales"],
            device=int(device),
        )
        index = cls(source, verify_rewrite_copy=bool(verify_rewrite_copy))
        index.codes = torch.empty(
            (capacity, index.code_bytes), dtype=torch.uint8, device=index.device
        )
        index.residual_codes = torch.empty(
            (capacity, index.residual_bytes),
            dtype=torch.uint8,
            device=index.device,
        )
        index.global_ids = torch.empty(
            capacity, dtype=torch.int64, device=index.device
        )
        index.scales = torch.empty(
            capacity, dtype=torch.float16, device=index.device
        )
        index.route_tags = torch.empty(
            capacity, dtype=torch.uint8, device=index.device
        )
        if size:
            index.codes[:size].copy_(payload["codes"].to(index.device))
            index.residual_codes[:size].copy_(
                payload["residual_codes"].to(index.device)
            )
            index.global_ids[:size].copy_(payload["global_ids"].to(index.device))
            index.scales[:size].copy_(payload["scales"].to(index.device))
            index.route_tags[:size].copy_(payload["route_tags"].to(index.device))
        index.size = size
        index.capacity = capacity
        observed = index._prefix_manifest()
        for key, expected in payload["checksums"].items():
            if observed.get(key) != expected:
                raise TargetFreeV3Error(
                    f"geometric snapshot checksum differs: {key}"
                )
        index.old_bytes_rewritten = int(payload["old_bytes_rewritten"])
        index.old_bytes_verified = int(payload["old_bytes_verified"])
        index.peak_allocation_overlap_vram_bytes = int(
            payload["peak_allocation_overlap_vram_bytes"]
        )
        return index

    load = load_snapshot


class _LazyInterleavedPage:
    def __init__(
        self,
        *,
        ordinal: int,
        capacity: int,
        code_bytes: int,
        residual_bytes: int,
        device: Any,
    ) -> None:
        torch = _torch()
        self.ordinal = int(ordinal)
        self.capacity = int(capacity)
        self.size = 0
        self.sealed = False
        self.codes = torch.empty(
            (self.capacity, int(code_bytes)),
            dtype=torch.uint8,
            device=device,
        )
        self.residual_codes = torch.empty(
            (self.capacity, int(residual_bytes)),
            dtype=torch.uint8,
            device=device,
        )
        self.global_ids = torch.empty(
            self.capacity, dtype=torch.int64, device=device
        )
        self.scales = torch.empty(
            self.capacity, dtype=torch.float16, device=device
        )
        self.route_tags = torch.empty(
            self.capacity, dtype=torch.uint8, device=device
        )

    @property
    def remaining(self) -> int:
        return int(self.capacity - self.size)


class LazyInterleavedPagedCudaIndex:
    """Lazy arrival-order pages with explicit route tags and branch/gather search."""

    VARIANT_ID = "lazy_interleaved_paged_direct_packed"

    def __init__(
        self,
        source: TieredRoutedResidualPagedCudaIndex,
        *,
        page_schedule: str = "tiered",
        verify_immutability_on_append: bool = True,
    ) -> None:
        if str(page_schedule) not in {"tiered", "fixed65536"}:
            raise ValueError("page_schedule must be tiered or fixed65536")
        self.preflight = require_cuda(source.device.index or 0)
        self.device = source.device
        self.dimension = int(source.dimension)
        self.n_routes = int(source.n_routes)
        self.code_bytes = int(source.code_bytes)
        self.residual_bytes = int(source.residual_bytes)
        self.rotations = source.rotations.clone()
        self.centers = source.centers.clone()
        self.edges = source.edges.clone()
        self.residual_bases = source.residual_bases.clone()
        self.residual_scales = source.residual_scales.clone()
        self.page_schedule = str(page_schedule)
        self.verify_immutability_on_append = bool(verify_immutability_on_append)
        self.pages: list[_LazyInterleavedPage] = []
        self.size = 0
        self._global_ids: set[int] = set()
        self._write_range_ledger: list[dict[str, Any]] = []
        self.old_bytes_rewritten = 0
        self.old_bytes_verified = 0
        self.peak_temporary_vram_bytes = 0

    def _residual_basis(self, route: int) -> Any:
        return self.residual_bases[
            0 if int(self.residual_bases.shape[0]) == 1 else int(route)
        ]

    def _residual_scale(self, route: int) -> Any:
        return self.residual_scales[
            0 if int(self.residual_scales.shape[0]) == 1 else int(route)
        ]

    def _page_capacity(self, ordinal: int) -> int:
        return (
            page_capacity_for_ordinal(int(ordinal))
            if self.page_schedule == "tiered"
            else STEADY_PAGE_CAPACITY
        )

    def _new_page(self) -> _LazyInterleavedPage:
        page = _LazyInterleavedPage(
            ordinal=len(self.pages),
            capacity=self._page_capacity(len(self.pages)),
            code_bytes=self.code_bytes,
            residual_bytes=self.residual_bytes,
            device=self.device,
        )
        self.pages.append(page)
        return page

    @staticmethod
    def _sha(value: Any, size: int) -> str:
        return (
            hashlib.sha256(b"").hexdigest()
            if int(size) == 0
            else frozen._tensor_sha256(value[: int(size)])
        )

    def _prefix_manifest(self) -> list[dict[str, Any]]:
        output: list[dict[str, Any]] = []
        for page in self.pages:
            row: dict[str, Any] = {
                "ordinal": int(page.ordinal),
                "capacity": int(page.capacity),
                "size": int(page.size),
                "sealed": bool(page.sealed),
                "write_ledger_length": len(self._write_range_ledger),
            }
            for name in (
                "codes",
                "residual_codes",
                "global_ids",
                "scales",
                "route_tags",
            ):
                value = getattr(page, name)
                row[f"{name}_ptr"] = int(value.data_ptr())
                row[f"{name}_shape"] = list(value.shape)
                row[f"{name}_stride"] = list(value.stride())
                row[f"{name}_sha256"] = self._sha(value, page.size)
            row["used_bytes"] = int(
                page.size
                * (self.code_bytes + self.residual_bytes + 8 + 2 + 1)
            )
            output.append(row)
        return output

    def _verify_old_prefixes(self, before: Sequence[Mapping[str, Any]]) -> None:
        after = {int(page.ordinal): page for page in self.pages}
        ledger_start = int(before[0]["write_ledger_length"]) if before else 0
        expected_sizes = {
            int(row["ordinal"]): int(row["size"]) for row in before
        }
        for write in self._write_range_ledger[ledger_start:]:
            ordinal = int(write["ordinal"])
            expected = expected_sizes.get(ordinal, 0)
            if (
                int(write["prior_used_count"]) != expected
                or int(write["range_start"]) != expected
                or write.get("destination_is_exact_unused_suffix") is not True
            ):
                raise TargetFreeV3Error(
                    "lazy interleaved write did not target the unused suffix"
                )
            expected_sizes[ordinal] = int(write["range_stop"])
        if expected_sizes != {
            int(page.ordinal): int(page.size) for page in self.pages
        }:
            raise TargetFreeV3Error("lazy interleaved write ledger differs")
        verified = 0
        for row in before:
            page = after.get(int(row["ordinal"]))
            if (
                page is None
                or int(page.capacity) != int(row["capacity"])
                or int(page.size) < int(row["size"])
            ):
                raise TargetFreeV3Error("lazy interleaved page identity changed")
            for name in (
                "codes",
                "residual_codes",
                "global_ids",
                "scales",
                "route_tags",
            ):
                value = getattr(page, name)
                if (
                    int(value.data_ptr()) != int(row[f"{name}_ptr"])
                    or list(value.shape) != list(row[f"{name}_shape"])
                    or list(value.stride()) != list(row[f"{name}_stride"])
                    or self._sha(value, int(row["size"]))
                    != row[f"{name}_sha256"]
                ):
                    raise TargetFreeV3Error(
                        f"lazy interleaved old allocation changed: {name}"
                    )
            verified += int(row["used_bytes"])
        self.old_bytes_verified += verified

    def append_physical(self, records: Mapping[str, Any]) -> dict[str, Any]:
        torch = _torch()
        required = {
            "codes",
            "residual_codes",
            "global_ids",
            "scales",
            "route_tags",
        }
        if set(records) != required:
            raise ValueError("physical record fields differ")
        values = {
            "codes": torch.as_tensor(
                records["codes"], dtype=torch.uint8, device=self.device
            ),
            "residual_codes": torch.as_tensor(
                records["residual_codes"], dtype=torch.uint8, device=self.device
            ),
            "global_ids": torch.as_tensor(
                records["global_ids"], dtype=torch.int64, device=self.device
            ),
            "scales": torch.as_tensor(
                records["scales"], dtype=torch.float16, device=self.device
            ),
            "route_tags": torch.as_tensor(
                records["route_tags"], dtype=torch.uint8, device=self.device
            ),
        }
        count = int(values["global_ids"].numel())
        if (
            values["codes"].shape != (count, self.code_bytes)
            or values["residual_codes"].shape != (count, self.residual_bytes)
            or values["scales"].shape != (count,)
            or values["route_tags"].shape != (count,)
            or bool((values["route_tags"] >= self.n_routes).any().item())
            or int(torch.unique(values["global_ids"]).numel()) != count
        ):
            raise ValueError("lazy interleaved physical arrays are misaligned")
        ids_cpu = values["global_ids"].cpu().tolist()
        if self._global_ids.intersection(int(value) for value in ids_cpu):
            raise ValueError("global IDs overlap the lazy interleaved prefix")
        audit_before_started = time.perf_counter()
        before = (
            self._prefix_manifest()
            if self.verify_immutability_on_append
            else []
        )
        audit_before_ms = 1000.0 * (
            time.perf_counter() - audit_before_started
        )
        allocated_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        operational_started = time.perf_counter()
        started.record()
        offset = 0
        write_visits = 0
        touched_ordinals: set[int] = set()
        while offset < count:
            page = self.pages[-1] if self.pages else self._new_page()
            if page.remaining == 0:
                page.sealed = True
                page = self._new_page()
            take = min(page.remaining, count - offset)
            start = int(page.size)
            stop = start + take
            self._write_range_ledger.append(
                {
                    "sequence": len(self._write_range_ledger),
                    "ordinal": int(page.ordinal),
                    "prior_used_count": start,
                    "range_start": start,
                    "range_stop": stop,
                    "destination_is_exact_unused_suffix": True,
                }
            )
            for name, value in values.items():
                getattr(page, name)[start:stop].copy_(
                    value[offset : offset + take]
                )
            page.size = stop
            if page.size == page.capacity:
                page.sealed = True
            offset += take
            write_visits += 1
            touched_ordinals.add(int(page.ordinal))
        stopped.record()
        stopped.synchronize()
        operational_cuda_ms = float(started.elapsed_time(stopped))
        operational_wall_ms = 1000.0 * (
            time.perf_counter() - operational_started
        )
        self.size += count
        self._global_ids.update(int(value) for value in ids_cpu)
        allocated_after = int(torch.cuda.memory_allocated(self.device))
        operation_peak = int(torch.cuda.max_memory_allocated(self.device))
        temporary = max(
            0, operation_peak - max(allocated_before, allocated_after)
        )
        self.peak_temporary_vram_bytes = max(
            int(self.peak_temporary_vram_bytes), temporary
        )
        audit_after_started = time.perf_counter()
        if self.verify_immutability_on_append:
            self._verify_old_prefixes(before)
        audit_after_ms = 1000.0 * (
            time.perf_counter() - audit_after_started
        )
        return {
            "new_labels": count,
            "active_labels": int(self.size),
            "logical_size": int(self.size),
            "allocated_capacity": int(sum(page.capacity for page in self.pages)),
            "slack_records": int(
                sum(page.capacity - page.size for page in self.pages)
            ),
            "operational_append_wall_ms": operational_wall_ms,
            "operational_append_cuda_ms": operational_cuda_ms,
            "immutability_audit_before_wall_ms": audit_before_ms,
            "immutability_audit_after_wall_ms": audit_after_ms,
            "operational_timing_excludes_sha_audit": True,
            "old_bytes_rewritten": 0,
            "old_bytes_verified": int(self.old_bytes_verified),
            "unique_pages_touched": len(touched_ordinals),
            "page_write_visits": write_visits,
            "peak_temporary_vram_bytes": temporary,
            "cpu_scientific_fallback": False,
        }

    def search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
        query_chunk_size: int = 64,
    ) -> frozen.RoutedSearchResult:
        torch = _torch()
        input_staging = _input_staging_metadata(
            queries, excluded_global_ids, self.device
        )
        if int(self.size) < int(topk):
            raise ValueError("lazy interleaved catalog is smaller than top-k")
        wall = time.perf_counter()
        query = frozen._normalize_rows(
            frozen._as_cuda_matrix(
                queries, self.dimension, self.device, "queries"
            )
        )
        excluded_array = _validate_exclusions(
            excluded_global_ids, int(query.shape[0])
        )
        excluded = torch.as_tensor(
            excluded_array, dtype=torch.int64, device=self.device
        ).contiguous()
        allocated_before = int(torch.cuda.memory_allocated(self.device))
        torch.cuda.reset_peak_memory_stats(self.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        started.record()
        outputs_ids = np.empty(
            (int(query.shape[0]), int(topk)), dtype=np.int64
        )
        outputs_scores = np.empty(
            (int(query.shape[0]), int(topk)), dtype=np.float32
        )
        id_bits = max(1, max(self._global_ids).bit_length())
        page_route_visits = 0
        maximum_gather_bytes = 0
        for query_start in range(0, int(query.shape[0]), int(query_chunk_size)):
            query_stop = min(
                query_start + int(query_chunk_size), int(query.shape[0])
            )
            query_chunk = query[query_start:query_stop]
            excluded_chunk = excluded[query_start:query_stop]
            best_keys = None
            for route in range(self.n_routes):
                rotated = query_chunk @ self.rotations[route]
                lut = (
                    rotated[:, :, None] * self.centers[None, None, :]
                ).contiguous()
                residual_query = (
                    (query_chunk @ self._residual_basis(route))
                    * self._residual_scale(route)[None, :]
                ).contiguous()
                for page in self.pages:
                    positions = torch.where(
                        page.route_tags[: page.size] == route
                    )[0]
                    page_route_visits += 1
                    if positions.numel() == 0:
                        continue
                    codes = page.codes[positions].contiguous()
                    residual_codes = page.residual_codes[positions].contiguous()
                    ids = page.global_ids[positions].contiguous()
                    scales = page.scales[positions].contiguous()
                    maximum_gather_bytes = max(
                        maximum_gather_bytes,
                        int(
                            codes.nelement() * codes.element_size()
                            + residual_codes.nelement()
                            * residual_codes.element_size()
                            + ids.nelement() * ids.element_size()
                            + scales.nelement() * scales.element_size()
                            + positions.nelement() * positions.element_size()
                        ),
                    )
                    if (
                        int(excluded_chunk.shape[1])
                        <= frozen.FUSED_FILTER_IDS_PER_QUERY
                    ):
                        kernel_excluded = excluded_chunk
                        page_filter = None
                    else:
                        kernel_excluded = torch.full(
                            (int(query_chunk.shape[0]), 1),
                            -1,
                            dtype=torch.int64,
                            device=self.device,
                        )
                        page_filter = torch.zeros(
                            (int(query_chunk.shape[0]), int(ids.numel())),
                            dtype=torch.uint8,
                            device=self.device,
                        )
                        for column in range(int(excluded_chunk.shape[1])):
                            forbidden = excluded_chunk[:, column]
                            page_filter |= (
                                (forbidden[:, None] >= 0)
                                & (ids[None, :] == forbidden[:, None])
                            ).to(torch.uint8)
                    keys = _launch_memory_bounded_packed_keys(
                        dimension=self.dimension,
                        lut=lut,
                        residual_query=residual_query,
                        codes=codes,
                        residual_codes=residual_codes,
                        global_ids=ids,
                        scales=scales,
                        excluded=kernel_excluded,
                        page_filter=page_filter,
                        id_bits=id_bits,
                        topk=int(topk),
                    )
                    retain = min(int(topk), int(keys.shape[1]))
                    local = torch.topk(
                        keys, k=retain, dim=1, largest=True, sorted=True
                    ).values
                    merged = (
                        local
                        if best_keys is None
                        else torch.cat((best_keys, local), dim=1)
                    )
                    best_keys = torch.topk(
                        merged,
                        k=min(int(topk), int(merged.shape[1])),
                        dim=1,
                        largest=True,
                        sorted=True,
                    ).values
            if best_keys is None or bool((best_keys < 0).any().item()):
                raise ValueError("filters leave fewer than top-k records")
            scores, ids = frozen._decode_float32_ranking_keys(
                best_keys, id_bits
            )
            outputs_scores[query_start:query_stop] = scores.cpu().numpy()
            outputs_ids[query_start:query_stop] = ids.cpu().numpy()
        stopped.record()
        stopped.synchronize()
        cuda_ms = float(started.elapsed_time(stopped))
        operation_peak = int(torch.cuda.max_memory_allocated(self.device))
        allocated_after = int(torch.cuda.memory_allocated(self.device))
        temporary = max(0, operation_peak - allocated_before)
        self.peak_temporary_vram_bytes = max(
            int(self.peak_temporary_vram_bytes), temporary
        )
        return frozen.RoutedSearchResult(
            indices=outputs_ids,
            scores=outputs_scores,
            query_time_ms=1000.0 * (time.perf_counter() - wall),
            metadata={
                "schema_version": BACKEND_SCHEMA,
                "variant_id": self.VARIANT_ID,
                "query_cuda_seconds": cuda_ms / 1000.0,
                "query_wall_seconds": time.perf_counter() - wall,
                "page_route_visits": int(page_route_visits),
                "maximum_gather_temporary_bytes": maximum_gather_bytes,
                "peak_temporary_vram_bytes": temporary,
                "operation_allocated_vram_before_bytes": int(allocated_before),
                "operation_allocated_vram_after_bytes": int(allocated_after),
                "operation_peak_allocated_vram_bytes": int(operation_peak),
                "explicit_route_tags_consumed": True,
                "same_direct_packed_kernel_as_primary": True,
                "indices_are_global_ids": True,
                "ranking_contract": RANKING_CONTRACT,
                "route_rotation_lut_scope": (
                    "once per route per query tile, reused across arrival pages"
                ),
                "cpu_fallback": False,
                **input_staging,
            },
        )

    def byte_ledger(self) -> dict[str, Any]:
        record_bytes = self.code_bytes + self.residual_bytes + 8 + 2 + 1
        allocated_records = sum(page.capacity for page in self.pages)
        model = _model_parameter_bytes(self)
        used = int(self.size * record_bytes)
        allocated = int(allocated_records * record_bytes)
        bitpacked_route_lower_bound = int(math.ceil(self.size * 2 / 8.0))
        page_metadata = int(len(self.pages) * 4 * 8)
        header = _header_bytes(
            {
                "schema_version": BACKEND_SCHEMA,
                "variant_id": self.VARIANT_ID,
                "dimension": self.dimension,
                "routes": self.n_routes,
                "page_schedule": self.page_schedule,
            }
        )
        return {
            "variant_id": self.VARIANT_ID,
            "page_schedule": self.page_schedule,
            "logical_size": int(self.size),
            "allocated_capacity": int(allocated_records),
            "slack_records": int(allocated_records - self.size),
            "page_count": len(self.pages),
            "base_codes": int(self.size * self.code_bytes),
            "residual_codes": int(self.size * self.residual_bytes),
            "fp16_scales": int(self.size * 2),
            "global_ids": int(self.size * 8),
            "route_tags_uint8": int(self.size),
            "route_tag_allocated_bytes": int(allocated_records),
            "route_bits_fairness_charge": 0,
            "bitpacked_route_lower_bound_bytes": bitpacked_route_lower_bound,
            "physical_route_tag_bytes_per_label": 1,
            "bitpacked_route_lower_bound_not_added_to_totals": True,
            "model_parameters": model,
            "page_metadata": page_metadata,
            "headers": header,
            "fragmentation": int(allocated - used),
            "physical_index_used_vram_bytes": int(used + model),
            "physical_index_resident_vram_bytes": int(allocated + model),
            "complete_serialized_used_bytes": int(
                used + model + page_metadata + header
            ),
            "complete_serialized_allocated_bytes": int(
                allocated + model + page_metadata + header
            ),
            "old_bytes_rewritten": 0,
            "old_bytes_verified": int(self.old_bytes_verified),
            "peak_temporary_vram_bytes": int(
                self.peak_temporary_vram_bytes
            ),
        }

    def save_snapshot(self, path: str | pathlib.Path) -> pathlib.Path:
        torch = _torch()
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        records = {
            name: torch.cat(
                [getattr(page, name)[: page.size] for page in self.pages]
            ).cpu()
            for name in (
                "codes",
                "residual_codes",
                "global_ids",
                "scales",
                "route_tags",
            )
        }
        manifest = self._prefix_manifest()
        page_audit = [
            {
                key: value
                for key, value in row.items()
                if not key.endswith("_ptr") and key != "write_ledger_length"
            }
            for row in manifest
        ]
        payload = {
            "schema_version": BACKEND_SCHEMA,
            "variant_id": self.VARIANT_ID,
            "source_sha256": sha256_file(SOURCE_PATH),
            "dimension": self.dimension,
            "n_routes": self.n_routes,
            "page_schedule": self.page_schedule,
            "rotations": self.rotations.cpu(),
            "centers": self.centers.cpu(),
            "edges": self.edges.cpu(),
            "residual_bases": self.residual_bases.cpu(),
            "residual_scales": self.residual_scales.cpu(),
            "records": records,
            "page_audit": page_audit,
            "write_range_ledger": list(self._write_range_ledger),
            "old_bytes_rewritten": int(self.old_bytes_rewritten),
            "old_bytes_verified": int(self.old_bytes_verified),
            "peak_temporary_vram_bytes": int(
                self.peak_temporary_vram_bytes
            ),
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
        verify_immutability_on_append: bool = True,
    ) -> "LazyInterleavedPagedCudaIndex":
        torch = _torch()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("schema_version") != BACKEND_SCHEMA
            or payload.get("variant_id") != cls.VARIANT_ID
            or payload.get("source_sha256") != sha256_file(SOURCE_PATH)
        ):
            raise TargetFreeV3Error("lazy interleaved snapshot differs")
        count = int(payload["records"]["global_ids"].numel())
        source = TieredRoutedResidualPagedCudaIndex(
            int(payload["dimension"]),
            route_seeds=tuple(range(1, int(payload["n_routes"]) + 1)),
            capacity=max(1, count),
            centers=payload["centers"],
            edges=payload["edges"],
            rotations=payload["rotations"],
            residual_bases=payload["residual_bases"],
            residual_scales=payload["residual_scales"],
            device=int(device),
        )
        index = cls(
            source,
            page_schedule=str(payload["page_schedule"]),
            verify_immutability_on_append=bool(verify_immutability_on_append),
        )
        index.append_physical(payload["records"])
        observed_audit = [
            {
                key: value
                for key, value in row.items()
                if not key.endswith("_ptr") and key != "write_ledger_length"
            }
            for row in index._prefix_manifest()
        ]
        if observed_audit != payload.get("page_audit"):
            raise TargetFreeV3Error(
                "lazy interleaved snapshot page geometry/checksum differs"
            )
        index._write_range_ledger = list(payload.get("write_range_ledger", []))
        index._verify_old_prefixes([])
        index.old_bytes_rewritten = int(payload.get("old_bytes_rewritten", 0))
        index.old_bytes_verified = int(payload.get("old_bytes_verified", 0))
        index.peak_temporary_vram_bytes = int(
            payload.get("peak_temporary_vram_bytes", 0)
        )
        return index

    load = load_snapshot


class PerPageRouteStateRecomputeScorer:
    """Read-only control that intentionally rebuilds route state per page.

    This control traverses the same immutable pages, invokes the same fused
    direct-packed Triton block-top-k kernel, and performs the same global CUDA
    ranking-key merge as the primary scorer.  Its only intentional difference
    is moving query rotation, four-entry LUT construction, and residual query
    projection inside the page loop.  It is an addendum-only negative control,
    never an allocator-gate candidate or a main experimental configuration.
    """

    CONTROL_ID = "per_page_route_state_recompute_direct_packed_control"

    def __init__(self, index: TieredRoutedResidualPagedCudaIndex) -> None:
        if not isinstance(index, TieredRoutedResidualPagedCudaIndex):
            raise TypeError("route-state recompute control requires a v3 route-page index")
        self.index = index

    def search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
    ) -> frozen.RoutedSearchResult:
        torch = _torch()
        index = self.index
        input_staging = _input_staging_metadata(
            queries, excluded_global_ids, index.device
        )
        if not bool(input_staging["production_qps_eligible"]):
            raise TargetFreeV3Error(
                "route-state recompute timing requires pre-staged contiguous "
                "CUDA query and exclusion tensors"
            )
        if index.num_labels == 0:
            raise RuntimeError("cannot search an empty index")
        if int(topk) <= 0 or int(topk) > int(index.num_labels):
            raise ValueError("topk must be in 1..num_labels")
        if int(topk) > frozen.MAX_MEMORY_BOUNDED_TOPK:
            raise ValueError(
                "route-state recompute control supports only memory-bounded top-k"
            )

        wall_started = time.perf_counter()
        query_cuda = frozen._normalize_rows(
            frozen._as_cuda_matrix(
                queries, index.dimension, index.device, "queries"
            )
        )
        query_count = int(query_cuda.shape[0])
        if excluded_global_ids is None:
            index._v3_cuda_filter_tensor = None
            excluded_array = torch.full(
                (query_count, 1), -1, dtype=torch.int64, device=index.device
            )
        else:
            excluded_array = index._excluded_array(
                excluded_global_ids, query_count
            )
        fused_filter = (
            int(excluded_array.shape[1]) <= frozen.FUSED_FILTER_IDS_PER_QUERY
        )
        if fused_filter:
            excluded_all = torch.as_tensor(
                excluded_array, dtype=torch.int64, device=index.device
            ).contiguous()
            filter_plan: Any = {}
            filter_application = "triton_fused_global_id_compare"
        else:
            excluded_all = torch.full(
                (query_count, 1), -1, dtype=torch.int64, device=index.device
            )
            filter_plan = index._filter_plan(excluded_array)
            filter_application = (
                "cuda_page_mask_scatter_then_triton_pre_topk_filter"
            )

        id_bits = max(1, max(index._global_ids).bit_length())
        output_scores = np.empty((query_count, int(topk)), dtype=np.float32)
        output_ids = np.empty((query_count, int(topk)), dtype=np.int64)
        active_routes = sum(
            1 for route_pages in index.pages if any(page.size for page in route_pages)
        )
        active_pages = sum(
            1
            for route_pages in index.pages
            for page in route_pages
            if page.size
        )
        query_chunks = int(
            math.ceil(query_count / float(index.query_chunk_size))
        )

        allocated_before = int(torch.cuda.memory_allocated(index.device))
        torch.cuda.reset_peak_memory_stats(index.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        started.record()
        recompute_events: list[tuple[Any, Any]] = []
        recompute_count = 0
        page_visits = 0
        candidate_key_peak_bytes = 0
        page_filter_mask_peak_bytes = 0
        for query_start in range(0, query_count, index.query_chunk_size):
            query_stop = min(query_start + index.query_chunk_size, query_count)
            query_chunk = query_cuda[query_start:query_stop]
            excluded = excluded_all[query_start:query_stop]
            best_keys: Optional[Any] = None
            for route, route_pages in enumerate(index.pages):
                for page in route_pages:
                    if page.size == 0:
                        continue
                    state_started = torch.cuda.Event(enable_timing=True)
                    state_stopped = torch.cuda.Event(enable_timing=True)
                    state_started.record()
                    rotated = query_chunk @ index.rotations[route]
                    lut = (
                        rotated[:, :, None]
                        * index.centers[None, None, :]
                    ).contiguous()
                    residual_query = (
                        (query_chunk @ index._residual_basis(route))
                        * index._residual_scale(route)[None, :]
                    ).contiguous()
                    state_stopped.record()
                    recompute_events.append((state_started, state_stopped))
                    recompute_count += 1

                    page_filter = (
                        None
                        if fused_filter
                        else index._page_filter_mask(
                            filter_plan,
                            page,
                            query_start,
                            query_stop,
                        )
                    )
                    if page_filter is not None:
                        page_filter_mask_peak_bytes = max(
                            page_filter_mask_peak_bytes,
                            int(
                                page_filter.nelement()
                                * page_filter.element_size()
                            ),
                        )
                    page_keys = index._block_topk_page_keys(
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
                    page_visits += 1
                    del rotated, lut, residual_query, page_filter, page_keys
                    del page_best, merged_keys
            if best_keys is None or int(best_keys.shape[1]) < int(topk):
                raise RuntimeError("index contained too few searchable labels")
            if bool((best_keys < 0).any().item()):
                raise ValueError(
                    "a query excludes too many labels for the requested topk"
                )
            best_scores, best_ids = frozen._decode_float32_ranking_keys(
                best_keys, id_bits
            )
            output_scores[query_start:query_stop] = best_scores.cpu().numpy()
            output_ids[query_start:query_stop] = best_ids.cpu().numpy()
            del query_chunk, excluded, best_keys, best_scores, best_ids

        stopped.record()
        stopped.synchronize()
        cuda_seconds = float(started.elapsed_time(stopped)) / 1000.0
        recompute_cuda_seconds = float(
            sum(start.elapsed_time(stop) for start, stop in recompute_events)
        ) / 1000.0
        del recompute_events
        torch.cuda.synchronize(index.device)
        allocated_after = int(torch.cuda.memory_allocated(index.device))
        operation_peak = int(torch.cuda.max_memory_allocated(index.device))
        temporary = max(
            0, operation_peak - max(allocated_before, allocated_after)
        )
        wall_seconds = time.perf_counter() - wall_started
        route_chunk_reuse_count = int(active_routes * query_chunks)
        expected_recomputes = int(active_pages * query_chunks)
        if recompute_count != expected_recomputes or page_visits != expected_recomputes:
            raise TargetFreeV3Error("route-state recompute traversal count differs")
        metadata = {
            "schema_version": BACKEND_SCHEMA,
            "source_path": str(SOURCE_PATH.relative_to(REPO_ROOT)),
            "source_sha256": sha256_file(SOURCE_PATH),
            "control_id": self.CONTROL_ID,
            "implementation": (
                "per_page_rotation_lut_residual_projection_then_frozen_"
                "triton_direct_packed_block_topk"
            ),
            "addendum_priority": 2,
            "allocator_gate_candidate": False,
            "main_configuration": False,
            "read_only_same_physical_pages": True,
            "same_direct_packed_kernel_as_primary": True,
            "same_global_cuda_ranking_key_merge_as_primary": True,
            "query_cuda_seconds": cuda_seconds,
            "query_wall_seconds": wall_seconds,
            "route_state_recompute_cuda_seconds": recompute_cuda_seconds,
            "route_state_recompute_timed_with_per_page_cuda_events": True,
            "query_chunk_count": query_chunks,
            "active_route_count": active_routes,
            "active_page_count": active_pages,
            "route_state_recompute_count": recompute_count,
            "primary_route_state_construction_count": route_chunk_reuse_count,
            "avoidable_route_state_recompute_count": int(
                recompute_count - route_chunk_reuse_count
            ),
            "page_visits": page_visits,
            "query_rotation_scope": "once per physical page per query chunk",
            "four_entry_lut_scope": "once per physical page per query chunk",
            "residual_projection_scope": "once per physical page per query chunk",
            "filter_application": filter_application,
            "candidate_key_peak_bytes": candidate_key_peak_bytes,
            "page_filter_mask_peak_bytes": page_filter_mask_peak_bytes,
            "operation_allocated_vram_before_bytes": allocated_before,
            "operation_allocated_vram_after_bytes": allocated_after,
            "operation_peak_allocated_vram_bytes": operation_peak,
            "peak_temporary_vram_bytes": temporary,
            "operation_workspace_released_before_allocated_after": True,
            "peak_temporary_is_lower_bound": False,
            "packed_score_fused_in_triton": True,
            "block_topk_fused_with_packed_score": True,
            "decoded_catalog_materialized": False,
            "indices_are_global_ids": True,
            "ranking_contract": RANKING_CONTRACT,
            "input_h2d_inside_timing_bytes": 0,
            "result_d2h_inside_timing": True,
            "cpu_scientific_fallback": False,
            **input_staging,
        }
        return frozen.RoutedSearchResult(
            indices=output_ids,
            scores=output_scores,
            query_time_ms=1000.0 * wall_seconds,
            metadata=metadata,
        )


def per_page_route_state_recompute_control_record() -> dict[str, Any]:
    """Return an outcome-free, source-pinned addendum control declaration."""

    record = {
        "schema_version": BACKEND_SCHEMA,
        "control_id": PerPageRouteStateRecomputeScorer.CONTROL_ID,
        "source_path": str(SOURCE_PATH.relative_to(REPO_ROOT)),
        "source_sha256": sha256_file(SOURCE_PATH),
        "addendum_priority": 2,
        "allocator_gate_candidate": False,
        "main_configuration": False,
        "same_physical_pages_as_primary": True,
        "same_direct_packed_kernel_as_primary": True,
        "same_global_cuda_ranking_key_merge_as_primary": True,
        "only_intentional_difference": (
            "rotation, four-entry LUT, and residual query projection are "
            "recomputed for every physical page"
        ),
        "production_inputs": (
            "pre_staged_contiguous_cuda_float32_queries_and_optional_"
            "contiguous_cuda_int64_exclusions"
        ),
        "cpu_scientific_fallback": False,
        "reserved_outcomes_opened": False,
    }
    record["record_fingerprint"] = record_fingerprint(record)
    return record


class RoutePagedDecodeGemmScorer:
    """Audit baseline that decodes each route page then uses FP32 GEMM."""

    def __init__(self, index: TieredRoutedResidualPagedCudaIndex) -> None:
        self.index = index

    def search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
    ) -> frozen.RoutedSearchResult:
        torch = _torch()
        index = self.index
        input_staging = _input_staging_metadata(
            queries, excluded_global_ids, index.device
        )
        wall = time.perf_counter()
        query = frozen._normalize_rows(
            frozen._as_cuda_matrix(queries, index.dimension, index.device, "queries")
        )
        excluded_array = _validate_exclusions(
            excluded_global_ids, int(query.shape[0])
        )
        excluded = torch.as_tensor(
            excluded_array, dtype=torch.int64, device=index.device
        )
        allocated_before = int(torch.cuda.memory_allocated(index.device))
        torch.cuda.reset_peak_memory_stats(index.device)
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        started.record()
        id_bits = max(1, max(index._global_ids).bit_length())
        best_scores = best_ids = None
        maximum_decoded_bytes = 0
        for route, pages in enumerate(index.pages):
            rotated_query = query @ index.rotations[route]
            residual_query = (
                (query @ index._residual_basis(route))
                * index._residual_scale(route)[None, :]
            )
            for page in pages:
                if page.size == 0:
                    continue
                codes = frozen.unpack_2bit_cuda(
                    page.codes[: page.size], index.dimension
                ).to(torch.int64)
                decoded_base = index.centers[codes]
                residual_codes = frozen.unpack_signed_int4_cuda(
                    page.residual_codes[: page.size], index.residual_rank
                ).float()
                scores = rotated_query @ decoded_base.T
                scores *= page.scales[: page.size].float()[None, :]
                scores += residual_query @ residual_codes.T
                ids = page.global_ids[: page.size]
                for row in range(int(query.shape[0])):
                    valid = excluded[row][excluded[row] >= 0]
                    if valid.numel():
                        scores[row].masked_fill_(
                            torch.isin(ids, valid), -float("inf")
                        )
                candidate_scores, candidate_ids = frozen._select_topk(
                    scores, ids, int(topk), id_bits
                )
                best_scores, best_ids = frozen._merge_topk(
                    best_scores,
                    best_ids,
                    candidate_scores,
                    candidate_ids,
                    int(topk),
                    id_bits,
                )
                maximum_decoded_bytes = max(
                    maximum_decoded_bytes,
                    int(
                        decoded_base.nelement() * decoded_base.element_size()
                        + residual_codes.nelement()
                        * residual_codes.element_size()
                    ),
                )
        if best_scores is None or best_ids is None:
            raise TargetFreeV3Error("decode+GEMM scorer found no pages")
        output_scores = best_scores.cpu().numpy()
        output_ids = best_ids.cpu().numpy()
        stopped.record()
        stopped.synchronize()
        cuda_ms = float(started.elapsed_time(stopped))
        operation_peak = int(torch.cuda.max_memory_allocated(index.device))
        allocated_after = int(torch.cuda.memory_allocated(index.device))
        peak = max(0, operation_peak - allocated_before)
        return frozen.RoutedSearchResult(
            indices=output_ids,
            scores=output_scores,
            query_time_ms=1000.0 * (time.perf_counter() - wall),
            metadata={
                "schema_version": BACKEND_SCHEMA,
                "implementation": "route_paged_decode_then_fp32_gemm",
                "query_cuda_seconds": cuda_ms / 1000.0,
                "query_wall_seconds": time.perf_counter() - wall,
                "maximum_decoded_page_bytes": maximum_decoded_bytes,
                "peak_temporary_vram_bytes": peak,
                "operation_allocated_vram_before_bytes": int(allocated_before),
                "operation_allocated_vram_after_bytes": int(allocated_after),
                "operation_peak_allocated_vram_bytes": int(operation_peak),
                "decoded_catalog_materialized": True,
                "decode_scope": "base and residual decoded once per physical page",
                "score_equivalence": (
                    "algebraic FP32 equivalence; reduction order may change bits"
                ),
                "query_space_gemms": "rotated_query@base.T plus residual_query@int4.T",
                "ranking_contract": RANKING_CONTRACT,
                "cpu_fallback": False,
                **input_staging,
            },
        )


class RoutePagedMaterializedPackedScorer:
    """Direct packed baseline that materializes page score matrices before top-k."""

    def __init__(self, index: TieredRoutedResidualPagedCudaIndex) -> None:
        self.index = index

    def search(
        self,
        queries: Any,
        topk: int = 10,
        *,
        excluded_global_ids: Optional[Any] = None,
    ) -> frozen.RoutedSearchResult:
        result = self.index.search(
            queries,
            topk=int(topk),
            excluded_global_ids=excluded_global_ids,
            search_mode="debug_full_scores",
        )
        result.metadata = {
            **dict(result.metadata),
            "v3_baseline": "route_paged_packed_materialized_scores_before_topk",
            "same_physical_pages_as_primary": True,
            "cpu_fallback": False,
        }
        return result


def benchmark_search(
    scorer: Any,
    queries: Any,
    *,
    topk: int = 10,
    excluded_global_ids: Optional[Any] = None,
    warmup: int = 1,
    repetitions: int = 3,
    primary_memory_bounded: bool = False,
) -> dict[str, Any]:
    if int(warmup) < 0 or int(repetitions) <= 0:
        raise ValueError("warmup/repetitions are invalid")

    def execute() -> frozen.RoutedSearchResult:
        if primary_memory_bounded:
            return scorer.search(
                queries,
                topk=int(topk),
                excluded_global_ids=excluded_global_ids,
                search_mode="memory_bounded",
            )
        return scorer.search(
            queries,
            topk=int(topk),
            excluded_global_ids=excluded_global_ids,
        )

    for _ in range(int(warmup)):
        execute()
    wall_ms: list[float] = []
    cuda_ms: list[float] = []
    peak = 0
    metadata: dict[str, Any] = {}
    for _ in range(int(repetitions)):
        result = execute()
        wall_ms.append(float(result.query_time_ms))
        cuda_ms.append(1000.0 * float(result.metadata["query_cuda_seconds"]))
        peak = max(
            peak,
            int(
                result.metadata.get(
                    "peak_temporary_vram_bytes",
                    result.metadata.get("peak_temp_bytes", 0),
                )
            ),
        )
        metadata = dict(result.metadata)
    count = int(getattr(queries, "shape")[0])
    wall = np.asarray(wall_ms, dtype=np.float64)
    cuda = np.asarray(cuda_ms, dtype=np.float64)
    return {
        "warmup": int(warmup),
        "repetitions": int(repetitions),
        "queries_per_repetition": count,
        "wall_ms_p50": float(np.median(wall)),
        "cuda_ms_p50": float(np.median(cuda)),
        "wall_queries_per_second_p50": float(1000.0 * count / np.median(wall)),
        "cuda_queries_per_second_p50": float(1000.0 * count / np.median(cuda)),
        "peak_temporary_vram_bytes": int(peak),
        "last_search_metadata": metadata,
        "timing_summary_on_cpu_only": True,
        "cpu_scientific_fallback": False,
    }


__all__ = [
    "ALLOCATOR_ACTIVE_FRACTIONS",
    "ALLOCATOR_FULL_CATALOGS",
    "BACKEND_SCHEMA",
    "EARLY_PAGE_CAPACITY",
    "EARLY_PAGES_PER_ROUTE",
    "Fixed65536RoutedResidualPagedCudaIndex",
    "GEOMETRIC_CONTIGUOUS_SCHEMA",
    "GROWING_CONTIGUOUS_SCHEMA",
    "GeometricContiguousRoutedPackedCudaIndex",
    "GrowingContiguousRoutedPackedCudaIndex",
    "INTERLEAVED_SCHEMA",
    "InterleavedRoutedPackedCudaIndex",
    "LazyInterleavedPagedCudaIndex",
    "PerPageRouteStateRecomputeScorer",
    "RoutePagedDecodeGemmScorer",
    "RoutePagedMaterializedPackedScorer",
    "STEADY_PAGE_CAPACITY",
    "TargetFreeV3Error",
    "TieredRoutedResidualPagedCudaIndex",
    "allocated_capacities",
    "allocator_checkpoint_grid",
    "allocator_comparison",
    "append_encoded_audited",
    "append_physical_to_route_pages",
    "balanced_route_counts",
    "benchmark_search",
    "encode_physical_records_cuda",
    "physical_records_cuda",
    "per_page_route_state_recompute_control_record",
    "require_cuda",
]

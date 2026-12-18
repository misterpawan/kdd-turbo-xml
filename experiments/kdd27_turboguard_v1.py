#!/usr/bin/env python3
"""TurboGuard: accuracy-budgeted refinement over a frozen packed index.

This module is deliberately separate from the checksum-frozen KDD systems
backend.  It wraps any compatible packed index without changing its physical
records, scorer, append ledger, or snapshot implementation.

The first refinement tier stores normalized label vectors in immutable CPU
chunks.  Candidate vectors are gathered in their stored precision, transferred
in one batch, converted to FP32 on the scoring device, and ranked with
deterministic score-descending/global-ID-ascending ties.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import numpy as np


SCHEMA_VERSION = "kdd27-turboguard-v1"
STORE_SCHEMA_VERSION = "kdd27-turboguard-chunked-refinement-store-v1"
CALIBRATION_SCHEMA_VERSION = "kdd27-turboguard-risk-calibration-v1"
SNAPSHOT_SCHEMA_VERSION = "kdd27-turboguard-snapshot-v1"
SUPPORTED_STORE_DTYPES = {"float16", "float32"}
SUPPORTED_RISK_KINDS = {
    "candidate_miss",
    "final_top1_mismatch",
    "p1_harm",
}


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - environment failure
        raise RuntimeError("TurboGuard requires PyTorch") from exc
    return torch


def sha256_file(path: pathlib.Path, chunk_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _atomic_json(path: pathlib.Path, value: Any) -> None:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical_json_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _atomic_npy(path: pathlib.Path, value: np.ndarray) -> None:
    target = pathlib.Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.save(handle, np.asarray(value), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _as_id_vector(value: Any, *, name: str) -> np.ndarray:
    torch = _torch()
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be a vector")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must use an integer dtype")
    output = np.asarray(array, dtype=np.int64)
    if np.any(output < 0):
        raise ValueError(f"{name} must contain nonnegative global IDs")
    return np.ascontiguousarray(output)


def _pin_if_requested(value: Any, requested: bool) -> Any:
    torch = _torch()
    if requested and torch.cuda.is_available() and not value.is_pinned():
        return value.pin_memory()
    return value


@dataclass(frozen=True)
class _RefinementChunk:
    global_ids: np.ndarray
    vectors: Any


class ChunkedRefinementStore:
    """Append-only CPU vector store with exactly accounted physical tensors.

    Label-vector chunks never move after commit.  The global-ID index is stored
    as one sorted int64 vector per chunk, avoiding an unaccounted Python hash
    table.  Lookup cost is proportional to the number of append chunks, which
    is suitable for the first product prototype and makes all deployed bytes
    explicit.
    """

    def __init__(
        self,
        dimension: int,
        *,
        storage_dtype: str = "float16",
        pin_memory: bool = True,
    ) -> None:
        if int(dimension) <= 0:
            raise ValueError("dimension must be positive")
        if str(storage_dtype) not in SUPPORTED_STORE_DTYPES:
            raise ValueError(
                f"storage_dtype must be one of {sorted(SUPPORTED_STORE_DTYPES)}"
            )
        self.dimension = int(dimension)
        self.storage_dtype = str(storage_dtype)
        self.pin_memory = bool(pin_memory)
        self._chunks: list[_RefinementChunk] = []
        self._count = 0

    @property
    def count(self) -> int:
        return int(self._count)

    @property
    def chunks(self) -> int:
        return len(self._chunks)

    def _torch_dtype(self) -> Any:
        torch = _torch()
        return torch.float16 if self.storage_dtype == "float16" else torch.float32

    def _existing_mask(self, global_ids: np.ndarray) -> np.ndarray:
        found = np.zeros(global_ids.shape, dtype=bool)
        for chunk in self._chunks:
            positions = np.searchsorted(chunk.global_ids, global_ids)
            valid = positions < chunk.global_ids.size
            matches = np.zeros(global_ids.shape, dtype=bool)
            matches[valid] = (
                chunk.global_ids[positions[valid]] == global_ids[valid]
            )
            found |= matches
        return found

    def prepare_append(self, labels: Any, global_ids: Any) -> _RefinementChunk:
        """Validate and encode a chunk without mutating the live store."""

        torch = _torch()
        ids = _as_id_vector(global_ids, name="global_ids")
        if ids.size == 0:
            raise ValueError("an append chunk must be nonempty")
        if np.unique(ids).size != ids.size:
            raise ValueError("global_ids contain duplicates within the append")
        if bool(self._existing_mask(ids).any()):
            raise ValueError("global_ids overlap the committed refinement store")

        if isinstance(labels, torch.Tensor):
            matrix = labels.detach().to(device="cpu", dtype=torch.float32)
        else:
            matrix = torch.as_tensor(
                np.asarray(labels), dtype=torch.float32, device="cpu"
            )
        if matrix.ndim != 2 or tuple(matrix.shape) != (ids.size, self.dimension):
            raise ValueError(
                f"labels must have shape ({ids.size}, {self.dimension})"
            )
        if not bool(torch.isfinite(matrix).all().item()):
            raise ValueError("labels must be finite")
        norms = torch.linalg.vector_norm(matrix, dim=1, keepdim=True)
        if bool((norms <= 0).any().item()):
            raise ValueError("zero-norm labels are not permitted")
        normalized = (matrix / norms).to(self._torch_dtype()).contiguous()

        order = np.argsort(ids, kind="stable")
        sorted_ids = np.ascontiguousarray(ids[order])
        order_tensor = torch.from_numpy(np.ascontiguousarray(order))
        sorted_vectors = normalized.index_select(0, order_tensor).contiguous()
        sorted_vectors = _pin_if_requested(sorted_vectors, self.pin_memory)
        return _RefinementChunk(sorted_ids, sorted_vectors)

    def commit_prepared(self, chunk: _RefinementChunk) -> None:
        """Commit a validated chunk; this operation does not copy old chunks."""

        torch = _torch()
        if (
            not isinstance(chunk.global_ids, np.ndarray)
            or chunk.global_ids.dtype != np.int64
            or chunk.global_ids.ndim != 1
            or not isinstance(chunk.vectors, torch.Tensor)
            or chunk.vectors.device.type != "cpu"
            or tuple(chunk.vectors.shape)
            != (chunk.global_ids.size, self.dimension)
            or chunk.vectors.dtype != self._torch_dtype()
        ):
            raise ValueError("prepared refinement chunk has an invalid layout")
        if chunk.global_ids.size == 0 or np.any(chunk.global_ids[1:] <= chunk.global_ids[:-1]):
            raise ValueError("prepared refinement IDs must be strictly increasing")
        if bool(self._existing_mask(chunk.global_ids).any()):
            raise ValueError("prepared refinement IDs overlap committed chunks")
        self._chunks.append(chunk)
        self._count += int(chunk.global_ids.size)

    def append(self, labels: Any, global_ids: Any) -> None:
        self.commit_prepared(self.prepare_append(labels, global_ids))

    def gather(self, candidate_ids: Any) -> Any:
        """Gather candidates into one CPU tensor with the original ID shape."""

        torch = _torch()
        if isinstance(candidate_ids, torch.Tensor):
            candidate_array = candidate_ids.detach().cpu().numpy()
        else:
            candidate_array = np.asarray(candidate_ids)
        if candidate_array.ndim < 1 or not np.issubdtype(
            candidate_array.dtype, np.integer
        ):
            raise ValueError("candidate_ids must be an integer array")
        shape = tuple(int(value) for value in candidate_array.shape)
        flat = np.ascontiguousarray(candidate_array, dtype=np.int64).reshape(-1)
        if np.any(flat < 0):
            raise ValueError("candidate_ids must be nonnegative")

        use_pinned = self.pin_memory and torch.cuda.is_available()
        output = torch.empty(
            (flat.size, self.dimension),
            dtype=self._torch_dtype(),
            device="cpu",
            pin_memory=use_pinned,
        )
        resolved = np.zeros(flat.shape, dtype=bool)
        for chunk in self._chunks:
            positions = np.searchsorted(chunk.global_ids, flat)
            valid = positions < chunk.global_ids.size
            hits = np.zeros(flat.shape, dtype=bool)
            hits[valid] = chunk.global_ids[positions[valid]] == flat[valid]
            if bool((resolved & hits).any()):
                raise RuntimeError("a global ID occurs in multiple refinement chunks")
            if bool(hits.any()):
                output_rows = torch.from_numpy(np.flatnonzero(hits).astype(np.int64))
                source_rows = torch.from_numpy(
                    np.ascontiguousarray(positions[hits], dtype=np.int64)
                )
                selected = chunk.vectors.index_select(0, source_rows)
                output.index_copy_(0, output_rows, selected)
                resolved |= hits
        if not bool(resolved.all()):
            missing = np.unique(flat[~resolved])
            preview = ", ".join(str(int(value)) for value in missing[:8])
            raise KeyError(f"refinement store is missing global IDs: {preview}")
        return output.reshape(*shape, self.dimension)

    def accounting(self) -> dict[str, Any]:
        vector_bytes = sum(
            int(chunk.vectors.nelement() * chunk.vectors.element_size())
            for chunk in self._chunks
        )
        id_bytes = sum(int(chunk.global_ids.nbytes) for chunk in self._chunks)
        return {
            "schema_version": STORE_SCHEMA_VERSION,
            "dimension": self.dimension,
            "storage_dtype": self.storage_dtype,
            "labels": self.count,
            "chunks": self.chunks,
            "vector_bytes": vector_bytes,
            "global_id_bytes": id_bytes,
            "complete_accounted_bytes": vector_bytes + id_bytes,
            "old_vector_bytes_rewritten_on_append": 0,
            "python_hash_index_bytes": 0,
            "pinned_memory_requested": self.pin_memory,
        }

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        target = pathlib.Path(path)
        if target.exists():
            raise FileExistsError(f"refinement-store snapshot already exists: {target}")
        target.mkdir(parents=True)
        records: list[dict[str, Any]] = []
        for ordinal, chunk in enumerate(self._chunks):
            ids_path = target / f"chunk_{ordinal:06d}_ids.npy"
            vectors_path = target / f"chunk_{ordinal:06d}_vectors.npy"
            _atomic_npy(ids_path, chunk.global_ids)
            _atomic_npy(vectors_path, chunk.vectors.detach().cpu().numpy())
            records.append(
                {
                    "ordinal": ordinal,
                    "count": int(chunk.global_ids.size),
                    "ids_file": ids_path.name,
                    "ids_sha256": sha256_file(ids_path),
                    "vectors_file": vectors_path.name,
                    "vectors_sha256": sha256_file(vectors_path),
                }
            )
        manifest = {
            **self.accounting(),
            "schema_version": STORE_SCHEMA_VERSION,
            "chunks_manifest": records,
        }
        _atomic_json(target / "manifest.json", manifest)
        return target

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "ChunkedRefinementStore":
        torch = _torch()
        source = pathlib.Path(path)
        manifest_path = source / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != STORE_SCHEMA_VERSION:
            raise RuntimeError("refinement-store snapshot schema is incompatible")
        store = cls(
            int(manifest["dimension"]),
            storage_dtype=str(manifest["storage_dtype"]),
            pin_memory=bool(manifest["pinned_memory_requested"]),
        )
        expected_ordinal = 0
        for record in manifest["chunks_manifest"]:
            if int(record["ordinal"]) != expected_ordinal:
                raise RuntimeError("refinement-store chunk ordinals are not contiguous")
            ids_path = source / str(record["ids_file"])
            vectors_path = source / str(record["vectors_file"])
            if (
                sha256_file(ids_path) != str(record["ids_sha256"])
                or sha256_file(vectors_path) != str(record["vectors_sha256"])
            ):
                raise RuntimeError("refinement-store chunk checksum mismatch")
            ids = np.load(ids_path, allow_pickle=False)
            vectors = np.load(vectors_path, allow_pickle=False)
            expected_dtype = (
                np.float16 if store.storage_dtype == "float16" else np.float32
            )
            if (
                ids.dtype != np.int64
                or ids.ndim != 1
                or int(ids.size) != int(record["count"])
                or vectors.dtype != expected_dtype
                or tuple(vectors.shape) != (ids.size, store.dimension)
            ):
                raise RuntimeError("refinement-store chunk shape or dtype mismatch")
            tensor = torch.from_numpy(np.ascontiguousarray(vectors)).contiguous()
            tensor = _pin_if_requested(tensor, store.pin_memory)
            store.commit_prepared(
                _RefinementChunk(np.ascontiguousarray(ids), tensor)
            )
            expected_ordinal += 1
        if store.accounting()["complete_accounted_bytes"] != int(
            manifest["complete_accounted_bytes"]
        ):
            raise RuntimeError("refinement-store byte accounting changed on restore")
        return store


def _binomial_cdf_at_most(observed: int, total: int, probability: float) -> float:
    """Stable finite-sum binomial CDF for the low-risk regime used here."""

    if observed < 0:
        return 0.0
    if observed >= total:
        return 1.0
    if probability <= 0.0:
        return 1.0
    if probability >= 1.0:
        return 0.0
    log_p = math.log(probability)
    log_q = math.log1p(-probability)
    terms = [
        math.lgamma(total + 1)
        - math.lgamma(index + 1)
        - math.lgamma(total - index + 1)
        + index * log_p
        + (total - index) * log_q
        for index in range(observed + 1)
    ]
    maximum = max(terms)
    return math.exp(maximum) * math.fsum(
        math.exp(value - maximum) for value in terms
    )


def clopper_pearson_upper(
    misses: int,
    total: int,
    *,
    confidence: float = 0.95,
) -> float:
    """One-sided exact upper confidence bound for a binomial miss rate."""

    misses = int(misses)
    total = int(total)
    confidence = float(confidence)
    if total <= 0 or misses < 0 or misses > total:
        raise ValueError("misses/total are invalid")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    if misses == total:
        return 1.0
    alpha = 1.0 - confidence
    lower = misses / total
    upper = 1.0
    for _ in range(90):
        midpoint = 0.5 * (lower + upper)
        cdf = _binomial_cdf_at_most(misses, total, midpoint)
        if cdf > alpha:
            lower = midpoint
        else:
            upper = midpoint
    return upper


@dataclass(frozen=True)
class CalibrationRow:
    candidate_width: int
    misses: int
    total: int

    @property
    def observed_risk(self) -> float:
        return float(self.misses) / float(self.total)


@dataclass(frozen=True)
class RiskCalibrationTable:
    """Nested-width risk observations with simultaneous confidence control."""

    rows: tuple[CalibrationRow, ...]
    risk_kind: str
    family_size: int
    scope: str
    post_hoc: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.risk_kind not in SUPPORTED_RISK_KINDS:
            raise ValueError(f"unsupported calibration risk kind: {self.risk_kind}")
        if int(self.family_size) <= 0:
            raise ValueError("family_size must be positive")
        widths = [int(row.candidate_width) for row in self.rows]
        if not widths or widths != sorted(set(widths)):
            raise ValueError("calibration widths must be nonempty and increasing")
        totals = {int(row.total) for row in self.rows}
        if len(totals) != 1 or next(iter(totals)) <= 0:
            raise ValueError("calibration rows must share one positive sample size")
        misses = [int(row.misses) for row in self.rows]
        if any(value < 0 or value > next(iter(totals)) for value in misses):
            raise ValueError("calibration miss counts are invalid")
        if self.risk_kind == "candidate_miss" and any(
            later > earlier for earlier, later in zip(misses, misses[1:])
        ):
            raise ValueError("risk must be nonincreasing for nested candidate widths")

    def simultaneous_confidence(self, family_confidence: float) -> float:
        family_confidence = float(family_confidence)
        if not 0.0 < family_confidence < 1.0:
            raise ValueError("family_confidence must lie between zero and one")
        return 1.0 - (1.0 - family_confidence) / float(self.family_size)

    def evaluated_rows(self, *, confidence: float = 0.95) -> list[dict[str, Any]]:
        marginal = self.simultaneous_confidence(confidence)
        return [
            {
                "candidate_width": row.candidate_width,
                "misses": row.misses,
                "total": row.total,
                "observed_risk": row.observed_risk,
                "simultaneous_upper_risk": clopper_pearson_upper(
                    row.misses, row.total, confidence=marginal
                ),
            }
            for row in self.rows
        ]

    def select_width(
        self,
        max_risk: float,
        *,
        confidence: float = 0.95,
    ) -> dict[str, Any]:
        max_risk = float(max_risk)
        if not 0.0 < max_risk < 1.0:
            raise ValueError("max_risk must lie strictly between zero and one")
        for row in self.evaluated_rows(confidence=confidence):
            if float(row["simultaneous_upper_risk"]) <= max_risk:
                return {
                    **row,
                    "status": "passed",
                    "risk_kind": self.risk_kind,
                    "family_confidence": float(confidence),
                    "marginal_confidence": self.simultaneous_confidence(confidence),
                    "family_size": self.family_size,
                    "scope": self.scope,
                    "post_hoc": self.post_hoc,
                }
        raise RuntimeError(
            f"no calibrated candidate width satisfies {self.risk_kind} <= {max_risk}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": CALIBRATION_SCHEMA_VERSION,
            "risk_kind": self.risk_kind,
            "family_size": self.family_size,
            "scope": self.scope,
            "post_hoc": self.post_hoc,
            "rows": [
                {
                    "candidate_width": row.candidate_width,
                    "misses": row.misses,
                    "total": row.total,
                }
                for row in self.rows
            ],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RiskCalibrationTable":
        if value.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
            raise ValueError("calibration schema is incompatible")
        return cls(
            rows=tuple(
                CalibrationRow(
                    int(row["candidate_width"]),
                    int(row["misses"]),
                    int(row["total"]),
                )
                for row in value["rows"]
            ),
            risk_kind=str(value["risk_kind"]),
            family_size=int(value["family_size"]),
            scope=str(value["scope"]),
            post_hoc=bool(value.get("post_hoc", False)),
            metadata=dict(value.get("metadata", {})),
        )


def candidate_miss_calibration(
    exact_winner_ids: Any,
    candidate_ids: Any,
    widths: Sequence[int],
    *,
    family_size: Optional[int] = None,
    scope: str,
    post_hoc: bool = False,
    metadata: Optional[Mapping[str, Any]] = None,
) -> RiskCalibrationTable:
    winners = _as_id_vector(exact_winner_ids, name="exact_winner_ids")
    candidates = np.asarray(candidate_ids)
    if (
        candidates.ndim != 2
        or candidates.shape[0] != winners.size
        or not np.issubdtype(candidates.dtype, np.integer)
    ):
        raise ValueError("candidate_ids must be an integer (queries, candidates) matrix")
    candidate_matrix = np.ascontiguousarray(candidates, dtype=np.int64)
    ordered_widths = tuple(int(width) for width in widths)
    if (
        not ordered_widths
        or list(ordered_widths) != sorted(set(ordered_widths))
        or ordered_widths[0] <= 0
        or ordered_widths[-1] > candidate_matrix.shape[1]
    ):
        raise ValueError("widths must be increasing and within candidate_ids")
    rows = []
    for width in ordered_widths:
        retained = np.any(candidate_matrix[:, :width] == winners[:, None], axis=1)
        rows.append(CalibrationRow(width, int((~retained).sum()), winners.size))
    return RiskCalibrationTable(
        rows=tuple(rows),
        risk_kind="candidate_miss",
        family_size=int(family_size or len(rows)),
        scope=str(scope),
        post_hoc=bool(post_hoc),
        metadata=dict(metadata or {}),
    )


def final_top1_mismatch_calibration(
    exact_winner_ids: Any,
    predictions_by_width: Mapping[int, Any],
    *,
    family_size: Optional[int] = None,
    scope: str,
    post_hoc: bool = False,
    metadata: Optional[Mapping[str, Any]] = None,
) -> RiskCalibrationTable:
    winners = _as_id_vector(exact_winner_ids, name="exact_winner_ids")
    rows: list[CalibrationRow] = []
    for width in sorted(int(value) for value in predictions_by_width):
        predictions = _as_id_vector(
            predictions_by_width[width], name=f"predictions_at_{width}"
        )
        if predictions.shape != winners.shape:
            raise ValueError("prediction vectors must align with exact winners")
        rows.append(
            CalibrationRow(width, int(np.count_nonzero(predictions != winners)), winners.size)
        )
    return RiskCalibrationTable(
        rows=tuple(rows),
        risk_kind="final_top1_mismatch",
        family_size=int(family_size or len(rows)),
        scope=str(scope),
        post_hoc=bool(post_hoc),
        metadata=dict(metadata or {}),
    )


def p1_harm_calibration(
    reference_p1: Any,
    p1_by_width: Mapping[int, Any],
    *,
    family_size: Optional[int] = None,
    scope: str,
    post_hoc: bool = False,
    metadata: Optional[Mapping[str, Any]] = None,
) -> RiskCalibrationTable:
    """Calibrate the probability that refinement loses a relevant top-1."""

    reference = np.asarray(reference_p1, dtype=np.float64).reshape(-1)
    if (
        reference.size == 0
        or not np.isfinite(reference).all()
        or np.any((reference < 0.0) | (reference > 1.0))
    ):
        raise ValueError("reference_p1 must be a nonempty vector in [0, 1]")
    rows: list[CalibrationRow] = []
    for width in sorted(int(value) for value in p1_by_width):
        predicted = np.asarray(p1_by_width[width], dtype=np.float64).reshape(-1)
        if (
            predicted.shape != reference.shape
            or not np.isfinite(predicted).all()
            or np.any((predicted < 0.0) | (predicted > 1.0))
        ):
            raise ValueError("predicted P@1 vectors must align and lie in [0, 1]")
        rows.append(
            CalibrationRow(
                width,
                int(np.count_nonzero(reference > predicted)),
                int(reference.size),
            )
        )
    return RiskCalibrationTable(
        rows=tuple(rows),
        risk_kind="p1_harm",
        family_size=int(family_size or len(rows)),
        scope=str(scope),
        post_hoc=bool(post_hoc),
        metadata=dict(metadata or {}),
    )


@dataclass
class RefinementResult:
    indices: np.ndarray
    scores: np.ndarray
    refinement_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


def exact_refine_candidates(
    queries: Any,
    candidate_ids: Any,
    store: ChunkedRefinementStore,
    *,
    topk: int,
    device: Optional[Any] = None,
) -> RefinementResult:
    """Score stored candidate vectors exactly in FP32 accumulation."""

    torch = _torch()
    ids = np.asarray(candidate_ids)
    if (
        ids.ndim != 2
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.shape[1] < int(topk)
        or int(topk) <= 0
    ):
        raise ValueError("candidate_ids/topk are invalid")
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    if device is None:
        target = (
            queries.device
            if isinstance(queries, torch.Tensor) and queries.device.type == "cuda"
            else torch.device("cpu")
        )
    else:
        target = torch.device(device)
    query_was_staged = bool(
        isinstance(queries, torch.Tensor)
        and queries.device == target
        and queries.dtype == torch.float32
        and queries.is_contiguous()
    )
    query = torch.as_tensor(queries, dtype=torch.float32, device=target)
    if tuple(query.shape) != (ids.shape[0], store.dimension):
        raise ValueError(
            f"queries must have shape ({ids.shape[0]}, {store.dimension})"
        )
    if not bool(torch.isfinite(query).all().item()):
        raise ValueError("queries must be finite")
    query_norms = torch.linalg.vector_norm(query, dim=1, keepdim=True)
    if bool((query_norms <= 0).any().item()):
        raise ValueError("zero-norm queries are not permitted")
    query = (query / query_norms).contiguous()

    candidate_cpu = store.gather(ids)
    wall_started = time.perf_counter()
    if target.type == "cuda":
        started = torch.cuda.Event(enable_timing=True)
        stopped = torch.cuda.Event(enable_timing=True)
        started.record()
    candidate_vectors = candidate_cpu.to(
        device=target,
        non_blocking=bool(candidate_cpu.is_pinned() and target.type == "cuda"),
    )
    scores = torch.einsum(
        "qd,qkd->qk", query, candidate_vectors.to(torch.float32)
    )
    if bool(torch.isnan(scores).any().item()):
        raise RuntimeError("refinement produced NaN scores")
    scores = torch.where(scores == 0.0, torch.zeros_like(scores), scores)
    ids_cuda = torch.as_tensor(ids, dtype=torch.int64, device=target)

    # Stable score sorting after stable ID sorting implements score descending,
    # then global ID ascending, without constraining the global-ID bit width.
    id_order = torch.argsort(ids_cuda, dim=1, stable=True)
    ids_by_id = torch.gather(ids_cuda, 1, id_order)
    scores_by_id = torch.gather(scores, 1, id_order)
    score_order = torch.argsort(
        scores_by_id, dim=1, descending=True, stable=True
    )[:, : int(topk)]
    selected_ids = torch.gather(ids_by_id, 1, score_order)
    selected_scores = torch.gather(scores_by_id, 1, score_order)
    if target.type == "cuda":
        stopped.record()
        stopped.synchronize()
        cuda_ms: Optional[float] = float(started.elapsed_time(stopped))
    else:
        cuda_ms = None
    wall_ms = 1000.0 * (time.perf_counter() - wall_started)
    accounting = store.accounting()
    return RefinementResult(
        indices=selected_ids.detach().cpu().numpy(),
        scores=selected_scores.detach().cpu().numpy(),
        refinement_time_ms=wall_ms,
        metadata={
            "schema_version": SCHEMA_VERSION,
            "implementation": "candidate_gather_exact_dot_fp32_accumulation",
            "ranking_contract": "score_desc_then_global_id_asc",
            "candidate_width": int(ids.shape[1]),
            "final_topk": int(topk),
            "stored_label_dtype": store.storage_dtype,
            "source_vectors_are_fp32": store.storage_dtype == "float32",
            "reference_score_numerics_matched": False,
            "reference_score_numerics_note": (
                "candidate FP32 accumulation need not be bitwise identical to "
                "a full-catalog GEMM reduction on near ties"
            ),
            "candidate_transfer_bytes": (
                int(candidate_cpu.nelement() * candidate_cpu.element_size())
                if target.type == "cuda"
                else 0
            ),
            "query_transfer_bytes": (
                int(query.nelement() * query.element_size())
                if target.type == "cuda" and not query_was_staged
                else 0
            ),
            "refinement_wall_ms": wall_ms,
            "refinement_cuda_ms": cuda_ms,
            "cold_store": accounting,
            "energy_joules": None,
            "energy_measurement_status": "not_instrumented",
        },
    )


@dataclass
class TurboGuardSearchResult:
    indices: np.ndarray
    scores: np.ndarray
    query_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class TurboGuardIndex:
    """Drop-in candidate refinement and accuracy-budget wrapper."""

    def __init__(
        self,
        packed_index: Any,
        refinement_store: ChunkedRefinementStore,
        *,
        default_candidate_width: int = 32,
        calibration: Optional[RiskCalibrationTable] = None,
    ) -> None:
        dimension = int(getattr(packed_index, "dimension", -1))
        if dimension != refinement_store.dimension:
            raise ValueError("packed index and refinement store dimensions disagree")
        if int(default_candidate_width) <= 0:
            raise ValueError("default_candidate_width must be positive")
        self.packed_index = packed_index
        self.refinement_store = refinement_store
        self.default_candidate_width = int(default_candidate_width)
        self.calibration = calibration

    @property
    def dimension(self) -> int:
        return self.refinement_store.dimension

    @property
    def device(self) -> Any:
        return getattr(self.packed_index, "device", "cpu")

    def configure_calibration(self, calibration: RiskCalibrationTable) -> None:
        self.calibration = calibration

    def append(
        self,
        labels: Any,
        global_ids: Any,
        **packed_append_kwargs: Any,
    ) -> Any:
        """Append to both tiers while leaving all old chunks untouched."""

        ids = _as_id_vector(global_ids, name="global_ids")
        prepared = self.refinement_store.prepare_append(labels, ids)
        result = self.packed_index.append(
            labels, ids, **packed_append_kwargs
        )
        self.refinement_store.commit_prepared(prepared)
        if hasattr(result, "metadata"):
            result.metadata = {
                **dict(result.metadata),
                "turboguard_schema_version": SCHEMA_VERSION,
                "refinement_store": self.refinement_store.accounting(),
                "old_refinement_vector_bytes_rewritten": 0,
            }
        return result

    def _budgeted_width(
        self, max_top1_regret: float, confidence: float
    ) -> dict[str, Any]:
        if self.calibration is None:
            raise RuntimeError("budgeted search requires a calibration table")
        if self.calibration.risk_kind == "candidate_miss":
            raise RuntimeError(
                "candidate-miss calibration certifies retention, not the final "
                "scoring numerics; calibrate final_top1_mismatch end to end"
            )
        return self.calibration.select_width(
            float(max_top1_regret), confidence=float(confidence)
        )

    def search(
        self,
        queries: Any,
        topk: int = 5,
        *,
        mode: str = "faithful",
        candidate_width: Optional[int] = None,
        max_top1_regret: Optional[float] = None,
        confidence: float = 0.95,
        excluded_global_ids: Optional[Any] = None,
        search_mode: str = "auto",
    ) -> TurboGuardSearchResult:
        if str(mode) not in {"fast", "faithful", "budgeted"}:
            raise ValueError("mode must be fast, faithful, or budgeted")
        if int(topk) <= 0:
            raise ValueError("topk must be positive")
        calibration_decision: Optional[dict[str, Any]] = None
        resolved_mode = str(mode)
        if max_top1_regret is not None:
            resolved_mode = "budgeted"
        if resolved_mode == "budgeted":
            if max_top1_regret is None:
                raise ValueError("budgeted mode requires max_top1_regret")
            calibration_decision = self._budgeted_width(
                float(max_top1_regret), float(confidence)
            )
            width = int(calibration_decision["candidate_width"])
        else:
            width = int(candidate_width or self.default_candidate_width)
        if width < int(topk):
            raise ValueError("candidate_width must be at least topk")

        if resolved_mode == "fast":
            packed = self.packed_index.search(
                queries,
                topk=int(topk),
                excluded_global_ids=excluded_global_ids,
                search_mode=search_mode,
            )
            return TurboGuardSearchResult(
                indices=np.asarray(packed.indices),
                scores=np.asarray(packed.scores),
                query_time_ms=float(packed.query_time_ms),
                metadata={
                    **dict(packed.metadata),
                    "turboguard_schema_version": SCHEMA_VERSION,
                    "turboguard_mode": "fast",
                    "refinement_executed": False,
                },
            )

        packed = self.packed_index.search(
            queries,
            topk=width,
            excluded_global_ids=excluded_global_ids,
            search_mode=search_mode,
        )
        refined = exact_refine_candidates(
            queries,
            packed.indices,
            self.refinement_store,
            topk=int(topk),
            device=self.device,
        )
        total_ms = float(packed.query_time_ms) + float(refined.refinement_time_ms)
        return TurboGuardSearchResult(
            indices=refined.indices,
            scores=refined.scores,
            query_time_ms=total_ms,
            metadata={
                "schema_version": SCHEMA_VERSION,
                "turboguard_mode": resolved_mode,
                "refinement_executed": True,
                "candidate_width": width,
                "final_topk": int(topk),
                "candidate_search_wall_ms": float(packed.query_time_ms),
                "total_wall_ms": total_ms,
                "packed_search": dict(packed.metadata),
                "refinement": dict(refined.metadata),
                "accuracy_budget": calibration_decision,
                "post_hoc_calibration": (
                    None if self.calibration is None else self.calibration.post_hoc
                ),
            },
        )

    def save_snapshot(self, path: str | pathlib.Path) -> pathlib.Path:
        """Atomically snapshot the packed index, cold tier, and calibration."""

        target = pathlib.Path(path)
        if target.exists():
            raise FileExistsError(f"TurboGuard snapshot already exists: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = pathlib.Path(
            tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent)
        )
        try:
            packed_path = temporary / "packed_index.pt"
            self.packed_index.save_snapshot(packed_path)
            store_path = self.refinement_store.save(temporary / "refinement_store")
            calibration_value = (
                None if self.calibration is None else self.calibration.to_dict()
            )
            manifest = {
                "schema_version": SNAPSHOT_SCHEMA_VERSION,
                "dimension": self.dimension,
                "default_candidate_width": self.default_candidate_width,
                "packed_index_class": (
                    f"{type(self.packed_index).__module__}."
                    f"{type(self.packed_index).__qualname__}"
                ),
                "packed_index_file": packed_path.name,
                "packed_index_sha256": sha256_file(packed_path),
                "refinement_store_directory": store_path.name,
                "refinement_store_manifest_sha256": sha256_file(
                    store_path / "manifest.json"
                ),
                "calibration": calibration_value,
            }
            _atomic_json(temporary / "manifest.json", manifest)
            os.replace(temporary, target)
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise
        return target

    save = save_snapshot

    @classmethod
    def load_snapshot(
        cls,
        path: str | pathlib.Path,
        *,
        packed_index_class: Any,
        device: int = 0,
        verify_immutability_on_append: bool = False,
    ) -> "TurboGuardIndex":
        source = pathlib.Path(path)
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("schema_version") != SNAPSHOT_SCHEMA_VERSION:
            raise RuntimeError("TurboGuard snapshot schema is incompatible")
        expected_class = (
            f"{packed_index_class.__module__}.{packed_index_class.__qualname__}"
        )
        if str(manifest["packed_index_class"]) != expected_class:
            raise RuntimeError("TurboGuard packed-index class differs from snapshot")
        packed_path = source / str(manifest["packed_index_file"])
        if sha256_file(packed_path) != str(manifest["packed_index_sha256"]):
            raise RuntimeError("TurboGuard packed-index checksum mismatch")
        store_path = source / str(manifest["refinement_store_directory"])
        if sha256_file(store_path / "manifest.json") != str(
            manifest["refinement_store_manifest_sha256"]
        ):
            raise RuntimeError("TurboGuard refinement manifest checksum mismatch")
        packed = packed_index_class.load_snapshot(
            packed_path,
            device=int(device),
            verify_immutability_on_append=bool(verify_immutability_on_append),
        )
        store = ChunkedRefinementStore.load(store_path)
        calibration = (
            None
            if manifest.get("calibration") is None
            else RiskCalibrationTable.from_dict(manifest["calibration"])
        )
        return cls(
            packed,
            store,
            default_candidate_width=int(manifest["default_candidate_width"]),
            calibration=calibration,
        )

    load = load_snapshot


__all__ = [
    "CALIBRATION_SCHEMA_VERSION",
    "CalibrationRow",
    "ChunkedRefinementStore",
    "RefinementResult",
    "RiskCalibrationTable",
    "SCHEMA_VERSION",
    "TurboGuardIndex",
    "TurboGuardSearchResult",
    "candidate_miss_calibration",
    "clopper_pearson_upper",
    "exact_refine_candidates",
    "final_top1_mismatch_calibration",
    "p1_harm_calibration",
]

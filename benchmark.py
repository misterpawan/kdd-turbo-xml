"""Complete Amazon-131K request timing: host embeddings through CPU predictions."""

import argparse
import gc
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments import kdd27_routed_residual_paged_cuda_backend_v2 as rank_backend
from experiments.kdd27_turboguard_v1 import exact_refine_candidates
from reproduce import (
    DATASETS,
    SAVED,
    arrays,
    build,
    evaluate,
    load_inputs,
    require,
    setup_gpu,
    verify_evidence,
)


def normalize(x):
    x = np.array(x, dtype=np.float32, order="C", copy=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x


class FullFP16:
    def __init__(self, labels):
        self.pages = []
        page_size = 32768
        for start in range(0, len(labels), page_size):
            stop = min(start + page_size, len(labels))
            values = torch.zeros(
                (page_size, labels.shape[1]), device="cuda", dtype=torch.float16
            )
            values[: stop - start].copy_(
                torch.from_numpy(normalize(labels[start:stop]).astype(np.float16))
            )
            ids = torch.full((page_size,), -1, device="cuda", dtype=torch.int64)
            ids[: stop - start] = torch.arange(start, stop, device="cuda")
            self.pages.append((start, stop, values, ids))
        self.gpu_bytes = sum(v.nbytes for page in self.pages for v in page[2:])

    def search(self, queries, filters, topk=10, return_scores=False):
        q = torch.from_numpy(np.ascontiguousarray(queries)).to("cuda")
        q = (q / torch.linalg.vector_norm(q, dim=1, keepdim=True)).contiguous()
        result = np.empty((len(queries), topk), dtype=np.int64)
        result_scores = np.empty((len(queries), topk), dtype=np.float32)
        for start_q in range(0, len(q), 64):
            stop_q = min(start_q + 64, len(q))
            best_scores = best_ids = None
            for start, stop, values, ids in self.pages:
                scores = torch.mm(
                    q[start_q:stop_q].half(),
                    values[: stop - start].T,
                    out_dtype=torch.float32,
                )
                exclusions = filters[start_q:stop_q]
                row, column = np.nonzero((exclusions >= start) & (exclusions < stop))
                if len(row):
                    scores[
                        torch.from_numpy(row).to("cuda"),
                        torch.from_numpy(exclusions[row, column] - start).to("cuda"),
                    ] = -float("inf")
                selected_scores, selected_ids = rank_backend._select_topk(
                    scores, ids[: stop - start], topk, 21
                )
                best_scores, best_ids = rank_backend._merge_topk(
                    best_scores, best_ids, selected_scores, selected_ids, topk, 21
                )
            result[start_q:stop_q] = best_ids.cpu().numpy()
            if return_scores:
                result_scores[start_q:stop_q] = best_scores.cpu().numpy()
        return (result, result_scores) if return_scores else result


class HNSW:
    def __init__(self, labels):
        import faiss

        faiss.omp_set_num_threads(16)
        self.index = faiss.IndexHNSWFlat(
            labels.shape[1], 32, faiss.METRIC_INNER_PRODUCT
        )
        self.index.hnsw.efConstruction = 200
        self.index.hnsw.efSearch = 512
        self.build_log = []
        start = 0
        for fraction in [0.1, 0.25, 0.5, 0.75, 1.0]:
            stop = int(np.ceil(len(labels) * fraction))
            before = time.monotonic()
            vectors = normalize(labels[start:stop])
            self.index.add(vectors)
            self.build_log.append(
                {"rows": stop - start, "seconds": time.monotonic() - before}
            )
            start = stop
        self.serialized_bytes = int(faiss.serialize_index(self.index).nbytes)
        self.gpu_bytes = 0

    def search(self, queries, filters, topk=10, return_scores=False):
        q = np.ascontiguousarray(
            queries / np.linalg.norm(queries, axis=1, keepdims=True), dtype=np.float32
        )
        # At most max_excluded IDs can be removed. This depth guarantees K
        # eligible returned candidates without treating filtered labels as hits.
        depth = topk + int((filters >= 0).sum(axis=1).max())
        scores, ids = self.index.search(q, depth)
        output = np.empty((len(q), topk), dtype=np.int64)
        output_scores = np.empty((len(q), topk), dtype=np.float32)
        for i in range(len(q)):
            keep = (ids[i] >= 0) & ~np.isin(ids[i], filters[i][filters[i] >= 0])
            allowed = ids[i][keep]
            allowed_scores = scores[i][keep]
            order = np.lexsort((allowed, -allowed_scores))
            require(len(order) >= topk, "Insufficient valid HNSW results")
            output[i] = allowed[order[:topk]]
            output_scores[i] = allowed_scores[order[:topk]]
        return (output, output_scores) if return_scores else output


def time_method(name, inputs, args):
    native = name != "turbo"
    if name == "turbo":
        guard = build(inputs)
        model = guard.packed_index
        gpu_bytes = int(
            model.instrumentation()["byte_ledger"]["total_index_allocated_bytes"]
        )
    else:
        model = (HNSW if name == "hnsw" else FullFP16)(inputs["labels"])
        gpu_bytes = model.gpu_bytes

    def endpoint(q, filters):
        if native:
            candidates, scores = model.search(q, filters, return_scores=True)
            return candidates, candidates[:, :5], scores[:, :5]
        candidates = model.search(q, topk=10, excluded_global_ids=filters).indices
        final = exact_refine_candidates(
            q, candidates, guard.refinement_store, topk=5, device="cuda"
        )
        return candidates, final.indices, final.scores

    endpoint(inputs["queries"][:8], inputs["filters"][:8])
    record = {
        "gpu_index_bytes": gpu_bytes,
        "host_vectors_and_ids_bytes": 0
        if native
        else int(guard.refinement_store.accounting()["complete_accounted_bytes"]),
    }
    if name == "hnsw":
        record.update(
            additions=model.build_log, serialized_bytes=model.serialized_bytes
        )
    if not args.smoke:
        truth = arrays(SAVED / DATASETS[0] / "targets.npz")
        require(
            np.array_equal(inputs["query_ids"], truth["query_ids"]), "Query IDs differ"
        )
        _, pred, _ = endpoint(inputs["queries"], inputs["filters"])
        record["metrics"] = evaluate(pred, truth)[0]
        print(name, record, flush=True)
    observations = []
    for batch in [1, 8] if args.smoke else [1, 8, 32, 64, 512]:
        for _ in range(3):
            endpoint(inputs["queries"][:batch], inputs["filters"][:batch])
        latencies = []
        serialization = []
        repetitions = (
            2 if args.smoke else 200 if batch <= 8 else 100 if batch <= 64 else 30
        )
        for rep in range(repetitions):
            # Rotate within the same fixed 512-query timing cohort.
            start = (rep * batch) % (512 - batch + 1)
            q = inputs["queries"][start : start + batch]
            f = inputs["filters"][start : start + batch]
            if not native or gpu_bytes:
                torch.cuda.synchronize()
            before = time.perf_counter()
            _, ids, scores = endpoint(q, f)
            if not native or gpu_bytes:
                torch.cuda.synchronize()
            elapsed = (time.perf_counter() - before) * 1000
            require(
                ids.shape == scores.shape == (batch, 5) and np.isfinite(scores).all(),
                "Bad results",
            )
            require(
                not (ids[:, :, None] == f[:, None, :]).any(), "Excluded ID returned"
            )
            latencies.append(elapsed)
            before = time.perf_counter()
            json.dumps({"ids": ids.tolist(), "scores": scores.tolist()})
            serialization.append((time.perf_counter() - before) * 1000)
        row = {
            "batch": batch,
            "repetitions": repetitions,
            "median_ms": float(np.median(latencies)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "p99_ms": float(np.percentile(latencies, 99)),
            "median_QPS": batch / (np.median(latencies) / 1000),
            "json_serialization_median_ms": float(np.median(serialization)),
            "samples_ms": latencies,
        }
        observations.append(row)
        print(
            "LATENCY",
            name,
            json.dumps({k: v for k, v in row.items() if k != "samples_ms"}),
            flush=True,
        )
    record["latency"] = observations
    return record


def search(guard, data, i):
    return guard.search(
        data["queries"][8 * i : 8 * i + 8],
        candidate_width=10,
        excluded_global_ids=data["filters"][8 * i : 8 * i + 8],
    )


def queued(data):
    n = len(data["labels"])
    full = build(data)
    control_full = [
        (r.indices.copy(), r.scores.copy())
        for i in range(32)
        for r in [search(full, data, i)]
    ]
    del full
    gc.collect()
    torch.cuda.empty_cache()
    guard = build({**data, "labels": data["labels"][: n - 100]})
    control_prefix = [
        (r.indices.copy(), r.scores.copy())
        for i in range(32)
        for r in [search(guard, data, i)]
    ]
    before = guard.packed_index._prefix_manifest()
    cold_chunks = list(guard.refinement_store._chunks)
    cold_hashes = [
        (
            int(c.vectors.data_ptr()),
            hashlib.sha256(c.vectors.numpy().tobytes()).hexdigest(),
        )
        for c in cold_chunks
    ]
    lock = threading.Lock()
    version = [0]

    def request(i, submitted):
        with lock:
            started = time.perf_counter()
            observed_version = version[0]
            r = search(guard, data, i)
            torch.cuda.synchronize()
            finished = time.perf_counter()
            control = (control_full if observed_version else control_prefix)[i]
            require(np.array_equal(r.indices, control[0]), "Queue ID mismatch")
            require(
                np.array_equal(r.scores.view(np.uint32), control[1].view(np.uint32)),
                "Queue score mismatch",
            )
        return {
            "request": i,
            "batch": 8,
            "catalog_version": observed_version,
            "queue_ms": (started - submitted) * 1000,
            "service_ms": (finished - started) * 1000,
            "response_ms": (finished - submitted) * 1000,
            "id_and_score_bits_match_version_control": True,
        }

    def append(submitted):
        with lock:
            started = time.perf_counter()
            guard.append(
                np.array(data["labels"][-100:]),
                np.arange(n - 100, n, dtype=np.int64),
                routing="joint_euclidean",
                use_scale=True,
            )
            torch.cuda.synchronize()
            version[0] = 1
            finished = time.perf_counter()
        return {
            "labels": 100,
            "queue_ms": (started - submitted) * 1000,
            "service_ms": (finished - started) * 1000,
            "response_ms": (finished - submitted) * 1000,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = []
        for i in range(32):
            if i == 13:
                append_job = pool.submit(append, time.perf_counter())
            jobs.append(pool.submit(request, i, time.perf_counter()))
        rows = [j.result() for j in jobs]
        append_result = append_job.result()
    guard.packed_index._verify_old_prefixes(before)
    guard.packed_index._validate_write_ranges(before)
    require(
        all(
            a is b
            for a, b in zip(
                cold_chunks,
                guard.refinement_store._chunks[: len(cold_chunks)],
                strict=True,
            )
        )
        and cold_hashes
        == [
            (
                int(c.vectors.data_ptr()),
                hashlib.sha256(c.vectors.numpy().tobytes()).hexdigest(),
            )
            for c in cold_chunks
        ],
        "Original FP16 chunks changed",
    )
    result = {
        "status": "completed",
        "dataset": "lf_amazon131k",
        "configuration": "tiered production packed GPU + FP16 RAM; four routes; K10",
        "policy": "four concurrent client workers; external lock serializes complete query and append operations",
        "scope": "one 32-request burst and one 100-label append; no production SLA or lock-free CUDA concurrency claim",
        "rows": rows,
        "append": append_result,
        "all_predictions_match_version_controls": True,
        "old_hot_prefix_pointer_digest_ledger_and_cold_pointer_digest_checks": True,
        "response_median_ms": float(np.median([r["response_ms"] for r in rows])),
        "response_p95_ms": float(np.percentile([r["response_ms"] for r in rows], 95)),
        "response_p99_ms": float(np.percentile([r["response_ms"] for r in rows], 99)),
        "service_median_ms": float(np.median([r["service_ms"] for r in rows])),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    methods = ("turbo", "fp16", "hnsw")
    parser.add_argument("--methods", choices=methods, nargs="+", default=methods)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Two requests per batch size, no quality sweep",
    )
    parser.add_argument(
        "--queued",
        action="store_true",
        help="Also run the four-client serialized append check",
    )
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a new output file")
    verify_evidence()
    setup_gpu()
    inputs = load_inputs(DATASETS[0], args.data)
    results = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "smoke": args.smoke,
        "dataset": DATASETS[0],
        "methods": {},
    }
    for name in args.methods:
        results["methods"][name] = time_method(name, inputs, args)
        gc.collect()
        torch.cuda.empty_cache()
    if args.queued:
        results["queued"] = queued(inputs)
    with args.output.open("x") as out:
        json.dump(results, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

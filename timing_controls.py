"""Fixed-page Amazon-1.3M bulk append, filtering and batching controls."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments import kdd27_target_free_paged_cuda_backend_v3 as backend
from reproduce import build, load_inputs, require, setup_gpu


def make_index(data, routes=4):
    state = data["calibration"]
    return backend.Fixed65536RoutedResidualPagedCudaIndex(
        768,
        bits=2,
        route_seeds=tuple(map(int, state["route_seeds"][:routes])),
        centers=state["centers"],
        edges=state["edges"],
        rotations=state["rotations"][:routes],
        residual_bases=state["basis"],
        residual_scales=state["residual_steps"],
        device=0,
        query_chunk_size=64,
        encoding_chunk_size=16384,
        verify_immutability_on_append=False,
    )


def part(records, start, stop, routes=4):
    result = {k: v[start:stop] for k, v in records.items()}
    if routes != 4:
        result["route_tags"] = result["route_tags"] % routes
    return result


def bulk_controls(data, records, repetitions):
    n = len(data["labels"])
    prefix = round(0.75 * n)
    rows = []
    for routes in [1, 2, 4]:
        # Each repetition starts from the same old catalog, page capacities
        # and actual fields. Preparation/encoding/validation/audits stay out.
        for profiled in [False, True]:
            samples = []
            for repetition in range(repetitions + 1):
                index = make_index(data, routes)
                backend.append_physical_to_route_pages(
                    index, part(records, 0, prefix, routes), audit_old_prefix=False
                )
                old_manifest = (
                    index._prefix_manifest()
                    if routes == 4 and profiled and repetition == 1
                    else None
                )
                if profiled:
                    index.mapping_wall_ms = 0.0
                result = backend.append_physical_to_route_pages(
                    index, part(records, prefix, n, routes), audit_old_prefix=False
                )
                if old_manifest is not None:
                    index._verify_old_prefixes(old_manifest)
                    index._validate_write_ranges(old_manifest)
                if repetition:
                    samples.append(
                        {
                            "storage_publication_wall_ms": result[
                                "operational_append_wall_ms"
                            ],
                            "id_transfer_and_CPU_mapping_wall_ms": index.mapping_wall_ms
                            if profiled
                            else None,
                            "page_write_visits": result["page_write_visits"],
                        }
                    )
                del index
                gc.collect()
                torch.cuda.empty_cache()
            row = {
                "routes": routes,
                "profiled": profiled,
                "samples": samples,
                "median_storage_publication_wall_ms": float(
                    np.median([s["storage_publication_wall_ms"] for s in samples])
                ),
                "median_id_transfer_and_CPU_mapping_wall_ms": float(
                    np.median(
                        [s["id_transfer_and_CPU_mapping_wall_ms"] for s in samples]
                    )
                )
                if profiled
                else None,
            }
            rows.append(row)
            print("BULK", json.dumps(row), flush=True)
    result = {
        "status": "completed",
        "dataset": "lf_amazon13m",
        "old_labels": prefix,
        "new_labels": n - prefix,
        "fixed_page_capacity": 65536,
        "repetitions": repetitions,
        "warmups_per_condition": 1,
        "rows": rows,
        "scope": "same actual fields and old/new counts; 1/2/4 storage partitions; 4-route unchanged representation; other route tags collapsed only for storage sensitivity",
        "profile_boundary": "per-page ID device-to-host transfer, Python list conversion and location-dictionary loop; includes any wait for preceding GPU writes",
        "measurement_boundary": "original operational storage-publication timer; encoding/staging/validation/old-prefix auditing and global-ID-set update excluded",
        "four_route_old_prefix_pointer_hash_and_suffix_ledger_checked": True,
    }
    return result


def query_controls(data, records, repetitions):
    index = make_index(data)
    backend.append_physical_to_route_pages(index, records, audit_old_prefix=False)
    filters = data["systems"]["filters"]
    system_q = torch.from_numpy(data["systems"]["queries"]).to("cuda")
    system_gpu_filters = torch.from_numpy(filters).to("cuda")
    cohort_q = torch.from_numpy(data["queries"]).to("cuda")
    cases = [
        ("systems512_numpy", system_q, filters, 512),
        ("systems512_cuda", system_q, system_gpu_filters, 512),
        ("same10000_numpy_requests512", cohort_q, data["filters"], 512),
        ("same10000_numpy_request10000", cohort_q, data["filters"], 10000),
    ]
    rows = []
    predictions = {}
    for name, q, f, batch in cases:
        times = []
        backend_times = []
        for repetition in range(repetitions + 1):
            outputs = []
            backend_sum = 0.0
            torch.cuda.synchronize()
            started = time.perf_counter()
            for start in range(0, len(q), batch):
                stop = min(start + batch, len(q))
                r = index.search(
                    q[start:stop], topk=10, excluded_global_ids=f[start:stop]
                )
                backend_sum += r.query_time_ms
                outputs.append(r.indices)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - started) * 1000
            measured = np.concatenate(outputs)
            if name in predictions:
                require(
                    np.array_equal(predictions[name], measured),
                    "Predictions changed between runs",
                )
            else:
                predictions[name] = measured.copy()
            if repetition:
                times.append(elapsed)
                backend_times.append(backend_sum)
        row = {
            "case": name,
            "queries": len(q),
            "request_batch": batch,
            "query_input": "same prestaged FP32 CUDA embeddings",
            "exclusion_format": "CUDA int64" if torch.is_tensor(f) else "NumPy int64",
            "filter_width": f.shape[1],
            "samples_wall_ms": times,
            "samples_backend_wall_ms": backend_times,
            "median_wall_ms": float(np.median(times)),
            "median_QPS": float(len(q) * 1000 / np.median(times)),
        }
        rows.append(row)
        print("QUERY", json.dumps(row), flush=True)
    require(
        np.array_equal(predictions["systems512_numpy"], predictions["systems512_cuda"]),
        "Filters changed predictions",
    )
    require(
        np.array_equal(
            predictions["same10000_numpy_requests512"],
            predictions["same10000_numpy_request10000"],
        ),
        "Batching changed predictions",
    )
    return {
        "status": "completed",
        "dataset": "lf_amazon13m",
        "catalog_labels": len(data["labels"]),
        "page_policy": "fixed65536, four routes, original head-to-tail bank0 state",
        "repetitions": repetitions,
        "warmups_per_case": 1,
        "rows": rows,
        "same_prediction_ids_in_each_pair": True,
        "filter_path_QPS_ratio_numpy_over_cuda": rows[0]["median_QPS"]
        / rows[1]["median_QPS"],
        "batch_QPS_ratio_10000_over_512": rows[3]["median_QPS"] / rows[2]["median_QPS"],
        "boundary": "prestaged GPU query input through CPU candidate IDs; excludes encoder, cold refinement and serialization; NumPy filter plan is inside timer",
        "scope": "paired controls isolate filter format and request batching on new hardware; they do not apportion the original cross-cohort aggregate ratio",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--case", choices=("bulk", "query", "both"), default="both")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(args.repetitions > 0, "Positive repetition count required")
    require(not args.output.exists(), "Use a new output file")
    setup_gpu()
    data = load_inputs("lf_amazon13m", args.data, systems=True)
    packed = build(data).packed_index
    records = backend.physical_records_cuda(
        packed, requested_global_ids=data["systems"]["order"]
    )
    del packed
    gc.collect()
    torch.cuda.empty_cache()
    result = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    if args.case in ("bulk", "both"):
        result["bulk"] = bulk_controls(data, records, args.repetitions)
    if args.case in ("query", "both"):
        result["query"] = query_controls(data, records, args.repetitions)
    with args.output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()

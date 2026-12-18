"""Recompute the Turbo-XML results from saved arrays or from frozen embeddings."""

import argparse
import hashlib
import json
import os
import tempfile
from itertools import pairwise
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / "evidence"
DATASETS = ("lf_amazon131k", "lf_wikiseealso320k", "lf_amazon13m")
WIDTHS = (5, 10, 16, 32)
FAMILY = len(WIDTHS) * len(DATASETS) * 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    require(actual == expected, f"SHA-256 mismatch: {path}")


def verify_evidence():
    for name, expected in read(SAVED / "checksums.json").items():
        verify(SAVED / name, expected)


def id_hash(ids):
    return hashlib.sha256(np.ascontiguousarray(ids, dtype="<i8").tobytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def confirmation_ids(n_test):
    """Regenerate the original static split from global test IDs."""
    exploratory = np.random.default_rng(42).choice(n_test, 10000, replace=False)
    remaining = np.setdiff1d(np.arange(n_test), exploratory)
    return np.sort(
        np.random.default_rng(20260721).choice(remaining, 10000, replace=False)
    )


def route_seeds(bank):
    seeds = []
    for route in range(4):
        tag = f"kdd27-rt-qsr-v2-route-bank|bank={bank}|route={route}"
        digest = hashlib.sha256(tag.encode()).digest()
        seeds.append(int.from_bytes(digest[:8], "little") % (2**31 - 1))
    return seeds


def load_inputs(key, directory=None, systems=False):
    """Fetch only the requested benchmark, or use a local checksummed mirror."""
    spec = read(ROOT / "inputs.json")
    files = {}
    for name in ("workload.npz", "labels.npy", "calibration.npz", "systems.npz"):
        if name == "systems.npz" and not systems:
            continue
        rel = f"{key}/{name}"
        if directory is None:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(
                    spec["repo"], rel, repo_type="dataset", revision=spec["revision"]
                )
            )
        else:
            path = Path(directory) / rel
        verify(path, spec["sha256"][rel])
        files[name] = path
    data = arrays(files["workload.npz"])
    data["labels"] = np.load(files["labels.npy"], mmap_mode="r")
    data["calibration"] = arrays(files["calibration.npz"])
    require(
        np.array_equal(data["calibration"]["route_seeds"], route_seeds(0)),
        "Unexpected bank",
    )
    src = read(SAVED / key / "source.json")
    require(data["labels"].shape == (src["label_count"], 768), "Wrong label matrix")
    require(data["queries"].shape == (10000, 768), "Wrong query matrix")
    require(
        data["filters"].shape[0] == 10000
        and data["filters"].max() < src["label_count"],
        "Invalid exclusions",
    )
    require(
        spec["sha256"][f"{key}/labels.npy"] == src["source_sha256"]["label_embeddings"]
        and spec["sha256"][f"{key}/calibration.npz"] == src["calibration_sha256"],
        "Source pins disagree",
    )
    if systems:
        data["systems"] = arrays(files["systems.npz"])
    return data


def setup_gpu():
    import torch

    from experiments.kdd27_routed_residual_paged_cuda_backend_v2 import require_cuda

    torch.set_num_threads(4)
    require_cuda()
    print(
        f"GPU: {torch.cuda.get_device_name(0)}, PyTorch {torch.__version__}", flush=True
    )


def build(data, audit=False):
    """Replay the original ascending-ID 65,536-row commits."""
    from experiments.kdd27_target_free_paged_cuda_backend_v3 import (
        TieredRoutedResidualPagedCudaIndex,
    )
    from experiments.kdd27_turboguard_v1 import ChunkedRefinementStore, TurboGuardIndex

    state = data["calibration"]
    index = TieredRoutedResidualPagedCudaIndex(
        768,
        bits=2,
        route_seeds=tuple(map(int, state["route_seeds"])),
        centers=state["centers"],
        edges=state["edges"],
        rotations=state["rotations"],
        residual_bases=state["basis"],
        residual_scales=state["residual_steps"],
        query_chunk_size=64,
        encoding_chunk_size=16384,
        verify_immutability_on_append=audit,
    )
    cold = ChunkedRefinementStore(768, storage_dtype="float16", pin_memory=True)
    guard = TurboGuardIndex(index, cold, default_candidate_width=10)
    labels = data["labels"]
    for start in range(0, len(labels), 65536):
        stop = min(start + 65536, len(labels))
        if audit and stop == len(labels):
            old_chunks = list(cold._chunks)
            before = [chunk_signature(c) for c in old_chunks]
        guard.append(
            np.array(labels[start:stop], dtype=np.float32),
            np.arange(start, stop, dtype=np.int64),
            routing="joint_euclidean",
            use_scale=True,
        )
    if audit:
        index._validate_write_ranges([])
        require(
            cold.chunks == len(old_chunks) + 1
            and all(a is b for a, b in zip(old_chunks, cold._chunks))
            and before == [chunk_signature(c) for c in old_chunks],
            "An old FP16 chunk changed during the last append",
        )
        print(
            "Packed append audits and final-append FP16 prefix checks passed.",
            flush=True,
        )
    return guard


def chunk_signature(chunk):
    return (
        chunk.vectors.data_ptr(),
        chunk.global_ids.ctypes.data,
        hashlib.sha256(chunk.vectors.numpy()).digest(),
        hashlib.sha256(chunk.global_ids).digest(),
    )


def reference(data):
    """Independent exhaustive FP32 scoring. Global ID equals the column index."""
    import torch

    def normalize(x):
        t = torch.as_tensor(np.asarray(x), dtype=torch.float32, device="cuda")
        return t / torch.linalg.vector_norm(t, dim=1, keepdim=True).clamp_min_(1e-12)

    # Transfer in chunks to avoid holding two complete catalogs on the GPU.
    y = torch.empty(data["labels"].shape, dtype=torch.float32, device="cuda")
    for start in range(0, len(y), 65536):
        y[start : start + 65536] = normalize(
            np.array(data["labels"][start : start + 65536])
        )
    out = []
    for start in range(0, len(data["queries"]), 128):
        q = normalize(data["queries"][start : start + 128])
        score = q @ y.T
        f = data["filters"][start : start + 128]
        row, col = np.nonzero(f >= 0)
        score[
            torch.as_tensor(row, device="cuda"),
            torch.as_tensor(f[row, col], device="cuda"),
        ] = -torch.inf
        # torch.max returns the first column on ties. Do not rely on topk tie order.
        ids = []
        for _ in range(5):
            best = score.max(dim=1, keepdim=True).indices
            score.scatter_(1, best, -torch.inf)
            ids.append(best)
        out.append(torch.cat(ids, dim=1).cpu().numpy())
    return np.concatenate(out)


def evaluate(ids, truth):
    """Precision, propensity-scored precision and nDCG on aligned query rows."""
    counts = truth["counts"]
    ptr = truth["indptr"]
    labels = truth["indices"]
    require(ids.shape == (len(ptr) - 1, 5), "Expected five IDs per query")
    require((ids >= 0).all() and (ids < len(counts)).all(), "Bad label ID")
    require((np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "Duplicate predictions")
    # The paper uses whole test-target frequencies, including rows outside this cohort.
    c = (np.log(max(int(truth["n_test"]), 2)) - 1) * 2.5**0.55
    weight = 1 + c * (counts + 1.5) ** -0.55
    hits = np.zeros_like(ids, dtype=bool)
    ideal = np.zeros_like(ids, dtype=float)
    for i, pred in enumerate(ids):
        relevant = labels[ptr[i] : ptr[i + 1]]
        hits[i] = (pred[:, None] == relevant[None, :]).any(axis=1)
        w = np.sort(weight[relevant])[::-1][:5]
        ideal[i, : len(w)] = w
    discount = 1 / np.log2(np.arange(2, 7))
    metrics = {}
    for k in (1, 3, 5):
        h = hits[:, :k]
        dcg = (h * discount[:k]).sum(1)
        idcg = np.r_[0.0, discount[:k].cumsum()][np.minimum(np.diff(ptr), k)]
        metrics[f"P@{k}"] = float(h.mean())
        metrics[f"nDCG@{k}"] = float((dcg / np.maximum(idcg, 1e-12)).mean())
        metrics[f"PSP@{k}"] = float(
            (
                (h * weight[ids[:, :k]]).sum(1) / np.maximum(ideal[:, :k].sum(1), 1e-12)
            ).mean()
        )
    return metrics, hits[:, 0]


def upper(n, count):
    return (
        1.0 if count == n else float(beta.ppf(1 - 0.05 / FAMILY, count + 1, n - count))
    )


def passes(miss_bound, harm_bound, refined_p1, fp32_p1):
    return miss_bound <= 0.005 and harm_bound <= 0.005 and refined_p1 >= fp32_p1 - 0.001


def deployment_table(key):
    """Reconstruct the archived common operating points before budgeted replay."""
    from experiments.kdd27_turboguard_v1 import CalibrationRow, RiskCalibrationTable

    common = set(WIDTHS)
    rows = {}
    for dataset in DATASETS:
        old = arrays(SAVED / dataset / "predictions.npz")
        truth = arrays(SAVED / dataset / "targets.npz")
        require(np.array_equal(old["query_ids"], truth["query_ids"]), "Truth alignment")
        fp, correct = evaluate(old["fp32"], truth)
        n = len(correct)
        for width in WIDTHS:
            retained = (old[f"candidate_{width}"] == old["fp32"][:, :1]).any(1)
            ref, predicted = evaluate(old[f"refined_{width}"], truth)
            harms = int((correct & ~predicted).sum())
            if not passes(
                upper(n, int((~retained).sum())), upper(n, harms), ref["P@1"], fp["P@1"]
            ):
                common.discard(width)
            if dataset == key:
                rows[width] = CalibrationRow(width, harms, n)
    return RiskCalibrationTable(
        rows=tuple(rows[w] for w in sorted(common)),
        risk_kind="p1_harm",
        family_size=FAMILY,
        scope=f"{key}, archived full catalog, common widths, 10,000 queries",
        post_hoc=True,
    )


def evaluate_dataset(key, opts):
    src = read(SAVED / key / "source.json")
    truth = arrays(SAVED / key / "targets.npz")
    old = arrays(SAVED / key / "predictions.npz")
    require(np.array_equal(truth["query_ids"], old["query_ids"]), "Truth alignment")
    n = len(old["query_ids"])
    require(
        np.array_equal(confirmation_ids(int(truth["n_test"])), old["query_ids"]),
        "Unexpected query split",
    )
    require(n == 10000 and np.unique(old["query_ids"]).size == n, "Unexpected cohort")
    if opts.gpu:
        from experiments.kdd27_turboguard_v1 import exact_refine_candidates

        data = load_inputs(key, opts.data)
        q, f = data["queries"], data["filters"]
        require(np.array_equal(data["query_ids"], old["query_ids"]), "Query alignment")
    fp = reference(data) if opts.fresh_reference else old["fp32"]
    fp_metrics, correct = evaluate(fp, truth)
    report = {"fp32": fp_metrics, "widths": {}}
    if opts.fresh_reference:
        a, b = fp[:, 0], old["fp32"][:, 0]
        changed = np.flatnonzero(a != b)
        report["reference_top1_changes"] = len(changed)
        report["reference_top5_changed_rows"] = int(
            np.any(fp != old["fp32"], axis=1).sum()
        )
        q64 = q[changed].astype(np.float64)

        def cosine(ids):
            labels = data["labels"][ids[changed]].astype(np.float64)
            return np.sum(labels * q64, axis=1) / (
                np.linalg.norm(q64, axis=1) * np.linalg.norm(labels, axis=1)
            )

        report["reference_max_absolute_cosine_gap"] = float(
            np.max(np.abs(cosine(a) - cosine(b)), initial=0.0)
        )
        print(
            "Maximum FP64 cosine gap between differing FP32 winners:",
            report["reference_max_absolute_cosine_gap"],
        )
        print("FP32 reference winner changes:", len(changed))
    print(key, "FP32 P@1", fp_metrics["P@1"], flush=True)
    if opts.gpu:
        guard = build(data, audit=opts.audit)
        packed = guard.packed_index
        cold = guard.refinement_store
        allocated = int(
            packed.instrumentation()["byte_ledger"]["total_index_allocated_bytes"]
        )
        host = int(cold.accounting()["complete_accounted_bytes"])
    else:
        allocated, host = (src["stored_bytes"][k] for k in ("gpu", "cold"))
    if opts.gpu:
        report["storage_matches_archive"] = (
            allocated == src["stored_bytes"]["gpu"]
            and host == src["stored_bytes"]["cold"]
        )
    raw = 768 * 4 * src["label_count"]
    report["storage"] = {
        "gpu": allocated,
        "cold": host,
        "gpu_factor": raw / allocated,
        "combined_factor": raw / (allocated + host),
    }
    print(
        f"Index MiB {allocated / 2**20:.4f}, cold MiB {host / 2**20:.4f}, "
        f"factors {raw / allocated:.4f} and {raw / (allocated + host):.4f}"
    )
    for row in src["measurements"]:
        k = row["candidate_width"]
        if k not in opts.widths:
            continue
        if opts.gpu:

            def cascade(batch, exclusions, width=k):
                candidate = packed.search(
                    batch, topk=width, excluded_global_ids=exclusions
                )
                final = exact_refine_candidates(
                    batch, candidate.indices, cold, topk=5, device="cuda"
                )
                return candidate, final

            cascade(q[:64], f[:64])
            search, refined = cascade(q, f)
            ids, final = search.indices, refined.indices
            ms = search.query_time_ms + refined.refinement_time_ms
        else:
            ids, final = old[f"candidate_{k}"], old[f"refined_{k}"]
            ms = row["candidate_search_wall_ms"] + row["refinement_wall_ms"]
        require(ids.shape == (n, k), "Width mismatch")
        require(
            (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), "Duplicate candidates"
        )
        require(
            np.all((final[:, :, None] == ids[:, None, :]).any(2)),
            "Non-candidate returned",
        )
        coarse, _ = evaluate(ids[:, :5], truth)
        refined_metrics, predicted = evaluate(final, truth)
        miss = ~(ids == fp[:, :1]).any(1)
        changed = final[:, 0] != fp[:, 0]
        harms = correct & ~predicted
        counts = {
            "candidate_misses": int(miss.sum()),
            "final_top1_mismatches": int(changed.sum()),
            "p1_harmful_queries": int(harms.sum()),
        }
        r = dict(
            counts,
            packed=coarse,
            refined=refined_metrics,
            recall=float(1 - miss.mean()),
            upper={name: upper(n, v) for name, v in counts.items()},
            gains=int((~correct & predicted).sum()),
            compute_qps=n * 1000 / ms,
        )
        r["all_counts_match_archive"] = all(
            row[name] == value for name, value in counts.items()
        )
        if opts.gpu:
            # Prediction arrays above come from the rebuilt index. Only compare after scoring.
            r["candidate_changed_rows"] = int(
                np.any(ids != old[f"candidate_{k}"], axis=1).sum()
            )
            r["refined_changed_rows"] = int(
                np.any(final != old[f"refined_{k}"], axis=1).sum()
            )
            r["candidate_set_changed_rows"] = int(
                np.any(
                    np.sort(ids, axis=1) != np.sort(old[f"candidate_{k}"], axis=1),
                    axis=1,
                ).sum()
            )
            r["refined_top1_changes"] = int(
                (final[:, 0] != old[f"refined_{k}"][:, 0]).sum()
            )
            orig_final, _ = evaluate(old[f"refined_{k}"], truth)
            orig_packed, _ = evaluate(old[f"candidate_{k}"][:, :5], truth)
            r["all_metrics_match_archive"] = (
                refined_metrics == orig_final and coarse == orig_packed
            )
            require(
                all(not np.isin(row, excl).any() for row, excl in zip(ids, f)),
                "Excluded candidate returned",
            )
            if k == 10:
                previous = read(SAVED / "controls.json")["datasets"][key]["rtx5090_k10"]
                r["matches_5090_candidate_order"] = (
                    id_hash(ids) == previous["candidate_ids_sha256"]
                )
                r["matches_5090_final_order"] = (
                    id_hash(final) == previous["refined_ids_sha256"]
                )
            print(
                f"  K={k}  changed sets {r['candidate_set_changed_rows']}, "
                f"changed candidate/final rows {r['candidate_changed_rows']}/{r['refined_changed_rows']}, "
                f"changed final winners {r['refined_top1_changes']}, "
                f"counts match {r['all_counts_match_archive']}, "
                f"metrics match {r['all_metrics_match_archive']}"
            )
        r["passes"] = passes(
            r["upper"]["candidate_misses"],
            r["upper"]["p1_harmful_queries"],
            refined_metrics["P@1"],
            fp_metrics["P@1"],
        )
        if not opts.gpu:
            require(
                all(row[name] == value for name, value in counts.items()),
                f"Count mismatch {key}/{k}",
            )
            rounding = ~miss & changed & (old[f"fp32_refiner_{k}"] == fp[:, 0])
            r.update(
                rounding_losses=int(rounding.sum()),
                rounding_harms=int((rounding & harms).sum()),
                other_contained=int((~miss & changed & ~rounding).sum()),
            )
        report["widths"][k] = r
        print(
            f"  K={k:2}  retention {r['recall']:.4%}  P@1 {refined_metrics['P@1']:.4f}  "
            f"harms {harms.sum()}  upper {r['upper']['p1_harmful_queries']:.5%}",
            flush=True,
        )
        if opts.snapshot and k == 10:
            with tempfile.TemporaryDirectory() as work:
                path = Path(work) / "snapshot"
                guard.configure_calibration(deployment_table(key))
                guard.save_snapshot(path)
                restored = type(guard).load_snapshot(
                    path, packed_index_class=type(packed)
                )
                replay = restored.search(
                    q,
                    topk=5,
                    mode="budgeted",
                    max_top1_regret=0.005,
                    excluded_global_ids=f,
                )
                r["archived_budget_decision"] = replay.metadata["accuracy_budget"]
                require(
                    replay.metadata["candidate_width"] == k
                    and np.array_equal(final, replay.indices)
                    and np.array_equal(
                        refined.scores.view(np.uint32), replay.scores.view(np.uint32)
                    ),
                    "Restored scores or IDs differ",
                )
                del restored
                print(
                    "  Restored budgeted search selected K=10 and matched all IDs and score bits.",
                    flush=True,
                )
                r["snapshot_exact"] = True
    if not opts.gpu:
        report["same_page_containment"] = {
            m: float((old[m] == fp[:, :1]).any(1).mean()) for m in ("pq192", "opq192")
        }
    return report


def systems():
    saved = read(SAVED / "systems.json")
    for flag, value in saved["audit"].items():
        if flag.startswith("all_"):
            require(value is True, f"Failed saved audit: {flag}")
    rows = saved["records"]
    primary = [r for r in rows if r["variant"] == saved["audit"]["primary_variant"]]
    groups = {(r["dataset"], r["arrival_mode"], r["bank"]) for r in primary}
    require(len(groups) == 45 and len(primary) == 225, "Incomplete session log")
    for g in groups:
        subset = [
            r for r in primary if (r["dataset"], r["arrival_mode"], r["bank"]) == g
        ]
        require(
            sorted(r["active_fraction"] for r in subset) == [0.1, 0.25, 0.5, 0.75, 1.0],
            "Missing checkpoint",
        )
    for r in primary:
        require(
            np.isclose(512000 / r["wall_ms"], r["wall_qps"]), "Inconsistent query time"
        )
        require(r["old_bytes_rewritten_this_append"] == 0, "Old bytes rewritten")
    verified = int(sum(r["old_prefix_bytes_verified_this_append"] for r in primary))
    result = {"sessions": len(groups), "verified_bytes": verified, "layouts": {}}
    result["full_fixed"] = {}
    for key in DATASETS:
        full = [r for r in primary if r["dataset"] == key and r["active_fraction"] == 1]
        require(len(full) == 15, "Incomplete full-catalog sample")
        result["full_fixed"][key] = {
            name: float(np.median([r[name] for r in full]))
            for name in (
                "wall_qps",
                "page_count",
                "physical_resident_vram_bytes",
                "fragmentation_percent_allocated_record_bytes",
                "end_to_end_append_cuda_ms",
            )
        }
    for v in sorted({r["variant"] for r in rows}):
        subset = [
            r for r in rows if r["variant"] == v and r["dataset"] == "lf_amazon13m"
        ]

        def median(metric, fraction=None, unit=1, group=subset):
            values = [
                r[metric]
                for r in group
                if (
                    r["active_fraction"] == fraction
                    if fraction is not None
                    else r["active_fraction"] > 0.1
                )
            ]
            return float(np.median(values) / unit)

        result["layouts"][v] = {
            "early_GiB": median("physical_resident_vram_bytes", 0.1, 2**30),
            "final_GiB": median("physical_resident_vram_bytes", 1, 2**30),
            "copied_GiB": median("old_bytes_rewritten_cumulative", 1, 2**30),
            "bulk_ms": median("storage_only_append_wall_ms"),
            "qps": median("wall_qps", 1),
        }
    n = read(SAVED / "lf_amazon13m" / "source.json")["label_count"]
    active = [round(n * f) for f in (0.1, 0.25, 0.5, 0.75, 1.0)]
    capacity = active[0]
    copies = 0
    for old, new in pairwise(active):
        if new > capacity:
            copies += old * 219
            capacity = max(new, 2 * capacity)
    geom = next(
        row for name, row in result["layouts"].items() if name.startswith("geometric")
    )
    require(geom["copied_GiB"] == copies / 2**30, "Geometric copy count mismatch")
    print(
        f"Saved fixed-page logs: {len(groups)} sessions, zero old bytes rewritten, {verified / 2**30:.3f} GiB verified"
    )
    return result


def timings():
    summary = {}
    for method, rec in read(SAVED / "timings.json").items():
        summary[method] = {}
        for row in rec["latency"]:
            samples = row["samples_ms"]
            require(len(samples) == row["repetitions"], "Missing timing samples")
            pct = np.percentile(samples, [50, 95, 99])
            require(
                np.allclose(pct, [row[k] for k in ("median_ms", "p95_ms", "p99_ms")]),
                "Timing mismatch",
            )
            summary[method][row["batch"]] = dict(
                zip(("median_ms", "p95_ms", "p99_ms"), pct.tolist())
            )
    query = {}
    for row in read(SAVED / "query.json")["rows"]:
        qps = float(row["queries"] * 1000 / np.median(row["samples_wall_ms"]))
        require(np.isclose(qps, row["median_QPS"]), "Filter control mismatch")
        query[row["case"]] = qps
    summary["filter_and_batch_qps"] = query
    bulk = {}
    for row in read(SAVED / "bulk.json")["rows"]:
        samples = row["samples"]
        ms = float(np.median([x["storage_publication_wall_ms"] for x in samples]))
        require(
            np.isclose(ms, row["median_storage_publication_wall_ms"]),
            "Bulk control mismatch",
        )
        if not row["profiled"]:
            bulk[row["routes"]] = ms
        elif row["routes"] == 4:
            summary["profiled_map_fraction"] = (
                float(
                    np.median(
                        [x["id_transfer_and_CPU_mapping_wall_ms"] for x in samples]
                    )
                )
                / ms
            )
    summary["unprofiled_bulk_ms"] = bulk
    return summary


def controls():
    data = read(SAVED / "controls.json")
    out = {}
    for key in DATASETS:
        rows = [r for r in data["prefix_quality"] if r["dataset"] == key]
        require(
            len({(r["arrival_mode"], r["fraction"]) for r in rows}) == 15,
            "Incomplete growth controls",
        )
        groups = [r for r in data["subcohorts"] if r["dataset"] == key]
        require(len(groups) == 4, "Incomplete subcohorts")
        gap = max(
            abs(m["refined"][name] - m["FP32"][name])
            for m in (r["metrics"] for r in groups)
            for name in m["FP32"]
            if name in {"P@3", "P@5", "PSP@3", "PSP@5", "nDCG@3", "nDCG@5"}
        )
        out[key] = {
            "minimum_prefix_retention": min(x["candidate_retention"] for x in rows),
            "maximum_prefix_harm": max(x["refined"]["harmful_queries"] for x in rows),
            "maximum_subgroup_gap": gap,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-paper",
        action="store_true",
        help="Fail on a mismatch in candidate sets, top five, counts, metrics or index bytes",
    )
    parser.add_argument(
        "--gpu", action="store_true", help="Rebuild the index and run CUDA searches"
    )
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--widths", type=int, choices=WIDTHS, nargs="+", default=WIDTHS)
    parser.add_argument(
        "--fresh-reference",
        action="store_true",
        help="Also rerun exhaustive FP32 scoring on CUDA",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="Audit packed prefixes on append and FP16 chunks on the final append",
    )
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Save, reload and compare budgeted search against all K=10 scores and IDs",
    )
    parser.add_argument(
        "--data", type=Path, help="Local directory with pinned dataset subfolders"
    )
    parser.add_argument(
        "--output", type=Path, help="New JSON report (must not already exist)"
    )
    args = parser.parse_args()
    if not args.gpu and (
        args.data or args.fresh_reference or args.snapshot or args.audit
    ):
        parser.error("Input, audit, reference and snapshot options require --gpu")
    if args.snapshot and 10 not in args.widths:
        parser.error("--snapshot requires width 10")
    if args.check_paper and (not args.gpu or args.fresh_reference):
        parser.error("--check-paper requires --gpu and the archived FP32 comparator")
    if args.output:
        require(not args.output.exists(), "Use a new report file")
    verify_evidence()
    print("Predictions and byte counts:", "rebuilt on GPU" if args.gpu else "archived")
    print(
        "FP32 comparator:", "recomputed on GPU" if args.fresh_reference else "archived"
    )
    results = {
        "saved_systems": systems(),
        "saved_timings": timings(),
        "saved_controls": controls(),
        "datasets": {},
        "predictions": "CUDA replay" if args.gpu else "saved",
        "reference": "fresh" if args.fresh_reference else "saved",
    }
    if args.gpu:
        setup_gpu()
    for key in args.dataset:
        results["datasets"][key] = evaluate_dataset(key, args)
    if args.gpu:
        import torch

        results["device"] = torch.cuda.get_device_name(0)
        results["torch"] = torch.__version__
    if set(args.dataset) == set(DATASETS) and set(args.widths) == set(WIDTHS):
        passing = [
            w
            for w in WIDTHS
            if all(r["widths"][w]["passes"] for r in results["datasets"].values())
        ]
        results["smallest_passing_width"] = min(passing, default=None)
        print("Smallest common passing width:", results["smallest_passing_width"])
    if args.check_paper:
        results["paper_check_passed"] = all(
            record["storage_matches_archive"]
            and all(
                row["all_counts_match_archive"]
                and row["all_metrics_match_archive"]
                and not row["candidate_set_changed_rows"]
                and not row["refined_changed_rows"]
                for row in record["widths"].values()
            )
            for record in results["datasets"].values()
        )
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(results, f, indent=2, allow_nan=False)
            f.write("\n")

    if args.check_paper:
        require(
            results["paper_check_passed"],
            "A result differs. Inspect the reported changes.",
        )
        print("Paper check passed for selected benchmarks and widths.")


if __name__ == "__main__":
    main()

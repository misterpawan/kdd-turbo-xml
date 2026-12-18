"""Independently audit the archived FP32 winners by a chunked, exhaustive CPU scan."""

import argparse
import json
from pathlib import Path

import numpy as np

from reproduce import DATASETS, SAVED, arrays, load_inputs, require, verify_evidence


def check(key, directory):
    data = load_inputs(key, directory)
    excluded = data["filters"]
    queries = data["queries"]
    labels = data["labels"]
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    n = len(queries)
    top = np.full(n, -np.inf, np.float32)
    ids = np.zeros(n, np.int64)
    rows, cols = np.nonzero(excluded >= 0)
    filtered = excluded[rows, cols]
    # Visit global IDs in increasing order and retain the earlier ID on exact ties.
    for start in range(0, len(labels), 16384):
        x = labels[start : start + 16384]
        x = x / np.linalg.norm(x, axis=1, keepdims=True)
        scores = queries @ x.T
        mask = (filtered >= start) & (filtered < start + len(x))
        scores[rows[mask], filtered[mask] - start] = -np.inf
        idx = scores.argmax(axis=1)
        values = scores[np.arange(n), idx]
        take = values > top
        top[take] = values[take]
        ids[take] = idx[take] + start

    require(np.isfinite(top).all(), "Invalid exhaustive scores")
    archived = arrays(SAVED / key / "predictions.npz")
    require(
        np.array_equal(archived["query_ids"], data["query_ids"]), "Query IDs differ"
    )
    fp = archived["fp32"][:, 0]

    # Re-evaluate the two winners with the original inputs at higher precision.
    def cosine(indices):
        q = data["queries"].astype(np.float64)
        y = labels[indices].astype(np.float64)
        return np.sum(q * y, axis=1) / (
            np.linalg.norm(q, axis=1) * np.linalg.norm(y, axis=1)
        )

    diff = np.abs(cosine(fp) - cosine(ids))
    return {
        "queries": n,
        "winner_disagreements": int((fp != ids).sum()),
        "maximum_absolute_cosine_gap": float(diff.max()),
        "gaps_above_1e-6": int((diff > 1e-6).sum()),
        "excluded_archived_winners": int((fp[rows] == filtered).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, nargs="+", default=DATASETS)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(not args.output or not args.output.exists(), "Use a new report file")
    verify_evidence()
    reports = {}
    for key in args.dataset:
        reports[key] = check(key, args.data)
        print(key, reports[key], flush=True)
    if args.output:
        with args.output.open("x") as f:
            json.dump(reports, f, indent=2, allow_nan=False)
    require(
        all(
            r["gaps_above_1e-6"] == r["excluded_archived_winners"] == 0
            for r in reports.values()
        ),
        "Check the reported gaps and exclusions",
    )


if __name__ == "__main__":
    main()

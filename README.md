# Turbo-XML

**Turbo-XML: Zero-Retraining Online Extreme Classification with Data-Oblivious Quantization**
Pawan Kumar, KDD 2027 · [Paper DOI](https://doi.org/10.1145/3862868.3871098) · [Frozen inputs](https://huggingface.co/datasets/misterpawan/turbo-xml-kdd27/tree/3eac380ce3627d356e0e7f10bd086cf31db89d3d)

This release reproduces the main label-index results from frozen DEXML embeddings. It includes the packed CUDA/Triton scorer, tiered and fixed GPU pages, FP16 host refinement, risk calculations, recovery checks and request timers. The encoder and quantizer state stay fixed during insertion. The original state was calibrated on an initial label prefix and 4,000 separate queries.

## 1. Check the published measurements offline

Use Python 3.12. Run commands from the repository root. Choose a new filename for each output report.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --output saved.json
```

This requires only NumPy and SciPy. It verifies the evidence hashes and regenerates the query split. It scores saved rankings against the sparse targets, recomputes 36 simultaneous bounds and the smallest passing width, checks physical append counters across 225 saved checkpoints, and recomputes latency percentiles from request samples. The JSON separates historical measurements from live inference.

| Catalog | Labels | FP32 P@1 | K=10 containment | Refined P@1 | Harms / 10,000 | Upper harm | GPU MiB | Host MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Amazon-131K | 131,073 | 0.4231 | 99.95% | 0.4236 | 3 | 0.126% | 43.16 | 193.00 |
| Wiki-320K | 312,330 | 0.1802 | 99.99% | 0.1806 | 2 | 0.108% | 118.09 | 459.90 |
| Amazon-1.3M | 1,305,265 | 0.4674 | 99.78% | 0.4672 | 6 | 0.176% | 295.22 | 1,921.97 |

The GPU ratio compares 3,072 FP32 vector bytes per label with all allocated packed pages, including IDs, unused rows and frozen GPU tensors. It ranges from 7.75× to 12.95×. Charging the full host FP16 vectors and lookup IDs gives 1.58× to 1.72×. Both exclude host bookkeeping, encoder weights and temporary search memory. Fixed-page system results use a separate layout. The 8.521 GiB audit total sums prefix bytes checked over time, including repeated checks of earlier rows.

## 2. Rebuild and search the index

The tested GPU environment uses Linux x86-64, Python 3.12.3, a CUDA 12.8 compatible NVIDIA driver, PyTorch 2.11.0+cu128, Triton 3.6.0 and an RTX 5090. The requirements also install the Hugging Face client and CPU Faiss. The first run downloads only the selected inputs and compiles Triton kernels. It requires a working C compiler. All three input folders together need about 5.12 GiB of cache. Pinned host memory holds the FP16 store and temporary snapshots need extra disk space.

```bash
python -m pip install -r requirements-gpu.txt
python reproduce.py --gpu --dataset lf_amazon131k --widths 10 --audit --snapshot --check-paper --output amazon.json
python reproduce.py --gpu --widths 10 --audit --check-paper --output three.json
```

The first run appends the smaller catalog. It checks the packed addresses, digests and write ranges and verifies the old FP16 chunks and IDs during the last append. It rebuilds the calibration table from the archived outcomes across all catalogs, saves and reloads a temporary snapshot, and runs budgeted search after restart. The selected width, all 10,000 returned top-five ID rows and all score bits must agree with the live K=10 search. The second run covers all three datasets. The GPU path computes every candidate and refined ranking from the frozen inputs. It uses the original FP32 comparator to measure changes against the same target as the paper.

`--check-paper` requires matching candidate **sets**, ordered final IDs, packed and refined task metrics, miss/mismatch/harm counts and byte totals. A difference produces a nonzero exit after the JSON report is written. The report separately counts candidate order changes and compares the K=10 ID hashes with the original RTX 5090 control. Timing is excluded from this equality test. For a diagnostic run on a different stack or across all four widths, use `python reproduce.py --gpu --output widths.json` and inspect the differences.

### Verify the FP32 comparator independently

```bash
python -m pip install huggingface_hub==1.33.0
python check_reference.py --output independent.json
python reproduce.py --gpu --dataset lf_amazon131k --widths 10 --fresh-reference --output fresh.json
```

The first script only needs the CPU dependencies and Hugging Face client. It scores every eligible label in blocks on the CPU, checks for excluded winners, and compares each selected pair in FP64. It counts ID disagreements and fails on excluded archived winners or a cosine gap above 1e-6. This diagnostic tolerance is separate from the task risk budget. The second script requires the GPU environment and uses a newly computed exhaustive FP32 GPU top five in the quality calculations.

Floating-point reduction order can change near ties. For example, on the validation RTX 5090, recomputing the full FP32 scan on Amazon-131K changed 78 winning IDs. The largest original top-two margin on those rows was 2.39e-7 or less. This yielded reference P@1 of 0.4234 and four harms, while refined P@1 remained 0.4236. The archived comparator gives 0.4231 and three harms. Changing the reference changes the question being measured. The saved 5090 endpoint run and original RTX PRO 6000 run differ in candidate order on 1, 0 and 8 rows at K=10, respectively, with identical sets and identical final top-five rows. Cross-platform bitwise equality is not assumed.

The RTX 5090 validation run rebuilt all four widths. The table counts queries with a changed candidate **set** and a changed ordered final top five, in that order. Each cell covers 10,000 queries against the original RTX PRO 6000 rankings.

| Dataset | K=5 | K=10 | K=16 | K=32 |
|---|---:|---:|---:|---:|
| Amazon-131K | 0 / 0 | 0 / 0 | 0 / 0 | 2 / 0 |
| Wiki-320K | 0 / 0 | 0 / 0 | 2 / 0 | 3 / 0 |
| Amazon-1.3M | 1 / 1 | 0 / 0 | 2 / 0 | 4 / 0 |

All refined winners, packed and refined task metrics and error counts matched using the archived FP32 comparator. The strict check passes at K=10. It correctly flags the changed sets when run across all widths.

### Inputs and provenance

`inputs.json` pins [dataset revision 3eac380](https://huggingface.co/datasets/misterpawan/turbo-xml-kdd27/tree/3eac380ce3627d356e0e7f10bd086cf31db89d3d) and SHA-256 for each downloaded file. For offline use, add `--data /path/to/snapshot` pointing to the parent of the following folders. No private paths or access tokens are required.

| Dataset argument | Original DEXML checkpoint |
|---|---|
| `lf_amazon131k` | [AmazonTitles-131K, 3ca1416](https://huggingface.co/quicktensor/dexml_lf-amazontitles-131k/tree/3ca1416e4974aec0622dc3454e408f84238605cd) |
| `lf_wikiseealso320k` | [Wikipedia-500K, 43099cd](https://huggingface.co/quicktensor/dexml_lf-wikipedia-500k/tree/43099cdeb39d87afebc236474e30883f57f837fb), used across domains |
| `lf_amazon13m` | [AmazonTitles-1.3M, 4b6e9a6](https://huggingface.co/quicktensor/dexml_lf-amazontitles-1.3m/tree/4b6e9a6ee044c8b5f93513aacd3e37dab82b44aa) |

`labels.npy` contains FP32 label embeddings in global ID order. `workload.npz` contains the 10,000 FP32 queries, their original IDs and exclusions padded with −1. `calibration.npz` contains the four rotations, their seeds, scalar levels and edges, shared residual basis and coefficient steps. The extra `systems.npz` for Amazon-1.3M provides the fixed-page order, 512 queries and exclusions. These files are sufficient to rebuild the index. The DEXML weights are linked for provenance.

## 3. Request and insertion timings

```bash
python benchmark.py --methods turbo --smoke --output smoke.json
python benchmark.py --queued --output latency.json
python timing_controls.py --output controls.json
```

- `benchmark.py` times Amazon-131K from host embeddings and exclusions through final CPU IDs and scores, including RAM lookup when needed, required transfers, ranking and synchronization. It compares Turbo with a full-vector FP16 scan and a 16-thread Faiss HNSW32 CPU index (construction breadth 200, search breadth 512). HNSW adds incremental blocks through 10%, 25%, 50%, 75% and 100%. The insertion timer includes normalization. Parallel HNSW construction can vary. The default benchmark uses three warm-ups and 200/200/100/100/30 sampled requests at batch sizes 1/8/32/64/512 from the first 512 queries, and reports JSON serialization separately. The optional four-client check serializes operations around a 100-label append. The smoke mode only exercises batches one and eight twice each. Use an idle machine for performance comparisons.
- `timing_controls.py` measures Amazon-1.3M with a fixed 65,536-row layout. `--case bulk` compares one, two and four storage partitions for the same 326,316 incoming rows and separately profiles the wait, ID transfer and CPU location map. `--case query` compares CUDA and NumPy exclusions on 512 queries, then batches of 512 and 10,000 on one 10,000-query cohort. The paired rankings must match.
- The original RTX PRO 6000 system measurements use pre-staged queries through packed CPU return. The cascade compute rate adds transfer, scoring, sorting and synchronization **after** refinement preparation and host lookup. Final CPU copies follow that interval. The historical large-batch rates and the RTX 5090 complete-request timings use different workloads and measurement boundaries. Encoder inference, queues, audit work and persistence are outside query timings.

## Seeds, calibration and scope

- NumPy's default generator samples 10,000 exploratory test IDs without replacement with seed 42. A separate generator with seed 20260721 selects 10,000 from the remainder. Both lists are sorted. The verifier regenerates the second split and checks every ID.
- The cascade uses head-to-tail bank 0, arrival seed 17. Its rotation seeds are 1779136622, 1061771848, 1435228090 and 1979923688. For bank `b` and route `r` (zero based), take the first eight SHA-256 bytes of `kdd27-rt-qsr-v2-route-bank|bank=b|route=r`, interpret as unsigned little endian, and reduce modulo 2³¹−1. `route_seeds()` implements the exact substitution. Frozen arrays avoid differences from refitting on another machine.
- The fixed-page study paired banks 0 through 4 with seeds 17, 43, 101, 127 and 2027 under random, head-to-tail and cluster-block arrival. Each of the 45 sessions contains five checkpoints. Its allocator probe used seeds 314159 for records, 270722 for queries and 2027 for routes. Systems role allocation permuted eligible test IDs with NumPy PCG64, using the first eight SHA-256 bytes of `kdd27-immutable-packed-systems-v3|dataset` with the dataset argument substituted, interpreted little endian modulo 2⁶³−1. The first 4,000 queries calibrate the basis, with a separate 512-query workload. Levels, bin edges and residual steps use only the initial 10% arrival prefix.
- The tiered build appends in global ID order in groups of 65,536, encoding 16,384 rows at a time. Each route uses two 32,768-row pages then 65,536-row pages. Score chunks contain up to 64 queries. Ties prefer the smaller global ID. The packed scorer stores IDs as int64 and accepts unique nonnegative IDs below 2³⁰. The scorer disables TF32 and requests deterministic PyTorch operations.
- We test K in {5, 10, 16, 32}. Bonferroni-adjusted one-sided Clopper–Pearson bounds cover three events across four widths and three datasets. The smallest common passing width is 10. Miss and P@1-harm upper bounds must both be at most 0.5%, with refined P@1 at least FP32 P@1 minus 0.001. The same full catalogs and queries were used to select and report the width. The 512-query growth checks are descriptive. PSP uses whole test-target counts with A=0.55 and B=1.5. Tail subsets use training frequency.
- `evidence/` contains the per-query IDs, sparse target rows and frequencies, source hashes, historical checkpoint counters and timing samples. `controls.json` contains additional growth, subgroup, ablation, sequential-page, recovery and queued-run summaries. Matched-page PQ/OPQ containment is recomputed from per-query candidates. On Amazon-1.3M the matched-page PQ/OPQ rates are 99.49%/99.75% and the sequential controls are 99.51%/99.78%. The full 45-session harness, model training and fitting of all auxiliary controls are outside this compact release.

The original systems and cascade runs used an RTX PRO 6000 Blackwell, PyTorch 2.12.1+cu130 and Triton 3.7.1. The request controls used an RTX 5090 with PyTorch 2.11.0+cu128. Saved measurements describe their original environments.

The source code uses the [Apache 2.0 license](LICENSE). Please observe the upstream [benchmark](http://manikvarma.org/downloads/XC/XMLRepository.html) and model terms and cite [DEXML](https://openreview.net/forum?id=dNe1T0Ahby) when using its representations.

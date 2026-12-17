# Screening lightweight MDS matrices under a synthesis budget

The study compares ten ranking methods on five configurations. Each method ranks the same pool of 1,000 matrices with a shared key for breaking ties. The main outcome is the lowest Paar1 gate count among the first ten candidates. The full pool supplies the reference minimum for measuring retrieval. Paar1 and bounded Paar2 give costs of realizable circuits without certifying global optimality.

## Run from source

Use Python 3.14 and a C++17 compiler on macOS or Linux. All candidates, exclusions, splits, features, models and synthesis labels are generated locally. The checkout needs no data downloads, saved selections or trained weights.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -u run.py all
```

The runner executes notebooks 01–09 in order, displays tqdm progress and writes only to `runs/journal/` for study outputs. Set `MDS_JOBS` before the first run to change the worker count, which defaults to at most six. On macOS, `caffeinate -i python -u run.py all` keeps the host awake.

A clean checkout starts at candidate generation. Repeat the command after an interruption to resume. To start over after a run, move `runs/journal/` out of the way first. A change to the code, compiler, dependencies or protocol requires a fresh directory. Generated data, checkpoints, compiled tools, executed notebooks and archives stay outside Git.

| Stage | Output |
|---|---|
| 01 | Candidates, MDS checks, feature vectors and split counts |
| 02–03 | Feature ablations, ranked pools, development calibration and the independent Cauchy audit inputs |
| 04 | Timings on nested candidate lists and checksums of scores before test synthesis |
| 05–06 | Full-pool Paar1 evaluation, Cauchy reference checks and shortlist synthesis timings |
| 07 | Direct XOR tie analysis and circuit checks for reference matrices and selected winners |
| 08 | Paired statistics and Figures 1–2 for all five configurations |
| 09 | Bounded Paar2 comparison and Tables 1–11 |

Stage 08 writes `e1_e9_paar1.zip`. Stage 09 writes `e1_e9_tables.zip` for the compact report and `e1_e9_complete.zip` for all results and circuits. Each archive has a SHA-256 checksum. The figures in `results/figures/` include vector PDF and SVG, 600 dpi PNG, input tables and captions. The manuscript tables are in `results/tables/`.

To regenerate the tables and figures from either final archive, extract it and run

```sh
python src/report.py /path/to/extracted/results --out rebuilt
```

## Experimental units

Counts below are **per polynomial**. Each row has two polynomial representations in the indicated polynomial basis. Pool comparisons stay within a representation and word size.

| Construction | Matrix | Word bits | Moduli in hex | Train | Dev | Test | Test pools per modulus |
|---|---|---:|---|---:|---:|---:|---:|
| Involutory Hadamard | 8×8 | 8 | 11b, 1c3 | 20,000 | 10,000 | 100,000 | 100 |
| Left circulant | 8×8 | 8 | 11b, 1c3 | 20,000 | 10,000 | 100,000 | 100 |
| Hadamard–Cauchy (HC) | 8×8 | 8 | 11b, 1c3 | 7,811 | 1,000 | 3,000 | 3 |
| Cauchy | 4×4 | 4 | 13, 19 | 10,000 | 3,000 | 10,000 | 10 |
| Cauchy | 4×4 | 8 | 11b, 1c3 | 20,000 | 10,000 | 100,000 | 100 |

The main cohorts contain 849,622 matrices. The unfiltered distribution audit adds four independent 1,000-draw lists. Every coefficient takes two hex characters, including four-bit elements. Rows are concatenated in row-major order. Binary maps are 16×16, 32×32 or 64×64 with the low bit first. The C++ validator checks every nonempty square minor. Independent Python expansion checks selected circuits by propagating symbolic input masks through the straight-line program.

## What is reproduced

* **Hadamard** follows [Sim et al., Lightweight MDS Involution Matrices, §§4.1 and 5.2](https://eprint.iacr.org/2015/258). Enumerate distinct nonzero coefficients by multiplication cost, require row XOR one and use at most 30 representatives per set. The first MDS representative is retained. The stream must recover the published 0x1c3 coefficient set at row cost 46.
* **Circulant** follows [Liu and Sim, Lightweight MDS Generalized Circulant Matrices, §5.1 and Table 4](https://www.iacr.org/archive/fse2016/97830097/97830097.pdf#page=16). Use the left-circulant subclass, five multiplicity types and affine index representatives. Check the 0x1c3 type 0–4 minima of 42, 35, 33, 32 and 30 and the 0x11b type 4 minimum of 35 before selecting the study cohorts. Use the paper rows for circuit comparisons since equivalent representatives may have different tie-breaking outcomes.
* **HC** uses [Sim et al., Algorithm 1 and Table 1](https://eprint.iacr.org/2015/258.pdf#page=9). Generate a three-dimensional binary subspace S and a point z outside it. Invert each element of z + S and normalize by the inverse XOR sum. The Hadamard indexing preserves the binary order. For exhaustive coverage, rescale by the inverse of z so that z becomes one. This factor cancels in normalization. Enumerating RREF bases gives 97,155 subspaces, 94,488 avoiding one and 11,811 distinct normalized unordered row sets, each encountered eight times. Preserve a valid ordering for each representative. The published HC set must occur. A second, seeded subspace sampler generates 8,000 signatures per field. These signatures and the published reference stay outside the test pools. The enumeration and partition are study choices.
* **Cauchy** follows [Kranz et al., Shorter Linear Straight-Line Programs for MDS Matrices, Definition 3, §4.2 and Table 4](https://ko.stoffelen.nl/papers/tosc2017i4-slpmds.pdf#page=14) and the authors’ [Sage definitions of cauchy, field2bin and naive_xor_count](https://github.com/rub-hgi/shorter_linear_slps_for_mds_matrices/blob/1de21b4ea01676c1bb8fb6632a7358884911e952/code.sage). Sample eight distinct field elements uniformly without replacement, allowing zero. Use the first four as X and the rest as Y. Entry i,j is the reciprocal of the XOR of X[i] and Y[j]. There is no diagonal scaling. Use the ordinary four-bit and eight-bit constructions, excluding the separate subfield-lift experiment. Retain the defining elements in each export.

The articles provide constructions and reference results. The extended ML splits, additional polynomial representations, random seeds, budgets and models belong to this study. The original random draws are unavailable in the cited material. An independent 1,000-draw audit per Cauchy modulus preserves the sampling distribution with no deduplication. The main ML generator excludes those groups and keeps one representative modulo independent row and column permutations, common XOR translation and transposition. This conditioning matters especially at four bits. Scalar-equivalent sets may remain distinct.

For the unfiltered Cauchy audit, uniform ordered sampling makes each entry marginally uniform over nonzero field elements. Each multiplication-map column is then uniform over nonzero bit vectors. The resulting expected Direct count is 120.53 for four bits and 482.01 for eight bits, independent of the polynomial. Table 4 reports 120.7 and 454.1 respectively. The eight-bit mean is an unresolved discrepancy. Table 11 shows both observed means alongside the published mean.

## Candidate selection

Within each eight-bit modulus the generator processes Hadamard first and left circulant second. It tracks published examples, reserved HC signatures, coefficient multisets and cross-ratio histograms across both streams. The histogram is a conservative grouping rule. Each stream skips a prefix of 100,000 new signatures, then retains 130,000 candidates with both a new signature and a new coefficient multiset. The code rebuilds the exclusions directly from the generators and fixed seeds. All splits precede model fitting and test synthesis.

## Ranking and evaluation

* **Direct XOR** is the traditional baseline. It ranks by increasing binary weight minus the number of outputs, following the naive XOR count in the [reference implementation of Kranz et al.](https://github.com/rub-hgi/shorter_linear_slps_for_mds_matrices/blob/1de21b4ea01676c1bb8fb6632a7358884911e952/code.sage).
* **OCSVM, Deep SVDD, Isolation Forest, QCAD, LOF, Directional, COPOD and ECOD** use no synthesis labels. The core features are binary weight, matching gain, peak and upper-tail overlap, conflict rate and Jaccard dispersion. Directional uses one-sided neighbor distances. The feature study compares density, reuse and core inputs for six detectors.
* **Adaptive** is a calibrated hybrid. A development-only grid search uses Paar1 costs to choose how much conditional tail evidence to mix into the Direct ranking. A zero weight recovers the baseline.
* Five seeds select up to 8,192 training examples per replicate. The five budgets allow 1, 5, 10, 50 or 100 synthesis calls per 1,000 candidates. The tie analysis compares the fixed ordering with the exact expectation over uniform draws without replacement and the best possible tie resolution.
* Paired comparisons average seeds within each pool. A negative difference in gate count favors the named method over Direct. The analysis uses polynomial-stratified bootstrap intervals, two-sided sign flips and Holm adjustment over 45 primary contrasts. HC has six pools. Regrouping the same HC candidates into 30 pools of 200 is a sensitivity check.
* A separate analysis uses bounded Paar2 on the union of all ten-candidate shortlists for seed 619 and eight reference matrices. Each search visits at most 4,096 states. The output records whether the search finished within the bound. The 45 shortlist contrasts receive a separate Holm adjustment.

The comparisons describe these generated pools, representations and budgets. The four unfiltered Cauchy lists serve only as distribution checks.

# ML screening of lightweight MDS diffusion layers

This standalone artifact ranks matrices under a fixed circuit-synthesis budget. Direct XOR is the only traditional ranking baseline. All ten rankers receive the same candidate IDs and deterministic tie keys. The primary endpoint is the mean of the lowest verified Paar1 cost reached with ten calls per 1,000 candidates. Bounded Paar2 synthesis checks the stability of the shortlist. BP is optional and disabled by default. These costs describe realizable circuits. They do not certify minimum circuit complexity.

## Reproduce

Use Python 3.14, a C++17 compiler and a POSIX host. From this directory on macOS run

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
caffeinate -i python -u run.py all 2>&1 | tee -a e1_e9_v2.log
```

On Linux omit caffeinate. The runner executes the nine numbered notebooks in order, shows tqdm, saves executed notebooks, locks one process per output directory and resumes completed stages. Repeat the last command after interruption. Use `python run.py 09` for the synthesis stage alone after 08. Code, dependency, compiler or protocol changes require a fresh output directory. Keep the existing directory as a backup.

The default run has bp_scope set to off. It skips BP compilation, the BP comparison to Kranz, the shortlist BP pass and full-pool BP. Run all nine notebooks to include the bounded Paar2 comparison. The default MDS_PAAR2_NODES is 4096 states per candidate. The exported traversal flags indicate truncation. Results apply to this computational budget. MDS_JOBS controls concurrency and defaults to at most six workers.

Outputs are under `runs/five_cohorts/e1_e9_no_bp/`. Stage 08 writes `e1_e9_paar1.zip` with the primary results and figures. Stage 09 writes `e1_e9_tables.zip` with summary tables and figures, and `e1_e9_no_bp.zip` with all results and verified circuits. Archives have SHA-256 sidecars. This run directory is separate from earlier versions. Existing checkpoints in `runs/e1_e9/` remain untouched. A previous process already executing BP will continue until stopped.

Optional extensions use separate directories. Set MDS_BP_SCOPE to union or pool before the first stage only if BP is explicitly required. Both modes add the four-bit Table 4 audit and shortlist BP. Pool additionally synthesizes the entire main test set without a timeout. The only BP claims supported by the default run are clearly attributed published values. Report the absence of BP validation as a limitation.

## Manuscript figures

The stage 08 notebook renders three English-language figures in `results/figures/`. Use the vector PDFs at 178 mm width. SVG and 600 dpi PNG files, source CSV tables, input digests and draft captions accompany them. Figure 1 shows all nine ML models against Direct XOR. Figure 2 compares minimum-hit probabilities at five budgets. Figure 3 presents paired effects and pointwise uncertainty alongside multiplicity-adjusted tests. Figures 2 and 3 highlight Directional and Adaptive as a descriptive subset. All five datasets are shown.

To redraw from exported tables without fitting models or running circuit synthesis, run

```sh
python src/figures.py /path/to/results --out paper_figures
```

Supply E9_primary.csv and E3_summary.csv in that directory. The preliminary export named Paar1_summary.csv is also accepted. Do not mix tables from different experiments. Replace preliminary plots with the stage 08 output for the manuscript.

## Scope of this revision

The five original test cohorts define the comparison. The reporting scope was narrowed after reviewing the earlier run. These results apply to the listed candidate generators and cost ranges. The two primary tables still compare all nine models with Direct on every cohort. E6 is exploratory and reuses the same targets with different training sources. The revised E6 grid has 22 source–target configurations and 99 model contrasts after grouping by task and family. Its Holm adjustment is separate from the two 45-contrast analyses.

## Experimental units

Counts below are **per polynomial**. Each row has two polynomial representations in the indicated polynomial basis. Pool comparisons stay within a representation and word size.

| Construction | Matrix | Word bits | Moduli in hex | Train | Dev | Test | Test pools per modulus |
|---|---|---:|---|---:|---:|---:|---:|
| Involutory Hadamard | 8×8 | 8 | 11b, 1c3 | 20,000 | 10,000 | 100,000 | 100 |
| Left circulant | 8×8 | 8 | 11b, 1c3 | 20,000 | 10,000 | 100,000 | 100 |
| Hadamard–Cauchy (HC) | 8×8 | 8 | 11b, 1c3 | 7,811 | 1,000 | 3,000 | 3 |
| Cauchy | 4×4 | 4 | 13, 19 | 10,000 | 3,000 | 10,000 | 10 |
| Cauchy | 4×4 | 8 | 11b, 1c3 | 20,000 | 10,000 | 100,000 | 100 |

The main cohorts contain 849,622 matrices. The unfiltered distribution audit adds four independent 1,000-draw lists. E6 reuses these exact test IDs for every comparison. Every coefficient takes two hex characters, including four-bit elements. Rows are concatenated in row-major order. Binary maps are 16×16, 32×32 or 64×64 with the low bit first. The C++ validator checks every nonempty square minor. Independent Python expansion checks selected circuits by propagating symbolic input masks through the straight-line program.

## What is reproduced

* **Hadamard** follows [Sim et al., Lightweight MDS Involution Matrices, §§4.1 and 5.2](https://eprint.iacr.org/2015/258). Enumerate distinct nonzero coefficients by multiplication cost, require row XOR one and use at most 30 representatives per set. The first MDS representative is retained. The stream must recover the published 0x1c3 coefficient set at row cost 46.
* **Circulant** follows [Liu and Sim, Lightweight MDS Generalized Circulant Matrices, §5.1 and Table 4](https://www.iacr.org/archive/fse2016/97830097/97830097.pdf#page=16). Use the left-circulant subclass, five multiplicity types and affine index representatives. Check the 0x1c3 type 0–4 minima of 42, 35, 33, 32 and 30 and the 0x11b type 4 minimum of 35 before applying any sampling mask. Use the paper rows for circuit comparisons since equivalent representatives may have different tie-breaking outcomes.
* **HC** uses [Sim et al., Algorithm 1 and Table 1](https://eprint.iacr.org/2015/258.pdf#page=9). Generate a three-dimensional binary subspace S and a point z outside it. Invert each element of z + S and normalize by the inverse XOR sum. The Hadamard indexing preserves the binary order. For exhaustive coverage, rescale by the inverse of z so that z becomes one. This factor cancels in normalization. Enumerating RREF bases gives 97,155 subspaces, 94,488 avoiding one and 11,811 distinct normalized unordered row sets, each encountered eight times. Preserve a valid ordering for each representative. The published HC set must occur. The 8,000 pilot signatures per field and the reference set are excluded from test. The enumeration and partition are study choices.
* **Cauchy** follows [Kranz et al., Shorter Linear Straight-Line Programs for MDS Matrices, Definition 3, §4.2 and Table 4](https://ko.stoffelen.nl/papers/tosc2017i4-slpmds.pdf#page=14) and the authors’ [Sage definitions of cauchy, field2bin and naive_xor_count](https://github.com/rub-hgi/shorter_linear_slps_for_mds_matrices/blob/1de21b4ea01676c1bb8fb6632a7358884911e952/code.sage). Sample eight distinct field elements uniformly without replacement, allowing zero. Use the first four as X and the rest as Y. Entry i,j is the reciprocal of the XOR of X[i] and Y[j]. There is no diagonal scaling. Use the ordinary four-bit and eight-bit constructions, excluding the separate subfield-lift experiment. Retain the defining elements in each export.

**Replication boundary.** The articles provide constructions and reference results. The extended ML splits, additional polynomial representations, random seeds, budgets and models belong to this study. The original random draws are unavailable in the cited material. We make no claim of identical random samples. An independent 1,000-draw audit per Cauchy modulus preserves the sampling distribution with no deduplication. The main ML generator excludes those groups and keeps one representative modulo independent row and column permutations, common XOR translation and transposition. This conditioning matters especially at four bits. Scalar-equivalent sets may remain distinct.

For the unfiltered Cauchy audit, uniform ordered sampling makes each entry marginally uniform over nonzero field elements. Each multiplication-map column is then uniform over nonzero bit vectors. The resulting expected Direct count is 120.53 for four bits and 482.01 for eight bits, independent of the polynomial. Table 4 reports 120.7 and 454.1 respectively. The eight-bit mean is an unresolved discrepancy. Report the observed differences from the paper without tuning the sampler to the reference. The paper has no eight-bit BP distribution for this row.

## Replays and provenance

Hadamard and circulant were explored previously. Their reruns provide reproducibility evidence and are not fresh confirmation. The ML extensions continue the cost-ordered search after the published optima and use a frozen selection of one representative per coefficient multiset and cross-ratio histogram. The histogram is a conservative grouping signature, not a proof of equivalence. The compressed bit masks in `design/` select one-based MDS draw positions. The candidate SHA-256 checks include matrix, signature, draw, cost, type, split, pool, ID and tie order. Historical pilot records contain only first row, split and pool for HC exclusions and the lower-cost E6 training and calibration subsets. The optional `tools/freeze.py` records how these inputs were exported from the two historical results directories. All required files are already included. No precomputed optimization labels, fitted weights or predictions are imported.

## Analysis

* **E1** exports candidates, features, split counts, search checks and seeds. **E2** ablates coefficient, field, diffusion and sharing features. **E3** evaluates OCSVM, Isolation Forest, LOF, ECOD, COPOD, Deep SVDD, QCAD, Directional and Adaptive against Direct. Core inputs are binary weight, matching gain, peak and upper-tail overlap, conflict rate and Jaccard dispersion. Scores rank high first. Direct orders by increasing binary weight minus the number of outputs. Directional uses oriented one-sided neighbor distances. Adaptive mixes Direct and conditional tail ranks using a development-only grid. It uses Paar1 labels for calibration and may choose zero weight. It must be described as label-assisted.
* Use up to 8,192 training examples per replicate and five fixed seeds. Deep SVDD trains on complete 512-row batches. Some scores depend on the query pool. Score manifests, including the separate raw Cauchy audit, are sealed before test synthesis. **E4** compares bounded Paar2 costs on the union of the top 1% for the first seed plus published anchors. Full BP, if explicitly enabled, uses all five seeds and all budgets. Synthesis costs are evaluation labels.
* **E5** measures nested candidate counts up to the available test size, synthesis calls and timing. **E6** evaluates cross-field transfer for Hadamard, circulant and Cauchy after filtering field images, cross-family transfer for the 8×8 families, low-to-high coefficient costs for Hadamard and circulant, and exploratory cross-width transfer for Cauchy. HC has finite support and uses Hadamard as source. **E7** checks density ties, optimistic tie breaking and permutation sensitivity. **E8** compares published rows and distribution summaries. Blank literature comparisons indicate missing compatible references.
* **E9** averages the seeds within each pool before computing model minus Direct. Negative deltas favor ML. Use a polynomial-stratified bootstrap, paired two-sided sign flips and Holm adjustment over 45 primary model–dataset contrasts. The inference is conditional on the generated lists and representations. See `E9_per_polynomial.csv` for each representation. HC has just six main pools. Even six strict wins give an exact two-sided p-value of 0.03125 before adjustment. The secondary HC check rescoring 30 pools of 200 with two calls each reuses those same candidates. It is exploratory and cannot count as an independent replication. Report all five rows regardless of outcome.

The main tables are `E1_splits.csv`, `E3_summary.csv`, `E8_Kranz_paar.csv`, `E9_primary.csv`, `E9_hc200_sensitivity.csv` and `E9_paar2_shortlist.csv`. The raw Kranz comparisons are descriptive because each modulus contributes just one random list.

"""Generate the eleven manuscript tables from study measurements and definitions."""

import argparse
from pathlib import Path

from figures import FAMS, LABELS, NAMES, load_tables, render
from protocol import (
    ABLATION,
    MODELS,
    CELLS,
    SPLITS,
    SIZE,
    SEEDS,
    RESULT,
    pd,
    np,
    order,
    bits,
)
from ties import audit

DISPLAY = dict(zip(MODELS, NAMES, strict=True))
FEATURES = [
    ["Feature", "Definition", "Preferred"],
    [
        ["Binary weight", "Number of ones in the complete binary map.", "Lower"],
        [
            "Matching gain",
            "Visit edges in descending weight, breaking ties by input indices. Accept disjoint pairs with r > 1 and sum r − 1.",
            "Higher",
        ],
        ["Peak overlap", "Largest edge weight.", "Higher"],
        [
            "Tail overlap",
            "Weight at zero-based index floor(P/20) in descending order over the P input pairs.",
            "Higher",
        ],
        [
            "Conflict rate",
            "Fraction of ordered, distinct edge pairs sharing an endpoint among edges at or above the tail threshold.",
            "Lower",
        ],
        [
            "Jaccard dispersion",
            "Population standard deviation of intersection size divided by union size over all input pairs.",
            "Higher",
        ],
    ],
]
METHODS = [
    ["Method", "Approach", "Implementation and source"],
    [
        [
            "Direct XOR",
            "Fixed cost",
            "Rank by the full binary count, smallest first [3, 4, 5].",
        ],
        [
            "OCSVM",
            "Kernel",
            "One-class SVM with a radial basis kernel, ν = 0.05 and scale-based bandwidth [9].",
        ],
        [
            "Deep SVDD",
            "Neural network",
            "Bias-free layers of widths 32, 16 and 8. Fixed center, 30 epochs, batches of 512 [10].",
        ],
        [
            "Isolation Forest",
            "Tree ensemble",
            "Isolation score from 150 randomized trees [11].",
        ],
        [
            "QCAD",
            "Quantile forest",
            "Adaptation of [17]. Ten trees per feature on the 1,000 nearest weights. Average enclosing interval widths over a 101-quantile grid, with an extrapolation penalty.",
        ],
        ["LOF", "Local density", "Novelty mode with 20 reference neighbors [12]."],
        [
            "Directional",
            "Neighbor distance",
            "Twentieth one-sided neighbor distance [15] using the directions in Table 2.",
        ],
        ["COPOD", "Empirical copula", "Copula tail scores by query pool [13]."],
        ["ECOD", "Empirical CDF", "Marginal tail scores by query pool [14]."],
        [
            "Adaptive",
            "Calibrated hybrid",
            "Conditional tail rank mixed with the rank of negative Direct XOR. We select the weight on development data.",
        ],
    ],
]


def population(splits):
    grid = splits.set_index(["field", "family", "split"])
    if not grid.index.is_unique or len(grid) != len(CELLS) * 3:
        raise ValueError("Unexpected E1 split grid")
    rows = []
    for family, title in zip(
        FAMS,
        ["Hadamard", "Left circulant", "Hadamard–Cauchy", "Cauchy", "Cauchy"],
        strict=True,
    ):
        fields = [p for p, f in CELLS if f == family]
        n = order(family)
        for p in fields:
            counts = [
                int(grid.at[(p, family, s), "n"]) for s in ["train", "dev", "test"]
            ]
            if (
                tuple(counts) != SPLITS[family]
                or grid.at[(p, family, "test"), "groups"] * SIZE != counts[2]
            ):
                raise ValueError(f"Mismatch in {p} {family} splits")
        rows.append(
            [
                title,
                f"{n} × {n}",
                bits(p),
                ", ".join(fields).upper(),
                *[f"{x:,}" for x in counts],
                len(fields) * counts[2] // SIZE,
            ]
        )
    return pd.DataFrame(
        rows,
        columns=[
            "Construction",
            "Order",
            "Bits",
            "Moduli (hex)",
            "Train",
            "Dev.",
            "Test",
            "Pools",
        ],
    )


def grid_table(cell, methods=MODELS):
    return pd.DataFrame(
        [[DISPLAY[m], *[cell(f, m) for f in FAMS]] for m in methods],
        columns=["Ranker", *LABELS],
    )


def tables(src, out):
    """Use archived summary files, with exact tie expectations from the pool labels."""
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def read(name):
        return pd.read_csv(src / (name + ".csv"), dtype={"field": str})

    primary, scores, _ = load_tables(src)
    primary = primary.sort_index()
    if [x[0] for x in METHODS[1]] != NAMES:
        raise ValueError("Method definitions out of order")

    def paired(f, m):
        r = primary.loc[(f, m)]
        counts = [int(r[k]) for k in ("wins", "ties", "losses")]
        if sum(counts) != int(r.groups):
            raise ValueError("Invalid paired pool counts")
        return " / ".join(map(str, counts))

    # Table 7 can also be rebuilt from a compact archive containing the tie audit.
    if all((src / f"labels_x_{p}_{f}.csv.gz").is_file() for p, f in CELLS):
        ties = audit(src, out)
    else:
        diagnostic = src / "tables" / "direct_ties_by_pool.csv"
        if not diagnostic.is_file():
            raise FileNotFoundError(
                "Table 7 requires all main pool labels or the exported pool tie diagnostics"
            )
        details = pd.read_csv(diagnostic)
        if details.duplicated(["field", "family", "pool"]).any() or len(details) != sum(
            SPLITS[f][-1] // SIZE for _, f in CELLS
        ):
            raise ValueError("Invalid pool tie diagnostics")
        ties = (
            details.drop(columns=["field", "pool"])
            .groupby("family", as_index=False)
            .mean()
        )
    ties = ties.set_index("family")
    tie_cols = [
        "levels",
        "ties",
        "fixed_direct",
        "expected_direct",
        "optimistic",
        "oracle",
    ]
    for f in FAMS:
        if not np.isclose(
            ties.at[f, "fixed_direct"],
            scores.at[(f, "Direct", 0.01), "best"],
            rtol=0,
            atol=1e-8,
        ):
            raise ValueError(f"Direct tie audit disagrees with primary results for {f}")
    ab = read("E2_summary").query("budget == 0.01").set_index(["family", "model"])
    calls = read("E5_calls").query("target == 0.8")
    if calls.duplicated(["family", "model", "seed", "field"]).any() or set(
        calls[["field", "family", "model", "seed"]].itertuples(index=False, name=None)
    ) != {(p, f, m, s) for p, f in CELLS for m in MODELS for s in SEEDS}:
        raise ValueError("Incomplete call thresholds")
    median = calls.groupby(["family", "model"]).k.median()
    secondary = read("E9_paar2_shortlist").set_index(["family", "model"])
    if not secondary.index.is_unique or set(secondary.index) != set(primary.index):
        raise ValueError("Incomplete Paar2 shortlist contrasts")
    second = {}
    for f in FAMS:
        group = secondary.loc[f]
        if group.direct.nunique() != 1 or not np.allclose(
            group.best - group.direct, group.delta, atol=1e-8, rtol=0
        ):
            raise ValueError(f"Inconsistent Paar2 counts for {f}")
        second[f] = {"Direct": group.direct.iloc[0], **group.best.to_dict()}
    reference = read("E8_Kranz_paar").set_index(["field", "metric"])
    audit_rows = []
    for w, fields in [(4, ["13", "19"]), (8, ["11b", "1c3"])]:
        for metric, label in [("direct", "Direct XOR"), ("paar", "Paar1")]:
            refs = [reference.loc[(p, metric)] for p in fields]
            if refs[0].paper_mean != refs[1].paper_mean or any(
                v.n != 1000 for v in refs
            ):
                raise ValueError("Unexpected reference audit")
            audit_rows.append(
                [
                    w,
                    ", ".join(fields).upper(),
                    label,
                    refs[0].paper_mean,
                    *[v.observed_mean for v in refs],
                ]
            )

    frames = [
        population(read("E1_splits")),
        pd.DataFrame(FEATURES[1], columns=FEATURES[0]),
        pd.DataFrame(METHODS[1], columns=METHODS[0]),
        grid_table(lambda f, m: f"{scores.at[(f, m, 0.01), 'best']:.3f}"),
        grid_table(lambda f, m: f"{100 * scores.at[(f, m, 0.01), 'hit']:.1f}"),
        grid_table(paired, MODELS[1:]),
        pd.DataFrame(
            [
                [label, *[f"{ties.at[f, c]:.3f}" for c in tie_cols]]
                for label, f in zip(LABELS, FAMS, strict=True)
            ],
            columns=[
                "Configuration",
                "Levels",
                "Tied at cut",
                "Fixed",
                "Uniform",
                "Ideal tie",
                "Pool min.",
            ],
        ),
        pd.DataFrame(
            [
                [
                    DISPLAY[m],
                    *[
                        f"{ab.at[(f, m + '_' + kind), 'best']:.2f}"
                        for f in FAMS[:2]
                        for kind in ("F4", "F56", "Core")
                    ],
                ]
                for m in ABLATION
            ],
            columns=[
                "Model",
                "H density",
                "H reuse",
                "H core",
                "C density",
                "C reuse",
                "C core",
            ],
        ),
        grid_table(lambda f, m: f"{median.at[(f, m)]:.1f}"),
        grid_table(lambda f, m: f"{second[f][m]:.3f}"),
        pd.DataFrame(
            audit_rows,
            columns=[
                "Bits",
                "Moduli",
                "Cost",
                "Published",
                "First modulus",
                "Second modulus",
            ],
        ),
    ]
    for i, frame in enumerate(frames, 1):
        if frame.isna().any().any() or frame.isin(["nan", "inf", "-inf"]).any().any():
            raise ValueError(f"Missing values for Table {i}")
        frame.to_csv(out / f"Table{i:02}.csv", index=False)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", type=Path, default=RESULT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = args.out or args.results
    print(tables(args.results, root / "tables"))
    print(render(args.results, root / "figures"))

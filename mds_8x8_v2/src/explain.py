"""Explain ranking reversals, validate SLPs, and compare compatible published matrices."""

from protocol import (
    CELLS,
    DATA,
    EXPLAIN,
    MODELS,
    REPEATS,
    RESULT,
    SEEDS,
    sizes,
    order,
    FAMILIES,
    np,
    pd,
    rank,
    table,
    test,
    tqdm,
)

from circuits import binary, circuit, verify
from cohorts import ANCHORS, expand
from dataset import Generator
from scipy.stats import spearmanr

from evaluation import labelled, measure
from scoring import CORE, main_scores


def perm_report():
    rows = []
    for p, f in tqdm(CELLS, desc="E7 permutations"):
        y = labelled(p, f).iloc[:EXPLAIN]
        d = main_scores(p, f, SEEDS[0]).iloc[:EXPLAIN]
        base = pd.DataFrame(measure(d, y, MODELS, [0.01])).set_index(["pool", "model"])
        for col in CORE:
            for r in range(REPEATS):
                z = pd.read_pickle(DATA / f"perm_{p}_{f}_{col}_{r}.pkl")
                cur = pd.DataFrame(measure(z, y, MODELS, [0.01])).set_index(
                    ["pool", "model"]
                )
                rows.append(
                    pd.DataFrame(
                        {
                            "extra_gates": cur.best - base.best,
                            "hit_loss": base.hit - cur.hit,
                        }
                    )
                    .reset_index()
                    .assign(field=p, family=f, feature=col, repeat=r)
                )
    a = table("E7_permutation.csv", pd.concat(rows))
    return table(
        "E7_importance.csv",
        a.groupby(["family", "feature", "model"], as_index=False)[
            ["extra_gates", "hit_loss"]
        ].mean(),
    )


def explain():
    cases = []
    pairs = []
    corr = []
    ties = []
    for p, f in tqdm(CELLS, desc="E7 matched Direct"):
        x = test(p, f)
        y = labelled(p, f)
        d = main_scores(p, f, SEEDS[0])
        assert d.id.equals(x.id) and y.id.equals(x.id)
        for col in CORE:
            for target, v in [("paar", y.paar), ("saving", y.direct - y.paar)]:
                corr.append(
                    dict(
                        field=p,
                        family=f,
                        feature=col,
                        target=target,
                        spearman=spearmanr(x[col], v).statistic
                        if x[col].nunique() > 1
                        else np.nan,
                    )
                )
        for i, g in d.groupby("pool"):
            ids = g.index.to_numpy()
            k = int(np.ceil(len(g) * 0.01))
            cut = np.sort(g.direct)[k - 1]
            opt = y.paar.loc[g.index[g.direct <= cut]].min()
            costs = y.paar.to_numpy()
            # Same Direct pairs, ties in score receive half credit.
            # Evaluate unordered pairs within each tie group.
            total = 0
            wins = np.zeros(len(MODELS))
            for _, same in g.groupby("direct"):
                v = same.index.to_numpy()
                a, b = np.triu_indices(len(v), 1)
                diff = np.sign(costs[v[b]] - costs[v[a]])
                total += np.count_nonzero(diff)
                if not np.any(diff):
                    continue
                for j, m in enumerate(MODELS):
                    scores = same[m].to_numpy()
                    wins[j] += (np.sign(scores[a] - scores[b]) * diff).sum()
            for j, m in enumerate(MODELS):
                pairs.append(
                    dict(
                        field=p,
                        family=f,
                        pool=i,
                        model=m,
                        pairs=total,
                        agreement=(1 + wins[j] / total) / 2 if total else np.nan,
                    )
                )
                take = ids[rank(g, m)[:k]]
                w = take[costs[take].argmin()]
                if m == "Direct":
                    ref = w
                ties.append(
                    dict(
                        field=p,
                        family=f,
                        pool=i,
                        model=m,
                        best=costs[w],
                        direct_cutoff=cut,
                        optimistic_direct=opt,
                        delta_to_optimistic=costs[w] - opt,
                        beyond=int(y.direct[w] > cut),
                    )
                )
                cases.append(
                    dict(
                        field=p,
                        family=f,
                        pool=i,
                        model=m,
                        selected=y.id[w],
                        direct_winner=y.id[ref],
                        selected_row=y.matrix_hex[w][: 2 * order(f)],
                        direct_row=y.matrix_hex[ref][: 2 * order(f)],
                        selected_direct=y.direct[w],
                        baseline_direct=y.direct[ref],
                        selected_paar=costs[w],
                        baseline_paar=costs[ref],
                        delta=costs[w] - costs[ref],
                        **{c: x.at[w, c] for c in CORE},
                        **{"baseline_" + c: x.at[ref, c] for c in CORE},
                    )
                )
    table("E7_cases.csv", pd.DataFrame(cases))
    table("E7_optimistic_ties.csv", pd.DataFrame(ties))
    table("E7_correlations.csv", pd.DataFrame(corr))
    return (
        table("E7_matched.csv", pd.DataFrame(pairs))
        .groupby(["family", "model"])
        .agreement.mean()
    )


def validate_candidate(g, p, h, uid, expected):
    assert g.lib.mds(bytes.fromhex(h))
    mat = binary(h, p)
    text = circuit(mat)
    assert verify(text, mat, 0) == expected
    (RESULT / "circuits" / f"{uid}.txt").write_text(text)


def anchors():
    rows = []
    for field, uid, f, h, cost, expected in ANCHORS:
        a = expand(f, bytes.fromhex(h))
        m = binary(a.hex(), field)
        assert int(m.sum()) - len(m) == cost
        pair = verify(circuit(m), m, 0)
        if expected is not None:
            assert pair == expected
        validate_candidate(Generator(field), field, a.hex(), uid, pair)
        rows.append(
            dict(
                field=field,
                family=f,
                id=uid,
                matrix_hex=a.hex(),
                direct=cost,
                paar=pair,
            )
        )
    active = pd.DataFrame(rows)
    # Kranz et al. Table 2 and Xiang et al. 2020 p. 135. Reported figures aren't
    # reruns. Retain the matrix orientation of each source separately.
    table(
        "E8_literature.csv",
        pd.DataFrame(
            [
                ["FSE_SKOP15_i_8x8_8", 430, 428, 348],
                ["FSE_LiuSim16_8x8_8", 464, 447, None],
            ],
            columns=[
                "KLSW_id",
                "reported_paar1",
                "reported_bp",
                "xiang_2020_last_column",
            ],
        ),
    )
    table("E8_anchors.csv", active)
    scale = pd.read_csv(RESULT / "E5_scale_cost.csv")
    results = []
    for p, f in tqdm(CELLS, desc="E8 verify winning circuits"):
        g = Generator(p, order(f))
        y = labelled(p, f).set_index("id")
        benchmarks = active[(active.family == f) & (active.field == p)]
        match = scale.loc[
            (scale.field == p)
            & (scale.family == f)
            & (scale.n == sizes(f)[-1])
            & (scale.budget == 0.01)
        ]
        assert len(match) == len(MODELS)
        for r in match.itertuples():
            z = y.loc[r.winner]
            validate_candidate(g, p, z.matrix_hex, r.winner, r.best)
            for aid in list(benchmarks.id) or [None]:
                val = (
                    benchmarks.loc[benchmarks.id == aid, "paar"].item()
                    if aid
                    else np.nan
                )
                results.append(
                    dict(
                        field=p,
                        family=f,
                        model=r.model,
                        id=r.winner,
                        matrix_hex=z.matrix_hex,
                        mds=True,
                        direct=z.direct,
                        paar=r.best,
                        reference=aid,
                        reference_paar=val,
                        delta=r.best - val,
                    )
                )
    return table("E8_comparison.csv", pd.DataFrame(results))


def chart():
    import matplotlib.pyplot as plt

    d = pd.read_csv(RESULT / "E3_summary.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    for ax, f in zip(axes.flat, FAMILIES):
        for m in MODELS:
            z = d[(d.family == f) & (d.model == m)]
            ax.plot(
                z.budget * 100,
                z.regret,
                marker=".",
                label=m,
                linewidth=2 if m == "Direct" else 1.4,
            )
        ax.set(
            xscale="log",
            title=f.title(),
            xlabel="Synthesis budget (%)",
            ylabel="Mean excess Paar1 gates",
        )
        ax.grid(alpha=0.2)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(
        *axes.flat[0].get_legend_handles_labels(), loc="center", frameon=False
    )
    fig.savefig(RESULT / "budget.pdf")
    fig.savefig(RESULT / "budget.png", dpi=180)
    plt.close(fig)

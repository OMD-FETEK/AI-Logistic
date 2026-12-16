"""Paired best-of-K evaluation on the same candidates and tie order."""

import json
import math

from circuits import binary, circuit, verify
from scipy.stats import spearmanr

from models_ad import ID, WEIGHTS, check
from study import (
    BUDGETS,
    DATA,
    FIELDS,
    MAIN,
    RESULT,
    blocks,
    cohorts,
    np,
    pd,
    read,
    seedof,
    tqdm,
    write_json,
)


def locked(p, f, split):
    tag = "scores_" + split
    check(DATA / f"{tag}_{p}_{f}.pkl", RESULT / f"{tag}_{p}_{f}.json")
    return read(tag, p, f)


def label(p, f, split):
    d = locked(p, f, split)
    y = blocks(p, f, d, "paar_all")
    assert (y.direct == d.direct).all() and (y.paar <= d.direct).all()
    d["paar"] = y.paar
    return d


def measure(group, p, f, i, methods, scope="pool", label="paar"):
    n = len(group)
    y = group[label].to_numpy(int)
    lo = y.min()
    tie = group.tie.to_numpy()
    truth = np.zeros(n, bool)
    # Independent tie breaking for the lowest 5% labels, as in the previous protocol.
    truth[
        np.lexsort((np.random.default_rng(seedof("truth", p, f, i)).permutation(n), y))[
            : math.ceil(n * 0.05)
        ]
    ] = True
    order = np.lexsort((tie, -group.Direct.to_numpy()))
    direct = np.minimum.accumulate(y[order])
    ranks = np.empty(n, int)
    ranks[order] = np.arange(1, n + 1)
    for name in methods:
        idx = np.lexsort((tie, -group[name].to_numpy()))
        sorted_cost = y[idx]
        first = int(np.argmax(sorted_cost == lo) + 1)
        for fraction in BUDGETS:
            k = math.ceil(n * fraction)
            chosen = idx[:k]
            w = chosen[y[chosen].argmin()]
            best = int(y[w])
            yield dict(
                field=p,
                family=f,
                scope=scope,
                pool=i,
                n=n,
                model=name,
                budget=fraction,
                k=k,
                best=best,
                oracle=int(lo),
                regret=int(best - lo),
                hit=int(best == lo),
                rank_min=first,
                delta=int(best - direct[k - 1]),
                recall=truth[chosen].sum() / truth.sum(),
                precision=truth[chosen].mean(),
                winner=group.id.iloc[w],
                winner_direct_rank=ranks[w].item(),
            )


def select():
    # Only the calibration of the mixing weight consumes dev labels.
    rows = []
    choices = {}
    for p in FIELDS:
        for f in MAIN:
            d = label(p, f, "dev")
            names = ["Direct"] + [f"Context_w{w:g}" for w in WEIGHTS]
            dev = pd.DataFrame(
                r for i, g in d.groupby("pool") for r in measure(g, p, f, i, names)
            )
            rows.append(dev)
            key = p + "_" + f
            a = dev[dev.budget == 0.01].groupby("model").best.mean()
            choices[key] = min(names[1:], key=lambda name: a[name])
            d[["id", "direct", "paar"]].to_csv(
                RESULT / f"dev_{key}.csv.gz", index=False
            )
    pd.concat(rows, ignore_index=True).to_csv(RESULT / "development.csv", index=False)
    dest = RESULT / "selection.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == choices
    write_json(dest, choices)
    return pd.Series(choices, name="dev_choice")


def evaluate():
    # Verify every score file before allowing any test synthesis.
    for p, f in cohorts():
        locked(p, f, "test")
    records = []
    scale = []
    density = []
    mechanism = []
    wins = []
    for p, f in tqdm(cohorts(), desc="Test Paar1"):
        d = label(p, f, "test")
        d.to_csv(RESULT / f"test_{p}_{f}.csv.gz", index=False)
        methods = [c for c in d if c not in ID + ["paar"] and "_w" not in c]
        for i, g in d.groupby("pool"):
            records.extend(measure(g, p, f, i, methods))
            # Compare agreement at identical Direct, separately from the budget experiment.
            for name in ["Context", "OCSVM_F3", "Adaptive"]:
                better = total = tied = covered = 0
                for _, same in g.groupby("direct"):
                    if len(same) < 2:
                        continue
                    covered += len(same)
                    y = same.paar.to_numpy()
                    v = same[name].to_numpy()
                    a, b = np.triu_indices(len(y), 1)
                    dh = y[b] - y[a]
                    ds = v[a] - v[b]
                    better += (dh * ds > 0).sum() + 0.5 * ((dh != 0) & (ds == 0)).sum()
                    total += (dh != 0).sum()
                    tied += (dh == 0).sum()
                mechanism.append(
                    dict(
                        field=p,
                        family=f,
                        pool=i,
                        model=name,
                        pairs=total,
                        cost_ties=tied,
                        coverage=covered / len(g),
                        concordance=better / total if total else np.nan,
                    )
                )
        density.append(
            dict(
                field=p,
                family=f,
                n=len(d),
                direct_min=d.direct.min(),
                direct_mean=d.direct.mean(),
                paar_min=d.paar.min(),
                paar_mean=d.paar.mean(),
                rho=spearmanr(d.direct, d.paar).statistic,
            )
        )
        for n in sorted(set([min(len(d), x) for x in (1000, 5000, 10000, len(d))])):
            part = d.iloc[:n].copy()
            # Recompute within-list rank percentiles for adaptive scoring at this size.
            from models_ad import blends

            part["pool"] = 0
            blends(part)
            selected = json.loads((RESULT / "selection.json").read_text())[
                p + "_" + f.removeprefix("old_")
            ]
            part["Adaptive"] = part[selected]
            scale.extend(
                measure(
                    part,
                    p,
                    f,
                    -1,
                    ["Direct", "OCSVM_F3", "Context", "Adaptive"],
                    "nested",
                )
            )
        # Materialize and verify the top-1% global winners and the global oracle.
        winner_ids = {
            r["winner"]
            for r in scale
            if r["field"] == p
            and r["family"] == f
            and r["n"] == len(d)
            and r["budget"] == 0.01
        }
        winner_ids.add(d.id.iloc[d.paar.argmin()])
        for row in d[d.id.isin(winner_ids)].itertuples():
            a = binary(row.matrix_hex, p)
            text = circuit(a)
            assert verify(text, a, 0) == row.paar
            (RESULT / "circuits" / (row.id + ".txt")).write_text(text)
            wins.append(
                dict(
                    field=p,
                    family=f,
                    id=row.id,
                    matrix_hex=row.matrix_hex,
                    paar=row.paar,
                )
            )
    for name, rows in [
        ("by_pool", records),
        ("scale", scale),
        ("density", density),
        ("same_direct", mechanism),
        ("verified", wins),
    ]:
        pd.DataFrame(rows).to_csv(RESULT / (name + ".csv"), index=False)
    return pd.DataFrame(density)


def report():
    import matplotlib
    from scipy.stats import binomtest

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pd.read_csv(RESULT / "by_pool.csv")
    ref = d[d.model == "Direct"]
    keys = ["field", "family", "pool", "budget"]
    paired = d.merge(
        ref[keys + ["best", "k", "hit"]].rename(
            columns={"best": "ref", "k": "refk", "hit": "refhit"}
        ),
        on=keys,
        validate="m:1",
    )
    assert (paired.refk == paired.k).all() and (
        paired.delta == paired.best - paired.ref
    ).all()
    tables = []
    for fields, df in [("pooled", paired)] + list(paired.groupby("field")):
        a = (
            df.groupby(["family", "model", "budget"])
            .agg(
                groups=("pool", "size"),
                best=("best", "mean"),
                direct=("ref", "mean"),
                delta=("delta", "mean"),
                hit=("hit", "mean"),
                direct_hit=("refhit", "mean"),
                regret=("regret", "mean"),
                recall=("recall", "mean"),
                precision=("precision", "mean"),
            )
            .reset_index()
        )
        a["field"] = fields
        tables.append(a)
    pd.concat(tables).to_csv(RESULT / "summary.csv", index=False)
    rows = []
    for (family, model), g in paired[
        (paired.budget == 0.01) & (paired.model != "Direct")
    ].groupby(["family", "model"]):
        delta = g.delta.to_numpy(float)
        rng = np.random.default_rng(seedof("bootstrap", family, model))
        samples = np.zeros(10000)
        for _, h in g.groupby("field"):
            samples += rng.choice(h.delta.to_numpy(), size=(10000, len(h))).sum(1)
        lo, hi = np.quantile(samples / len(delta), [0.025, 0.975])
        w = int((delta < 0).sum())
        l = int((delta > 0).sum())
        # Two-sided paired sign-flip test for the mean. Keep sign test separate.
        extremes = 0
        for _ in range(20):
            x = rng.choice([-1.0, 1.0], size=(1000, len(delta))) @ delta
            extremes += int((abs(x) >= abs(delta.sum())).sum())
        rows.append(
            dict(
                family=family,
                model=model,
                groups=len(g),
                direct=g.ref.mean(),
                best=g.best.mean(),
                delta=delta.mean(),
                median=np.median(delta),
                lo=lo,
                hi=hi,
                hit=g.hit.mean(),
                direct_hit=g.refhit.mean(),
                wins=w,
                ties=len(delta) - w - l,
                losses=l,
                p_flip=(1 + extremes) / 20001,
                p_sign=binomtest(w, w + l).pvalue if w + l else 1,
            )
        )
    a = pd.DataFrame(rows)
    primary = (a.model == "Adaptive") & a.family.isin(
        ["hadamard", "cauchy", "circulant", "hc"]
    )
    ordered = a[primary].sort_values("p_flip")
    assert len(ordered) == 4
    a.loc[ordered.index, "holm_primary"] = np.minimum(
        1, np.maximum.accumulate(ordered.p_flip.to_numpy() * np.arange(4, 0, -1))
    )
    a.to_csv(RESULT / "paired.csv", index=False)
    costs = []
    for (family, model, n), g in paired[paired.budget == 0.01].groupby(
        ["family", "model", "n"]
    ):
        baseline = ref[(ref.family == family) & (ref.budget == 0.01) & (ref.n == n)]
        for target in (0.5, 0.6, 0.8):
            idx = math.ceil(len(g) * target) - 1
            k = int(np.sort(g.rank_min)[idx])
            b = int(np.sort(baseline.rank_min)[idx])
            costs.append(
                dict(
                    family=family,
                    n=n,
                    model=model,
                    target=target,
                    groups=len(g),
                    k=k,
                    direct_k=b,
                    reduction=1 - k / b,
                )
            )
    pd.DataFrame(costs).to_csv(RESULT / "budget.csv", index=False)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharey=True)
    for ax, f in zip(axes.flat, MAIN):
        sub = tables[0]
        for m, color in [
            ("Direct", "#394050"),
            ("OCSVM_F3", "#477cc1"),
            ("Adaptive", "#00836c"),
        ]:
            z = sub[(sub.family == f) & (sub.model == m)]
            ax.plot(100 * z.budget, 100 * z.hit, "o-", label=m, color=color)
        ax.set(xscale="log", title=f, xlabel="Số lượt tổng hợp (% kho)", ylim=(-2, 102))
        ax.grid(alpha=0.2)
    axes[1, 2].axis("off")
    axes[1, 2].legend(
        *axes[0, 0].get_legend_handles_labels(), loc="center", frameon=False
    )
    fig.supylabel("Nhóm tìm trúng cực tiểu Paar1 (%)")
    fig.savefig(RESULT / "hit.png", dpi=170)
    plt.close(fig)
    return a[a.model == "Adaptive"].round(4)

"""External Table 4 distribution checks. Never part of the ML training set."""

from protocol import (
    C4,
    C8,
    CELLS,
    DATA,
    MODELS,
    SEEDS,
    get,
    save,
    st,
    np,
    pd,
    seedof,
    table,
    order,
    tqdm,
)
from datasets import extract
from scoring import cached, CORE, fitset, weight
from evaluation import measure

TARGETS = {
    C4: {"direct": (120.7, 77.3), "paar": (62.9, 11.0), "bp": (53.1, 4.0)},
    C8: {"direct": (454.1, 467.2), "paar": (215.1, 39.6)},
}
CASES = [(p, f) for p, f in CELLS if order(f) == 4]


def freeze_paper():
    for p, f in tqdm(CASES, desc="Table 4 unfiltered cohorts"):
        a = get("paper", p, f)
        assert len(a) == 1000 and set(a.group_key).isdisjoint(get("x", p, f).group_key)
        a = extract(p, f, a)
        a["pool"] = 0
        a["tie"] = np.random.default_rng(seedof("paper-tie", p)).permutation(len(a))
        save("audit", p, f, a)
        for seed in SEEDS:
            key = f"audit_score_{p}_{seed}"
            scores = cached(
                key,
                fitset(p, f, seed),
                a,
                seed,
                {m: (m, CORE) for m in MODELS},
                weight(p, f, seed),
            )
            table("E3_scores_" + key + ".csv.gz", scores)


def report(bp=False):
    from protocol import verifylock

    verifylock("blind")
    info = []
    comparisons = []
    for p, f in tqdm(CASES, desc="Table 4 checks"):
        if bp and f != C4:
            continue
        a = get("audit", p, f)
        y = st.blocks(p, "Table4", a, "paar_all")
        assert a.direct.equals(y.direct)
        a["paar"] = y.paar
        if bp:
            from synthesis import run_jobs

            counts = run_jobs(a.assign(field=p, family=f), "bp", "bp_Kranz_" + p)
            a["bp"] = a.id.map(counts.set_index("id").gates)
            assert a.bp.notna().all()
        label = "bp" if bp else "paar"
        table(f"E8_Kranz_{label}_{p}_labels.csv.gz", a)
        for metric in ["bp"] if bp else ["direct", "paar"]:
            mu, var = TARGETS[f][metric]
            v = a[metric]
            w = int(p, 16).bit_length() - 1
            expected = 16 * w * w * (1 << (w - 1)) / ((1 << w) - 1) - 4 * w
            info.append(
                dict(
                    field=p,
                    family=f,
                    metric=metric,
                    n=len(v),
                    unique_groups=a.group_key.nunique(),
                    paper_mean=mu,
                    paper_var=var,
                    observed_mean=v.mean(),
                    observed_var=v.var(ddof=1),
                    delta_mean=v.mean() - mu,
                    delta_var=v.var(ddof=1) - var,
                    uniform_expected=expected if metric == "direct" else np.nan,
                )
            )
        for seed in SEEDS:
            scores = pd.read_pickle(DATA / f"audit_score_{p}_{seed}.pkl")
            comparisons.append(
                pd.DataFrame(measure(scores, a.assign(paar=a[label]), MODELS)).assign(
                    field=p, family=f, seed=seed
                )
            )
    table(f"E3_Kranz_{label}_raw.csv", pd.concat(comparisons))
    return table(f"E8_Kranz_{label}.csv", pd.DataFrame(info))

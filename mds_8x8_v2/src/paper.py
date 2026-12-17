"""External Table 4 distribution checks. Never part of the ML training set."""

from protocol import (
    C4,
    C8,
    CELLS,
    get,
    save,
    st,
    np,
    pd,
    table,
    order,
    tqdm,
)
from datasets import extract

TARGETS = {
    C4: {"direct": (120.7, 77.3), "paar": (62.9, 11.0)},
    C8: {"direct": (454.1, 467.2), "paar": (215.1, 39.6)},
}
CASES = [(p, f) for p, f in CELLS if order(f) == 4]


def freeze_paper():
    for p, f in tqdm(CASES, desc="Table 4 unfiltered cohorts"):
        a = get("paper", p, f)
        assert len(a) == 1000 and set(a.group_key).isdisjoint(get("x", p, f).group_key)
        a = extract(p, f, a)
        save("audit", p, f, a)


def report():
    from protocol import verifylock

    verifylock("blind")
    info = []
    for p, f in tqdm(CASES, desc="Table 4 checks"):
        a = get("audit", p, f)
        y = st.blocks(p, "Table4", a, "paar_all")
        assert a.direct.equals(y.direct)
        a["paar"] = y.paar
        table(f"E8_Kranz_paar_{p}_labels.csv.gz", a)
        for metric in ["direct", "paar"]:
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
    return table("E8_Kranz_paar.csv", pd.DataFrame(info))

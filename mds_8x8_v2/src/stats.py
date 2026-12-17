"""Paired inference. Never count seeds, nested lists or candidates as independent pools."""

from protocol import (
    CELLS,
    modes,
    DRAWS,
    MODELS,
    RESULT,
    SEEDS,
    np,
    pd,
    seedof,
    table,
    tqdm,
)


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    corrected = np.empty_like(p)
    corrected[order] = np.maximum.accumulate(
        (len(p) - np.arange(len(p))) * p[order]
    ).clip(0, 1)
    return corrected


def paired(v, key):
    rng = np.random.default_rng(seedof("inference", key))
    d = v.to_numpy(float)
    n = len(d)
    groups = [a.to_numpy(float) for _, a in v.groupby(level="field")]
    boot = np.zeros(DRAWS)
    extreme = 0
    for i in range(0, DRAWS, 512):
        r = min(DRAWS - i, 512)
        for g in groups:
            boot[i : i + r] += rng.choice(g, size=(r, len(g))).sum(1)
        sums = ((2 * rng.integers(2, size=(r, n)) - 1) * d).sum(1)
        extreme += np.count_nonzero(abs(sums) >= abs(d.sum()) - 1e-9)
    if n <= 16:
        signs = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)
        p_flip = np.mean(abs(signs @ d) >= abs(d.sum()) - 1e-9)
    else:
        p_flip = (1 + extreme) / (DRAWS + 1)
    lo, hi = np.quantile(boot / n, [0.025, 0.975])
    return dict(
        groups=n,
        delta=d.mean(),
        median=np.median(d),
        lo=lo,
        hi=hi,
        wins=int((d < 0).sum()),
        ties=int((d == 0).sum()),
        losses=int((d > 0).sum()),
        p_flip=p_flip,
        exact=n <= 16,
    )


def paired_table(a, name, cols):
    rows = []
    for keys, t in tqdm(a.groupby(cols), desc=name):
        if not isinstance(keys, tuple):
            keys = (keys,)
        extra = dict(zip(cols, keys))
        # Aggregate over training replicates *before* resampling.
        v = (
            t.groupby(["field", "pool", "model"])[
                ["best", "hit"] if "hit" in t else ["best"]
            ]
            .mean()
            .unstack("model")
        )
        assert not v.best.isna().any().any()
        for m in MODELS[1:]:
            diff = v.best[m] - v.best.Direct
            rows.append(
                dict(
                    **extra,
                    model=m,
                    best=v.best[m].mean(),
                    direct=v.best.Direct.mean(),
                    **(
                        dict(hit=v.hit[m].mean(), direct_hit=v.hit.Direct.mean())
                        if "hit" in t
                        else {}
                    ),
                    **paired(diff, (name, keys, m)),
                )
            )
    out = pd.DataFrame(rows)
    out["holm"] = holm(out.p_flip)
    return table(name + ".csv", out)


def inference():
    a = pd.read_csv(RESULT / "E3_by_pool.csv.gz").query("budget==0.01")
    assert a.groupby(["field", "family", "pool", "model"]).size().eq(len(SEEDS)).all()
    assert not a.duplicated(["field", "family", "pool", "model", "seed"]).any()
    table(
        "E9_by_seed.csv",
        a.groupby(["field", "family", "seed", "model"], as_index=False)[
            ["best", "regret", "hit"]
        ].mean(),
    )
    table(
        "E9_stability.csv",
        a.groupby(["family", "seed", "model"])
        .best.mean()
        .groupby(["family", "model"])
        .agg(["mean", "std", "min", "max"])
        .reset_index(),
    )
    main = paired_table(a, "E9_primary", ["family"])
    paired_table(a, "E9_per_polynomial", ["family", "field"])
    paired_table(
        pd.read_csv(RESULT / "E3_hc200_by_pool.csv.gz"),
        "E9_hc200_sensitivity",
        ["family"],
    )
    s = pd.read_csv(RESULT / "E6_by_pool.csv.gz").query("budget==0.01")
    expected = {(p, f, mode) for p, f in CELLS for mode in modes(f)}
    if set(zip(s.field, s.family, s.transfer)) != expected:
        raise ValueError("E6 inputs do not match the current study design")
    paired_table(s, "E9_transfer_exploratory", ["transfer", "family"])
    return main

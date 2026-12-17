"""Budget-matched ranking on frozen candidate lists. All counts refer to Paar1."""

import io
import math
import subprocess as sp
import time

from threadpoolctl import threadpool_limits

from protocol import (
    BIN,
    BUDGETS,
    CELLS,
    DATA,
    HERE,
    MODELS,
    SEEDS,
    sizes,
    modes,
    BASE,
    np,
    pd,
    put,
    rank,
    st,
    table,
    test,
    tqdm,
    verifylock,
)
from scoring import ID, fitset, main_scores, score, weight


def raw_call(tool, p, d):
    t = time.perf_counter()
    raw = ("\n".join(d.matrix_hex) + "\n").encode()
    out = sp.check_output([str(BIN / tool), p], input=raw)
    a = pd.read_csv(io.BytesIO(out))
    assert len(a) == len(d)
    return a, time.perf_counter() - t


def scale_scores():
    # One actual list per size. Recompute all list-dependent models inside each list.
    seed = SEEDS[0]
    sp.run(
        [
            "c++",
            "-std=c++17",
            "-march=native",
            "-O3",
            str(HERE / "density.cpp"),
            "-o",
            str(BIN / "density"),
        ],
        check=True,
    )
    for p, f in tqdm(CELLS, desc="E5 timing before label access"):
        train = fitset(p, f, seed)
        w = weight(p, f, seed)
        q = test(p, f)
        for n in tqdm(sizes(f), desc=p + " " + f):
            key = f"scale_{p}_{f}_{n}"
            path = DATA / (key + ".pkl")
            if path.exists():
                continue
            part = q.iloc[:n].copy()
            assert len(part) == n
            part["pool"] = 0
            z = part[ID].copy()
            timing = []
            density, td = raw_call("density", p, part)
            reuse, tr = raw_call("sharing", p, part)
            assert np.array_equal(density.W, part.W) and np.allclose(
                reuse, part[reuse.columns]
            )
            for m in tqdm(MODELS, desc=key):
                with threadpool_limits(limits=1):
                    t = time.perf_counter()
                    z[m] = score(m, train, part, seed, w=w)
                    assert np.isfinite(z[m]).all()
                    rank(z, m)
                    elapsed = time.perf_counter() - t
                timing.append(
                    dict(
                        model=m,
                        density_s=td,
                        sharing_s=tr if m != "Direct" else 0,
                        fit_score_rank_s=elapsed,
                    )
                )
            z.attrs["timing"] = timing
            put(path, z)
            table("E5_" + key + ".csv.gz", z)
    from protocol import filelock

    filelock("scale", list(DATA.glob("scale_*.pkl")))


def labelled(p, f, old=False):
    s = "random" if old else "x"
    return pd.read_pickle(DATA / f"labels_{s}_{p}_{f}.pkl")


def open_labels():
    for seal in ["inputs", "blind", "scale"]:
        verifylock(seal)
    for p, f in tqdm(CELLS, desc="Paar1 audit"):
        for s in ["x", "random"] if f in BASE else ["x"]:
            q = test(p, f) if s == "x" else pd.read_pickle(DATA / f"random_{p}_{f}.pkl")
            y = st.blocks(p, s + " " + f, q, "paar_all")
            assert np.array_equal(q.direct, y.direct) and (y.paar <= y.direct).all()
            out = q[["id", "pool", "tie", "direct", "matrix_hex", "group_key"]].copy()
            out["paar"] = y.paar
            out["ns_paar"] = y.ns_paar
            put(DATA / f"labels_{s}_{p}_{f}.pkl", out)
            table(f"labels_{s}_{p}_{f}.csv.gz", out)
    from protocol import filelock

    filelock("labels", list(DATA.glob("labels_*.pkl")))


def measure(d, y, models, budgets=BUDGETS):
    assert d.id.equals(y.id)
    costs = y.paar.to_numpy()
    tie = d.tie.to_numpy()
    ids = d.id.to_numpy()
    for pool, I in d.groupby("pool", sort=False).indices.items():
        n = len(I)
        c = costs[I]
        # Fractional relevance for ties at the lightest 5% cutoff.
        count = math.ceil(0.05 * n)
        cut = np.partition(c, count - 1)[count - 1]
        truth = (c < cut).astype(float)
        truth[c == cut] = (count - truth.sum()) / (c == cut).sum()
        oracle = c.min()
        for m in models:
            v = d[m].to_numpy()[I]
            order = np.lexsort((tie[I], -v))
            all_costs = c[order]
            first = 1 + all_costs.argmin()
            for b in budgets:
                k = math.ceil(n * b)
                winner = all_costs[:k].argmin()
                cost = all_costs[winner]
                tp = truth[order[:k]].sum()
                yield dict(
                    pool=pool,
                    n=n,
                    model=m,
                    budget=b,
                    k=k,
                    oracle=oracle,
                    best=cost,
                    regret=cost - oracle,
                    hit=int(cost == oracle),
                    rank_min=first,
                    precision=tp / k,
                    recall=tp / count,
                    winner=ids[I[order[winner]]],
                    distinct=len(np.unique(v)),
                    ties_at_cut=int((v == v[order[k - 1]]).sum()),
                )


def summary(name, records, dims):
    a = pd.concat(records, ignore_index=True)
    table(name + "_by_pool.csv.gz", a)
    s = a.groupby(dims + ["family", "budget", "model"], as_index=False)[
        ["best", "regret", "hit", "precision", "recall", "distinct"]
    ].mean()
    return table(name + "_summary.csv", s)


def compare():
    main, ab, sensitivity = [], [], []
    for p, f in tqdm(CELLS, desc="E2 / E3"):
        y = labelled(p, f)
        for seed in SEEDS:
            d = main_scores(p, f, seed)
            if f == "hc":
                z = pd.read_pickle(DATA / f"main_small_{p}_{f}_{seed}.pkl")
                sensitivity.append(
                    pd.DataFrame(measure(z, y, MODELS, [0.01])).assign(
                        field=p, family=f, seed=seed
                    )
                )
            main.append(
                pd.DataFrame(measure(d, y, MODELS)).assign(field=p, family=f, seed=seed)
            )
        a = pd.read_pickle(DATA / f"ablate_{p}_{f}.pkl")
        for m in MODELS[1:]:
            a[m + "_Core"] = main_scores(p, f, SEEDS[0])[m]
        ab.append(
            pd.DataFrame(measure(a, y, [m for m in a if m not in ID])).assign(
                field=p, family=f, seed=SEEDS[0]
            )
        )
    summary("E3_hc200", sensitivity, [])
    summary("E2", ab, [])
    s = summary("E3", main, [])
    rows = []
    for (field, family, seed, model), v in (
        pd.concat(main)
        .query("budget==0.01")
        .groupby(["field", "family", "seed", "model"])
    ):
        for target in [0.5, 0.8, 0.9]:
            rows.append(
                dict(
                    field=field,
                    family=family,
                    seed=seed,
                    model=model,
                    target=target,
                    k=int(np.quantile(v.rank_min, target, method="inverted_cdf")),
                )
            )
    table("E5_calls.csv", pd.DataFrame(rows))
    return s[s.budget == 0.01]


def transfer_results():
    a = []
    for p, f in tqdm(CELLS, desc="E6"):
        for mode in modes(f):
            d = pd.read_pickle(DATA / f"shift_{mode}_{p}_{f}.pkl")
            y = labelled(p, f, mode == "random")
            a.append(
                pd.DataFrame(measure(d, y, MODELS)).assign(
                    field=p, family=f, transfer=mode
                )
            )
    s = summary("E6", a, ["transfer"])
    return s[s.budget == 0.01]


def scaling():
    verifylock("scale")
    records = []
    for p, f in tqdm(CELLS, desc="E5 costs"):
        y = labelled(p, f)
        for n in tqdm(sizes(f), desc=f):
            d = pd.read_pickle(DATA / f"scale_{p}_{f}_{n}.pkl")
            timing = {a["model"]: a for a in d.attrs["timing"]}
            for row in measure(d, y.iloc[:n], MODELS):
                m = row["model"]
                part = y.iloc[rank(d, m)[: row["k"]]]
                synth, secs = raw_call("paar_all", p, part)
                assert np.array_equal(synth.paar, part.paar)
                row.update(timing[m])
                total = (
                    row["density_s"] + row["sharing_s"] + row["fit_score_rank_s"] + secs
                )
                records.append(
                    dict(**row, field=p, family=f, synthesis_s=secs, total_s=total)
                )
    return table("E5_scale_cost.csv", pd.DataFrame(records))

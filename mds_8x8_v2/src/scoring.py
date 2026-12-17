"""Unlabelled scoring, with separate dev-only calibration of the Adaptive model."""

import ctypes as ct
import time

from protocol import (
    BIN,
    CELLS,
    DATA,
    FIT,
    ML,
    RESULT,
    SEEDS,
    get,
    np,
    pd,
    put,
    seedof,
    st,
    table,
    test,
    tqdm,
    verifylock,
)

from common import A, B, D, S
from deep import svdd
from models_ad import BEHAVIOR, OVER, SHARE, conditional
from pyod.models.copod import COPOD
from pyod.models.ecod import ECOD
from qcad import score as qcad
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits


CORE = ["W"] + BEHAVIOR
SETS = {
    "F1": S,
    "F2": A,
    "F3": D,
    "F4": ["W"] + B,
    "F5": SHARE,
    "F6": OVER,
    "F56": SHARE + OVER,
    "F456": ["W"] + B + SHARE + OVER,
    "All": S + A + D + ["W"] + B + SHARE + OVER,
    "Core": CORE,
}
ID = ["id", "tie", "pool", "direct"]
WEIGHTS = [0.0, 0.05, 0.15, 0.30, 0.60, 1.0]


def fitset(p, f, seed):
    t = get("x", p, f)
    return (
        t[t.split == "train"]
        .sample(
            n=min(FIT, int((t.split == "train").sum())),
            random_state=seedof("fit2", p, f, seed),
        )
        .reset_index(drop=True)
    )


def prepare(t, q, cols):
    cols = [c for c in cols if t[c].nunique() > 1]
    if not cols:
        return [], None, None
    scale = StandardScaler().fit(t[cols])
    return cols, scale.transform(t[cols]), scale.transform(q[cols])


def nearest(x, y, signed):
    fn = ct.CDLL(str(BIN / "nearest.so")).nearest
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
    fn.argtypes = [arr, arr] + [ct.c_int] * 5 + [arr]
    fn.restype = None
    result = np.zeros(len(y))
    fn(
        np.asfortranarray(x),
        np.asfortranarray(y),
        len(x),
        len(y),
        x.shape[1],
        20,
        int(signed),
        result,
    )
    return result


def pct(q, v):
    a = np.zeros(len(q))
    for ids in q.groupby("pool", sort=False).indices.values():
        a[ids] = rankdata(v[ids]) / len(ids)
    return a


def score(m, t, q, seed, cols=CORE, w=None):
    if m == "Direct":
        return -q.direct.to_numpy(float)
    if m == "Adaptive":
        assert w is not None
        return (1 - w) * pct(q, -q.direct.to_numpy(float)) + w * pct(
            q, conditional(t, q)
        )
    if m == "QCAD":
        beh = [c for c in BEHAVIOR if t[c].nunique() > 1]
        return (
            np.mean([qcad(t, q, "W", [c])[0] for c in beh], axis=0)
            if beh
            else np.zeros(len(q))
        )
    keep, x, z = prepare(t, q, cols)
    if not keep:
        return np.zeros(len(q))
    if m in ["Directional", "symmetric"]:
        signs = np.array([1 if c in ["W", "conflict_rate"] else -1 for c in keep])
        return nearest(x * signs, z * signs, m == "Directional")
    if m == "OCSVM":
        return (
            -OneClassSVM(nu=0.05, gamma="scale", cache_size=512).fit(x).score_samples(z)
        )
    if m == "IForest":
        return (
            -IsolationForest(n_estimators=150, random_state=seed, n_jobs=1)
            .fit(x)
            .score_samples(z)
        )
    if m == "LOF":
        return (
            -LocalOutlierFactor(
                n_neighbors=20, novelty=True, algorithm="brute", n_jobs=1
            )
            .fit(x)
            .score_samples(z)
        )
    if m == "DeepSVDD":
        # A different seeded training subset/order per replicate. Keep initialization fixed.
        return svdd(x[: len(x) // 512 * 512], z)[0]
    cls = {"ECOD": ECOD, "COPOD": COPOD}[m]
    det = cls().fit(x)
    pred = np.zeros(len(q))
    for ids in q.groupby("pool", sort=False).indices.values():
        pred[ids] = det.decision_function(z[ids])
    return pred


def cached(name, t, q, seed, spec, w=None):
    out = q[ID].copy()
    timing = []
    with threadpool_limits(limits=1):
        for tag, (m, cols) in tqdm(spec.items(), desc=name):
            temp = DATA / (name + "_" + tag + ".pkl")
            if not temp.exists():
                start = time.perf_counter()
                a = score(m, t, q, seed, cols, w)
                assert np.isfinite(a).all() and len(a) == len(q)
                pdump = pd.DataFrame({"value": a})
                pdump.attrs.update(seconds=time.perf_counter() - start)
                put(temp, pdump)
            v = pd.read_pickle(temp)
            out[tag] = v.value.to_numpy()
            timing.append(
                dict(
                    task=name,
                    model=tag,
                    seconds=v.attrs["seconds"],
                    unique=out[tag].nunique(),
                    n=len(q),
                )
            )
    table("timing_" + name + ".csv", pd.DataFrame(timing))
    put(DATA / (name + ".pkl"), out)
    return out


def ablate():
    import subprocess as sp

    from protocol import HERE

    sp.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            str(HERE / "nearest.cpp"),
            "-o",
            str(BIN / "nearest.so"),
        ],
        check=True,
    )
    verifylock("inputs")
    spec = {m + "_" + s: (m, c) for m in ML[:6] for s, c in SETS.items() if s != "Core"}
    spec.update(
        {
            "Directional_no_W": ("Directional", BEHAVIOR),
            "Directional_W_only": ("Directional", ["W"]),
            "symmetric_Core": ("symmetric", CORE),
            "symmetric_no_W": ("symmetric", BEHAVIOR),
        }
    )
    for p, f in tqdm(CELLS, desc="E2"):
        t = fitset(p, f, SEEDS[0])
        q = test(p, f)
        name = "ablate_" + p + "_" + f
        a = cached(name, t, q, SEEDS[0], spec)
        a["Context"] = conditional(t, q)
        a["Direct"] = score("Direct", t, q, 0)
        put(DATA / (name + ".pkl"), a)
        table("E2_scores_" + p + "_" + f + ".csv.gz", a)
    return len(spec) + 2


def choose(p, f, t, dev):
    y = st.blocks(p, "development", dev, "paar_all")
    assert np.array_equal(y.direct, dev.direct)
    direct = pct(dev, -dev.direct.to_numpy(float))
    ctx = pct(dev, conditional(t, dev))
    logs = []
    for w in WEIGHTS:
        z = (1 - w) * direct + w * ctx
        vals = []
        for ids in dev.groupby("pool").indices.values():
            order = np.lexsort((dev.tie.to_numpy()[ids], -z[ids]))
            vals.append(
                y.paar.to_numpy()[ids[order[: int(np.ceil(0.01 * len(ids)))]]].min()
            )
        logs.append((w, np.mean(vals)))
    pick = min(logs, key=lambda item: item[1])[0]
    return (
        pick,
        logs,
        pd.DataFrame(dict(id=dev.id, paar=y.paar, ctx=ctx, direct=direct)),
    )


def benchmark():
    verifylock("inputs")
    choices = []
    for p, f in tqdm(CELLS, desc="E3"):
        x = get("x", p, f)
        q = test(p, f)
        dev = x[x.split == "dev"].reset_index(drop=True)
        for seed in tqdm(SEEDS, desc=p + " " + f + " seeds"):
            t = fitset(p, f, seed)
            w, log, d = choose(p, f, t, dev)
            choices.extend(
                dict(field=p, family=f, seed=seed, weight=u, best=b, chosen=u == w)
                for u, b in log
            )
            key = f"{p}_{f}_{seed}"
            table("dev_" + key + ".csv.gz", d)
            results = cached(
                "main_" + key, t, q, seed, {m: (m, CORE) for m in ["Direct"] + ML}, w
            )
            table("E3_scores_" + key + ".csv.gz", results)
            if f == "hc":
                # Secondary, smaller pools. Recompute all pool-dependent scores.
                small = q.copy()
                small["pool"] = np.arange(len(q)) // 200
                a = cached(
                    "main_small_" + key,
                    t,
                    small,
                    seed,
                    {m: (m, CORE) for m in ["Direct"] + ML},
                    w,
                )
                table("E3_scores_hc200_" + key + ".csv.gz", a)
    return table("dev_choices.csv", pd.DataFrame(choices)).query("chosen")


def weight(p, f, seed):
    d = pd.read_csv(RESULT / "dev_choices.csv")
    return float(
        d.loc[
            (d.field == p) & (d.family == f) & (d.seed == seed) & d.chosen, "weight"
        ].item()
    )


def main_scores(p, f, seed):
    return pd.read_pickle(DATA / f"main_{p}_{f}_{seed}.pkl")

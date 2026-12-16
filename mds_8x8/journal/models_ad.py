"""Higher scores rank earlier. No synthesis imports or cost labels here."""

import ctypes as ct

from common import A, B, D, S
from deep import svdd
from pyod.models.copod import COPOD
from pyod.models.ecod import ECOD
from qcad import score as qcad_score
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

from study import (
    BIN,
    DATA,
    FIELDS,
    FIT_MAX,
    MAIN,
    RESULT,
    np,
    pd,
    read,
    save,
    seedof,
    sha,
    tqdm,
    write_json,
)

SHARE = ["reuse_mean", "reuse_sd", "reuse_peak", "reuse_q95", "matching_gain"]
OVER = ["peak_degree", "degree_sd", "conflict_rate", "jaccard_mean", "jaccard_sd"]
BEHAVIOR = ["matching_gain", "reuse_peak", "reuse_q95", "conflict_rate", "jaccard_sd"]
ID = ["id", "matrix_hex", "group_key", "split", "pool", "tie", "direct"]
WEIGHTS = (0.05, 0.15, 0.3, 0.6, 1.0)


def fit_rows(p, f):
    d = read("x", p, f)
    t = d[d.split == "train"]
    assert len(t) > 100 and t.group_key.is_unique
    return t.sample(
        n=min(len(t), FIT_MAX), random_state=seedof("fit", p, f)
    ).reset_index(drop=True)


def coordinates(t, q, cols):
    x = t[cols].to_numpy(float)
    keep = x.std(0) > 1e-10
    if not keep.any():
        return np.zeros((len(x), 1)), np.zeros((len(q), 1))
    norm = StandardScaler().fit(x[:, keep])
    return norm.transform(x[:, keep]), norm.transform(q[cols].to_numpy(float)[:, keep])


def oc(t, q, cols):
    x, z = coordinates(t, q, cols)
    return -OneClassSVM(nu=0.05, gamma="scale", cache_size=256).fit(x).score_samples(z)


def directional(t, q):
    fn = ct.CDLL(str(BIN / "ramp.so")).ramp
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
    fn.argtypes = [arr, arr] + [ct.c_int] * 4 + [arr]
    fn.restype = None
    x, z = coordinates(t, q, ["W"] + BEHAVIOR)
    # Lower values signal anomalies to ramp. Orient high potential reuse toward lower.
    signs = np.array([1, -1, -1, -1, 1, -1])[
        t[["W"] + BEHAVIOR].to_numpy(float).std(0) > 1e-10
    ]
    if not len(signs):
        return np.zeros(len(q))
    x, z = np.asfortranarray(x * signs), np.asfortranarray(z * signs)
    v = np.empty(len(q))
    fn(x, z, len(x), len(z), x.shape[1], 20, v)
    return v


def conditional(t, q):
    # Compute one-sided empirical tail evidence within nearest Direct contexts.
    # No estimate of a target XOR label. Half credit for tied values.
    a = t.W.to_numpy(float)
    b = q.W.to_numpy(float)
    out = np.empty((len(q), len(BEHAVIOR)))
    x = t[BEHAVIOR].to_numpy(float)
    z = q[BEHAVIOR].to_numpy(float)
    n = min(512, len(a))
    for w in np.unique(b):
        near = np.argsort(abs(a - w), kind="stable")[:n]
        idx = b == w
        for j, name in enumerate(BEHAVIOR):
            ref = np.sort(x[near, j])
            left = np.searchsorted(ref, z[idx, j], side="left")
            right = np.searchsorted(ref, z[idx, j], side="right")
            below = (left + right) * 0.5
            tail = below if name == "conflict_rate" else n - below
            out[idx, j] = -np.log((tail + 1) / (n + 1))
    return out.mean(1)


def other_field(p, f, q):
    # Compare signatures under *every* embedding into the target field. Because
    # HC has finite support, a random field transfer can otherwise see copies.
    from dataset import Generator

    other = next(v for v in FIELDS if v != p)
    source = fit_rows(other, f)
    target = Generator(p)
    m = target.m

    def poly(x, c):
        v = 0
        for j in range(8, -1, -1):
            v = m[x][v] ^ ((c >> j) & 1)
        return v

    roots = [x for x in range(256) if not poly(x, int(other, 16))]
    assert len(roots) == 8
    maps = [bytes(poly(x, c) for c in range(256)) for x in roots]
    seen = set(q.group_key)
    ok = [
        all(target.key(bytes.fromhex(h).translate(t)).hex() not in seen for t in maps)
        for h in source.matrix_hex
    ]
    return source.loc[ok]


def base_scores(p, f, q):
    family = f.removeprefix("old_")
    t = fit_rows(p, family)
    assert set(t.group_key).isdisjoint(q.group_key)
    transfer = other_field(p, family, q)
    others = pd.concat(
        [
            fit_rows(p, k).iloc[: FIT_MAX // (len(MAIN) - 1)]
            for k in MAIN
            if k != family
        ],
        ignore_index=True,
    )
    assert set(others.group_key).isdisjoint(q.group_key)
    x, z = coordinates(t, q, D)
    yield "Direct", -q.direct.to_numpy(float)
    for name, model in [
        ("OCSVM_F3", OneClassSVM(nu=0.05, gamma="scale", cache_size=256)),
        ("IForest", IsolationForest(n_estimators=150, random_state=2026, n_jobs=1)),
        (
            "LOF",
            LocalOutlierFactor(
                n_neighbors=20, novelty=True, algorithm="brute", n_jobs=1
            ),
        ),
    ]:
        yield name, -model.fit(x).score_samples(z)
    # PyOD pools the query with train for the ECDF. Score only one unlabeled pool at a time.
    for name, est in [("ECOD", ECOD), ("COPOD", COPOD)]:
        pred = np.empty(len(q))
        model = est().fit(x)
        for idx in q.groupby("pool").indices.values():
            pred[idx] = model.decision_function(z[idx])
        yield name, pred
    # Historical NumPy implementation uses batches of 512.
    cut = len(x) // 512 * 512
    if cut < 512:
        raise RuntimeError("Too few independent training roots for Deep SVDD")
    yield "DeepSVDD", svdd(x[:cut], z)[0]
    beh = [c for c in BEHAVIOR if t[c].nunique() > 1]
    # Average per-feature QCAD scores without query-dependent feature weighting.
    # Quantile width scaling is train-only in the single-feature case.
    qs = [qcad_score(t, q, "W", [c])[0] for c in beh]
    yield "QCAD_adapted", np.mean(qs, axis=0) if qs else np.zeros(len(q))
    yield "Directional", directional(t, q)
    yield "Context", conditional(t, q)
    for name, columns in [
        ("F1_F2", S + A),
        ("F3_12", D[:7]),
        ("F4", B + ["W"]),
        ("F5", SHARE),
        ("F6", OVER),
        ("F3_F5_F6", D + SHARE + OVER),
        ("all", S + A + D + B + ["W"] + SHARE + OVER),
    ]:
        yield "OCSVM_" + name, oc(t, q, columns)
    yield "OCSVM_other_families", oc(others, q, D)
    if len(transfer) >= 100:
        yield "OCSVM_other_field", oc(transfer, q, D)


def blends(d):
    # Combine rank percentiles inside each actual candidate pool.
    for _, idx in d.groupby("pool").indices.items():
        direct = rankdata(d.Direct.to_numpy()[idx]) / len(idx)
        for src in ("Context", "OCSVM_F3"):
            anomaly = rankdata(d[src].to_numpy()[idx]) / len(idx)
            for w in WEIGHTS:
                d.loc[idx, f"{src}_w{w:g}"] = (1 - w) * direct + w * anomaly


def lock_scores(p, f, split):
    tag = "scores_" + split
    path = DATA / f"{tag}_{p}_{f}.pkl"
    lock = RESULT / f"{tag}_{p}_{f}.json"
    if lock.exists():
        check(path, lock)
        return
    x = read("x", p, f)
    q = x[x.split == split].reset_index(drop=True)
    assert len(q) and not {"paar", "bp", "oracle"}.intersection(q)
    d = q[ID].copy()
    with threadpool_limits(limits=1):
        for name, v in tqdm(base_scores(p, f, q), total=19, desc=f"{split} {p} {f}"):
            assert np.shape(v) == (len(q),) and np.isfinite(v).all(), name
            d[name] = v
    blends(d)
    scores = list(d.columns[len(ID) :])
    assert np.isfinite(d[scores].to_numpy()).all()
    if split == "test":
        import json

        pick = json.loads((RESULT / "selection.json").read_text())[
            p + "_" + f.removeprefix("old_")
        ]
        d["Adaptive"] = d[pick]
        d["Adaptive_ablate_context"] = d[pick.replace("Context", "OCSVM_F3")]
    save(tag, p, f, d)
    write_json(
        lock,
        dict(
            file=path.name,
            sha256=sha(path),
            n=len(d),
            features=BEHAVIOR,
            columns=list(d.columns[len(ID) :]),
            selection=sha(RESULT / "selection.json") if split == "test" else None,
        ),
    )


def check(path, lock):
    import json

    meta = json.loads(lock.read_text())
    if meta["sha256"] != sha(path) or (
        meta["selection"] and meta["selection"] != sha(RESULT / "selection.json")
    ):
        raise RuntimeError(f"Changed data after score lock: {path}")

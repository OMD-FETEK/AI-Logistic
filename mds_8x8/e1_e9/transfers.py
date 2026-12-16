"""Out-of-distribution evaluation and label-blind permutation controls."""

import hashlib

# Load the isolated workspace before the shared pilot modules.
from protocol import (
    CELLS,
    DATA,
    EXPLAIN,
    FAMILIES,
    FIELDS,
    FIT,
    MODELS,
    REPEATS,
    RESULT,
    SEEDS,
    SIZE,
    filelock,
    get,
    np,
    pd,
    put,
    seedof,
    table,
    test,
    tqdm,
    verifylock,
)

from dataset import Generator

from datasets import coefs, extract
from scoring import CORE, cached, choose, fitset, main_scores, weight


def exclude_images(t, source, target, dest):
    # Reject any training or calibration example matching under any field isomorphism.
    g = Generator(target)

    def evaluate(x, c):
        v = 0
        for i in range(8, -1, -1):
            v = g.m[x][v] ^ ((c >> i) & 1)
        return v

    roots = [x for x in range(256) if evaluate(x, int(source, 16)) == 0]
    assert len(roots) == 8
    maps = [bytes(evaluate(r, c) for c in range(256)) for r in roots]
    known = set(dest.group_key)
    coeff = set(dest.matrix_hex.map(coefs))

    def clean(h):
        for m in maps:
            a = bytes.fromhex(h).translate(m)
            if g.key(a).hex() in known or bytes(sorted(a[:8])) in coeff:
                return False
        return True

    return t.loc[t.matrix_hex.map(clean)].reset_index(drop=True)


def transfer():
    verifylock("inputs")
    seed = SEEDS[0]
    logs = []
    for p, f in tqdm(CELLS, desc="E6 transfer"):
        dest = test(p, f)
        for mode in ("field", "family", "low_high", "random"):
            other = next(x for x in FIELDS if x != p) if mode == "field" else p
            source = next(x for x in FAMILIES if x != f) if mode == "family" else f
            q = dest
            t = fitset(other, source, seed)
            dev = get("x", other, source).query("split=='dev'").reset_index(drop=True)
            key = f"{mode}_{p}_{f}"
            if mode == "field":
                t = exclude_images(t, other, p, dest)
                dev = exclude_images(dev, other, p, dest)
            if mode == "low_high":
                prior = get("pilot", p, f).query("split!='test'").reset_index(drop=True)
                prior = extract(p, f, prior)
                prior = prior.loc[prior.direct < dest.direct.min()]
                t = (
                    prior.query("split=='train'")
                    .sample(frac=1, random_state=seed)
                    .iloc[:FIT]
                )
                dev = prior.query("split=='dev'").copy()
                assert (
                    t.direct.max() < q.direct.min()
                    and dev.direct.max() < q.direct.min()
                )
            if mode == "random":
                raw = get("pilot", p, "old_" + f)
                q = extract(p, f, raw)
                q["tie"] = np.random.default_rng(seedof(key)).permutation(len(q))
                q["id"] = key + "-" + q.index.astype(str)
                put(DATA / f"random_{p}_{f}.pkl", q)
                table("random_" + p + "_" + f + ".csv.gz", q)
            t = t.reset_index(drop=True)
            dev = dev.reset_index(drop=True)
            assert len(t) >= 512 and len(dev) >= 100
            if other == p:
                assert set(q.group_key).isdisjoint(t.group_key) and set(
                    q.group_key
                ).isdisjoint(dev.group_key)
            if mode in ["field", "low_high"]:
                dev["pool"] = np.arange(len(dev)) // SIZE
                dev["tie"] = np.random.default_rng(seedof("dev", key)).permutation(
                    len(dev)
                )
                dev["id"] = dev.group_key
                w, _, diag = choose(other, source, t, dev)
                table("transfer_dev_" + key + ".csv.gz", diag)
            else:
                w = weight(other, source, seed)
            scores = cached(
                "shift_" + key, t, q, seed, {m: (m, CORE) for m in MODELS}, w
            )
            table("E6_scores_" + key + ".csv.gz", scores)
            logs.append(
                dict(
                    task=mode,
                    field=p,
                    family=f,
                    train_field=other,
                    train_family=source,
                    ntrain=len(t),
                    ndev=len(dev),
                    ntest=len(q),
                    weight=w,
                    train_max=t.direct.max(),
                    test_min=q.direct.min(),
                    train_hash=hashlib.sha256(
                        "".join(t.group_key).encode()
                    ).hexdigest(),
                )
            )
    return table("E6_design.csv", pd.DataFrame(logs))


def permutations():
    seed = SEEDS[0]
    for p, f in tqdm(CELLS, desc="E7 within-pool permutations"):
        t = fitset(p, f, seed)
        w = weight(p, f, seed)
        q = test(p, f).iloc[:EXPLAIN].copy()
        base = main_scores(p, f, seed).iloc[:EXPLAIN]
        assert q.id.equals(base.id)
        for col in tqdm(CORE, desc=f"{p} {f}"):
            for r in range(REPEATS):
                z = q.copy()
                rng = np.random.default_rng(seedof("permutation", p, f, col, r))
                z[col] = z.groupby("pool")[col].transform(
                    lambda a: rng.permutation(a.to_numpy())
                )
                if col == "W":
                    z["direct"] = z.W - 64
                key = f"perm_{p}_{f}_{col}_{r}"
                cached(key, t, z, seed, {m: (m, CORE) for m in MODELS}, w)
    paths = [
        p
        for p in DATA.glob("*.pkl")
        if p.name.startswith(("main_", "shift_", "perm_", "ablate_", "random_"))
    ]
    filelock("blind", paths + [RESULT / "dev_choices.csv"])
    print(
        "Sealed",
        len(paths),
        "score and checkpoint files before opening confirmation labels.",
    )

"""Reconstruct the exclusion set, then continue the two cost-ordered searches."""

import hashlib
import json

# Load the isolated workspace before the shared pilot modules.
from protocol import (
    DATA,
    FAMILIES,
    FIELDS,
    HERE,
    NDEV,
    NTEST,
    NTRAIN,
    ROOT,
    SIZE,
    filelock,
    get,
    np,
    pd,
    put,
    save,
    seedof,
    st,
    table,
    tqdm,
)

from cohorts import ANCHORS, expand, generate, paper_search
from dataset import Generator


def pilot(p):
    checks = json.loads((HERE / "pilot.json").read_text())
    prior = ROOT / "runs/journal/results"
    names = [name for name in checks if name.startswith("pool_" + p + "_")]
    if not all((prior / name).exists() for name in names):
        print("Replaying pilot exclusions using the pinned generator", p)
        generate(p)
    used = set()
    multisets = set()
    for name in tqdm(names, desc=p + " pilot ID checks"):
        f = name[len("pool_" + p + "_") : -7]
        d = pd.read_csv(prior / name) if (prior / name).exists() else get("raw", p, f)
        digest = hashlib.sha256(
            "".join(sorted(d.group_key + d.matrix_hex)).encode()
        ).hexdigest()
        if digest != checks[name]:
            raise RuntimeError("Pilot fingerprint mismatch " + name)
        used.update(d.group_key)
        if f.removeprefix("old_") in FAMILIES:
            multisets.update(d.matrix_hex.map(coefs))
            save(
                "pilot",
                p,
                f,
                d[["matrix_hex", "split", "pool", "group_key"]].reset_index(drop=True),
            )
    return used, multisets


def coefs(h):
    return bytes(sorted(bytes.fromhex(h[:16])))


def fresh(p):
    used, msets = pilot(p)
    g = Generator(p)
    for field, _, family, h, *_ in ANCHORS:
        if p == field:
            used.add(g.key(expand(family, bytes.fromhex(h))).hex())
            msets.add(coefs(h))
    n = NTRAIN + NDEV + NTEST
    for f in FAMILIES:
        path = DATA / f"fresh_{p}_{f}.pkl"
        if not path.exists():
            rows = []
            stream = paper_search(g, f)
            with tqdm(total=n, desc=p + " " + f + " unseen MDS") as bar:
                try:
                    for attempt, (a, t, c) in enumerate(stream, 1):
                        k = g.key(a).hex()
                        coeff = bytes(sorted(a[:8]))
                        if k in used or coeff in msets:
                            continue
                        if not g.lib.mds(a):
                            raise ValueError("Invalid MDS")
                        rows.append((a.hex(), k, attempt, t, c))
                        used.add(k)
                        msets.add(coeff)
                        bar.update()
                        if len(rows) == n:
                            break
                finally:
                    stream.close()
            assert len(rows) == n
            d = pd.DataFrame(
                rows,
                columns=[
                    "matrix_hex",
                    "group_key",
                    "draw",
                    "ls_type",
                    "coefficient_cost",
                ],
            )
            d = d.sample(frac=1, random_state=seedof("confirm", p, f)).reset_index(
                drop=True
            )
            d["split"] = np.repeat(["train", "dev", "test"], [NTRAIN, NDEV, NTEST])
            d["pool"] = d.groupby("split").cumcount() // SIZE
            d["id"] = p + "-" + f + "-v2-" + d.index.astype(str)
            d["tie"] = np.random.default_rng(seedof("tie2", p, f)).permutation(n)
            put(path, d)
        else:
            d = pd.read_pickle(path)
            assert used.isdisjoint(d.group_key) and msets.isdisjoint(
                d.matrix_hex.map(coefs)
            )
            used.update(d.group_key)
            msets.update(d.matrix_hex.map(coefs))
        assert (
            len(d) == n and d.group_key.is_unique and d.matrix_hex.map(coefs).is_unique
        )
        table(f"candidates_{p}_{f}.csv.gz", d)


def extract(p, f, d):
    x = pd.concat(
        [
            d.reset_index(drop=True),
            *(st.blocks(p, f, d, tool) for tool in ["features", "sharing"]),
        ],
        axis=1,
    )
    x["direct"] = x.W - 64
    if f == "hadamard":
        assert x.invol.eq(1).all()
    if "coefficient_cost" in x:
        assert (x.direct == 448 + 8 * x.coefficient_cost).all()
    return x


def create():
    st.build()
    report = []
    for p in FIELDS:
        fresh(p)
        for f in FAMILIES:
            x = extract(p, f, get("fresh", p, f))
            save("x", p, f, x)
            table(
                f"features_{p}_{f}.csv.gz", x.drop(columns=["matrix_hex", "group_key"])
            )
            for split, d in x.groupby("split"):
                assert d.groupby("pool").size().eq(SIZE).all()
                report.append(
                    dict(
                        field=p,
                        family=f,
                        split=split,
                        n=len(d),
                        groups=d.pool.nunique(),
                        min_direct=d.direct.min(),
                        max_direct=d.direct.max(),
                        levels=d.direct.nunique(),
                        signatures=d.group_key.nunique(),
                        coefficient_sets=d.matrix_hex.map(coefs).nunique(),
                    )
                )
    filelock("inputs", list(DATA.glob("x_*.pkl")) + list(DATA.glob("pilot_*.pkl")))
    return table("E1_splits.csv", pd.DataFrame(report))

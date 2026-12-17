"""Paper constructions and versioned, label-free sampling for the ML comparison."""

import gzip
import hashlib
import itertools
import json
import random
from collections import Counter
from functools import reduce
from operator import xor
from protocol import (
    BASE,
    CELLS,
    DATA,
    ROOT,
    SIZE,
    SPLITS,
    bits,
    order,
    filelock,
    get,
    np,
    pd,
    save,
    seedof,
    st,
    table,
    tqdm,
)
from cohorts import expand, paper_search, ANCHORS
from dataset import Generator

DESIGN = ROOT / "design"


def coefs(h):
    return bytes(sorted(bytes.fromhex(h[:16])))


def prior(p, f, g):
    raw = gzip.decompress((DESIGN / f"prior_{p}_{f}.gz").read_bytes())
    assert len(raw) % 11 == 0
    for j in range(0, len(raw), 11):
        row = raw[j : j + 8]
        if f == "old_circulant":
            a = bytes(row[(k - i) % 8] for i in range(8) for k in range(8))
        else:
            a = expand(f.removeprefix("old_"), row)
        yield (
            a.hex(),
            g.key(a).hex(),
            ["train", "dev", "test"][raw[j + 8]],
            int.from_bytes(raw[j + 9 : j + 11], "little"),
        )


def replay(p, f, g):
    stem = p + "_" + f
    mask = np.unpackbits(
        np.frombuffer(
            gzip.decompress((DESIGN / (stem + ".gz")).read_bytes()), dtype=np.uint8
        )
    )
    rows = []
    # Check the original stream before any historical exclusions.
    targets = {
        coefs(h): (uid, (direct - 448) // 8)
        for pp, uid, ff, h, direct, _ in ANCHORS
        if pp == p and f == ff
    }
    minima, found = {}, {}
    stream = paper_search(g, f)
    try:
        for draw in tqdm(
            range(1, int(np.flatnonzero(mask)[-1]) + 1), desc=stem + " MDS stream"
        ):
            a, t, c = next(stream)
            minima.setdefault(t, c)
            if len(found) < len(targets):
                h = bytes(sorted(a[:8]))
                if h in targets:
                    uid, expected = targets[h]
                    assert minima[t] == c == expected
                    found.setdefault(
                        uid,
                        dict(
                            id=uid,
                            field=p,
                            family=f,
                            ls_type=t,
                            min_cost=c,
                            draw=draw,
                            first_row=a[:8].hex(),
                        ),
                    )
            if mask[draw]:
                assert g.lib.mds(a)
                rows.append((a.hex(), g.key(a).hex(), draw, t, c))
    finally:
        stream.close()
    assert len(found) == len(targets)
    if found:
        table("E1_stream_" + stem + ".csv", pd.DataFrame(found.values()))
    return pd.DataFrame(
        rows, columns=["matrix_hex", "group_key", "draw", "ls_type", "coefficient_cost"]
    )


def subspaces():
    # Unique binary RREF bases. The LSB is the first column.
    for pivots in itertools.combinations(range(8), 3):
        choices = []
        for i in pivots:
            xs = [1 << i]
            for j in range(i + 1, 8):
                if j not in pivots:
                    xs += [x ^ (1 << j) for x in xs]
            choices.append(xs)
        yield from itertools.product(*choices)


def hc_rows(g):
    # Algorithm 1 with z=1, using common rescaling before normalization.
    seen = Counter()
    reps = []
    for basis in tqdm(subspaces(), total=97155, desc="HC subspaces"):
        s = [0]
        for b in basis:
            s += [x ^ b for x in s]
        if 1 in s:
            continue
        h = [g.inv[1 ^ x] for x in s]
        v = g.inv[reduce(xor, h)]
        row = bytes(g.m[v][x] for x in h)
        assert reduce(xor, row) == 1
        key = bytes(sorted(row))
        seen[key] += 1
        if seen[key] == 1:
            reps.append((basis, row))
    assert len(reps) == 11811 and set(seen.values()) == {8}
    return reps


def hc(p, g):
    known = {k for _, k, _, _ in prior(p, "hc", g)}
    assert len(known) == 8000
    rows = []
    for basis, row in tqdm(hc_rows(g), desc="HC all minors"):
        a = expand("hc", row)
        assert g.lib.mds(a)
        k = g.key(a).hex()
        rows.append((a.hex(), k, bytes(basis).hex(), k in known))
    d = pd.DataFrame(rows, columns=["matrix_hex", "group_key", "basis_z1", "prior"])
    assert d.group_key.is_unique and d.prior.sum() == 8000
    anchors = {coefs(h) for field, _, f, h, *_ in ANCHORS if field == p and f == "hc"}
    assert anchors <= set(d.matrix_hex.map(coefs))
    # Keep pilot and literature examples out of the held-out pools.
    d["reserved"] = d.prior | d.matrix_hex.map(coefs).isin(anchors)
    return d


def xy_signature(x, y):
    # Permute either set, translate both, or transpose. Canonicalize without
    # sorting matrix entries, which would generally destroy the construction.
    return min(
        bytes(sorted(i ^ z for i in a) + sorted(i ^ z for i in b))
        for a, b in ((x, y), (y, x))
        for z in a
    ).hex()


def cauchy_stream(p, g, tag):
    rng = random.Random(seedof("kranz", tag, p))
    support = range(1 << bits(p))
    for i in itertools.count(1):
        a = rng.sample(support, 8)
        x, y = a[:4], a[4:]
        m = bytes(g.inv[u ^ v] for u in x for v in y)
        assert g.lib.mds(m)
        yield m.hex(), xy_signature(x, y), bytes(x).hex(), bytes(y).hex(), i


def cauchy(p, f, g):
    cols = ["matrix_hex", "group_key", "x_hex", "y_hex", "draw"]
    # Literal 1000 draws without filtering for the Table 4 distribution check.
    paper = pd.DataFrame(
        itertools.islice(cauchy_stream(p, g, "paper"), 1000), columns=cols
    )
    paper["id"] = [f"audit-{p}-{i}" for i in range(len(paper))]
    save("paper", p, f, paper)
    table(f"E1_Kranz_{p}.csv.gz", paper)
    used = set(paper.group_key)
    rows = []
    n = sum(SPLITS[f])
    with tqdm(total=n, desc=f"{p} {f} unique Cauchy") as bar:
        for r in cauchy_stream(p, g, "ml"):
            if r[1] in used:
                continue
            used.add(r[1])
            rows.append(r)
            bar.update()
            if len(rows) == n:
                break
    return pd.DataFrame(rows, columns=cols)


def split(p, f, d):
    n = sum(SPLITS[f])
    assert len(d) == n and d.group_key.is_unique and d.matrix_hex.is_unique
    d = d.sample(frac=1, random_state=seedof("confirm", p, f))
    if f == "hc":
        d = d.sort_values("reserved", ascending=False, kind="stable")
    d = d.reset_index(drop=True)
    d["split"] = np.repeat(["train", "dev", "test"], SPLITS[f])
    if f == "hc":
        assert not d.loc[d.split == "test", "reserved"].any()
        # Mix the two non-test partitions after reserving the unseen test.
        k = sum(SPLITS[f][:2])
        d = pd.concat(
            [
                d.iloc[:k]
                .drop(columns="split")
                .sample(frac=1, random_state=seedof(p, "hc-dev")),
                d.iloc[k:].drop(columns="split"),
            ],
            ignore_index=True,
        )
        d["split"] = np.repeat(["train", "dev", "test"], SPLITS[f])
    d["pool"] = d.groupby("split").cumcount() // SIZE
    d["id"] = p + "-" + f + "-v2-" + d.index.astype(str)
    d["tie"] = np.random.default_rng(seedof("tie2", p, f)).permutation(n)
    if f in BASE:
        h = hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()
        assert h == json.loads((DESIGN / "cohorts.json").read_text())[p + "_" + f], (
            p,
            f,
            h,
        )
    return d


def extract(p, f, d):
    x = pd.concat(
        [
            d.reset_index(drop=True),
            *(st.blocks(p, f, d, tool) for tool in ["features", "sharing"]),
        ],
        axis=1,
    )
    x["direct"] = x.W - order(f) * bits(p)
    if f in ["hadamard", "hc"]:
        assert x.invol.eq(1).all()
    if "coefficient_cost" in x:
        assert (x.direct == 448 + 8 * x.coefficient_cost).all()
    assert np.isfinite(x.select_dtypes(include="number")).all().all()
    return x


def create():
    st.build()
    report = []
    used = {}
    for p, f in CELLS:
        g = Generator(p, order(f))
        if f in BASE:
            for tag in [f, "old_" + f]:
                pilot = pd.DataFrame(
                    prior(p, tag, g),
                    columns=["matrix_hex", "group_key", "split", "pool"],
                )
                save("pilot", p, tag, pilot)
        path = DATA / f"fresh_{p}_{f}.pkl"
        if not path.exists():
            d = (
                replay(p, f, g)
                if f in BASE
                else hc(p, g)
                if f == "hc"
                else cauchy(p, f, g)
            )
            save("fresh", p, f, split(p, f, d))
        d = get("fresh", p, f)
        if order(f) == 8:
            keys = used.setdefault(p, set())
            assert keys.isdisjoint(d.group_key)
            keys.update(d.group_key)
            assert d.matrix_hex.map(coefs).is_unique
        table(f"candidates_{p}_{f}.csv.gz", d)
        x = extract(p, f, d)
        save("x", p, f, x)
        table(f"features_{p}_{f}.csv.gz", x.drop(columns=["matrix_hex", "group_key"]))
        for name, a in x.groupby("split"):
            if name != "train":
                assert a.groupby("pool").size().eq(SIZE).all()
            report.append(
                dict(
                    field=p,
                    family=f,
                    order=order(f),
                    bits=bits(p),
                    split=name,
                    n=len(a),
                    groups=a.pool.nunique(),
                    min_direct=a.direct.min(),
                    max_direct=a.direct.max(),
                    levels=a.direct.nunique(),
                    signatures=a.group_key.nunique(),
                )
            )
    filelock(
        "inputs",
        [p for tag in ["x", "pilot", "paper"] for p in DATA.glob(tag + "_*.pkl")],
    )
    return table("E1_splits.csv", pd.DataFrame(report))

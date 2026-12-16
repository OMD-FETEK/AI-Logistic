"""Generate *unlabelled* pools. Retain field, first row, source and group identity."""

import csv
import hashlib
import io
import random
import subprocess as sp
import zipfile

from circuits import binary, circuit, verify
from common import FAMS
from dataset import Generator

from study import (
    BIN,
    COUNTS,
    DATA,
    HERE,
    MAIN,
    OLD,
    RESULT,
    blocks,
    np,
    pd,
    read,
    save,
    seedof,
    tqdm,
)

R = range(8)

# SKOP15 Table 1, Kumar et al. Table 3 and Liu & Sim Table 4.
# Preserve paper orientations, not the right rotation in the KLSW17 code.
ANCHORS = [
    ("1c3", "SKOP15", "hadamard", "01020391047005e1", 816, 430),
    ("1c3", "Kumar24_A", "hadamard", "01020370049105e1", 816, None),
    ("1c3", "Kumar24_B", "hadamard", "010208384891e10a", 864, None),
    ("11b", "HC_SKOP15_table1", "hc", "0102068c30fb87c4", 1424, None),
    ("1c3", "LS16_T4", "circulant", "010102e108e001a9", 688, 464),
    ("1c3", "LS16_T3", "circulant", "0101910204021291", 704, None),
    ("1c3", "LS16_T2", "circulant", "01010402a9910203", 712, None),
    ("1c3", "LS16_T1", "circulant", "010102e006e19104", 728, None),
    ("1c3", "LS16_T0", "circulant", "010291080406e103", 784, None),
    ("11b", "LS16_T4_AES", "circulant", "01010201748d4604", 728, None),
    ("11d", "LS16_T4_11D", "circulant", "0101028e47100146", 720, None),
]


def expand(f, row):
    return bytes(row[(i + j) % 8 if f == "circulant" else i ^ j] for i in R for j in R)


def references():
    logs = []
    with zipfile.ZipFile(HERE / "KLSW17_64bit_references.zip") as bundle:
        for item in tqdm(
            list(csv.DictReader(io.StringIO(bundle.read("manifest.csv").decode()))),
            desc="KLSW17",
        ):
            raw = bundle.read(item["bp_path"])
            assert hashlib.sha256(raw).hexdigest() == item["sha256"]
            ints = np.fromstring(raw.decode(), dtype=int, sep=" ")
            assert list(ints[:3]) == [1, 64, 64]
            mat = ints[3:].reshape(64, 64).astype("uint8")
            text = circuit(mat)
            count = verify(text, mat, 0)
            pair = {
                "FSE_SKOP15_i_8x8_8": (816, 430),
                "FSE_LiuSim16_8x8_8": (688, 464),
                "FSE_SKOP15_8x8_8": (768, 474),
            }.get(item["id"], (None, None))
            logs.append(
                dict(
                    id=item["id"],
                    source="KLSW17",
                    field=item["representation"],
                    direct=int(mat.sum()) - 64,
                    paar=count,
                    expected_direct=pair[0],
                    expected_paar=pair[1],
                )
            )
            (RESULT / "circuits" / ("ref_" + item["id"] + ".txt")).write_text(text)
    for p, tag, f, h, expected, paired in tqdm(ANCHORS, desc="Hàng đầu đã công bố"):
        a = expand(f, bytes.fromhex(h))
        d = pd.DataFrame({"matrix_hex": [a.hex()]})
        z = blocks(p, tag, d, "paar_all").iloc[0]
        valid = bool(Generator(p).lib.mds(a))
        mat = binary(a.hex(), p)
        invol = bool(np.array_equal((mat @ mat) % 2, np.eye(64)))
        assert verify(circuit(mat), mat, 0) == z.paar
        logs.append(
            dict(
                id=tag,
                field=p,
                source="paper",
                matrix_hex=a.hex(),
                mds=valid,
                invol=invol,
                direct=int(z.direct),
                paar=int(z.paar),
                expected_direct=expected,
                expected_paar=paired,
            )
        )
    out = pd.DataFrame(logs)
    out["direct_match"] = out.direct.eq(out.expected_direct).where(
        out.expected_direct.notna()
    )
    out["paar_match"] = out.paar.eq(out.expected_paar).where(out.expected_paar.notna())
    out.to_csv(RESULT / "references.csv", index=False)
    # Retain discrepancies in ancillary examples instead of silently correcting a paper.
    for name in ("SKOP15", "LS16_T4", "FSE_SKOP15_i_8x8_8", "FSE_LiuSim16_8x8_8"):
        r = out.set_index("id").loc[name]
        if not r.direct_match:
            raise ValueError(f"Failed reference {name}: {r}")
        if not r.paar_match:
            print(
                "WARNING: Paar1 ordering differs from published reference",
                name,
                r.paar,
                r.expected_paar,
            )
    return out


def historical(g):
    # Replay fa0430f's RNG and exclusions. Consume all random draws of variants,
    # retaining only the gốc used in the pure dataset. No legacy labels needed.
    p = g.f
    for fam in FAMS:
        for split, n in [("train", 256), ("cal", 64), ("test", 512)]:
            for i in range(n):
                uid = f"{p}-{fam}-{split}-{i:04d}"
                g.draw(fam, random.Random(seedof("root", uid)), True)
    rng = random.Random(int(p, 16) + 701238)
    for fam in ("cauchy", "hadamard", "hc", "circulant"):
        for _ in range(800):
            list(g.variants(g.draw(fam, rng), rng))
    rows = []
    for pure, n in [(False, 250), (True, 50)]:
        for i in tqdm(range(n), desc=f"{p} replay {'D7' if pure else 'exclusions'}"):
            rng = random.Random(seedof("post-v1", p, i, pure))
            for fam in FAMS[:3] if pure else FAMS:
                for _ in range(1000 if pure else 32):
                    a = g.draw(fam, rng)
                    if pure:
                        rows.append((a.hex(), g.key(a).hex(), fam, i))
                    else:
                        list(g.variants(a, rng))
    d = pd.DataFrame(rows, columns=["matrix_hex", "group_key", "source", "pool"])
    d["position"] = np.arange(len(d))
    for f in OLD:
        part = d.loc[d.source == f[4:]].copy().reset_index(drop=True)
        part["split"] = "test"
        save("raw", p, f, part)


def paper_search(g, f):
    proc = sp.Popen([str(BIN / "search"), g.f, f], stdout=sp.PIPE, text=True)
    try:
        for line in proc.stdout:
            h, typ, cost = line.split()
            yield expand(f, bytes.fromhex(h)), int(typ), int(cost)
        raise RuntimeError(f"Search ended prematurely: {proc.wait()}")
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        proc.stdout.close()


def scaled21(g, rng):
    # Independent constrained Cauchy-like extension, not a transcription of Mousavi.
    # Row 0 has seven units. Each other row has one in its matched column and one
    # in column 7. Denominators are nonzero after the X/Y disjointness check.
    m, inv = g.m, g.inv
    while True:
        *ys, t, s = rng.sample(range(1, 256), 9)
        xs = [m[m[y][s ^ t]][inv[s ^ y]] for y in ys]
        if set(xs).isdisjoint(ys + [t]):
            break
    a = bytes(
        m[m[u][v]][inv[x ^ y]]
        for x, u in [(0, 1)] + [(x, m[x ^ t][inv[s]]) for x in xs]
        for y, v in zip(ys + [t], ys + [s])
    )
    assert a.count(1) == 21
    return a


def draws(g, f):
    if f in ("hadamard", "circulant"):
        yield from paper_search(g, f)
        return
    rng = random.Random(seedof("journal-sources", g.f, f))
    for _ in range(500000 if f == "hc" else 10 * COUNTS[f]):
        a = scaled21(g, rng) if f == "light21" else g.candidate(f, rng)
        if a:
            yield a, -1, -1


def generate(p):
    if not all((DATA / f"raw_{p}_{f}.pkl").exists() for f in OLD):
        historical(Generator(p))
    g = Generator(p)
    reserved = {
        g.key(expand(f, bytes.fromhex(h))).hex()
        for field, _, f, h, _, _ in ANCHORS
        if field == p
    }
    used = set(reserved)
    for f in OLD:
        used.update(read("raw", p, f).group_key)
    for f in MAIN:
        path = DATA / f"raw_{p}_{f}.pkl"
        if path.exists():
            keys = read("raw", p, f).group_key
            assert used.isdisjoint(keys)
            used.update(keys)
            continue
        rows = []
        stream = draws(g, f)
        with tqdm(total=COUNTS[f], desc=f"{p} {f} • MDS", mininterval=1) as bar:
            try:
                for attempt, (a, t, c) in enumerate(stream, 1):
                    key = g.key(a).hex()
                    if key in used:
                        continue
                    if not g.lib.mds(a):
                        raise ValueError(f"Non-MDS {p} {f} {a.hex()}")
                    rows.append((a.hex(), key, attempt, t, c))
                    used.add(key)
                    bar.update()
                    if len(rows) == COUNTS[f]:
                        break
            finally:
                stream.close()
        if len(rows) < 1000 or (f != "hc" and len(rows) != COUNTS[f]):
            raise RuntimeError((p, f, len(rows)))
        d = pd.DataFrame(
            rows,
            columns=["matrix_hex", "group_key", "draw", "ls_type", "coefficient_cost"],
        )
        d = d.sample(frac=1, random_state=seedof("split", p, f)).reset_index(drop=True)
        n = len(d) // 5
        size = 200 if f == "hc" else 1000
        d["split"] = np.repeat(["train", "dev", "test"], [len(d) - 2 * n, n, n])
        if f == "circulant":
            # Keep different arrangements of the same eight coefficients together.
            # Pack whole sets, using the small sets to fill the residual capacity.
            family_id = d.matrix_hex.map(lambda h: bytes(sorted(bytes.fromhex(h[:16]))))
            groups = family_id.value_counts(sort=False).sort_values(
                ascending=False, kind="stable"
            )
            remaining = {
                name: int((d.split == name).sum()) for name in ("train", "dev", "test")
            }
            assign = {}
            for key, num in groups.items():
                target = max(remaining, key=remaining.get)
                assign[key] = target
                remaining[target] -= int(num)
            d["split"] = family_id.map(assign)
            assert d.groupby(family_id).split.nunique().max() == 1
        d["pool"] = d.groupby("split").cumcount() // size
        d["source"] = f
        save("raw", p, f, d)
    return audit(p, reserved)


def audit(p, reserved):
    seen = set()
    log = []
    for f in MAIN + OLD:
        d = read("raw", p, f)
        assert (
            d.group_key.is_unique
            and d.matrix_hex.is_unique
            and seen.isdisjoint(d.group_key)
        )
        if f in MAIN:
            assert reserved.isdisjoint(d.group_key)
        seen.update(d.group_key)
        for name, q in d.groupby("split"):
            log.append(
                dict(
                    field=p,
                    family=f,
                    split=name,
                    n=len(q),
                    groups=q.pool.nunique(),
                    published_overlap=q.group_key.isin(reserved).sum(),
                    attempts=d.draw.max() if "draw" in d else None,
                )
            )
    pd.DataFrame(log).to_csv(RESULT / f"split_{p}.csv", index=False)
    return pd.DataFrame(log)


def features(p):
    hashes = {
        "11b": "63b2c3b0f54a088aa728ed2d4c12cb0e53fe8df70a8f08f19ad08827e44b8cb6",
        "1c3": "27dd90bea935adb00f46686c28a6dcae2801e0db79d03f85ada57ba8446646ca",
    }
    old = np.empty(150000, dtype="float64")
    for f in MAIN + OLD:
        d = read("raw", p, f)
        x = pd.concat(
            [d, blocks(p, f, d, "features"), blocks(p, f, d, "sharing")], axis=1
        )
        x["id"] = p + "-" + f + "-" + x.index.astype(str)
        x["direct"] = x.W - 64
        x["tie"] = np.random.default_rng(seedof("journal-tie", p, f)).permutation(
            len(x)
        )
        if f in OLD:
            old[x.position] = -x.direct
        if f in ("hadamard", "hc", "old_hadamard"):
            assert x.invol.eq(1).all()
        if f in ("hadamard", "circulant"):
            assert (x.direct == 448 + 8 * x.coefficient_cost).all()
        save("x", p, f, x)
        x[
            ["id", "group_key", "matrix_hex", "source", "split", "pool", "tie"]
            + [c for c in ["draw", "coefficient_cost", "ls_type", "position"] if c in x]
        ].to_csv(RESULT / f"pool_{p}_{f}.csv.gz", index=False)
    assert hashlib.sha256(old.tobytes()).hexdigest() == hashes[p], (
        "D7 mismatch with archived scores"
    )

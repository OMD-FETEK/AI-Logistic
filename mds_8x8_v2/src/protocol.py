"""Immutable protocol, per-stage checkpoints, and input integrity checks."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess as sp
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import study as st
from study import OUT, DATA, RESULT, LOCK, BIN

EXE = OUT / "executed"
from study import (
    BUDGETS,
    FIELDS,
    WORKERS,
    np,
    pd,
    put,
    write_json,
)
from study import seedof as seedof
from study import tqdm as tqdm

BASE = ["hadamard", "circulant"]
C4, C8 = "cauchy4_w4", "cauchy4_w8"
FAMILIES = BASE + ["hc", C8, C4]
CELLS = list(product(FIELDS, FAMILIES[:-1])) + [("13", C4), ("19", C4)]
SIZE, FIT = 1000, 8192
SPLITS = {f: (20000, 10000, 100000) for f in BASE + [C8]}
SPLITS.update({"hc": (7811, 1000, 3000), C4: (10000, 3000, 10000)})


def bits(p):
    return int(p, 16).bit_length() - 1


def order(f):
    return 4 if f in (C4, C8) else 8


def sizes(f):
    return sorted({x for x in SIZES if x <= SPLITS[f][-1]} | {SPLITS[f][-1]})


def modes(f):
    if f in BASE:
        return ("field", "family", "low_high", "random")
    if f == "hc":
        return ("family",)
    return ("field", "width")


SEEDS = [619, 1777, 2713, 4013, 5653]
ML = [
    "OCSVM",
    "IForest",
    "LOF",
    "ECOD",
    "COPOD",
    "DeepSVDD",
    "QCAD",
    "Directional",
    "Adaptive",
]
MODELS = ["Direct", *ML]
SIZES = [1000, 5000, 10000, 20000, 50000, 100000]
EXPLAIN = 10000
REPEATS = 3
DRAWS = 20000
P2_NODES = int(os.environ.get("MDS_PAAR2_NODES", "4096"))
BP_SCOPE = os.environ.get("MDS_BP_SCOPE", "pool")
assert P2_NODES >= 0 and BP_SCOPE in ["union", "pool"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fd:
        for buf in iter(lambda: fd.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def source_files():
    return [ROOT / "requirements.txt", ROOT / "README.md"] + [
        p
        for b in (HERE, ROOT, ROOT / "design", ROOT / "tests", ROOT / "tools")
        for p in sorted(b.iterdir())
        if p.suffix in {".cpp", ".py", ".ipynb", ".json", ".gz"}
    ]


def settings():
    return dict(
        fields=sorted({p for p, _ in CELLS}),
        families=FAMILIES,
        models=MODELS,
        cells=CELLS,
        splits=SPLITS,
        size=SIZE,
        fit=FIT,
        seeds=SEEDS,
        primary_budget=0.01,
        budgets=BUDGETS,
        scale={f: sizes(f) for f in FAMILIES},
        workers=WORKERS,
        primary="mean per-pool best Paar1 over training seeds, paired vs Direct; Holm over 45 contrasts",
        e4="all groups, first prespecified seed, top 1% per method, plus anchors",
        bp_scope=BP_SCOPE,
        paar2_nodes=P2_NODES,
        explain=EXPLAIN,
        permutations=REPEATS,
        draws=DRAWS,
    )


def begin(stage):
    if not __debug__ or WORKERS < 1:
        raise RuntimeError("Check python flags and MDS_JOBS")
    for d in (OUT, DATA, LOCK, RESULT, BIN, EXE, RESULT / "circuits"):
        d.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT)
    cfg = dict(
        protocol=settings(),
        python=platform.python_version(),
        machine=platform.machine(),
        compiler=sp.check_output(["c++", "--version"], text=True).splitlines()[0],
        versions={
            s.split("==")[0]: importlib.metadata.version(s.split("==")[0])
            for s in (ROOT / "requirements.txt").read_text().splitlines()
            if s
        },
        files={str(p.relative_to(ROOT)): st.fingerprint(p) for p in source_files()},
    )
    env = RESULT / "environment.json"
    current = json.loads(json.dumps(cfg))
    if env.exists() and json.loads(env.read_text()) != current:
        raise RuntimeError(
            "Code, dependencies or protocol changed. Move runs/e1_e9 to a backup before a new run."
        )
    if not env.exists():
        write_json(env, cfg)
    if stage > 1 and not (LOCK / f"{stage - 1:02}.ok").is_file():
        raise RuntimeError("Missing previous notebook")
    print("Stage", stage, "·", OUT, flush=True)


def complete(stage):
    env = RESULT / "environment.json"
    (LOCK / f"{stage:02}.ok").write_text(sha(env) + "\n")


def table(name, df):
    path = RESULT / name
    tmp = path.with_name("write_" + name)
    df.to_csv(tmp, index=False)
    tmp.replace(path)
    return df


def get(tag, p, f):
    return pd.read_pickle(DATA / f"{tag}_{p}_{f}.pkl")


def save(tag, p, f, d):
    put(DATA / f"{tag}_{p}_{f}.pkl", d)


def rank(d, m):
    return np.lexsort((d.tie.to_numpy(), -d[m].to_numpy()))


def test(p, f):
    x = get("x", p, f)
    return x.loc[x.split == "test"].reset_index(drop=True)


def filelock(name, paths):
    path = LOCK / (name + ".json")
    h = {str(p.relative_to(OUT)): sha(p) for p in sorted(paths)}
    if path.exists() and json.loads(path.read_text()) != h:
        raise RuntimeError("Changed sealed files " + name)
    if not path.exists():
        write_json(path, h)


def verifylock(name):
    for k, h in json.loads((LOCK / (name + ".json")).read_text()).items():
        if sha(OUT / k) != h:
            raise RuntimeError("Hash mismatch " + k)

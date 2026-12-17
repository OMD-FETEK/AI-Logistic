"""Immutable protocol, per-stage checkpoints, and isolated reuse of the pilot tools."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess as sp
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LEGACY = ROOT / "journal"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(LEGACY))
import study as st

OUT = ROOT / "runs" / "e1_e9"
DATA, RESULT, LOCK, BIN, EXE = [
    OUT / s for s in ["data", "results", "locks", "bin", "executed"]
]
# Redirect before importing any of the pilot modules which import these by value.
st.OUT, st.DATA, st.RESULT, st.LOCK, st.BIN = OUT, DATA, RESULT, LOCK, BIN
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

FAMILIES = ["hadamard", "circulant"]
CELLS = list(product(FIELDS, FAMILIES))
NTRAIN, NDEV, NTEST, SIZE, FIT = 20000, 10000, 100000, 1000, 8192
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
    return [ROOT / "requirements.txt"] + [
        p
        for b in (HERE, LEGACY, LEGACY / "lib")
        for p in sorted(b.iterdir())
        if p.suffix in {".cpp", ".py", ".ipynb", ".json", ".zip"}
    ]


def settings():
    return dict(
        fields=FIELDS,
        families=FAMILIES,
        models=MODELS,
        train=NTRAIN,
        dev=NDEV,
        test=NTEST,
        size=SIZE,
        fit=FIT,
        seeds=SEEDS,
        primary_budget=0.01,
        budgets=BUDGETS,
        scale=SIZES,
        workers=WORKERS,
        primary="mean per-pool best Paar1 over training seeds, paired vs Direct; Holm over 18 contrasts",
        e4="all groups, first prespecified seed, top 1% per method, plus anchors",
        bp_scope=BP_SCOPE,
        paar2_nodes=P2_NODES,
        explain=EXPLAIN,
        permutations=REPEATS,
        draws=DRAWS,
    )


def resume_bp_progress_fix(env, current):
    """Admit only the notebook 09 watchdog patch on top of the 4c24e82 run."""
    # Keep the original manifest intact: its digest is recorded by notebooks 01-08.
    if not (LOCK / "08.ok").is_file() or (LOCK / "08.ok").read_text().strip() != sha(
        env
    ):
        return False
    if (
        current["files"]["e1_e9/run.py"]
        != "98da2eddefc31e805c0e3831644af86d5c0c81059d9b9996e94cd314e1d33a59"
    ):
        return False
    if (
        current["files"]["e1_e9/synthesis.py"]
        != "0db075cf6715ed15bb5e161d7a8f209b774e5db0b7cd53c426bdccb858e23ced"
    ):
        return False
    original = {
        "e1_e9/protocol.py": "89f70ec3bd2030fece397b90129e9eb09d71c8c14bcb93139ac4a27e04790b85",
        "e1_e9/run.py": "fbb3e21e7ce45efc17b58964b5d68c79760a805e32899aac1ba58a9cabdbcb97",
        "e1_e9/synthesis.py": "ea1e202bf5e4cb535c12c4c7b3dcecf32b81472c425c6f2eedd2ac8cb832787a",
    }
    expected = dict(current, files={**current["files"], **original})
    if expected != json.loads(env.read_text()):
        return False
    updated = RESULT / "environment_bp.json"
    if updated.exists():
        return json.loads(updated.read_text()) == current
    write_json(updated, current)
    print("Resuming BP with the progress fix. Stages 01-08 remain sealed.", flush=True)
    return True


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
    if (
        env.exists()
        and json.loads(env.read_text()) != current
        and not resume_bp_progress_fix(env, current)
    ):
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
    if stage == 9 and (RESULT / "environment_bp.json").exists():
        env = RESULT / "environment_bp.json"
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

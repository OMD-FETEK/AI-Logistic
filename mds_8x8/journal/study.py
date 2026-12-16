"""Isolated, resumable notebook workspace. Every result belongs to one code version."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess as sp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = HERE / "lib"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SRC))
OUT = ROOT / "runs" / "journal"
DATA = OUT / "data"
RESULT = OUT / "results"
LOCK = OUT / "locks"
BIN = OUT / "bin"
import numpy as np
import pandas as pd
from common import FIELDS, WORKERS
from common import seedof as seedof
from tqdm import tqdm

__all__ = ["np", "seedof"]

MAIN = ["hadamard", "hc", "circulant", "cauchy", "light21"]
OLD = ["old_cauchy", "old_hadamard", "old_circulant"]
COUNTS = dict.fromkeys(MAIN, 100000)
COUNTS["hc"] = 8000
FIT_MAX = 8192
BUDGETS = (0.001, 0.005, 0.01, 0.05, 0.1)


def cohorts():
    return [(p, f) for p in FIELDS for f in MAIN + OLD]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True))
    tmp.replace(path)


def put(path, x):
    tmp = path.with_suffix(".tmp")
    x.to_pickle(tmp)
    tmp.replace(path)


def read(tag, p, f):
    return pd.read_pickle(DATA / f"{tag}_{p}_{f}.pkl")


def save(tag, p, f, x):
    put(DATA / f"{tag}_{p}_{f}.pkl", x)


def fingerprint(file):
    if file.suffix != ".ipynb":
        return sha(file)
    cells = [
        (c["cell_type"], "".join(c["source"]))
        for c in json.loads(file.read_text())["cells"]
    ]
    return hashlib.sha256(json.dumps(cells).encode()).hexdigest()


def boot(stage):
    if not __debug__:
        raise RuntimeError("Python -O disables integrity checks")
    for d in (OUT, DATA, RESULT, LOCK, BIN, OUT / "executed", RESULT / "circuits"):
        d.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT)
    files = [
        file
        for d in (HERE, SRC)
        for file in d.iterdir()
        if file.suffix in (".py", ".cpp", ".ipynb", ".zip")
    ] + [ROOT / "requirements.txt"]
    versions = {
        s.split("==")[0]: importlib.metadata.version(s.split("==")[0])
        for s in (ROOT / "requirements.txt").read_text().splitlines()
        if s
    }
    config = dict(
        python=platform.python_version(),
        versions=versions,
        files={str(file.relative_to(ROOT)): fingerprint(file) for file in files},
    )
    env = RESULT / "environment.json"
    if env.exists() and json.loads(env.read_text()) != config:
        raise RuntimeError(
            "Source or environment changed. Archive runs/journal before starting a new run."
        )
    write_json(env, config)
    prior = stage - 1 if stage < 90 else 6
    if prior and not (LOCK / f"{prior:02}.ok").exists():
        raise RuntimeError(f"Finish notebook {prior:02} first")
    print("Notebook", stage, OUT)


def done(n):
    (LOCK / f"{n:02}.ok").write_text("OK\n")


def build():
    tasks = {
        "validate.so": SRC / "validate.cpp",
        "features": SRC / "features.cpp",
        "paar_all": SRC / "paar.cpp",
        "sharing": HERE / "sharing.cpp",
        "search": HERE / "search.cpp",
        "ramp.so": SRC / "ramp.cpp",
    }
    for name, file in tqdm(tasks.items(), desc="C++17"):
        flags = ["-shared", "-fPIC"] if name.endswith(".so") else []
        sp.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-march=native",
                *flags,
                str(file),
                "-o",
                str(BIN / name),
            ],
            check=True,
        )
    # Reuse historical generators and the exact same all-minors checker.
    path = DATA / "validate.so"
    if not path.exists():
        path.symlink_to(BIN / "validate.so")


def blocks(p, tag, d, tool):
    import io
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        part = d.iloc[i : i + 2048]
        raw = ("\n".join(part.matrix_hex) + "\n").encode()
        cache = DATA / f"{p}_{tool}_{hashlib.sha256(raw).hexdigest()}.pkl"
        if not cache.exists():
            z = pd.read_csv(
                io.BytesIO(sp.check_output([str(BIN / tool), p], input=raw))
            )
            assert len(z) == len(part)
            put(cache, z)
        return pd.read_pickle(cache)

    indices = range(0, len(d), 2048)
    with ThreadPoolExecutor(WORKERS) as ex:
        return pd.concat(
            tqdm(ex.map(one, indices), total=len(indices), desc=f"{p} {tag} {tool}"),
            ignore_index=True,
        )

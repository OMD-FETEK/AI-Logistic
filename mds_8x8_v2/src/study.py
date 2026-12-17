"""Isolated, resumable notebook workspace. Every result belongs to one code version."""

import hashlib
import json
import subprocess as sp
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = HERE
from run_scope import OUT as OUT, BP_SCOPE as BP_SCOPE

DATA, RESULT, LOCK, BIN = [OUT / n for n in ["data", "results", "locks", "bin"]]
import numpy as np
import pandas as pd
from common import WORKERS, FIELDS as FIELDS
from common import seedof as seedof
from tqdm import tqdm

__all__ = ["np", "seedof"]

BUDGETS = (0.001, 0.005, 0.01, 0.05, 0.1)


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


def fingerprint(file):
    if file.suffix != ".ipynb":
        return sha(file)
    cells = [
        (c["cell_type"], "".join(c["source"]))
        for c in json.loads(file.read_text())["cells"]
    ]
    return hashlib.sha256(json.dumps(cells).encode()).hexdigest()


def build():
    tasks = {
        "validate.so": SRC / "validate.cpp",
        "features": SRC / "features.cpp",
        "paar_all": SRC / "paar.cpp",
        "sharing": HERE / "sharing.cpp",
        "search": HERE / "search.cpp",
        "validate4.so": SRC / "validate.cpp",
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
                *(["-DORDER=4"] if name == "validate4.so" else []),
                str(file),
                "-o",
                str(BIN / name),
            ],
            check=True,
        )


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

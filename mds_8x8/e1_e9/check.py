"""Fast deterministic checks for ranking, the distance kernel, both circuit solvers and BP resume."""

import subprocess as sp
import tempfile
from pathlib import Path

import nbformat

# Load the isolated workspace before the shared pilot modules.
from protocol import HERE, np, pd

from circuits import verify

import scoring
from evaluation import measure
from scoring import nearest
from stats import holm


def check():
    notebooks = sorted(HERE.glob("*.ipynb"))
    assert len(notebooks) == 9
    for path in notebooks:
        nb = nbformat.read(path, 4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
    assert np.allclose(holm([0.012, 0.001, 0.03]), [0.024, 0.003, 0.03])
    d = pd.DataFrame(
        dict(id=list("abcde"), pool=0, tie=[1, 0, 2, 3, 4], M=[1, 1, 0, 0, 0])
    )
    a, b = measure(d, d.assign(paar=[9, 10, 9, 12, 11]), ["M"], [0.2, 0.4])
    assert a["best"] == 10 and a["rank_min"] == 2 and b["hit"] and b["recall"] == 0.5
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for task, src in [
            ("bp", HERE / "bp.cpp"),
            ("paar2", HERE / "paar2.cpp"),
            ("nearest.so", HERE / "nearest.cpp"),
        ]:
            extra = ["-fPIC", "-shared"] if task.endswith(".so") else []
            sp.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O3",
                    *extra,
                    str(src),
                    "-o",
                    str(folder / task),
                ],
                check=True,
            )
        # 64x64 invertible triangular map with shared subexpressions.
        mat = np.eye(64, dtype=int)
        mat[4:8, :2] = 1
        mat[8:10, 2:4] = 1
        raw = "1\n64 64\n" + "\n".join(" ".join(map(str, row)) for row in mat) + "\n"

        def run(task, arg):
            return sp.check_output(
                [str(folder / task), arg], input=raw, text=True, stderr=sp.PIPE
            )

        a = run("bp", str(folder / "state"))
        assert verify(a, mat, 0) > 0 and run("bp", str(folder / "state")) == a
        b = run("paar2", "0")
        assert int(b.splitlines()[0].split()[2]) == 1 and verify(b, mat, 0) == 8
        old = scoring.BIN
        scoring.BIN = folder
        rng = np.random.default_rng(167)
        x = rng.normal(size=(38, 6))
        y = rng.normal(size=(18, 6))
        for flag in [True, False]:
            gap = x[None] - y[:, None]
            dist = (np.maximum(0, gap) if flag else abs(gap)).sum(2)
            assert np.allclose(nearest(x, y, flag), np.sort(dist)[:, 19])
        scoring.BIN = old
    print(
        "9 notebooks, paired ranking, Holm, directional and symmetric kNN, Paar2, BP and BP replay passed."
    )


if __name__ == "__main__":
    check()

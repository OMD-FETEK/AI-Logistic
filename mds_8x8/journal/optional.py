"""BP sensitivity only on the union of locked shortlists in pre-specified first pools."""

import math
import subprocess as sp

from circuits import binary, verify

from assessment import locked
from study import BIN, DATA, FIELDS, RESULT, SRC, np, pd, tqdm


def compare():
    dest = RESULT / "bp"
    dest.mkdir(exist_ok=True)
    sp.run(
        ["c++", "-std=c++17", "-O3", str(SRC / "bp_exact.cpp"), "-o", str(BIN / "bp")],
        check=True,
    )
    jobs = {}
    for p in FIELDS:
        for f in ["hadamard", "circulant", "cauchy", "hc"]:
            d = locked(p, f, "test")
            d = d[d.pool == 0]
            k = math.ceil(len(d) * 0.01)
            for m in ("Direct", "Adaptive", "OCSVM_F3"):
                for r in d.iloc[np.lexsort((d.tie, -d[m]))[:k]].itertuples():
                    jobs.setdefault(r.id, [p, f, r.matrix_hex, []])[-1].append(m)
    out = []
    for uid, (p, f, h, models) in tqdm(jobs.items(), desc="BP • first pool only"):
        mat = binary(h, p)
        path = dest / (uid + ".txt")
        if not path.exists():
            raw = (
                "1\n64 64\n" + "\n".join(" ".join(map(str, row)) for row in mat) + "\n"
            )
            state = DATA / (uid + "_" + h + ".state")
            with (DATA / (uid + ".bp.log")).open("a") as log:
                text = sp.check_output(
                    [str(BIN / "bp"), str(state)], input=raw, text=True, stderr=log
                )
            verify(text, mat, 0)
            path.write_text(text)
        gates = verify(path.read_text(), mat, 0)
        out.extend(dict(field=p, family=f, model=m, id=uid, bp=gates) for m in models)
        pd.DataFrame(out).to_csv(RESULT / "bp_cases.csv", index=False)
    result = (
        pd.DataFrame(out).groupby(["field", "family", "model"]).bp.agg(["min", "size"])
    )
    result.to_csv(RESULT / "bp_shortlist.csv")
    return result

"""Bounded Paar2 synthesis and verification on the seed-619 shortlists."""

import subprocess as sp
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from protocol import (
    BIN,
    CELLS,
    HERE,
    MODELS,
    P2_NODES,
    RESULT,
    SEEDS,
    WORKERS,
    filelock,
    np,
    pd,
    rank,
    sha,
    table,
    tqdm,
    verifylock,
    write_json,
)

from circuits import binary, verify

from evaluation import labelled
from scoring import main_scores
from stats import paired_table


def plan():
    verifylock("blind")
    verifylock("inputs")
    verifylock("labels")
    sp.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            "-march=native",
            str(HERE / "paar2.cpp"),
            "-o",
            str(BIN / "paar2"),
        ],
        check=True,
    )
    rows = []
    for p, f in tqdm(CELLS, desc="E4 lock all shortlists"):
        y = labelled(p, f)
        d = main_scores(p, f, SEEDS[0])
        assert y.id.equals(d.id)
        for i, g in d.groupby("pool"):
            k = int(np.ceil(0.01 * len(g)))
            for m in MODELS:
                for j, idx in enumerate(g.index[rank(g, m)[:k]], 1):
                    rows.append(
                        dict(
                            field=p,
                            family=f,
                            pool=i,
                            model=m,
                            rank=j,
                            id=y.id[idx],
                            matrix_hex=y.matrix_hex[idx],
                            paar=y.paar[idx],
                        )
                    )
    choices = pd.DataFrame(rows)
    jobs = choices.sort_values(
        ["pool", "rank", "field", "family", "model"]
    ).drop_duplicates("id")
    a = pd.read_csv(RESULT / "E8_anchors.csv")
    jobs = pd.concat([a, jobs])[
        ["field", "family", "id", "matrix_hex", "paar"]
    ].reset_index(drop=True)
    assert jobs.id.is_unique
    table("E4_membership.csv", choices)
    table("E4_union.csv", jobs)
    filelock("union", [RESULT / "E4_membership.csv", RESULT / "E4_union.csv"])
    print("Unique circuits including references", len(jobs))
    return jobs


def one(job):
    uid = job.id
    folder = RESULT / "paar2" / uid[-3:]
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (uid + ".txt")
    mat = binary(job.matrix_hex, job.field)
    if not path.exists():
        raw = (
            f"1\n{len(mat)} {len(mat)}\n"
            + "\n".join(" ".join(map(str, line)) for line in mat)
            + "\n"
        )
        before = time.monotonic()
        code = sp.check_output(
            [str(BIN / "paar2"), str(P2_NODES)], input=raw, text=True
        )
        assert (
            verify(code, mat, 0)
            == int(code.splitlines()[0].split()[3])
            <= int(job.paar)
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            code + f"# last_segment_seconds {time.monotonic() - before:.6f}\n"
        )
        tmp.replace(path)
    text = path.read_text()
    gates = verify(text, mat, 0)
    nodes, finished, header_gates = map(int, text.splitlines()[0].split()[1:4])
    assert gates == header_gates <= int(job.paar)
    assert finished in (0, 1) and (P2_NODES == 0 or nodes <= P2_NODES)
    return dict(
        id=uid,
        method="paar2",
        gates=gates,
        nodes=nodes,
        complete=finished,
        last_segment_s=float(text.splitlines()[-1].split()[-1]),
        sha256=sha(path),
    )


def run_jobs(jobs):
    assert jobs.id.is_unique
    it = iter(jobs.itertuples())
    pool = ThreadPoolExecutor(WORKERS)
    active = {}

    def submit():
        j = next(it, None)
        if j is not None:
            active[pool.submit(one, j)] = j.id

    rows = []
    started = time.monotonic()
    last_snapshot = 0

    def snapshot():
        nonlocal last_snapshot
        last_snapshot = time.monotonic()
        write_json(
            RESULT / "E4_progress.json",
            dict(
                stage="paar2",
                done=len(rows),
                total=len(jobs),
                active=list(active.values()),
                session_seconds=last_snapshot - started,
            ),
        )
        if rows:
            table("E4_paar2_progress.csv", pd.DataFrame(rows))

    with tqdm(total=len(jobs), desc="E4 Paar2", unit="SLP", mininterval=1) as bar:
        try:
            for _ in range(WORKERS):
                submit()
            snapshot()
            while active:
                finished, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
                if not finished:
                    bar.set_postfix(active=len(active))
                for future in finished:
                    active.pop(future)
                    rows.append(future.result())
                    bar.update()
                    submit()
                if time.monotonic() - last_snapshot >= 300 or (
                    len(rows) == 1 and finished
                ):
                    snapshot()
            snapshot()
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    a = pd.DataFrame(rows).sort_values("id", ignore_index=True)
    assert len(a) == len(jobs)
    return table("E4_paar2_gates.csv", a)


def compare(jobs):
    verifylock("union")
    counts = run_jobs(jobs)
    sel = pd.read_csv(RESULT / "E4_membership.csv").merge(
        counts, on="id", how="left", validate="m:1"
    )
    assert sel.gates.notna().all()
    rows = []
    for (p, f, i, m), g in sel.groupby(["field", "family", "pool", "model"]):
        winner = g.loc[g.gates.idxmin()]
        rows.append(
            dict(
                field=p,
                family=f,
                pool=i,
                model=m,
                best=winner.gates,
                winner=winner.id,
                paired_paar=g.paar.min(),
                k=len(g),
                top1=g.loc[g["rank"] == 1, "gates"].item(),
                agreement=winner.paar == g.paar.min(),
                traversal_complete_fraction=g.complete.mean(),
            )
        )
    a = table("E4_paar2_by_pool.csv", pd.DataFrame(rows))
    anchors = pd.read_csv(RESULT / "E8_anchors.csv").merge(
        counts, on="id", validate="1:1"
    )
    assert len(anchors) == len(pd.read_csv(RESULT / "E8_anchors.csv"))
    table("E8_paar2_anchors.csv", anchors)
    best = a.groupby(["field", "family", "model"], as_index=False).best.min()
    match = best.merge(
        anchors[["field", "family", "id", "gates"]], on=["field", "family"], how="left"
    )
    match["delta"] = match.best - match.gates
    table("E8_paar2_comparison.csv", match)
    # No full-pool oracle here. Report the fraction of strict wins over Direct
    # separately, without assigning a hit rate to a partial shortlist.
    return paired_table(a, "E9_paar2_shortlist", ["family"])

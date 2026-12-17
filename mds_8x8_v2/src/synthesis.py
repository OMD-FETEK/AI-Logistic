"""Paar-II sensitivity and optional Boyar-Peralta verification."""

import subprocess as sp
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from protocol import (
    BIN,
    BP_SCOPE,
    CELLS,
    C4,
    C8,
    DATA,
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
    for name in ["paar2"] if BP_SCOPE == "off" else ["paar2", "bp"]:
        src = HERE / f"{name}.cpp"
        sp.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-march=native",
                str(src),
                "-o",
                str(BIN / name),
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
    print("Unique circuits including references", len(jobs), "BP scope", BP_SCOPE)
    return jobs


def one(job, method):
    if method == "bp" and BP_SCOPE == "off":
        raise RuntimeError("BP is disabled for this run")
    uid = job.id
    folder = RESULT / method / uid[-3:]
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (uid + ".txt")
    state = DATA / "state" / uid[-3:]
    state.mkdir(exist_ok=True, parents=True)
    mat = binary(job.matrix_hex, job.field)
    check = state / (uid + ".state")
    log = state / (uid + "." + method + ".log")
    if not path.exists():
        raw = (
            f"1\n{len(mat)} {len(mat)}\n"
            + "\n".join(" ".join(map(str, line)) for line in mat)
            + "\n"
        )
        arg = str(check) if method == "bp" else str(P2_NODES)
        before = time.monotonic()
        with log.open("a") as err:
            code = sp.check_output(
                [str(BIN / method), arg], input=raw, text=True, stderr=err
            )
        gates = verify(code, mat, 0)
        if method == "paar2":
            assert gates == int(code.splitlines()[0].split()[3]) and gates <= int(
                job.paar
            )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            code + f"# last_segment_seconds {time.monotonic() - before:.6f}\n"
        )
        tmp.replace(path)
    text = path.read_text()
    gates = verify(text, mat, 0)
    if method == "bp":
        check.unlink(missing_ok=True)
    log.unlink(missing_ok=True)
    nodes, finished = (
        map(int, text.splitlines()[0].split()[1:3]) if method == "paar2" else (None, 1)
    )
    return dict(
        id=uid,
        method=method,
        gates=gates,
        nodes=nodes,
        complete=finished,
        last_segment_s=float(text.splitlines()[-1].split()[-1]),
        sha256=sha(path),
    )


def run_jobs(jobs, method, name):
    assert jobs.id.is_unique
    it = iter(jobs.itertuples())
    pool = ThreadPoolExecutor(WORKERS)
    active = {}

    def submit():
        j = next(it, None)
        if j is not None:
            active[pool.submit(one, j, method)] = j.id

    rows = []
    started = time.monotonic()
    last_snapshot = 0

    def snapshot():
        nonlocal last_snapshot
        last_snapshot = time.monotonic()
        write_json(
            RESULT / "E4_progress.json",
            dict(
                stage=name,
                done=len(rows),
                total=len(jobs),
                active=list(active.values()),
                session_seconds=last_snapshot - started,
            ),
        )
        if rows:
            table("E4_" + name + "_progress.csv", pd.DataFrame(rows))

    with tqdm(total=len(jobs), desc="E4 " + name, unit="SLP", mininterval=1) as bar:
        try:
            for _ in range(WORKERS):
                submit()
            snapshot()
            while active:
                finished, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
                if not finished:
                    message = []
                    # Keys are Futures. Values are the IDs used for checkpoint files.
                    for uid in active.values():
                        path = DATA / "state" / uid[-3:] / (uid + "." + method + ".log")
                        try:
                            with path.open("rb") as fh:
                                size = fh.seek(0, 2)
                                fh.seek(max(0, size - 256))
                                lines = fh.read().decode(errors="ignore").splitlines()
                        except FileNotFoundError:
                            # Log not created yet or already removed by the worker.
                            continue
                        if lines and lines[-1].split():
                            message.append(uid[-6:] + "@" + lines[-1].split()[0])
                    bar.set_postfix_str("active gate " + " ".join(message))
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
    a = pd.DataFrame(rows).sort_values("id")
    assert len(a) == len(jobs)
    return table("E4_" + name + "_gates.csv", a)


def compare(jobs, method):
    verifylock("union")
    counts = run_jobs(jobs, method, method)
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
    a = table("E4_" + method + "_by_pool.csv", pd.DataFrame(rows))
    anchors = pd.read_csv(RESULT / "E8_anchors.csv").merge(
        counts, on="id", validate="1:1"
    )
    assert len(anchors) == len(pd.read_csv(RESULT / "E8_anchors.csv"))
    table("E8_" + method + "_anchors.csv", anchors)
    best = a.groupby(["field", "family", "model"], as_index=False).best.min()
    match = best.merge(
        anchors[["field", "family", "id", "gates"]], on=["field", "family"], how="left"
    )
    match["delta"] = match.best - match.gates
    table("E8_" + method + "_comparison.csv", match)
    # No full-pool oracle here. Report the fraction of strict wins over Direct
    # separately, without assigning a hit rate to a partial shortlist.
    return paired_table(a, "E9_" + method + "_shortlist", ["family"])


def complete_pool(early=False):
    if BP_SCOPE != "pool":
        return
    verifylock("union")
    verifylock("labels")
    rows = []
    sequence = sorted(CELLS, key=lambda t: (t[1] != C4, t[1] != C8, t[1] == "hc"))
    for p, f in tqdm(sequence, desc="BP full 4 bit" if early else "BP full 100%"):
        if early and f != C4:
            continue
        y = labelled(p, f)
        jobs = y.assign(field=p, family=f)
        counts = run_jobs(jobs, "bp", "bp_all_" + p + "_" + f)
        bp = y.id.map(counts.set_index("id").gates)
        assert bp.notna().all()
        from evaluation import measure

        for seed in SEEDS:
            d = main_scores(p, f, seed)
            rec = pd.DataFrame(measure(d, y.assign(paar=bp), MODELS))
            rows.append(rec.assign(field=p, family=f, seed=seed))
        table(f"E4_full_BP_{p}_{f}.csv.gz", pd.concat(rows[-len(SEEDS) :]))
    if early:
        a = table("E4_full_BP_w4.csv.gz", pd.concat(rows))
        return paired_table(a.loc[a.budget == 0.01], "E9_full_BP_w4", ["family"])
    a = table("E4_full_BP.csv.gz", pd.concat(rows))
    return paired_table(a.loc[a.budget == 0.01], "E9_full_BP", ["family"])

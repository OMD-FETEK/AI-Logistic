"""Post-selection diagnostics for Direct XOR at the primary budget."""

from math import comb
from pathlib import Path

from protocol import CELLS, SIZE, SPLITS, RESULT, np, pd, tqdm


def tie_stats(direct, costs, tie, k):
    """Average the minimum over uniform subsets at the Direct cutoff.

    If the first chosen tied candidate is at sorted index j, the other s-1
    choices come from the n-j-1 later entries. Count subsets exactly. Equal
    synthesis costs are distinct candidates and need no special ordering.
    """
    direct, costs, tie = map(np.asarray, (direct, costs, tie))
    if not 1 <= k <= len(costs) or not direct.shape == costs.shape == tie.shape:
        raise ValueError("Invalid budget or candidate arrays")
    idx = np.lexsort((tie, direct))
    cutoff = direct[idx[k - 1]]
    fixed = costs[direct < cutoff]
    boundary = np.sort(costs[direct == cutoff])
    n, slots = len(boundary), k - len(fixed)
    oracle = int(costs.min())
    limit = int(fixed.min()) if fixed.size else int(boundary[-1])
    total = comb(n, slots)
    weighted = hits = 0
    for j in range(n - slots + 1):
        best = min(limit, int(boundary[j]))
        count = comb(n - j - 1, slots - 1)
        weighted += best * count
        if best == oracle:
            hits += count
    return dict(
        levels=len(np.unique(direct)),
        ties=n,
        slots=slots,
        fixed_direct=int(costs[idx[:k]].min()),
        expected_direct=weighted / total,
        expected_hit=hits / total,
        optimistic=min(limit, int(boundary[0])),
        oracle=oracle,
    )


def audit(src=RESULT, out=None):
    src = Path(src)
    out = Path(out or src)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p, f in tqdm(CELLS, desc="Direct XOR tie analysis"):
        cols = ["pool", "tie", "direct", "paar"]
        labels = pd.read_csv(src / f"labels_x_{p}_{f}.csv.gz", usecols=cols)
        if (
            len(labels) != SPLITS[f][-1]
            or not labels.tie.is_unique
            or labels.isna().any().any()
            or not labels.groupby("pool").size().eq(SIZE).all()
        ):
            raise ValueError(f"Malformed pool labels for {p} {f}")
        for pool, g in labels.groupby("pool"):
            rows.append(
                dict(
                    field=p,
                    family=f,
                    pool=pool,
                    **tie_stats(g.direct, g.paar, g.tie, SIZE // 100),
                )
            )
    data = pd.DataFrame(rows)
    summary = (
        data.drop(columns=["field", "pool"]).groupby("family", as_index=False).mean()
    )
    data.to_csv(out / "direct_ties_by_pool.csv", index=False)
    summary.to_csv(out / "direct_ties_summary.csv", index=False)
    return summary

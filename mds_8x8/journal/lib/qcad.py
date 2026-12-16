"""Out-of-sample adaptation of Li & van Leeuwen QCAD. Train-only quantile forests.
One scalar context gives an exact cache key. Use enclosing quantile interval
as in the paper (not the shifted Python index in the legacy repository)."""

import time

import numpy as np
from quantile_forest import RandomForestQuantileRegressor
from tqdm import tqdm


def score(train, test, ctx, beh):
    t = time.perf_counter()
    x = train[ctx].to_numpy(float)
    y = train[beh].to_numpy(float)
    z = test[beh].to_numpy(float)
    span = np.ptp(y, axis=0)
    z = (z - y.min(0)) / span
    y = (y - y.min(0)) / span
    out = np.zeros_like(z)
    query = test[ctx].to_numpy()
    rng = np.random.default_rng(2026)
    tie = rng.permutation(len(x))
    for c in tqdm(np.unique(query), desc="QCAD " + ctx):
        idx = np.lexsort((tie, abs(x - c)))[:1000]
        mask = query == c
        for j in range(len(beh)):
            rf = RandomForestQuantileRegressor(
                n_estimators=10,
                min_samples_split=10,
                max_samples_leaf=None,
                random_state=0,
                n_jobs=1,
            )
            rf.fit(x[idx, None], y[idx, j])
            q = rf.predict([[c]], quantiles=np.linspace(0, 1, 101).tolist())[0]
            width = np.diff(q)
            val = z[mask, j]
            loc = np.clip(np.searchsorted(q, val, side="right") - 1, 0, 99)
            gap = np.maximum(np.maximum(q[0] - val, val - q[-1]), 0)
            out[mask, j] = 1000 * np.where(
                gap > 0, width.max() * (1 + gap / max(q[75] - q[25], 1e-9)), width[loc]
            )
    if len(beh) > 1:
        out = out.clip(max=100)
        weights = []
        for v in out.T:
            edges = np.linspace(0, v.max(), 101)
            vs = np.sort(v)
            counts = vs.searchsorted(edges + 1, side="left") - vs.searchsorted(
                edges, side="right"
            )
            weights.append(np.dot(counts, edges + 1))
        if max(weights) > 0:
            out *= 2 - np.array(weights) / max(weights)
    return out.mean(1), time.perf_counter() - t

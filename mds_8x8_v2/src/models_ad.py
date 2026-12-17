import numpy as np

SHARE = ["reuse_mean", "reuse_sd", "reuse_peak", "reuse_q95", "matching_gain"]
OVER = ["peak_degree", "degree_sd", "conflict_rate", "jaccard_mean", "jaccard_sd"]
BEHAVIOR = ["matching_gain", "reuse_peak", "reuse_q95", "conflict_rate", "jaccard_sd"]


def conditional(t, q):
    # Compute one-sided empirical tail evidence within nearest Direct contexts.
    # No estimate of a target XOR label. Half credit for tied values.
    a = t.W.to_numpy(float)
    b = q.W.to_numpy(float)
    out = np.empty((len(q), len(BEHAVIOR)))
    x = t[BEHAVIOR].to_numpy(float)
    z = q[BEHAVIOR].to_numpy(float)
    n = min(512, len(a))
    for w in np.unique(b):
        near = np.argsort(abs(a - w), kind="stable")[:n]
        idx = b == w
        for j, name in enumerate(BEHAVIOR):
            ref = np.sort(x[near, j])
            left = np.searchsorted(ref, z[idx, j], side="left")
            right = np.searchsorted(ref, z[idx, j], side="right")
            below = (left + right) * 0.5
            tail = below if name == "conflict_rate" else n - below
            out[idx, j] = -np.log((tail + 1) / (n + 1))
    return out.mean(1)

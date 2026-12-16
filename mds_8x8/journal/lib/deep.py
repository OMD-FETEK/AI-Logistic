"""One-class Deep SVDD, Ruff et al. (2018). NumPy implementation, fixed centre, bias-free MLP."""

import time

import numpy as np


def svdd(train, test):
    t = time.perf_counter()
    rng = np.random.default_rng(2026)
    dims = [train.shape[1], 32, 16, 8]
    w = [rng.normal(size=(i, j)) * np.sqrt(2 / i) for i, j in zip(dims, dims[1:])]

    def forward(x):
        h = [x]
        for a in w[:-1]:
            z = h[-1] @ a
            h.append(np.where(z >= 0, z, z * 0.01))
        return h, h[-1] @ w[-1]

    c = forward(train)[1].mean(0)
    c = np.where(abs(c) < 0.1, np.where(c < 0, -0.1, 0.1), c)
    m = [np.zeros_like(a) for a in w]
    v = [x.copy() for x in m]
    step = 0
    for epoch in range(30):
        lr = 0.001 if epoch < 20 else 0.0001
        for idx in np.split(rng.permutation(len(train)), len(train) // 512):
            h, y = forward(train[idx])
            delta = (2 / len(idx)) * (y - c)
            step += 1
            for i in [2, 1, 0]:
                grad = h[i].T @ delta + 1e-6 * w[i]
                if i:
                    delta = (delta @ w[i].T) * np.where(h[i] >= 0, 1, 0.01)
                m[i] = 0.9 * m[i] + 0.1 * grad
                v[i] = 0.999 * v[i] + 0.001 * grad**2
                w[i] -= (
                    lr
                    * (m[i] / (1 - 0.9**step))
                    / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
                )
    fit = time.perf_counter() - t
    return ((forward(test)[1] - c) ** 2).sum(1), fit

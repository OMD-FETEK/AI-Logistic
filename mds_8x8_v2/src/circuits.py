"""Binary expansion, XOR circuits and independent output checks."""

import heapq

import numpy as np


def binary(h, f):
    n = 4 if len(h) == 32 else 8
    w = 4 if int(f, 16) < 256 else 8
    assert len(h) == 2 * n * n and (n, w) in {(4, 4), (4, 8), (8, 8)}
    a = np.frombuffer(bytes.fromhex(h), dtype=np.uint8).reshape(n, n).astype(int)
    cols = []
    for b in range(w):
        cols.append(a.copy())
        a = (a << 1) ^ ((a >> (w - 1)) * int(f, 16))
    return (
        np.unpackbits(
            np.stack(cols, axis=-1).astype(np.uint8)[..., None],
            axis=-1,
            bitorder="little",
        )[..., :w]
        .transpose(0, 3, 1, 2)
        .reshape(n * w, n * w)
    )


def verify(text, mat, offset):
    wires = {f"x{i + offset}": 1 << i for i in range(len(mat))}
    gates = 0
    for line in text.splitlines():
        if "=" not in line:
            continue
        lhs, rhs = map(str.strip, line.split("="))
        v = 0
        for term in rhs.split("+"):
            v ^= wires[term.strip()]
        gates += rhs.count("+")
        wires[lhs] = v
    for i, row in enumerate(mat):
        assert wires[f"y{i + offset}"] == sum(int(b) << j for j, b in enumerate(row)), i
    return gates


def circuit(m):
    loc = [
        int.from_bytes(x, "little") for x in np.packbits(m.T, axis=1, bitorder="little")
    ]
    code = []
    heap = []

    def push(i, j):
        n = (loc[i] & loc[j]).bit_count()
        if n >= 2:
            heapq.heappush(heap, (-n, i, j))

    for j in range(len(m)):
        for i in range(j):
            push(i, j)
    while heap:
        neg, i, j = heapq.heappop(heap)
        shared = loc[i] & loc[j]
        if shared.bit_count() != -neg:
            push(i, j)
            continue
        u = len(loc)
        loc.append(shared)
        loc[i] ^= shared
        loc[j] ^= shared
        code.append(f"x{u} = x{i} + x{j}")
        for k in range(u):
            push(k, u)
    u = len(loc)
    for i in range(len(m)):
        wires = [f"x{k}" for k, col in enumerate(loc) if col >> i & 1]
        while len(wires) > 1:
            a, b = wires.pop(0), wires.pop(0)
            code.append(f"x{u} = {a} + {b}")
            wires.append(f"x{u}")
            u += 1
        code.append(f"y{i} = " + wires[0])
    return "\n".join(code) + "\n"

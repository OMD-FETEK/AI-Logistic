"""Field operations, validation and reproducible candidate generation."""

import ctypes as ct
import hashlib
from functools import reduce
from operator import xor

R = range(8)


def field(p):
    def mul(a, b):
        z = 0
        while b:
            if b & 1:
                z ^= a
            b >>= 1
            a = (a << 1) ^ (p if a & 128 else 0)
        return z

    m = [bytes(mul(i, j) for j in range(256)) for i in range(256)]
    return m, [0] + [r.index(1) for r in m[1:]]


class Generator:
    def __init__(self, f):
        self.f = f
        self.m, self.inv = field(int(f, 16))
        self.lib = ct.CDLL("./data/validate.so")
        self.lib.setup(int(f, 16))
        self.lib.key.argtypes = [ct.c_char_p, ct.c_void_p]
        self.lib.mds.argtypes = [ct.c_char_p]
        self.buf = ct.create_string_buffer(512)
        self.seen = set()

    def key(self, a):
        self.lib.key(a, self.buf)
        return hashlib.sha256(self.buf.raw).digest()

    def remember(self, a):
        k = self.key(a)
        if k in self.seen:
            raise ValueError("Repeated parent signature")
        self.seen.add(k)

    def candidate(self, fam, rng, old=False):
        m, inv = self.m, self.inv
        if fam == "cauchy":
            x = rng.sample(range(256), 16)
            return bytes(inv[i ^ j] for i in x[:8] for j in x[8:])
        if fam == "circulant":
            row = (
                [rng.randrange(1, 256) for _ in R]
                if old
                else rng.choices(range(1, 256), k=8)
            )
            return bytes(row[(j - i) % 8] for i in R for j in R)
        if fam == "hc":
            u = [0]
            while len(u) < 8:
                v = rng.randrange(1, 256)
                if v not in u:
                    u.extend([j ^ v for j in u])
            z = rng.choice([i for i in range(1, 256) if i not in u])
            h = bytes(inv[i ^ z] for i in u)
        else:
            assert fam == "hadamard"
            h = bytes(rng.sample(range(1, 256), 8))
        v = reduce(xor, h)
        if v:
            return bytes(m[h[i ^ j]][inv[v]] for i in R for j in R)

    def draw(self, fam, rng, old=False):
        for _ in range(100000):
            a = self.candidate(fam, rng, old)
            if a and self.lib.mds(a) and self.key(a) not in self.seen:
                self.remember(a)
                return a
        raise RuntimeError(
            f"Không tìm thấy gốc khác lớp cho {fam}. Đã có {len(self.seen)} gốc."
        )

    def variants(self, a, rng, old=False):
        m = self.m
        yield a
        for c in rng.sample(range(2, 256), 15):
            yield a.translate(m[c])

        def choose(n):
            return (
                [rng.randrange(1, 256) for _ in range(n)]
                if old
                else rng.choices(range(1, 256), k=n)
            )

        for _ in range(16):
            l = [1] + choose(7)
            r = choose(8)
            yield bytes(m[m[l[i]][a[i * 8 + j]]][r[j]] for i in R for j in R)

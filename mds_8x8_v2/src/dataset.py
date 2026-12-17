"""Field operations, validation and reproducible candidate generation."""

from protocol import BIN
import ctypes as ct
import hashlib

R = range(8)


def field(p):
    q = 1 << (p.bit_length() - 1)

    def mul(a, b):
        z = 0
        while b:
            if b & 1:
                z ^= a
            b >>= 1
            a = (a << 1) ^ (p if a & (q // 2) else 0)
        return z

    m = [bytes(mul(i, j) for j in range(q)) for i in range(q)]
    return m, [0] + [r.index(1) for r in m[1:]]


class Generator:
    def __init__(self, f, order=8):
        self.order = order
        self.f = f
        self.m, self.inv = field(int(f, 16))
        self.lib = ct.CDLL(str(BIN / ("validate4.so" if order == 4 else "validate.so")))
        self.lib.setup(int(f, 16))
        self.lib.key.argtypes = [ct.c_char_p, ct.c_void_p]
        self.lib.mds.argtypes = [ct.c_char_p]
        self.buf = ct.create_string_buffer(512)

    def key(self, a):
        assert len(a) == self.order**2
        self.lib.key(a, self.buf)
        return hashlib.sha256(self.buf.raw).digest()

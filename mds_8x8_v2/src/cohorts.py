from protocol import BIN
import subprocess as sp

R = range(8)
ANCHORS = [
    ("1c3", "SKOP15", "hadamard", "01020391047005e1", 816, 430),
    ("11b", "HC_SKOP15_table1", "hc", "0102068c30fb87c4", 1424, 651),
    ("1c3", "LS16_T4", "circulant", "010102e108e001a9", 688, 464),
    ("1c3", "LS16_T3", "circulant", "0101910204021291", 704, None),
    ("1c3", "LS16_T2", "circulant", "01010402a9910203", 712, None),
    ("1c3", "LS16_T1", "circulant", "010102e006e19104", 728, None),
    ("1c3", "LS16_T0", "circulant", "010291080406e103", 784, None),
    ("11b", "LS16_T4_AES", "circulant", "01010201748d4604", 728, None),
]


def expand(f, row):
    return bytes(row[(i + j) % 8 if f == "circulant" else i ^ j] for i in R for j in R)


def paper_search(g, f):
    proc = sp.Popen([str(BIN / "search"), g.f, f], stdout=sp.PIPE, text=True)
    try:
        for line in proc.stdout:
            h, typ, cost = line.split()
            yield expand(f, bytes.fromhex(h)), int(typ), int(cost)
        raise RuntimeError(f"Search ended prematurely: {proc.wait()}")
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        proc.stdout.close()

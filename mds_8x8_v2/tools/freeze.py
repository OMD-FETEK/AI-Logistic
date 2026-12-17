"""One-time conversion of unlabelled historical inputs to reproducible search masks."""

from pathlib import Path
import sys, gzip, hashlib, json
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parents[1] / "design"


def store(name, raw):
    (out / (name + ".gz")).write_bytes(gzip.compress(raw, mtime=0))


meta = {}
for p in ["11b", "1c3"]:
    for f in ["hadamard", "circulant"]:
        stem = p + "_" + f
        d = pd.read_csv(Path(sys.argv[1]) / f"candidates_{stem}.csv.gz")
        assert d.draw.is_unique
        mask = np.zeros(d.draw.max() + 1, dtype="uint8")
        mask[d.draw] = 1
        store(stem, np.packbits(mask).tobytes())
        meta[stem] = hashlib.sha256(d.to_csv(index=False).encode()).hexdigest()
    for f in ["hadamard", "circulant", "old_hadamard", "old_circulant", "hc"]:
        d = pd.read_csv(
            Path(sys.argv[2]) / f"pool_{p}_{f}.csv.gz",
            usecols=["matrix_hex", "split", "pool"],
        )
        if f in ("hadamard", "circulant"):
            d = d[d.split != "test"]
        raw = b"".join(
            bytes.fromhex(h[:16])
            + bytes([["train", "dev", "test"].index(s)])
            + int(i).to_bytes(2, "little")
            for h, s, i in d.itertuples(index=False, name=None)
        )
        store("prior_" + p + "_" + f, raw)
(out / "cohorts.json").write_text(json.dumps(meta, indent=2) + "\n")

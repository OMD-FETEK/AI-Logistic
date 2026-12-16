import os

FIELDS = ["11b", "1c3"]
FAMS = ("cauchy", "hadamard", "circulant", "hc")
WORKERS = max(1, int(os.getenv("MDS_JOBS", min(6, os.cpu_count() or 2))))


def seedof(*parts):
    import hashlib

    return int(hashlib.sha256(repr((20261217, *parts)).encode()).hexdigest()[:8], 16)


S = [
    "ones",
    "distinct",
    "mode",
    "entropy",
    "row_unique_mean",
    "col_unique_mean",
    "row_unique_sd",
    "col_unique_sd",
]
A = ["rank_plus_I", "trace_w", "invol"]
D = ["d1_min", "d1_max", "d1_sd"] + [
    f"d{i}_{j}" for i in [2, 3] for j in ("min", "max", "mean", "sd")
]
B = ["byte_min", "byte_max", "byte_mean", "byte_sd", "row_min", "row_max", "row_sd"]

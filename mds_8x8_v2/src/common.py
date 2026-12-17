import os

FIELDS = ["11b", "1c3"]
WORKERS = max(1, int(os.getenv("MDS_JOBS", min(6, os.cpu_count() or 2))))


def seedof(*parts):
    import hashlib

    return int(hashlib.sha256(repr((20261217, *parts)).encode()).hexdigest()[:8], 16)


B = ["byte_min", "byte_max", "byte_mean", "byte_sd", "row_min", "row_max", "row_sd"]

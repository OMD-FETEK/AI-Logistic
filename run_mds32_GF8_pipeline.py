import hashlib
import multiprocessing as mp
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


N = 32
BITS = 8
Q = 1 << BITS
POLY = 0x11B
N_MATRICES = 1000
DATA_SEED = 42
POP_SIZE = 50
GENERATIONS = 25
ELITES = 5
P_CROSSOVER = 0.9
P_MUTATION = 0.5
GA_SEEDS = [1, 2, 3]
ALPHA, BETA, GAMMA = 1.0, 0.1, 5.0
DIFFUSION_SAMPLES = 2000
WORKERS = min(12, os.cpu_count() or 1)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
DATA_CSV = DATA_DIR / "mds32_GF2_8_dataset.csv"
ANOMALY_CSV = DATA_DIR / "mds32_GF2_8_anomaly_scores.csv"
GA_CSV = DATA_DIR / "mds32_GF2_8_ga_best.csv"
RUNTIME_TXT = DATA_DIR / "mds32_GF2_8_runtime.txt"
BASELINE_RUNTIME_TXT = DATA_DIR / "mds32_GF2_8_runtime.txt"
RUNTIME_COMPARISON_TXT = DATA_DIR / "mds32_GF2_8_runtime_comparison.txt"


def polynomial_remainder(dividend, divisor):
    while dividend and dividend.bit_length() >= divisor.bit_length():
        dividend ^= divisor << (dividend.bit_length() - divisor.bit_length())
    return dividend


def polynomial_gcd(left, right):
    while right:
        left, right = right, polynomial_remainder(left, right)
    return left


def polynomial_is_irreducible():
    x = 2
    power = x
    for _ in range(BITS):
        power = gf_mul(power, power)
    if power != x:
        return False
    power = x
    for _ in range(BITS // 2):
        power = gf_mul(power, power)
    return polynomial_gcd(POLY, power ^ x) == 1


def gf_mul(a, b):
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a & (1 << BITS):
            a ^= POLY
    return result


def gf_xtime(a):
    a <<= 1
    if a & (1 << BITS):
        a ^= POLY
    return a


def gf_pow(a, exponent):
    result = 1
    while exponent:
        if exponent & 1:
            result = gf_mul(result, a)
        a = gf_mul(a, a)
        exponent >>= 1
    return result


def gf_inv(a):
    if a == 0:
        raise ZeroDivisionError("zero has no multiplicative inverse")
    return gf_pow(a, Q - 2)


if not polynomial_is_irreducible():
    raise RuntimeError(f"POLY {hex(POLY)} is not irreducible")


def cauchy_matrix(theta):
    x = theta[:N]
    y = theta[N:]
    if len(set(theta)) != 2 * N:
        raise ValueError("Cauchy parameters must be pairwise distinct")
    return [[gf_inv(xi ^ yj) for yj in y] for xi in x]


def theta_text(theta):
    return "-".join(map(str, theta))


def theta_from_text(text):
    return [int(part) for part in text.split("-")]


def matrix_to_hex(matrix):
    return b"".join(value.to_bytes((BITS + 7) // 8, "big") for row in matrix for value in row).hex()


def popcount(value):
    return bin(value).count("1")


def multiplication_basis(coefficient):
    values = []
    current = coefficient
    for _ in range(BITS):
        values.append(current)
        current = gf_xtime(current)
    return values


def binary_rows(matrix, basis_by_coefficient=None):
    if basis_by_coefficient is None:
        basis_by_coefficient = {
            value: multiplication_basis(value)
            for row in matrix
            for value in row
        }
    rows = []
    for i in range(N):
        for out_bit in range(BITS):
            row_bits = 0
            for j in range(N):
                offset = j * BITS
                for in_bit, image in enumerate(basis_by_coefficient[matrix[i][j]]):
                    if (image >> out_bit) & 1:
                        row_bits |= 1 << (offset + in_bit)
            rows.append(row_bits)
    return rows, basis_by_coefficient


def xor_cost(rows):
    weights = [popcount(row) for row in rows]
    count = sum(weight - 1 for weight in weights if weight)
    depth = max(((weight - 1).bit_length() for weight in weights if weight), default=0)
    return count, depth


def c_mult(matrix, basis_by_coefficient):
    return sum(
        sum(popcount(image) for image in basis_by_coefficient[value]) - BITS
        for row in matrix
        for value in row
    )


def cnot_cost(rows):
    reduced = list(rows)
    gates = []
    for column in range(len(reduced)):
        if not ((reduced[column] >> column) & 1):
            pivot = next(
                (r for r in range(column + 1, len(reduced))
                 if (reduced[r] >> column) & 1),
                None,
            )
            if pivot is None:
                raise ValueError("binary matrix is singular; Cauchy MDS map must be invertible")
            reduced[column] ^= reduced[pivot]
            gates.append((pivot, column))
        pivot_row = reduced[column]
        for row_index in range(len(reduced)):
            if row_index != column and ((reduced[row_index] >> column) & 1):
                reduced[row_index] ^= pivot_row
                gates.append((column, row_index))

    layer = [0] * len(reduced)
    for control, target in gates:
        next_layer = 1 + max(layer[control], layer[target])
        layer[control] = next_layer
        layer[target] = next_layer
    return len(gates), max(layer, default=0)


def bit_diffusion(rows, seed):
    width = N * BITS
    columns = [
        sum(((row >> column) & 1) << row_index for row_index, row in enumerate(rows))
        for column in range(width)
    ]
    features = {}
    for weight in (1, 2, 3):
        if weight == 1:
            groups = ((column,) for column in range(width))
        else:
            rng = random.Random(seed + weight)
            groups = (
                rng.sample(range(width), weight)
                for _ in range(DIFFUSION_SAMPLES)
            )
        flips = []
        for group in groups:
            output = 0
            for column_index in group:
                output ^= columns[column_index]
            flips.append(popcount(output))
        values = np.asarray(flips, dtype=np.int32)
        features[f"bit_D{weight}"] = float(values.mean())
        features[f"bit_sigma{weight}"] = float(values.std())
        features[f"bit_L{weight}"] = int(values.min())
        features[f"bit_U{weight}"] = int(values.max())
    return features


def matrix_features(theta, matrix):
    matrix_hex = matrix_to_hex(matrix)
    basis = {
        value: multiplication_basis(value)
        for row in matrix
        for value in row
    }
    rows, basis = binary_rows(matrix, basis)
    xor_count, circuit_depth = xor_cost(rows)
    cnot_count, cnot_depth = cnot_cost(rows)
    entries = [value for row in matrix for value in row]
    features = {
        "xor_count": xor_count,
        "circuit_depth": circuit_depth,
        "c_mult": c_mult(matrix, basis),
        "cnot_count": cnot_count,
        "cnot_depth": cnot_depth,
        **bit_diffusion(rows, DATA_SEED + int(hashlib.sha256(matrix_hex.encode()).hexdigest()[:8], 16)),
        "sparsity": entries.count(0),
        "n_distinct_entries": len(set(entries)),
        "mean_entry_bits": sum(popcount(value) for value in entries) / len(entries),
        "is_involutory": int(matrix_multiply(matrix, matrix) == identity_matrix()),
        "is_mds_by_cauchy_construction": True,
    }
    return features


def compute_dataset_record(item):
    index, theta = item
    matrix = cauchy_matrix(theta)
    return {
        "id": index,
        "theta": theta_text(theta),
        "matrix_hex": matrix_to_hex(matrix),
        **matrix_features(theta, matrix),
    }


def matrix_multiply(left, right):
    return [
        [
            _xor_product_sum(gf_mul(left[row][k], right[k][column]) for k in range(N))
            for column in range(N)
        ]
        for row in range(N)
    ]


def _xor_product_sum(values):
    result = 0
    for product in values:
        result ^= product
    return result


def identity_matrix():
    return [[int(row == column) for column in range(N)] for row in range(N)]


def build_theta_list():
    rng = random.Random(DATA_SEED)
    return [
        rng.sample(range(Q), 2 * N)
        for _ in range(N_MATRICES)
    ]


def generate_dataset():
    start = time.perf_counter()
    theta_list = build_theta_list()
    records_by_id = {}

    if DATA_CSV.exists():
        existing = pd.read_csv(DATA_CSV)
        if "id" in existing and "theta" in existing:
            for record in existing.to_dict("records"):
                index = int(record["id"])
                if 0 <= index < N_MATRICES and record["theta"] == theta_text(theta_list[index]):
                    records_by_id[index] = record

    pending = [
        (index, theta)
        for index, theta in enumerate(theta_list)
        if index not in records_by_id
    ]
    print(
        f"GF(2^{BITS}), Cauchy 32x32; {len(records_by_id)} checkpointed, "
        f"{len(pending)} remaining; workers={WORKERS}",
        flush=True,
    )
    completed = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        futures = [executor.submit(compute_dataset_record, item) for item in pending]
        for future in as_completed(futures):
            record = future.result()
            records_by_id[record["id"]] = record
            completed += 1
            if completed % 25 == 0 or completed == len(pending):
                frame = pd.DataFrame(
                    [records_by_id[key] for key in sorted(records_by_id)]
                )
                frame.to_csv(DATA_CSV, index=False)
                print(
                    f"dataset {len(records_by_id)}/{N_MATRICES} "
                    f"({time.perf_counter() - start:.1f}s)",
                    flush=True,
                )

    frame = pd.DataFrame([records_by_id[key] for key in range(N_MATRICES)])
    frame.to_csv(DATA_CSV, index=False)
    return frame, time.perf_counter() - start


ML_FEATURES = [
    "bit_sigma1", "bit_L1", "bit_U1",
    "bit_D2", "bit_sigma2", "bit_L2", "bit_U2",
    "bit_D3", "bit_sigma3", "bit_L3", "bit_U3",
    "n_distinct_entries", "mean_entry_bits",
]


def run_anomaly_detection(frame):
    start = time.perf_counter()
    X = StandardScaler().fit_transform(frame[ML_FEATURES])
    iforest = IsolationForest(n_estimators=500, random_state=0).fit(X)
    lof = LocalOutlierFactor(n_neighbors=20).fit(X)
    ocsvm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(X)
    scores = pd.DataFrame({
        "iforest": -iforest.score_samples(X),
        "lof": -lof.negative_outlier_factor_,
        "ocsvm": -ocsvm.decision_function(X),
    })
    result = frame.copy()
    result["anomaly_score"] = scores.rank(pct=True).mean(axis=1)
    result["is_anomaly"] = result["anomaly_score"] >= result["anomaly_score"].quantile(0.95)
    for column in scores:
        result[column] = scores[column]
    result.to_csv(ANOMALY_CSV, index=False)
    elapsed = time.perf_counter() - start
    print(f"anomaly detection: {int(result['is_anomaly'].sum())} flagged ({elapsed:.2f}s)", flush=True)
    return result, elapsed


def fitness(theta):
    matrix = cauchy_matrix(theta)
    basis = {
        value: multiplication_basis(value)
        for row in matrix
        for value in row
    }
    rows, basis = binary_rows(matrix, basis)
    xor_count, circuit_depth = xor_cost(rows)
    cm = c_mult(matrix, basis)
    score = ALPHA * xor_count + BETA * cm + GAMMA * circuit_depth
    return {
        "xor_count": xor_count,
        "c_mult": cm,
        "circuit_depth": circuit_depth,
        "F": score,
    }


def tournament(population, rng, evaluate):
    candidates = rng.sample(population, 3)
    return list(min(candidates, key=lambda theta: evaluate(theta)["F"]))


def repair(theta, rng):
    result = list(theta)
    seen = set()
    for index, value in enumerate(result):
        if value in seen:
            while True:
                replacement = rng.getrandbits(BITS)
                if replacement not in seen:
                    result[index] = replacement
                    value = replacement
                    break
        seen.add(value)
    return result


def mutate(theta, rng):
    while True:
        result = list(theta)
        result[rng.randrange(2 * N)] = rng.getrandbits(BITS)
        if len(set(result)) == 2 * N:
            return result


def run_ga_job(job):
    label, seed, initial = job
    rng = random.Random(seed)
    population = [list(theta) for theta in initial]
    cache = {}

    def evaluate(theta):
        key = tuple(theta)
        if key not in cache:
            cache[key] = fitness(theta)
        return cache[key]

    history = []
    seen = {tuple(theta) for theta in population}
    for generation in range(GENERATIONS + 1):
        population.sort(key=lambda theta: evaluate(theta)["F"])
        history.append({
            "generation": generation,
            "best_F": evaluate(population[0])["F"],
            "best_xor": evaluate(population[0])["xor_count"],
            "mean_xor": float(np.mean([evaluate(theta)["xor_count"] for theta in population])),
        })
        if generation == GENERATIONS:
            break
        next_population = population[:ELITES]
        while len(next_population) < POP_SIZE:
            parent_a = tournament(population, rng, evaluate)
            parent_b = tournament(population, rng, evaluate)
            if rng.random() < P_CROSSOVER:
                cut = rng.randrange(1, 2 * N)
                child = parent_a[:cut] + parent_b[cut:]
            else:
                child = list(parent_a)
            child = repair(child, rng)
            if rng.random() < P_MUTATION or tuple(child) in seen:
                child = mutate(child, rng)
            key = tuple(child)
            if key not in seen:
                seen.add(key)
                next_population.append(child)
        population = next_population

    best = population[0]
    matrix = cauchy_matrix(best)
    result = {
        "method": label,
        "seed": seed,
        **evaluate(best),
        "cnot_count": None,
        "cnot_depth": None,
        "is_mds_by_cauchy_construction": True,
        "theta": theta_text(best),
        "matrix_hex": matrix_to_hex(matrix),
        "evaluated_candidates": len(cache),
        "history": history,
    }
    return result


def run_ga(frame, anomaly_frame):
    start = time.perf_counter()
    jobs = []
    for seed in GA_SEEDS:
        random_rows = frame.sample(POP_SIZE, random_state=seed)
        initial = [theta_from_text(value) for value in random_rows["theta"]]
        jobs.append(("GA, random population", seed, initial))

    guided_rows = anomaly_frame.nlargest(POP_SIZE, "anomaly_score")
    guided = [theta_from_text(value) for value in guided_rows["theta"]]
    for seed in GA_SEEDS:
        jobs.append(("GA, ML-guided population", seed, guided))

    results = []
    with ProcessPoolExecutor(max_workers=min(len(jobs), WORKERS)) as executor:
        futures = [executor.submit(run_ga_job, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"GA complete: {result['method']}, seed={result['seed']}, "
                f"F={result['F']:.1f}, XOR={result['xor_count']}",
                flush=True,
            )
    results.sort(key=lambda row: (row["method"], row["seed"]))
    cnot_start = time.perf_counter()
    for row in results:
        matrix = cauchy_matrix(theta_from_text(row["theta"]))
        rows, _ = binary_rows(matrix)
        row["cnot_count"], row["cnot_depth"] = cnot_cost(rows)
    print(
        f"GA finalists CNOT measurement: {time.perf_counter() - cnot_start:.2f}s",
        flush=True,
    )
    output = pd.DataFrame([
        {key: value for key, value in row.items() if key != "history"}
        for row in results
    ])
    output.to_csv(GA_CSV, index=False)
    pd.DataFrame([
        {"method": row["method"], "seed": row["seed"], **entry}
        for row in results
        for entry in row["history"]
    ]).to_csv(DATA_DIR / "mds32_GF2_8_ga_history.csv", index=False)
    return output, time.perf_counter() - start

def update_combined_dataset():
    sources = [
        ("4x4_GF2_8", "4x4", 8, "0x11b", "mds_anomaly_scores.csv"),
        ("32x32_GF2_8", "32x32", 8, "0x11b", "mds32_GF2_8_anomaly_scores.csv"),
        ("32x32_GF2_32", "32x32", 32, "0x10000008d", "mds32_GF2_32x32_extended_anomaly_scores.csv"),
    ]
    frames = []
    for config, matrix_size, field_bits, polynomial, filename in sources:
        source = DATA_DIR / filename
        if not source.exists():
            continue
        frame = pd.read_csv(source)
        frame.insert(0, "configuration", config)
        frame.insert(1, "matrix_size", matrix_size)
        frame.insert(2, "field_bits", field_bits)
        frame.insert(3, "field_polynomial", polynomial)
        frame.insert(4, "source_data", filename)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No per-matrix anomaly datasets are available to combine")
    combined = pd.concat(frames, ignore_index=True, sort=False)
    output = DATA_DIR / "mds_all_configs.csv"
    temporary = output.with_suffix(".csv.tmp")
    combined.to_csv(temporary, index=False)
    temporary.replace(output)
    print(f"Combined per-matrix data: {len(combined)} rows -> {output}", flush=True)
    return combined


def main():
    overall_start = time.perf_counter()
    print(f"Polynomial: {hex(POLY)}; matrix: {N}x{N}; field bits: {BITS}", flush=True)
    print(f"CPU workers: {WORKERS}; target samples: {N_MATRICES}", flush=True)
    dataset, dataset_seconds = generate_dataset()
    anomaly, anomaly_seconds = run_anomaly_detection(dataset)
    ga, ga_seconds = run_ga(dataset, anomaly)
    runtime = {
        "dataset_seconds": dataset_seconds,
        "anomaly_seconds": anomaly_seconds,
        "ga_seconds": ga_seconds,
        "total_seconds": time.perf_counter() - overall_start,
        "workers": WORKERS,
        "samples": len(dataset),
        "matrix_size": f"{N}x{N}",
        "field": f"GF(2^{BITS})",
        "polynomial": hex(POLY),
    }
    RUNTIME_TXT.write_text(
        "".join(f"{key}={value}\n" for key, value in runtime.items()),
        encoding="utf-8",
    )
    print("\nDataset cost summary:", flush=True)
    print(dataset[["xor_count", "c_mult", "circuit_depth", "cnot_count", "cnot_depth"]]
          .describe().round(2).to_string(), flush=True)
    print("\nGA summary:", flush=True)
    print(ga.groupby("method")[["F", "xor_count", "c_mult", "circuit_depth"]]
          .mean().round(2).to_string(), flush=True)
    print("\nRuntime:", runtime, flush=True)
    update_combined_dataset()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

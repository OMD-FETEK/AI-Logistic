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
BITS = 32
Q = 1 << BITS
POLY = 0x10000008D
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
DATA_CSV = DATA_DIR / "mds32_GF2_32x32_dataset.csv"
ANOMALY_CSV = DATA_DIR / "mds32_GF2_32x32_anomaly_scores.csv"
GA_CSV = DATA_DIR / "mds32_GF2_32x32_ga_best.csv"
RUNTIME_TXT = DATA_DIR / "mds32_GF2_32x32_runtime.txt"
BASELINE_RUNTIME_TXT = DATA_DIR / "mds32_GF2_8_runtime.txt"
RUNTIME_COMPARISON_TXT = DATA_DIR / "mds32_GF2_32x32_runtime_comparison.txt"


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
    return b"".join(value.to_bytes(4, "big") for row in matrix for value in row).hex()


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
        f"GF(2^32), Cauchy 32x32; {len(records_by_id)} checkpointed, "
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
    ]).to_csv(DATA_DIR / "mds32_GF2_32x32_ga_history.csv", index=False)
    return output, time.perf_counter() - start

import csv
import json
import multiprocessing as mp
import os
import shutil
import struct
import subprocess
import time
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd



ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SOURCE_DATA = DATA_DIR / "mds32_GF2_32x32_dataset.csv"
EXACT_DATA = DATA_DIR / "mds32_GF2_32x32_extended_dataset.csv"
EXACT_ANOMALY = DATA_DIR / "mds32_GF2_32x32_extended_anomaly_scores.csv"
EXACT_DIFFUSION = DATA_DIR / "mds32_GF2_32x32_exact_diffusion.csv"
EXACT_DIFFUSION_BIN = DATA_DIR / ".mds32_GF2_32x32_diffusion_input.bin"
GA_RUNS_DIR = DATA_DIR / "mds32_GF2_32x32_extended_ga_runs"
GA_RESULTS = DATA_DIR / "mds32_GF2_32x32_extended_ga_results.csv"
GA_HISTORY = DATA_DIR / "mds32_GF2_32x32_extended_ga_history.csv"
GA_CANDIDATES = DATA_DIR / "mds32_GF2_32x32_extended_ga_candidates.csv"
CNOT_CHECKPOINT = DATA_DIR / "mds32_GF2_32x32_extended_cnot_checkpoint.csv"
PARETO_CSV = DATA_DIR / "mds32_GF2_32x32_extended_pareto.csv"
RUNTIME_TXT = DATA_DIR / "mds32_GF2_32x32_extended_runtime.txt"
CPP_SOURCE = Path(tempfile.gettempdir()) / "mds_exact_diffusion_GF32.cpp"
CPP_BINARY = Path(tempfile.gettempdir()) / "exact_diffusion_GF32_extended"
CPP_SOURCE_TEXT = r"""
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t kWidth = 1024;
constexpr std::size_t kWords = kWidth / 64;
using Column = std::array<std::uint64_t, kWords>;

struct Record {
    int id;
    std::vector<Column> columns;
};

struct Stats {
    std::uint64_t count = 0;
    long double sum = 0;
    long double sum_squares = 0;
    std::uint16_t min = UINT16_MAX;
    std::uint16_t max = 0;

    void add(std::uint16_t value) {
        ++count;
        sum += value;
        sum_squares += static_cast<long double>(value) * value;
        if (value < min) min = value;
        if (value > max) max = value;
    }

    long double mean() const {
        return sum / count;
    }

    long double standard_deviation() const {
        const long double average = mean();
        const long double variance = sum_squares / count - average * average;
        return std::sqrt(variance > 0 ? variance : 0);
    }
};

std::uint16_t hamming_weight(const Column& a, const Column& b) {
    std::uint16_t weight = 0;
    for (std::size_t word = 0; word < kWords; ++word) {
        weight += static_cast<std::uint16_t>(
            __builtin_popcountll(a[word] ^ b[word]));
    }
    return weight;
}

std::uint16_t hamming_weight(const Column& pair_xor,
                             const Column& third,
                             bool) {
    std::uint16_t weight = 0;
    for (std::size_t word = 0; word < kWords; ++word) {
        weight += static_cast<std::uint16_t>(
            __builtin_popcountll(pair_xor[word] ^ third[word]));
    }
    return weight;
}

bool read_records(const std::string& path, std::vector<Record>& records) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        std::cerr << "Cannot open input file: " << path << '\n';
        return false;
    }
    std::uint32_t count = 0;
    input.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!input) {
        std::cerr << "Invalid input header\n";
        return false;
    }
    records.resize(count);
    for (std::uint32_t index = 0; index < count; ++index) {
        Record& record = records[index];
        std::uint32_t id = 0;
        input.read(reinterpret_cast<char*>(&id), sizeof(id));
        if (!input) {
            std::cerr << "Truncated record id at index " << index << '\n';
            return false;
        }
        record.id = static_cast<int>(id);
        record.columns.resize(kWidth);
        input.read(reinterpret_cast<char*>(record.columns.data()),
                   static_cast<std::streamsize>(kWidth * sizeof(Column)));
        if (!input) {
            std::cerr << "Truncated column data at index " << index << '\n';
            return false;
        }
    }
    return true;
}

std::set<int> read_completed_ids(const std::string& path, bool& has_header) {
    std::set<int> completed;
    std::ifstream input(path);
    has_header = false;
    if (!input) return completed;

    std::string line;
    if (std::getline(input, line)) has_header = true;
    while (std::getline(input, line)) {
        const std::size_t delimiter = line.find('\t');
        if (delimiter != std::string::npos) {
            try {
                completed.insert(std::stoi(line.substr(0, delimiter)));
            } catch (const std::exception&) {
                continue;
            }
        }
    }
    return completed;
}

void process_record(const Record& record,
                    std::ofstream& output,
                    std::mutex& output_mutex) {
    Stats pairs;
    for (std::size_t i = 0; i + 1 < kWidth; ++i) {
        for (std::size_t j = i + 1; j < kWidth; ++j) {
            pairs.add(hamming_weight(record.columns[i], record.columns[j]));
        }
    }

    Stats triples;
    Column pair_xor{};
    for (std::size_t i = 0; i + 2 < kWidth; ++i) {
        for (std::size_t j = i + 1; j + 1 < kWidth; ++j) {
            for (std::size_t word = 0; word < kWords; ++word) {
                pair_xor[word] = record.columns[i][word] ^ record.columns[j][word];
            }
            for (std::size_t k = j + 1; k < kWidth; ++k) {
                triples.add(hamming_weight(pair_xor, record.columns[k], true));
            }
        }
    }

    std::lock_guard<std::mutex> lock(output_mutex);
    output << record.id << '\t'
           << std::setprecision(12) << static_cast<double>(pairs.mean()) << '\t'
           << static_cast<double>(pairs.standard_deviation()) << '\t'
           << pairs.min << '\t' << pairs.max << '\t'
           << static_cast<double>(triples.mean()) << '\t'
           << static_cast<double>(triples.standard_deviation()) << '\t'
           << triples.min << '\t' << triples.max << '\n';
    output.flush();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: exact_diffusion_GF32 INPUT.bin OUTPUT.tsv THREADS\n";
        return 2;
    }
    const std::string input_path = argv[1];
    const std::string output_path = argv[2];
    const int thread_count = std::stoi(argv[3]);
    if (thread_count < 1) {
        std::cerr << "THREADS must be positive\n";
        return 2;
    }

    std::vector<Record> records;
    if (!read_records(input_path, records)) return 1;
    bool has_header = false;
    const std::set<int> completed = read_completed_ids(output_path, has_header);
    std::ofstream output(output_path, std::ios::app);
    if (!output) {
        std::cerr << "Cannot open output file: " << output_path << '\n';
        return 1;
    }
    if (!has_header) {
        output << "id\tbit_D2\tbit_sigma2\tbit_L2\tbit_U2"
                  "\tbit_D3\tbit_sigma3\tbit_L3\tbit_U3\n";
        output.flush();
    }

    std::atomic<std::size_t> next_index{0};
    std::atomic<std::size_t> finished{completed.size()};
    std::mutex output_mutex;
    std::mutex progress_mutex;
    const std::size_t total = records.size();
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(thread_count));

    for (int worker = 0; worker < thread_count; ++worker) {
        workers.emplace_back([&]() {
            while (true) {
                const std::size_t index = next_index.fetch_add(1);
                if (index >= total) break;
                const Record& record = records[index];
                if (completed.count(record.id)) continue;

                process_record(record, output, output_mutex);
                const std::size_t done = finished.fetch_add(1) + 1;
                if (done % 10 == 0 || done == total) {
                    std::lock_guard<std::mutex> lock(progress_mutex);
                    std::cerr << "exact diffusion " << done << '/' << total << '\n';
                }
            }
        });
    }
    for (std::thread& worker : workers) worker.join();
    return 0;
}

"""

WORKERS = min(12, os.cpu_count() or 1)
SEEDS = list(range(1, 11))
POPULATION_SIZES = [20, 50, 100]
GENERATIONS = 100
ELITES = 5
P_CROSSOVER = 0.9
P_MUTATION = 0.5
PARETO_OBJECTIVES = [
    "xor_count",
    "c_mult",
    "circuit_depth",
    "cnot_count",
    "cnot_depth",
]


def matrix_to_columns_bytes(matrix_hex):
    raw = bytes.fromhex(matrix_hex)
    matrix = [
        list(struct.unpack(">32I", raw[row * 128:(row + 1) * 128]))
        for row in range(32)
    ]
    rows, _ = binary_rows(matrix)
    packed_rows = np.frombuffer(
        b"".join(row.to_bytes(128, "little") for row in rows),
        dtype=np.uint8,
    ).reshape(1024, 128)
    packed_columns = np.ascontiguousarray(
        np.packbits(
            np.unpackbits(packed_rows, axis=1, bitorder="little").T,
            axis=1,
            bitorder="little",
        )
    )
    return packed_columns.tobytes()


def prepare_diffusion_record(item):
    matrix_id, matrix_hex = item
    return matrix_id, matrix_to_columns_bytes(matrix_hex)


def make_diffusion_input(frame):
    with ProcessPoolExecutor(max_workers=WORKERS) as executor:
        rows = executor.map(
            prepare_diffusion_record,
            zip(frame["id"].astype(int), frame["matrix_hex"]),
            chunksize=4,
        )
        with EXACT_DIFFUSION_BIN.open("wb") as output:
            output.write(struct.pack("<I", len(frame)))
            for matrix_id, columns in rows:
                output.write(struct.pack("<I", matrix_id))
                output.write(columns)


def run_exact_diffusion():
    print("Compiling exact diffusion enumerator...", flush=True)
    compiler = shutil.which("clang++")
    if not compiler:
        raise RuntimeError("clang++ is required for exact diffusion")
    CPP_SOURCE.write_text(CPP_SOURCE_TEXT, encoding="utf-8")
    subprocess.run(
        [compiler, "-O3", "-std=c++17", "-pthread", str(CPP_SOURCE), "-o", str(CPP_BINARY)],
        check=True,
    )

    frame = pd.read_csv(SOURCE_DATA)
    make_diffusion_input(frame)
    print("Starting exhaustive w=2/w=3 diffusion over 1,000 matrices", flush=True)
    subprocess.run(
        [str(CPP_BINARY), str(EXACT_DIFFUSION_BIN), str(EXACT_DIFFUSION), str(WORKERS)],
        check=True,
    )

    exact = pd.read_csv(EXACT_DIFFUSION, sep="\t")
    if len(exact) != len(frame) or exact["id"].nunique() != len(frame):
        raise RuntimeError(
            f"Exact diffusion incomplete: {len(exact)}/{len(frame)} records"
        )
    return frame, exact


def merge_exact_features(frame, exact):
    result = frame.copy()
    exact = exact.set_index("id")
    for column in (
        "bit_D2", "bit_sigma2", "bit_L2", "bit_U2",
        "bit_D3", "bit_sigma3", "bit_L3", "bit_U3",
    ):
        result[column] = result["id"].map(exact[column])
    if result[[
        "bit_D2", "bit_sigma2", "bit_L2", "bit_U2",
        "bit_D3", "bit_sigma3", "bit_L3", "bit_U3",
    ]].isna().any().any():
        raise RuntimeError("Exact diffusion merge produced missing values")
    result.to_csv(EXACT_DATA, index=False)
    return result


ML_FEATURES = [
    "bit_sigma1", "bit_L1", "bit_U1",
    "bit_D2", "bit_sigma2", "bit_L2", "bit_U2",
    "bit_D3", "bit_sigma3", "bit_L3", "bit_U3",
    "n_distinct_entries", "mean_entry_bits",
]


def train_anomaly_models(frame):
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import OneClassSVM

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
    for name in scores:
        result[name] = scores[name]
    result.to_csv(EXACT_ANOMALY, index=False)
    return result


def valid_theta(theta):
    return len(theta) == 64 and len(set(theta)) == 64


def repair_theta(theta, rng):
    repaired = list(theta[:64])
    seen = set()
    for index, value in enumerate(repaired):
        if value in seen:
            while True:
                replacement = rng.getrandbits(32)
                if replacement not in seen:
                    repaired[index] = replacement
                    value = replacement
                    break
        seen.add(value)
    if not valid_theta(repaired):
        raise RuntimeError("Cauchy theta repair failed")
    return repaired


def mutate_theta(theta, rng):
    while True:
        mutant = list(theta)
        mutant[rng.randrange(64)] = rng.getrandbits(32)
        if valid_theta(mutant):
            return mutant


def tournament(population, rng, evaluate):
    candidates = rng.sample(population, 3)
    return list(min(candidates, key=lambda theta: evaluate(theta)["F"]))


def run_ga_job(job):
    method, seed, population_size, initial = job
    rng = __import__("random").Random(seed + population_size * 1000)
    population = [list(theta) for theta in initial]
    cache = {}

    def evaluate(theta):
        key = tuple(theta)
        if key not in cache:
            cache[key] = fitness(theta)
        return cache[key]

    history = []
    for generation in range(GENERATIONS + 1):
        population.sort(key=lambda theta: evaluate(theta)["F"])
        history.append({
            "method": method,
            "seed": seed,
            "population_size": population_size,
            "generation": generation,
            "best_F": evaluate(population[0])["F"],
            "best_xor": evaluate(population[0])["xor_count"],
            "mean_xor": float(np.mean([
                evaluate(theta)["xor_count"] for theta in population
            ])),
        })
        if generation == GENERATIONS:
            break
        next_population = population[:ELITES]
        while len(next_population) < population_size:
            parent_a = tournament(population, rng, evaluate)
            parent_b = tournament(population, rng, evaluate)
            if rng.random() < P_CROSSOVER:
                cut = rng.randrange(1, 64)
                child = parent_a[:cut] + parent_b[cut:]
            else:
                child = list(parent_a)
            child = repair_theta(child, rng)
            if rng.random() < P_MUTATION or child in next_population:
                child = mutate_theta(child, rng)
            if child not in next_population:
                evaluate(child)
                next_population.append(child)
        population = next_population

    best_theta = population[0]
    best_metrics = evaluate(best_theta)
    candidate_rows = [
        {"theta": "-".join(map(str, theta)), **metrics}
        for theta, metrics in cache.items()
    ]
    result = {
        "method": method,
        "seed": seed,
        "population_size": population_size,
        "generations": GENERATIONS,
        "best_theta": "-".join(map(str, best_theta)),
        **best_metrics,
        "evaluated_candidates": len(cache),
    }
    return result, history, candidate_rows


def run_key(method, seed, population_size):
    return f"{method}_p{population_size}_s{seed}"


def save_ga_job(key, result, history, candidates):
    GA_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidates).to_csv(GA_RUNS_DIR / f"{key}_candidates.csv", index=False)
    pd.DataFrame(history).to_csv(GA_RUNS_DIR / f"{key}_history.csv", index=False)
    path = GA_RUNS_DIR / f"{key}_result.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace(path)


def build_ga_jobs(frame, anomaly):
    jobs = []
    for population_size in POPULATION_SIZES:
        for seed in SEEDS:
            random_initial = [
                theta_from_text(value)
                for value in frame.sample(population_size, random_state=seed)["theta"]
            ]
            guided_initial = [
                theta_from_text(value)
                for value in anomaly.nlargest(population_size, "anomaly_score")["theta"]
            ]
            jobs.append(("random", seed, population_size, random_initial))
            jobs.append(("ml_guided", seed, population_size, guided_initial))
    return jobs


def run_expanded_ga(frame, anomaly):
    start = time.perf_counter()
    jobs = build_ga_jobs(frame, anomaly)
    pending = []
    results = []

    for job in jobs:
        method, seed, population_size, _ = job
        key = run_key(method, seed, population_size)
        result_path = GA_RUNS_DIR / f"{key}_result.json"
        candidate_path = GA_RUNS_DIR / f"{key}_candidates.csv"
        history_path = GA_RUNS_DIR / f"{key}_history.csv"
        if result_path.exists() and candidate_path.exists() and history_path.exists():
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
        else:
            pending.append((key, job))

    print(
        f"GA jobs: {len(jobs)} total, {len(pending)} remaining; "
        f"workers={min(WORKERS, len(jobs))}",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=min(WORKERS, len(jobs))) as executor:
        futures = {
            executor.submit(run_ga_job, job): key
            for key, job in pending
        }
        for future in as_completed(futures):
            key = futures[future]
            result, history, candidates = future.result()
            save_ga_job(key, result, history, candidates)
            results.append(result)
            print(
                f"GA done {key}: F={result['F']:.1f}, "
                f"XOR={result['xor_count']}, candidates={result['evaluated_candidates']}",
                flush=True,
            )

    results.sort(key=lambda row: (row["population_size"], row["method"], row["seed"]))
    pd.DataFrame(results).to_csv(GA_RESULTS, index=False)
    histories = []
    all_candidates = []
    for path in sorted(GA_RUNS_DIR.glob("*_history.csv")):
        histories.append(pd.read_csv(path))
    for path in sorted(GA_RUNS_DIR.glob("*_candidates.csv")):
        all_candidates.append(pd.read_csv(path))
    history_frame = pd.concat(histories, ignore_index=True)
    candidate_frame = pd.concat(all_candidates, ignore_index=True).drop_duplicates("theta")
    history_frame.to_csv(GA_HISTORY, index=False)
    candidate_frame.to_csv(GA_CANDIDATES, index=False)
    return results, history_frame, candidate_frame, time.perf_counter() - start


def cnot_for_theta(theta_text):
    theta = theta_from_text(theta_text)
    matrix = cauchy_matrix(theta)
    rows, _ = binary_rows(matrix)
    count, depth = cnot_cost(rows)
    return theta_text, count, depth


def calculate_candidate_cnot(candidates, dataset):
    checkpoint = {}
    if CNOT_CHECKPOINT.exists():
        try:
            saved = pd.read_csv(CNOT_CHECKPOINT, on_bad_lines="skip")
            checkpoint = {
                row.theta: (int(row.cnot_count), int(row.cnot_depth))
                for row in saved.itertuples(index=False)
            }
        except pd.errors.EmptyDataError:
            checkpoint = {}

    for row in dataset.itertuples(index=False):
        checkpoint[row.theta] = (int(row.cnot_count), int(row.cnot_depth))

    pending = [
        theta for theta in candidates["theta"].unique()
        if theta not in checkpoint
    ]
    print(
        f"CNOT for Pareto candidates: {len(checkpoint)} cached, "
        f"{len(pending)} remaining",
        flush=True,
    )
    mode = "a" if CNOT_CHECKPOINT.exists() else "w"
    with CNOT_CHECKPOINT.open(mode, newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        if mode == "w":
            writer.writerow(["theta", "cnot_count", "cnot_depth"])
        with ProcessPoolExecutor(max_workers=WORKERS) as executor:
            for index, result in enumerate(
                executor.map(cnot_for_theta, pending, chunksize=4), start=1
            ):
                theta, count, depth = result
                checkpoint[theta] = (count, depth)
                writer.writerow([theta, count, depth])
                if index % 250 == 0:
                    output.flush()
                    print(
                        f"CNOT Pareto metrics {index}/{len(pending)}",
                        flush=True,
                    )
        output.flush()

    if any(theta not in checkpoint for theta in candidates["theta"].unique()):
        raise RuntimeError("CNOT metrics incomplete for Pareto candidates")
    return checkpoint


def pareto_front(frame):
    points = frame.drop_duplicates(PARETO_OBJECTIVES).sort_values(PARETO_OBJECTIVES)
    front = []
    front_vectors = []
    for row in points.to_dict("records"):
        vector = np.asarray([row[name] for name in PARETO_OBJECTIVES], dtype=np.float64)
        if front_vectors and np.any(np.all(np.asarray(front_vectors) <= vector, axis=1)):
            continue
        if front_vectors:
            keep = [
                not np.all(vector <= current)
                for current in front_vectors
            ]
            front = [item for item, retain in zip(front, keep) if retain]
            front_vectors = [item for item, retain in zip(front_vectors, keep) if retain]
        front.append(row)
        front_vectors.append(vector)
    return pd.DataFrame(front)


def build_pareto(frame, ga_candidates, ga_results, cnot_lookup):
    dataset_points = frame[
        ["id", "theta", "xor_count", "c_mult", "circuit_depth", "cnot_count", "cnot_depth"]
    ].copy()
    dataset_points["source"] = "dataset"
    ga_points = ga_candidates[
        ["theta", "xor_count", "c_mult", "circuit_depth", "F"]
    ].copy()
    ga_points["id"] = pd.NA
    ga_points["source"] = "GA evaluated"
    ga_points["cnot_count"] = ga_points["theta"].map(lambda theta: cnot_lookup[theta][0])
    ga_points["cnot_depth"] = ga_points["theta"].map(lambda theta: cnot_lookup[theta][1])
    combined = pd.concat([dataset_points, ga_points], ignore_index=True, sort=False)
    combined = combined.drop_duplicates("theta")
    front = pareto_front(combined)
    front["is_ga_finalist"] = front["theta"].isin(ga_results["best_theta"])
    front.to_csv(PARETO_CSV, index=False)
    return front


def write_runtime(runtime):
    RUNTIME_TXT.write_text(
        "".join(f"{key}={value}\n" for key, value in runtime.items()),
        encoding="utf-8",
    )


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
    total_start = time.perf_counter()
    if not SOURCE_DATA.exists():
        generate_dataset()
    print(
        f"Extended experiment: seeds={len(SEEDS)}, generations={GENERATIONS}, "
        f"populations={POPULATION_SIZES}, workers={WORKERS}",
        flush=True,
    )

    exact_start = time.perf_counter()
    frame, exact = run_exact_diffusion()
    frame = merge_exact_features(frame, exact)
    exact_seconds = time.perf_counter() - exact_start
    EXACT_DIFFUSION_BIN.unlink(missing_ok=True)
    CPP_BINARY.unlink(missing_ok=True)
    CPP_SOURCE.unlink(missing_ok=True)

    ml_start = time.perf_counter()
    anomaly = train_anomaly_models(frame)
    ml_seconds = time.perf_counter() - ml_start
    print(f"ML completed: {int(anomaly['is_anomaly'].sum())} anomalies", flush=True)

    ga_results_list, history, ga_candidates, ga_seconds = run_expanded_ga(frame, anomaly)
    ga_results = pd.DataFrame(ga_results_list)

    cnot_start = time.perf_counter()
    cnot_lookup = calculate_candidate_cnot(ga_candidates, frame)
    cnot_seconds = time.perf_counter() - cnot_start

    for index, row in ga_results.iterrows():
        count, depth = cnot_lookup[row["best_theta"]]
        ga_results.loc[index, "cnot_count"] = count
        ga_results.loc[index, "cnot_depth"] = depth
    ga_results.to_csv(GA_RESULTS, index=False)

    pareto_start = time.perf_counter()
    pareto = build_pareto(frame, ga_candidates, ga_results, cnot_lookup)
    pareto_seconds = time.perf_counter() - pareto_start

    runtime = {
        "exact_diffusion_seconds": exact_seconds,
        "anomaly_seconds": ml_seconds,
        "expanded_ga_seconds": ga_seconds,
        "pareto_cnot_seconds": cnot_seconds,
        "pareto_front_seconds": pareto_seconds,
        "total_seconds": time.perf_counter() - total_start,
        "samples": len(frame),
        "seeds": len(SEEDS),
        "generations": GENERATIONS,
        "population_sizes": ",".join(map(str, POPULATION_SIZES)),
        "ga_jobs": len(SEEDS) * len(POPULATION_SIZES) * 2,
        "ga_candidate_count": len(ga_candidates),
        "pareto_count": len(pareto),
        "workers": WORKERS,
        "diffusion": "exhaustive w=2 and w=3",
    }
    write_runtime(runtime)
    update_combined_dataset()

    print("\nGA summary by initialization and population:", flush=True)
    print(
        ga_results.groupby(["method", "population_size"])[
            ["F", "xor_count", "c_mult", "circuit_depth", "cnot_count", "cnot_depth"]
        ].mean().round(2).to_string(),
        flush=True,
    )
    print(
        f"\nExact diffusion rows: {len(exact)}; GA candidate theta: {len(ga_candidates)}; "
        f"5-objective Pareto front: {len(pareto)}",
        flush=True,
    )
    print("Runtime:", runtime, flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

// Density features for the main ranking and the density ablation.
struct Stats {
    int lo = 100, hi = 0, n = 0;
    double sum = 0, squares = 0;
    void add(int x) {
        lo = std::min(lo, x);
        hi = std::max(hi, x);
        ++n;
        sum += x;
        squares += x * x;
    }
    double sd() const {
        return std::sqrt(std::max(0., squares / n - sum / n * sum / n));
    }
};

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    const int poly = std::stoi(argv[1], nullptr, 16);
    const int w = poly < 256 ? 4 : 8;
    const int q = 1 << w;
    int mul[256][256] = {};
    for (int i = 0; i < q; ++i) {
        for (int j = 0; j < q; ++j) {
            int x = i;
            for (int b = j; b; b >>= 1) {
                if (b & 1) mul[i][j] ^= x;
                x <<= 1;
                if (x >= q) x ^= poly;
            }
        }
    }
    std::cout.precision(10);
    std::cout << "invol,W,byte_min,byte_max,byte_mean,byte_sd,row_min,row_max,row_sd\n";
    std::string s;
    while (std::cin >> s) {
        if (s.size() != 32 && s.size() != 128) return 2;
        const int n = s.size() == 32 ? 4 : 8;
        int a[8][8], weights[64] = {};
        Stats byte, row;
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                int v = std::stoi(s.substr(2 * (i * n + j), 2), nullptr, 16);
                if (v < 0 || v >= q) return 3;
                a[i][j] = v;
                byte.add(__builtin_popcount(v));
                for (int b = 0; b < w; ++b) {
                    int z = mul[v][1 << b];
                    for (int k = 0; k < w; ++k) weights[w * i + k] += (z >> k) & 1;
                }
            }
        }
        bool invol = true;
        for (int i = 0; i < n && invol; ++i) {
            for (int j = 0; j < n; ++j) {
                int u = 0;
                for (int k = 0; k < n; ++k) u ^= mul[a[i][k]][a[k][j]];
                if (u != (i == j)) invol = false;
            }
        }
        for (int i = 0; i < n * w; ++i) row.add(weights[i]);
        std::cout << invol << ',' << int(row.sum) << ',' << byte.lo << ',' << byte.hi
                  << ',' << byte.sum / byte.n << ',' << byte.sd() << ',' << row.lo
                  << ',' << row.hi << ',' << row.sd() << '\n';
    }
}

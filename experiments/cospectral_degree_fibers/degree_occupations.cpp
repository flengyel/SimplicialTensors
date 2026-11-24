// Exact signed Hamiltonian sums and degree-occupation counts modulo 13
// for the two Latin square graphs described below.
// Compile with g++ -std=c++17 -O3 -march=native degree_occupations.cpp -o verify
// and run ./verify. Requires an environment with about 1 GB of free memory.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using Mask = std::uint32_t;
using Counts = std::vector<int>;
using Wide = __int128;
constexpr int order = 25;
constexpr int left_size = 12;
constexpr int right_size = 13;
constexpr Mask full = (Mask{1} << order) - 1;

std::string as_decimal(Wide value) {
    if (value == 0) return "0";
    bool negative = value < 0;
    if (negative) value = -value;
    std::string digits;
    while (value > 0) {
        digits += char('0' + value % 10);
        value /= 10;
    }
    if (negative) digits += '-';
    std::reverse(digits.begin(), digits.end());
    return digits;
}

// Store only the two middle layers and the layers used to build them.
// The mask rank is its position within its layer.
struct Subsets {
    std::array<std::vector<Mask>, right_size + 1> by_size;
    std::vector<Mask> rank;

    Subsets() : rank(full + 1) {
        for (Mask mask = 1; mask <= full; ++mask) {
            int size = __builtin_popcount(mask);
            if (size <= right_size) {
                rank[mask] = by_size[size].size();
                by_size[size].push_back(mask);
            }
        }
    }
};

using Signs = std::array<std::array<int, order>, order>;

Signs latin_graph_signs(bool cyclic) {
    const std::array<std::string,5> second = {"01234", "14320", "23401", "30142", "42013"};
    auto symbol = [&](int v) {
        return cyclic ? (v / 5 + v % 5) % 5 : second[v / 5][v % 5] - '0';
    };
    Signs sign{};
    for (int u = 0; u < order; ++u) {
        for (int v = 0; v < order; ++v) {
            const bool adjacent = u / 5 == v / 5 || u % 5 == v % 5 || symbol(u) == symbol(v);
            sign[u][v] = u == v ? 0 : adjacent ? 1 : -1;
        }
    }
    return sign;
}

// For each S, store signed sums of simple paths on S in increasing terminal-vertex order.
// With |S| <= 13, each entry has absolute value at most 12!, which fits in int32.
Counts next_layer(int size, const Counts& previous, const Subsets& subsets, const Signs& sign) {
    const auto& layer = subsets.by_size[size];
    Counts next(size * layer.size());
    for (std::size_t index = 0; index < layer.size(); ++index) {
        Mask set = layer[index];
        int end_position = 0;
        for (Mask ends = set; ends; ends &= ends - 1, ++end_position) {
            int v = __builtin_ctz(ends);
            Mask rest = set ^ (Mask{1} << v);
            const int* counts = &previous[(size - 1) * subsets.rank[rest]];
            int sum = 0;
            int previous_position = 0;
            for (Mask bits = rest; bits; bits &= bits - 1, ++previous_position) {
                sum += sign[v][__builtin_ctz(bits)] * counts[previous_position];
            }
            next[size * index + end_position] = sum;
        }
    }
    return next;
}

Wide signed_hamiltonian_sum(const Subsets& subsets, const Signs& sign) {
    Counts current(order, 1);
    for (int size = 2; size <= left_size; ++size) {
        current = next_layer(size, current, subsets, sign);
    }
    const Counts left_counts = std::move(current);
    const Counts right_counts = next_layer(right_size, left_counts, subsets, sign);
    const auto& left_sets = subsets.by_size[left_size];
    Wide total = 0;
    // Split each oriented permutation at its middle edge. Undirected signs allow
    // the path on the right to be read backwards from its far endpoint.
    for (std::size_t index = 0; index < left_sets.size(); ++index) {
        Mask left = left_sets[index];
        Mask right = full ^ left;
        const int* a = &left_counts[left_size * index];
        const int* b = &right_counts[right_size * subsets.rank[right]];
        int i = 0;
        for (Mask ends = left; ends; ends &= ends - 1, ++i) {
            int u = __builtin_ctz(ends);
            int j = 0;
            std::int64_t sum = 0;
            for (Mask bits = right; bits; bits &= bits - 1, ++j) {
                sum += sign[u][__builtin_ctz(bits)] * b[j];
            }
            total += Wide(a[i]) * sum;
        }
    }
    // The absolute count, including intermediate sums, is bounded by 25! < 2^84.
    return total;
}

int main() {
    const Subsets subsets;
    for (bool cyclic : {true, false}) {
        Wide total = signed_hamiltonian_sum(subsets, latin_graph_signs(cyclic));
        int residue = int((-total % 13 + 13) % 13);
        std::cout << (cyclic ? "Cyclic" : "Second") << " Latin square: signed sum "
                  << as_decimal(total) << ", degree-occupation count ≡ " << residue
                  << " (mod 13).\n";
        if (residue != (cyclic ? 4 : 11)) return 1;
    }
}

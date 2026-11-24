// g++ -O3 -march=native -std=c++17 hamilton.cpp -o latin25_fibers
// ./latin25_fibers
// Peak memory is approximately 1.1 GB.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Mask = std::uint32_t;
using Count = __uint128_t;
using Square = std::array<std::string, 5>;
using Graph = std::array<Mask, 25>;

int size(Mask mask) { return __builtin_popcount(mask); }
int first(Mask mask) { return __builtin_ctz(mask); }
Mask low_bit(Mask mask) { return mask & -mask; }

std::string decimal(Count value) {
    std::string result;
    do {
        result.push_back('0' + static_cast<int>(value % 10));
        value /= 10;
    } while (value);
    std::reverse(result.begin(), result.end());
    return result;
}

Graph latin_graph(const Square& square) {
    Graph graph{};
    for (int v = 0; v < 25; ++v) {
        for (int u = 0; u < 25; ++u) {
            bool adjacent = u / 5 == v / 5 || u % 5 == v % 5
                || square[u / 5][u % 5] == square[v / 5][v % 5];
            if (u != v && adjacent) graph[v] |= Mask(1) << u;
        }
    }
    return graph;
}

// For a nonempty subset S, counts[offset[S] + j] counts paths ending
// at its j-th vertex in increasing order. An anchored path begins at
// vertex 24 and then visits just the members of S. An unanchored path
// visits just S. In both cases the upper bound per entry is 12!.
struct HalfPaths {
    Mask full;
    unsigned limit;
    std::vector<std::uint32_t> offset;
    std::vector<std::uint32_t> counts;

    HalfPaths(const Graph& graph, bool anchored)
        : full((Mask(1) << (anchored ? 24 : 25)) - 1),
          limit(anchored ? 12 : 13), offset(full + 1) {
        std::uint32_t entries = 0;
        for (Mask s = 1; s <= full; ++s) {
            unsigned k = size(s);
            if (k > limit) continue;
            offset[s] = entries;
            entries += k;
        }
        counts.resize(entries);
        for (Mask s = 1; s <= full; ++s) {
            if (unsigned(size(s)) > limit) continue;
            auto out = offset[s];
            if (s == low_bit(s)) {
                counts[out] = !anchored || (graph[24] & s);
                continue;
            }
            for (Mask vertices = s; vertices; vertices &= vertices - 1) {
                int v = first(vertices);
                Mask rest = s ^ low_bit(vertices);
                for (Mask options = rest & graph[v]; options; options &= options - 1) {
                    counts[out] += at(rest, low_bit(options));
                }
                ++out;
            }
        }
    }

    std::uint32_t at(Mask s, Mask vertex_bit) const {
        return counts[offset[s] + size(s & (vertex_bit - 1))];
    }
};

Count join_by_edge(const Graph& graph, const HalfPaths& paths) {
    Count total = 0;
    for (Mask left = 1; left <= paths.full; ++left) {
        if (size(left) != 12) continue;
        Mask right = paths.full ^ left;
        for (Mask vertices = left; vertices; vertices &= vertices - 1) {
            int v = first(vertices);
            std::uint64_t tails = 0;
            for (Mask options = graph[v] & right; options; options &= options - 1) {
                tails += paths.at(right, low_bit(options));
            }
            total += Count(paths.at(left, low_bit(vertices))) * tails;
        }
    }
    return total;
}

Count join_at_middle_vertex(const HalfPaths& paths) {
    Count total = 0;
    for (Mask left = 1; left <= paths.full; ++left) {
        if (size(left) != 13) continue;
        for (Mask vertices = left; vertices; vertices &= vertices - 1) {
            Mask center = low_bit(vertices);
            Mask right = (paths.full ^ left) | center;
            total += Count(paths.at(left, center)) * paths.at(right, center);
        }
    }
    return total;
}

void report(const Square& square) {
    Graph graph = latin_graph(square);
    {
        HalfPaths paths(graph, false);
        Count oriented = join_at_middle_vertex(paths);
        if (oriented != join_by_edge(graph, paths)) {
            throw std::logic_error("The vertex cut and edge cut disagree.");
        }
        std::cout << "Oriented Hamiltonian paths: " << decimal(oriented) << '\n';
    }
    HalfPaths rooted(graph, true);
    Count rooted_oriented = join_by_edge(graph, rooted);
    std::cout << "Unrooted unoriented Hamiltonian cycles: "
              << decimal(rooted_oriented / 2) << '\n';
    std::cout << "Indexed 300-letter balanced words fixed by shift 25: "
              << decimal(25 * rooted_oriented) << std::endl;
}

int main() {
    std::cout << "Cyclic Latin square\n";
    report({"01234", "12340", "23401", "34012", "40123"});
    std::cout << "Second Latin square\n";
    report({"01234", "14320", "23401", "30142", "42013"});
}

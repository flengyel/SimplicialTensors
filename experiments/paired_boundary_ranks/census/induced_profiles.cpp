// Count each induced subset once for every unlabeled pattern of orders 3 to 6.
// Usage: induced_profiles sr251256.g6 > induced_profiles25.csv
//
// In the CSV, a pattern on k vertices is the smallest adjacency mask among
// its k! vertex orders. The bit for i<j is at j*(j-1)/2+i (zero-based).
// "classes" counts distinct values of that single pattern count in the input.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using Mask = std::uint32_t;
using Graph = std::vector<Mask>;

Graph decode_graph6(const std::string& record) {
    const int n = static_cast<int>(record.at(0)) - 63;
    if (n < 1 || n > 32 || record.size() != static_cast<std::size_t>(1 + (n*(n-1)/2+5)/6)) {
        throw std::invalid_argument("Expected a graph6 record with 1 to 32 vertices");
    }
    Graph adjacency(n);
    int bit = 0;
    for (int j = 1; j < n; ++j) {
        for (int i = 0; i < j; ++i, ++bit) {
            int block = static_cast<int>(record[1+bit/6]) - 63;
            if (block < 0 || block > 63) throw std::invalid_argument("Invalid graph6 byte");
            if (block & (1 << (5-bit%6))) {
                adjacency[i] |= Mask{1} << j;
                adjacency[j] |= Mask{1} << i;
            }
        }
    }
    return adjacency;
}

class Patterns {
    const int k;
    Mask edge_bit[6][6]{};
    std::vector<int> pattern_of;

    void count_subsets(const Graph& graph, std::array<int,6>& vertices, int size,
                       int start, Mask mask, std::vector<int>& counts) const {
        if (size == k) {
            ++counts[pattern_of[mask]];
            return;
        }
        if (size >= static_cast<int>(vertices.size())) throw std::logic_error("Pattern too large");
        for (int v = start; v <= static_cast<int>(graph.size())-(k-size); ++v) {
            Mask extended = mask;
            vertices[size] = v;
            for (int j = 0; j < size; ++j) {
                if (graph[v] & (Mask{1} << vertices[j])) extended |= edge_bit[size][j];
            }
            count_subsets(graph, vertices, size+1, v+1, extended, counts);
        }
    }

public:
    std::vector<Mask> representatives;
    explicit Patterns(int order) : k(order), pattern_of(1u << (k*(k-1)/2), -1) {
        int bit = 0;
        for (int j = 1; j < k; ++j)
            for (int i = 0; i < j; ++i)
                edge_bit[i][j] = edge_bit[j][i] = Mask{1} << bit++;
        for (Mask mask = 0; mask < pattern_of.size(); ++mask) {
            if (pattern_of[mask] >= 0) continue;
            int index = static_cast<int>(representatives.size());
            representatives.push_back(mask);
            std::array<int,6> perm{0,1,2,3,4,5};
            do {
                Mask image = 0;
                for (int j = 1; j < k; ++j)
                    for (int i = 0; i < j; ++i)
                        if (mask & edge_bit[i][j]) image |= edge_bit[perm[i]][perm[j]];
                pattern_of[image] = index;
            } while (std::next_permutation(perm.begin(), perm.begin()+k));
        }
    }

    std::vector<int> census(const Graph& graph) const {
        std::vector<int> counts(representatives.size());
        std::array<int,6> vertices{};
        count_subsets(graph, vertices, 0, 0, 0, counts);
        return counts;
    }
};

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: induced_profiles GRAPH6_FILE\n";
        return 1;
    }
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error("Could not open graph6 file");
    std::vector<Graph> graphs;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) graphs.push_back(decode_graph6(line));
    }
    if (graphs.empty()) throw std::runtime_error("Empty graph6 file");
    std::cout << "vertices,mask,number_of_edges,classes";
    for (unsigned i = 0; i < graphs.size(); ++i) std::cout << ",graph_" << i+1;
    std::cout << '\n';
    for (int k = 3; k <= 6; ++k) {
        Patterns patterns(k);
        std::vector<std::vector<int>> counts;
        for (const auto& graph : graphs) counts.push_back(patterns.census(graph));
        std::set<std::vector<int>> profiles(counts.begin(), counts.end());
        std::cerr << k << " vertices, " << patterns.representatives.size()
                  << " patterns, " << profiles.size() << " full profiles\n";
        for (unsigned j = 0; j < patterns.representatives.size(); ++j) {
            Mask mask = patterns.representatives[j];
            std::set<int> values;
            for (const auto& c : counts) values.insert(c[j]);
            std::cout << k << ',' << mask << ',' << __builtin_popcount(mask)
                      << ',' << values.size();
            for (const auto& c : counts) std::cout << ',' << c[j];
            std::cout << '\n';
        }
    }
}

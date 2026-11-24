// Joint inserted boundary ranks for two alignments of each of two cospectral pairs.
// Compile: c++ -O2 -std=c++17 paired_alignments.cpp -o paired_alignments
#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

using Histogram = std::map<std::pair<int, int>, int>;
template <std::size_t N> using Graph = std::array<unsigned, N>;
template <std::size_t N> using Order = std::array<int, N>;

void check(bool condition, const char* message) {
    if (!condition) throw std::logic_error(message);
}

template <std::size_t N> Order<N> identity() {
    Order<N> vertices{};
    std::iota(vertices.begin(), vertices.end(), 0);
    return vertices;
}

template <std::size_t N> bool edge(const Graph<N>& graph, int u, int v) {
    return (graph[u] >> v) & 1U;
}

template <std::size_t N> Graph<N> relabel(const Graph<N>& graph, const Order<N>& image) {
    Graph<N> result{};
    for (unsigned u = 0; u < N; ++u)
        for (unsigned v = 0; v < N; ++v)
            if (edge(graph, u, v)) result[image[u]] |= 1U << image[v];
    return result;
}

template <std::size_t N> int rank_f2(std::array<unsigned, N> rows) {
    unsigned rank = 0;
    for (unsigned j = 0; j < N; ++j) {
        unsigned pivot = rank;
        while (pivot < N && !(rows[pivot] & (1U << j))) ++pivot;
        if (pivot == N) continue;
        std::swap(rows[rank], rows[pivot]);
        for (unsigned i = rank + 1; i < N; ++i)
            if (rows[i] & (1U << j)) rows[i] ^= rows[rank];
        ++rank;
    }
    return rank;
}

// Only the even positions in the padded matrix carry original vertices.
// Check the sum of principal deletions against twice the forward adjacency rank.
template <std::size_t N> int boundary_rank(const Graph<N>& graph, const Order<N>& order) {
    constexpr unsigned size = 2*N-1;
    std::array<unsigned, size> padded{};
    std::array<unsigned, N> forward{};
    for (unsigned i = 0; i < N; ++i) {
        for (unsigned j = 0; j < N; ++j) {
            if (edge(graph, order[i], order[j])) {
                padded[2*i] |= 1U << (2*j);
                if (i < j) forward[i] |= 1U << j;
            }
        }
    }
    std::array<unsigned, size-1> boundary{};
    for (unsigned k = 0; k < size; ++k) {
        const unsigned low = (1U << k) - 1;
        for (unsigned i = 0; i < size-1; ++i) {
            const unsigned row = padded[i + (i >= k)];
            boundary[i] ^= (row & low) | ((row >> 1) & ~low);
        }
    }
    const int rank = rank_f2(boundary);
    check(rank == 2*rank_f2(forward), "Forward rank disagrees with the principal deletions");
    return rank;
}

// A nonzero term in the Leibniz expansion of det(tI-A) is a signed
// monomial. Its exponent equals the number of fixed points.
template <std::size_t N> std::array<int, N+1> characteristic_polynomial(const Graph<N>& graph) {
    std::array<int, N+1> coefficients{};
    auto p = identity<N>();
    do {
        unsigned exponent = 0;
        int sign = 1;
        for (unsigned i = 0; i < N; ++i) {
            if (p[i] == static_cast<int>(i)) ++exponent;
            else if (edge(graph, i, p[i])) sign = -sign;
            else { sign = 0; break; }
            for (unsigned j = 0; j < i; ++j)
                if (p[j] > p[i]) sign = -sign;
        }
        coefficients[exponent] += sign;
    } while (std::next_permutation(p.begin(), p.end()));
    return coefficients;
}

template <std::size_t N>
void compare(const char* example, const Graph<N>& a, const Graph<N>& b,
             const Graph<N>& c, const Graph<N>& d,
             const Graph<N>& intersection, bool same_union,
             const std::array<int,N+1>& polynomial, std::pair<int,int> witness,
             int first_count, int second_count) {
    bool unions_equal = true;
    for (unsigned i = 0; i < N; ++i) {
        check((a[i] & b[i]) == intersection[i] && (c[i] & d[i]) == intersection[i],
              "Different labeled edge intersections");
        if ((a[i] | b[i]) != (c[i] | d[i])) unions_equal = false;
    }
    check(unions_equal == same_union, "Unexpected labeled edge unions");
    for (const auto& graph : {a,b,c,d})
        check(characteristic_polynomial(graph) == polynomial, "Wrong characteristic polynomial");

    auto order = identity<N>();
    auto flip = order;
    std::swap(flip[N-1],flip[N-2]);
    const std::set<Order<N>> expected_group{order,flip};
    std::set<Order<N>> first_group, second_group;
    Histogram first, second;
    bool isomorphic = false;
    do {
        const auto a_image = relabel(a,order);
        if (a_image == b) isomorphic = true;
        if (a_image == a && relabel(b,order) == b) first_group.insert(order);
        if (relabel(c,order) == c && relabel(d,order) == d) second_group.insert(order);
        ++first[{boundary_rank(a,order), boundary_rank(b,order)}];
        ++second[{boundary_rank(c,order), boundary_rank(d,order)}];
    } while (std::next_permutation(order.begin(),order.end()));
    check(!isomorphic, "Atlas graphs are isomorphic");
    check(first_group == expected_group && second_group == expected_group, "Wrong common group");
    check(first.at(witness) == first_count && second.at(witness) == second_count,
          "Wrong joint frequencies");
    std::set<std::pair<int,int>> keys;
    for (const Histogram* hist : {&first,&second})
        for (const auto& entry : *hist) keys.insert(entry.first);
    for (const auto& key : keys) {
        const int x = first[key], y = second[key];
        check(x % 2 == 0 && y % 2 == 0, "Nonintegral orbit count");
        std::cout << example << ',' << key.first << ',' << key.second << ',' << x << ',' << y
                  << ',' << x/2 << ',' << y/2 << '\n';
    }
}

int main() {
    std::cout << "atlas_pair,rank_A,rank_B,orders_first,orders_second,orbits_first,orbits_second\n";
    // Neighbor bitmasks in the NetworkX graph_atlas_g() labeling. Each listed
    // permutation maps an Atlas vertex number to its label in the comparison.
    const Graph<6> g115{2,49,56,4,38,22}, g117{62,1,9,5,33,17};
    const auto first117 = relabel(g117, {0,2,1,3,4,5});
    compare("115/117", g115, first117, g115, relabel(first117, {0,1,3,2,4,5}),
            Graph<6>{2,1,0,0,32,16}, false, {-1,4,7,-4,-7,0,1}, {8,8}, 64, 60);

    const Graph<7> g384{24,120,16,19,15,2,2}, g391{26,121,32,3,3,6,2};
    compare("384/391", relabel(g384, {1,2,3,0,4,5,6}), relabel(g391, {1,3,4,5,6,2,0}),
            g384, relabel(g391, {3,2,1,5,6,0,4}), Graph<7>{0,0,16,0,4,0,0},
            true, {0,-2,4,10,-4,-8,0,1}, {6,6}, 1152, 1108);
}

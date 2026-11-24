// g++ -O3 -std=c++17 six_orders.cpp -o six_orders
// ./six_orders sr251256.g6 > six_order_ranks.csv
// ./six_orders --pair > six_order_pair.csv
// Add --ordinary as the final argument in either invocation for the unpadded boundary.
#include <algorithm>
#include <array>
#include <cassert>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

using Mask = unsigned;
using Count = unsigned long long;
constexpr int n = 25;
constexpr int k = 6;
constexpr int ngraphs = 1 << (k*(k-1)/2);
using Graph = std::array<Mask,n>;
using Six = std::array<int,k>;
using Histogram = std::array<int,k>;
using Law = std::array<Count,k>;
using Joint = std::array<Law,k>;

bool ordinary = false;
int bit[k][k],rank_table[ngraphs];
std::array<Histogram,ngraphs> classes{};

int rank_f2(const std::array<Mask,k>& rows) {
    Mask pivots[k]{};
    int rank = 0;
    for (Mask x : rows) {
        while (x) {
            int j = __builtin_ctz(x);
            if (pivots[j]) { x ^= pivots[j]; }
            else { pivots[j] = x; ++rank; break; }
        }
    }
    return rank;
}

int permuted(int code,const Six& order) {
    int result = 0;
    for (int i = 0;i<k;i++)
        for (int j = i+1;j<k;j++)
            if (code & bit[order[i]][order[j]]) result |= bit[i][j];
    return result;
}

void precompute() {
    int pos = 0;
    for (int i=0;i<k;i++) for (int j=i+1;j<k;j++)
        bit[i][j] = bit[j][i] = 1 << pos++;
    for (int code=0;code<ngraphs;code++) {
        std::array<Mask,k> forward{};
        for (int i=0;i<k;i++) for (int j=i+1;j<k;j++)
            if (code & bit[i][j]) forward[i] |= 1u<<j;
        if (!ordinary) {
            rank_table[code] = rank_f2(forward);
        } else {
            std::array<Mask,k> boundary{};
            for (int skip=0;skip<k;skip++)
                for (int i=0;i<k-1;i++) for (int j=i+1;j<k-1;j++)
                    if (code & bit[i+(i>=skip)][j+(j>=skip)]) {
                        boundary[i] ^= 1u<<j;
                        boundary[j] ^= 1u<<i;
                    }
            int r = rank_f2(boundary);
            assert(r%2==0);
            rank_table[code] = r/2;
        }
    }
    std::array<bool,ngraphs> seen{};
    for (int code=0;code<ngraphs;code++) if (!seen[code]) {
        Histogram hist{};
        std::array<int,720> labels{};
        Six order{0,1,2,3,4,5};
        int i = 0;
        do {
            int label = permuted(code,order);
            labels[i++] = label;
            ++hist[rank_table[label]];
        } while (std::next_permutation(order.begin(),order.end()));
        if (!ordinary) {
            // Independently check the rank-two bucket. The support of
            // a nonzero binary rank-one forward matrix is a rectangle.
            std::array<Mask,k> adj{};
            Mask nonisolated = 0;
            for (int i=0;i<k;i++) for (int j=i+1;j<k;j++) if(code&bit[i][j]) {
                nonisolated |= (1u<<i)|(1u<<j);
                adj[i] |= 1u<<j; adj[j] |= 1u<<i;
            }
            int expected=0;
            if (nonisolated) {
                Mask B=adj[__builtin_ctz(nonisolated)], A=nonisolated^B;
                bool complete=true;
                for (Mask verts=nonisolated;verts;verts&=verts-1) {
                    int v=__builtin_ctz(verts);
                    if (adj[v]!=((A&(1u<<v))?B:A)) complete=false;
                }
                if (complete) {
                    int a=__builtin_popcount(A), b=__builtin_popcount(B);
                    constexpr int factorial[] = {1,1,2,6,24,120,720};
                    expected=2*720*factorial[a]*factorial[b]/factorial[a+b];
                }
            }
            assert(hist[1]==expected);
        }
        for (int label : labels) {seen[label]=true; classes[label]=hist;}
    }
}

Graph from_graph6(const std::string& rec) {
    assert(rec.size() == 51 && rec.front() == 'X');
    Graph g{};
    int pos=0;
    for (int j=0;j<n;j++) for (int i=0;i<j;i++,pos++)
        if ((rec.at(1+pos/6)-63) & (1<<(5-pos%6))) {
            g[i]|= 1u<<j;
            g[j]|= 1u<<i;
        }
    return g;
}

Graph latin(bool cyclic) {
    const std::array<std::string,5> other{"01234","14320","23401","30142","42013"};
    auto symbol = [&](int v) {return cyclic ? (v/5+v%5)%5 : other[v/5][v%5]-'0';};
    Graph g{};
    for (int v=0;v<n;v++) for (int u=0;u<n;u++)
        if (u!=v && (u/5==v/5 || u%5==v%5 || symbol(u)==symbol(v)))
            g[u] |= 1u<<v;
    return g;
}

template<int depth>
void subsets(const Graph& g,Six& used,int start,int code,Law& hist) {
    if constexpr (depth == k) {
        for (int r=0;r<k;r++) hist[r] += classes[code][r];
    } else {
        for (int u=start;u<=n-k+depth;u++) {
            int next = code;
            for (int i=0;i<depth;i++) if (g[u] & (1u<<used[i])) next |= bit[i][depth];
            used[depth] = u;
            subsets<depth+1>(g,used,u+1,next,hist);
        }
    }
}

// Direct enumeration of the six positions, retaining both ranks above each order.
template<int depth>
void tuples(const Graph& g,const Graph& h, Six& used,Mask avail,int a,int b,Joint& joint) {
    if constexpr (depth == k) {
        ++joint[rank_table[a]][rank_table[b]];
    } else {
        for (Mask choices=avail;choices;choices &= choices-1) {
            int u=__builtin_ctz(choices);
            int aa=a,bb=b;
            for (int i=0;i<depth;i++) {
                if (g[u] & (1u<<used[i])) aa |= bit[i][depth];
                if (h[u] & (1u<<used[i])) bb |= bit[i][depth];
            }
            used[depth]=u;
            tuples<depth+1>(g,h,used,avail^(1u<<u),aa,bb,joint);
        }
    }
}

int main(int argc, char** argv) {
    if (argc<2 || argc>3) return 1;
    ordinary = argc==3 && std::string(argv[2])=="--ordinary";
    precompute();
    Six used{};
    if (std::string(argv[1]) == "--pair") {
        Graph p=latin(true),l=latin(false);
        Joint hist{};
        tuples<0>(p,l,used,(1u<<n)-1,0,0,hist);
        std::cout<<"paley_rank,latin_rank,tuples,c4_orbits\n";
        for(int r=0;r<k;r++) for(int s=0;s<k;s++) if(hist[r][s]) {
            assert(hist[r][s]%4==0);
            std::cout<<2*r<<","<<2*s<<","<<hist[r][s]<<","<<hist[r][s]/4<<"\n";
        }
    } else {
        std::ifstream in(argv[1]); std::string rec; int row=0;
        std::cout<<"mckay_row";
        for(int r=0;r<(ordinary?3:k);++r) std::cout<<","<<(ordinary?"ordinary":"inserted")<<2*r;
        std::cout<<"\n";
        while (std::getline(in,rec)) {
            Law hist{};
            subsets<0>(from_graph6(rec),used,0,0,hist);
            assert(std::accumulate(hist.begin(),hist.end(),Count(0))==127512000);
            std::cout<<++row;
            for (int r=0;r<(ordinary?3:k);++r) std::cout<<","<<hist[r];
            std::cout<<"\n";
        }
        if(row!=15) return 1;
    }
}

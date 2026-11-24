// Compare six- and seven-vertex statistics on a graph6 catalogue.
// C++20. Usage: ./compare graphs.g6 degree lambda mu
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using Mask = std::uint64_t;
using Histogram = std::array<long long, 6>;
using Deck = std::array<int, 156>;  // Unlabeled graphs on six vertices.
using Order = std::array<int, 6>;
constexpr int adjacency_masks = 1 << 15;

void require(bool condition, const char* explanation) {
    if (!condition) throw std::runtime_error(explanation);
}

int pair_bit(int i, int j) {
    if (i < j) std::swap(i, j);
    return 1 << (i*(i-1)/2 + j);
}

bool adjacent(int code, int i, int j) {
    return (code & pair_bit(i,j)) != 0;  // Only called on distinct vertices.
}

// Finite binary elimination on the six ordered vertices. The inserted
// boundary rank is twice the rank of the strictly upper adjacency matrix.
int forward_rank(int code) {
    std::array<unsigned, 6> pivots{};
    int rank = 0;
    for (int i=0; i<6; ++i) {
        unsigned row = 0;
        for (int j=i+1; j<6; ++j)
            if (adjacent(code,i,j)) row |= 1u << j;
        while (row) {
            int lead = std::countr_zero(row);
            if (pivots[lead] == 0) {
                pivots[lead] = row;
                ++rank;
                break;
            }
            row ^= pivots[lead];
        }
    }
    return rank;
}

struct SixTypes {
    std::array<int,adjacency_masks> type;
    std::vector<Histogram> ranks;

    SixTypes() {
        type.fill(-1);
        for (int code=0; code<adjacency_masks; ++code) {
            if (type[code] >= 0) continue;
            Order p{0,1,2,3,4,5};
            Histogram counts{};
            do {
                int image = 0;
                for (int i=0; i<6; ++i)
                    for (int j=0; j<i; ++j)
                        if (adjacent(code,p[i],p[j])) image |= pair_bit(i,j);
                type[image] = int(ranks.size());
                ++counts[forward_rank(image)];
            } while (std::next_permutation(p.begin(),p.end()));
            ranks.push_back(counts);
        }
        require(ranks.size()==156, "incorrect number of graph types");
    }
};

using Graph = std::vector<Mask>;
Graph read_graph6(const std::string& record, int k, int lambda, int mu) {
    require(!record.empty(), "empty graph6 record");
    int n = record.front()-63;
    require(n>=7 && n<=62 && int(record.size()) == 1+(n*(n-1)/2+5)/6,
            "expected short graph6 format");
    Graph g(n);
    for (int j=0, bit=0; j<n; ++j) {
        for (int i=0; i<j; ++i, ++bit) {
            int packet = record[1+bit/6]-63;
            require(packet>=0 && packet<64, "bad graph6 character");
            if (packet & (32 >> (bit%6))) {
                g[i] |= Mask{1} << j;
                g[j] |= Mask{1} << i;
            }
        }
    }
    for (int i=0; i<n; ++i) {
        require(std::popcount(g[i])==k, "wrong degree");
        for (int j=0; j<i; ++j) {
            int expected = ((g[i] >> j)&1) ? lambda : mu;
            require(std::popcount(g[i]&g[j])==expected, "wrong common-neighbor count");
        }
    }
    return g;
}

int binom(int n,int k) {
    int value=1;
    for (int j=1; j<=k; ++j) value=value*(n-j+1)/j;
    return value;
}

struct Census {
    const Graph& graph;
    const SixTypes& types;
    Deck deck{};
    long long six_rank_two=0, seven_rank_two=0, hexagons=0, heptagons=0;
    std::array<int,7> order{};

    void inspect(Mask subset, int k) {
        Mask support=0, first_neighbors=0;
        bool regular_two=true;
        for (int i=0; i<k; ++i) {
            int v=order[i];
            Mask neighbors=graph[v]&subset;
            if (neighbors) {
                support |= Mask{1}<<v;
                if (!first_neighbors) first_neighbors=neighbors;
            }
            if (std::popcount(neighbors)!=2) regular_two=false;
        }
        if (regular_two) {
            Mask reached=Mask{1}<<order[0], frontier=reached;
            while (frontier) {
                Mask next=0;
                for (Mask bits=frontier; bits; bits&=bits-1)
                    next |= graph[std::countr_zero(bits)];
                frontier=next & subset & ~reached;
                reached|=frontier;
            }
            if (reached==subset) {
                if (k==6) ++hexagons;
                else ++heptagons;
            }
        }
        // A rank-one forward adjacency matrix has a rectangular support.
        // Test whether the nonisolated vertices induce K_(a,b).
        if (!support) return;
        Mask other_part=support ^ first_neighbors;
        for (Mask bits=support; bits; bits&=bits-1) {
            int v=std::countr_zero(bits);
            Mask expected=((other_part>>v)&1) ? first_neighbors : other_part;
            if ((graph[v]&subset)!=expected) return;
        }
        int divisor=binom(std::popcount(support),std::popcount(first_neighbors));
        if (k==6) six_rank_two+=1440/divisor;
        else seven_rank_two+=10080/divisor;
    }

    void visit(int depth,int start,Mask subset,int code) {
        if (depth==6) ++deck[types.type[code]];
        if (depth>=6) inspect(subset,depth);
        if (depth==7) return;
        int target=depth==6 ? 7 : 6;
        for (int v=start; v<=int(graph.size())-target+depth; ++v) {
            int next=code;
            if (depth<6) {
                for (int i=0; i<depth; ++i)
                    if ((graph[v]>>order[i])&1) next|=pair_bit(depth,i);
            }
            order[depth]=v;
            visit(depth+1,v+1,subset|(Mask{1}<<v),next);
        }
    }

    Histogram distribution() const {
        Histogram h{};
        for (int t=0; t<156; ++t)
            for (int r=0; r<6; ++r) h[r]+=deck[t]*types.ranks[t][r];
        require(h[1]==six_rank_two, "rank-two calculations disagree");
        return h;
    }
};

int main(int argc,char** argv) {
    if (argc!=5) {
        std::cerr<<"Usage: compare graphs.g6 degree lambda mu\n";
        return 1;
    }
    std::ifstream input(argv[1]);
    require(input.good(),"could not open graph6 file");
    const SixTypes types;
    std::map<Deck,int> first_row;
    std::cout<<"row,vertices,six_rank0,six_rank2,six_rank4,six_rank6,six_rank8,six_rank10,"
               "seven_rank2,induced_C6,induced_C7,first_row_with_same_six_deck\n";
    int row=0;
    std::string record;
    while (std::getline(input,record)) {
        Graph graph=read_graph6(record,std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]));
        Census c{graph,types};
        c.visit(0,0,0,0);
        ++row;
        auto first=first_row.emplace(c.deck,row).first;
        std::cout<<row<<','<<graph.size();
        for (auto count:c.distribution()) std::cout<<','<<count;
        std::cout<<','<<c.seven_rank_two<<','<<c.hexagons<<','<<c.heptagons<<','<<first->second<<'\n';
    }
    require(row>0,"empty graph6 catalogue");
}

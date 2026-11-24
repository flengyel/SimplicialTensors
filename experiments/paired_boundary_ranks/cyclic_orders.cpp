// Compare ranks on cyclically ordered H-orbits. Standard C++17, plus ctz.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <map>
#include <tuple>
using Bits = std::uint32_t;
using Rows = std::array<Bits,25>;
using Order = std::array<int,25>;

int gf2rank(Rows rows) {
    Rows basis{};
    int rank = 0;
    for (auto x : rows) {
        while (x) {
            int b = __builtin_ctz(x);
            if (basis[b]) x ^= basis[b];
            else { basis[b] = x; ++rank; break; }
        }
    }
    return rank;
}

int ordinary(const Rows& a) {
    // For output i<j: (i+1)a[i+1,j+1] + (j-i)a[i,j+1] + (24-j)a[i,j].
    // Below the diagonal interchange i,j and use symmetry.
    constexpr Bits even=0x555555u, odd=0xaaaaaau, mask=0xffffffu;
    Rows b{};
    for (int i=0; i<24; ++i) {
        Bits lo=(1u<<i)-1, hi=mask & ~(2*lo+1);
        Bits upper, lower;
        if (i%2==0) {
            upper = (a[i+1]>>1) ^ ((a[i]^(a[i]>>1)) & odd);
            lower = ((a[i+1]>>1)&even) ^ (a[i+1]&odd);
        } else {
            upper = ((a[i]>>1)&even) ^ (a[i]&odd);
            lower = ((a[i+1]^(a[i+1]>>1))&even) ^ a[i];
        }
        b[i]=(upper & hi) | (lower & lo);
    }
    return gf2rank(b);
}
int by_deletions(const Rows& a) {
    Rows b{};
    for (int k=0;k<25;++k) {
        Bits low=(1u<<k)-1;
        for(int i=0;i<24;++i) {
            Bits x=a[i+(i>=k)];
            b[i] ^= (x&low) | ((x>>1)&~low);
        }
    }
    return gf2rank(b);
}
int inserted(Rows a) {
    for(int i=0;i<25;++i) a[i] &= ~((2u<<i)-1);
    return 2*gf2rank(a);
}
struct Block {
    int n=0;
    std::array<int,4> v{};
};
using Orbit = std::array<Block,4>;
using Table = std::map<std::tuple<int,int,int,int>,long long>;

int main(){
    const char* L[]={"01234","14320","23401","30142","42013"};
    std::array<Rows,2> graph{};
    for(int v=0;v<25;++v) for(int w=0;w<25;++w) if(v!=w){
        bool line=v/5==w/5||v%5==w%5;
        if(line||(v/5+v%5)%5==(w/5+w%5)%5) graph[0][v]|=1u<<w;
        if(line||L[v/5][v%5]==L[w/5][w%5]) graph[1][v]|=1u<<w;
    }
    auto generator=[](int w){return 5*(3*(w%5)%5)+(3*(w/5)+4)%5;};
    std::array<Orbit,7> orbits{};
    unsigned seen=0;
    int n_orbits=0;
    for(int v=0;v<25;++v) if(!(seen & (1u<<v))) {
        std::array<int,4> cycle{};
        int length=0,u=v;
        do {cycle[length++]=u; seen|=1u<<u; u=generator(u);} while(u!=v);
        for(int phase=0;phase<length;++phase){
            Block& block=orbits[n_orbits][phase];
            block.n=length;
            for(int j=0;j<length;++j) block.v[j]=cycle[(phase+j)%length];
        }
        ++n_orbits;
    }
    assert(n_orbits==7);
    // For each vertex cache its adjacency to each block in each phase.
    unsigned part[2][25][7][4]={};
    for(int g=0;g<2;++g) for(int v=0;v<25;++v) for(int o=0;o<7;++o)
        for(int p=0;p<orbits[o][0].n;++p){
            const auto& b=orbits[o][p];
            for(int j=0;j<b.n;++j) part[g][v][o][p]|=((graph[g][v]>>b.v[j])&1u)<<j;
        }
    std::array<int,7> perm={0,1,2,3,4,5,6};
    Table histogram;
    std::uint64_t checks=0;
    do {
        std::array<int,7> start{};
        int pos=0,first_long=-1;
        for(int i=0;i<7;++i){
            start[i]=pos; pos+=orbits[perm[i]][0].n;
            if(first_long<0 && orbits[perm[i]][0].n==4) first_long=i;
        }
        for(unsigned code=0;code<1024;++code){
            // A single generator, one representative per free H-orbit. The
            // first nonsingleton block begins at its least labeled point.
            unsigned digits=code;
            Order order{}; std::array<int,7> phase{};
            for(int i=0;i<7;++i) {
                const auto& orb=orbits[perm[i]];
                if(i!=first_long && orb[0].n==4){phase[i]=digits&3; digits>>=2;}
                auto& b=orb[phase[i]];
                std::copy_n(b.v.begin(),b.n,order.begin()+start[i]);
            }
            int ranks[2][2];
            for(int g=0;g<2;++g){
                Rows m{};
                for(int i=0;i<25;++i){
                    auto& blocks=part[g][order[i]];
                    for(int j=0;j<7;++j) m[i]|=blocks[perm[j]][phase[j]]<<start[j];
                }
                ranks[g][0]=ordinary(m); ranks[g][1]=inserted(m);
                if(checks%4096==0) assert(ranks[g][0]==by_deletions(m));
            }
            ++checks;
            ++histogram[{ranks[0][0],ranks[1][0],ranks[0][1],ranks[1][1]}];
        }
    } while(std::next_permutation(perm.begin(),perm.end()));
    assert(checks==5160960);
    std::cout<<"ordinary_P,ordinary_L,inserted_P,inserted_L,orbits_both_generators\n";
    for(auto [k,n]:histogram) {
        auto [a,b,c,d]=k;
        // Reversal identifies the spectra for the two generator choices.
        std::cout<<a<<','<<b<<','<<c<<','<<d<<','<<2*n<<'\n';
    }
    return 0;
}

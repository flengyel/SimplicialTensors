// Uniformly shuffled vertex orders shared by both graphs. C++17; run sample [draws].
#define main cyclic_order_main
#include "../cyclic_orders.cpp"
#undef main
#include <random>
#include <string>
int main(int argc,char**argv){
    int draws=argc>1?std::stoi(argv[1]):4000000;
    std::mt19937_64 engine(20261124);
    const char* L[]={"01234","14320","23401","30142","42013"};
    // A 5-bit mask for each vertex's neighbors in each original row.
    unsigned row_mask[2][25][5]={};
    for(int u=0;u<25;++u) for(int v=0;v<25;++v) if(u!=v) {
        bool line=u/5==v/5||u%5==v%5;
        if(line||(u/5+u%5)%5==(v/5+v%5)%5) row_mask[0][u][v/5]|=1u<<(v%5);
        if(line||L[u/5][u%5]==L[v/5][v%5]) row_mask[1][u][v/5]|=1u<<(v%5);
    }
    std::array<int,25> order{};
    for(int i=0;i<25;++i) order[i]=i;
    Table hist;
    for(int trial=0;trial<draws;++trial) {
        std::shuffle(order.begin(),order.end(),engine);
        Bits pos[25], masks[5][32]{};
        for(int i=0;i<25;++i) pos[order[i]]=1u<<i;
        for(int r=0;r<5;++r) for(unsigned m=1;m<32;++m)
            masks[r][m]=masks[r][m&(m-1)]|pos[5*r+__builtin_ctz(m)];
        int a[2],b[2];
        for(int g=0;g<2;++g){
            Rows adj{};
            for(int i=0;i<25;++i)
                for(int r=0;r<5;++r) adj[i]|=masks[r][row_mask[g][order[i]][r]];
            a[g]=ordinary(adj); b[g]=inserted(adj);
            if(trial%20000==0) assert(a[g]==by_deletions(adj));
        }
        ++hist[{a[0],a[1],b[0],b[1]}];
    }
    std::cout<<"ordinary_P,ordinary_L,inserted_P,inserted_L,sample_frequency\n";
    for(auto[k,n]:hist){auto[a,b,c,d]=k;std::cout<<a<<','<<b<<','<<c<<','<<d<<','<<n<<'\n';}
}

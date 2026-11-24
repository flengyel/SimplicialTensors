// Enumerate acyclic orientations of a tree. For each, count linear extensions
// by interleaving rooted subtrees and compute the rank over F2 of its adjacency.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <utility>
#include <vector>
using Counts=std::vector<std::uint64_t>;
using Edge=std::pair<int,int>;
using Tree=std::vector<Edge>;
std::uint64_t binom[18][18]{};
struct Calculator {
    Tree edges;
    int n;
    std::vector<std::vector<std::pair<int,int>>> children;
    std::vector<unsigned> subedge;
    std::vector<std::vector<Counts>> saved;
    std::vector<std::vector<int>> signs;
    explicit Calculator(Tree es): edges(std::move(es)), n(edges.size()+1), children(n), subedge(n), saved(n), signs(n) {
        // Input is a rooted tree with all edges parent before child.
        for(int k=0;k<n-1;k++){
            auto [i,j]=edges[k];
            children[i].push_back({j,k});
        }
        for(int i=n-1;i>=0;i--){
            for(auto [j,k]:children[i]) subedge[i] |= subedge[j]|(1u<<k);
            for(int k=0;k<n-1;k++) if(subedge[i]&(1u<<k)) signs[i].push_back(k);
            if(i!=0) saved[i].resize(1u<<signs[i].size());
        }
    }
    Counts root_positions(int i,unsigned orientation){
        // p[a] counts orderings of the subtree in which i has position a (zero based).
        unsigned code=0;
        for(int j=0;j<int(signs[i].size());j++) if(orientation&(1u<<signs[i][j]))code|=1u<<j;
        if(i!=0&&!saved[i][code].empty())return saved[i][code];
        Counts p(1,1);
        for(auto [child,k]:children[i]){
            Counts q=root_positions(child,orientation);
            int m=p.size(), s=q.size();
            Counts allowed(s+1), merged(m+s);
            bool parent_first=orientation&(1u<<k);
            for(int t=0;t<=s;t++){
                // t is the number of vertices from this child before the parent.
                for(int a=0;a<s;a++) if(parent_first==(a>=t)) allowed[t]+=q[a];
            }
            for(int a=0;a<m;a++) if(p[a]){
                for(int t=0;t<=s;t++) if(allowed[t]){
                    merged[a+t] += p[a]*allowed[t]*binom[a+t][a]*binom[m-1-a+s-t][m-1-a];
                }
            }
            p=std::move(merged);
        }
        if(i!=0)saved[i][code]=p;
        return p;
    }
    int rank(unsigned orientation){
        unsigned row[17]{},pivots[17]{};
        for(int k=0;k<n-1;k++){
            auto [u,v]=edges[k];
            if(!(orientation&(1u<<k)))std::swap(u,v);
            row[u]|=1u<<v;
        }
        int value=0;
        for(unsigned x:row){
            while(x){
                int col=__builtin_ctz(x);
                if(!pivots[col]){pivots[col]=x;++value;break;}
                x ^= pivots[col];
            }
        }
        return value;
    }
    Counts distribution(){
        Counts h(2*n+1);
        for(unsigned o=0;o<(1u<<(n-1));o++){
            auto r=root_positions(0,o);
            h[2*rank(o)]+=std::accumulate(r.begin(),r.end(),std::uint64_t{});
        }
        return h;
    }
};
int main(){
    for(int i=0;i<=17;i++){
        binom[i][0]=binom[i][i]=1;
        for(int j=1;j<i;j++) binom[i][j]=binom[i-1][j]+binom[i-1][j-1];
    }
    Tree cores[2]={{{0,1},{0,2},{2,3},{3,4},{0,5},{5,6},{6,7},{6,8},{8,9}},
                   {{0,1},{0,2},{0,3},{3,4},{3,5},{5,6},{6,7},{7,8},{8,9}}};
    for(int fork=0;fork<2;fork++)for(int side=0;side<2;side++){
        Tree es=cores[side];
        es.push_back({0,10});
        for(int k=10;k<=15;k++) es.push_back({(fork&&k==15)?14:k,k+1});
        Counts h=Calculator(es).distribution();
        std::cout<<(fork?"fork":"tail")<<side<<": ";
        for(int k=0;k<int(h.size());k++)if(h[k])std::cout<<k<<":"<<h[k]<<" ";
        std::cout<<"total "<<std::accumulate(h.begin(),h.end(),std::uint64_t{})<<std::endl;
    }
}

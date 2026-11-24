#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
#include <string>
#include <tuple>
using Row=uint64_t;
using Matrix=std::vector<Row>;

int rank(Matrix m) {
    int r=0;
    std::array<Row,64> pivot{};
    for (Row x:m) while(x) {
        int j=__builtin_ctzll(x);
        if (pivot[j]) x^=pivot[j];
        else {pivot[j]=x; ++r; break;}
    }
    return r;
}
int deletion_rank(const Matrix& m) {
    unsigned n=m.size();
    Matrix b(n-1);
    for(unsigned s=0;s<n;++s){
        Row low=(Row(1)<<s)-1;
        for(unsigned i=0;i<n-1;++i){
            Row a=m[i+(i>=s)];
            b[i]^=(a&low)|((a>>1)&~low);
        }
    }
    return rank(b);
}

struct Stats {
    std::map<int,int> raw[2],padded[2];
    std::map<std::pair<int,int>,int> joint_raw,joint_padded;
    std::vector<std::tuple<int,int,int,int,int,int>> symmetry[3];
};
int main(){
    const std::string other[]={"01234","14320","23401","30142","42013"};
    const int n=25;
    Matrix adj[2]={Matrix(n),Matrix(n)};
    for(int i=0;i<n;++i) for(int j=0;j<n;++j) if(i!=j){
        int r=i/5,c=i%5,s=j/5,t=j%5;
        bool line=r==s||c==t;
        if(line||(r+c)%5==(s+t)%5) adj[0][i]|=Row(1)<<j;
        if(line||other[r][c]==other[s][t]) adj[1][i]|=Row(1)<<j;
    }
    Stats stats;
    for(int a=0;a<5;a++) for(int b=0;b<5;b++) for(int c=0;c<5;c++) for(int d=0;d<5;d++)
    if((a*d-b*c)%5) for(int u=0;u<5;u++) for(int v=0;v<5;v++){
        int p[n], raw[2],pad[2];
        bool same[2];
        for(int i=0;i<n;i++) p[i]=5*((a*(i/5)+b*(i%5)+u)%5)+(c*(i/5)+d*(i%5)+v)%5;
        for(int k=0;k<2;k++){
            Matrix m(n),placed(2*n-1),upper(n);
            for(int i=0;i<n;++i) for(int j=0;j<n;++j) if((adj[k][p[i]]>>p[j])&1){
                m[i]|=Row(1)<<j;
                placed[2*i]|=Row(1)<<(2*j);
                if(i<j)upper[i]|=Row(1)<<j;
            }
            same[k]=m==adj[k];
            raw[k]=deletion_rank(m); pad[k]=deletion_rank(placed);
            if(pad[k]!=2*rank(upper)) return 1;
            ++stats.raw[k][raw[k]]; ++stats.padded[k][pad[k]];
            if(same[k])stats.symmetry[k].emplace_back(a,b,c,d,u,v);
        }
        if(same[0]&&same[1]) stats.symmetry[2].emplace_back(a,b,c,d,u,v);
        ++stats.joint_raw[{raw[0],raw[1]}];
        ++stats.joint_padded[{pad[0],pad[1]}];
        if(a==1&&b==0&&c==0&&d==1&&u==0&&v==0)std::cout<<"at id raw "<<raw[0]<<' '<<raw[1]<<" padded "<<pad[0]<<' '<<pad[1]<<'\n';
    }
    for(int k:{0,1}){
        std::cout<<"Graph "<<k<<" raw\n";
        for(auto [r,x]:stats.raw[k])std::cout<<r<<" "<<x<<"\n";
        std::cout<<"padded\n"; for(auto [r,x]:stats.padded[k])std::cout<<r<<" "<<x<<"\n";
    }
    for(auto tab:{stats.joint_raw,stats.joint_padded}){
        std::cout<<"joint\n"; for(auto [rs,x]:tab)std::cout<<rs.first<<" "<<rs.second<<" "<<x<<"\n";
    }
    for(int k:{0,1,2})std::cout<<"affine automorphisms "<<k<<": "<<stats.symmetry[k].size()<<"\n";
    for(auto [a,b,c,d,u,v]:stats.symmetry[2])std::cout<<a<<" "<<b<<" "<<c<<" "<<d<<" "<<u<<" "<<v<<"\n";
}

// g++ -O3 -std=c++17 -march=native joint.cpp -o joint && ./joint
// Exact simultaneous boundary ranks of the two Latin graphs of order 5.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <map>
#include <cassert>
using Mask=uint32_t;
using Perm=std::array<int,5>;
using Table=std::array<std::array<uint64_t,5>,5>;
std::array<Perm,120> perms;
int rankcodes[1024];
struct Graph {
 Mask adj[25]{}, liftrow[5][120][32]{};
 explicit Graph(bool other){
   const char* rows[]={"01234","14320","23401","30142","42013"};
   auto sym=[&](int v){return other ? rows[v/5][v%5]-'0' : (v/5+v%5)%5;};
   for(int i=0;i<25;i++) for(int j=0;j<25;j++)
     if(i!=j && (i/5==j/5||i%5==j%5||sym(i)==sym(j))) adj[i]|=Mask(1)<<j;
   for(int a=0;a<120;a++){
     auto p=perms[a];
     for(int b=0;b<5;b++) for(int z=0;z<32;z++){
       Mask correction=0; int prior=0;
       for(int j=0;j<4;j++){
          int next=z>>p[j+1]&1;
          if(next!=prior) correction^=adj[b*5+p[j]];
          prior=next;
       }
       liftrow[b][a][z]=correction;
     }
   }
 }
 Mask advance(Mask row,int b,int permutation) const{
   return row^liftrow[b][permutation][(row>>(5*b))&31];
 }
};
void init(){
  Perm p={0,1,2,3,4};int k=0;
  do { perms[k++]=p; } while(std::next_permutation(p.begin(),p.end()));
  for(int c=0;c<1024;c++){
     int r=0,basis[4]={},offset=0;
     for(int j=1;j<=4;j++){
       int col=(c>>offset)&((1<<j)-1); offset+=j;
       while(col){
          int leading=__builtin_ctz(unsigned(col));
          if(!basis[leading]) {basis[leading]=col;r++;break;}
          col^=basis[leading];
       }
     }
     rankcodes[c]=r;
  }
}
struct Prefix {
  int code=0;
  std::array<Mask,4> current{};
};
template<int count>
Prefix through_block(const Graph &g,const Prefix &old,int b,int perm){
    Prefix next=old;
    int first=b*5+perms[perm][0], last=b*5+perms[perm][4];
    constexpr int offset=count*(count-1)/2;
    for(int i=0;i<count;i++){
      next.code|=((old.current[i]>>first)&1)<<(offset+i);
      next.current[i]=g.advance(old.current[i],b,perm);
    }
    next.current[count]=g.adj[last];
    return next;
}
inline int rank_at(const Prefix &x,int first){
 int code=x.code;
 for(int i=0;i<4;i++) code|=((x.current[i]>>first)&1)<<(6+i);
 return rankcodes[code];
}
Table for_rows(const Graph &p,const Graph &l,const Perm &b){
   Table hist{};
   for(int col=0;col<5;col++){
     Prefix p0,l0;
     p0.current[0]=p.adj[5*b[0]+col]; l0.current[0]=l.adj[5*b[0]+col];
     for(int i=0;i<120;i++){
       auto p1=through_block<1>(p,p0,b[1],i),l1=through_block<1>(l,l0,b[1],i);
       for(int j=0;j<120;j++){
         auto p2=through_block<2>(p,p1,b[2],j),l2=through_block<2>(l,l1,b[2],j);
         for(int k=0;k<120;k++){
           auto p3=through_block<3>(p,p2,b[3],k),l3=through_block<3>(l,l2,b[3],k);
           for(int x=5*b[4];x<5*b[4]+5;x++)
             hist[rank_at(p3,x)][rank_at(l3,x)]++;
         }
       }
     }
   }
   return hist;
}
Perm rep(Perm p){
   auto best=p;
   for(int invert=0;invert<2;invert++){
     if(invert) for(auto &x:p)x=(7-x)%5;   // g^2 on rows
     best=std::min(best,p);
     auto back=p;std::reverse(back.begin(),back.end());best=std::min(best,back);
   }
   return best;
}
int main(){
 init(); Graph p(false),l(true);
 std::map<Perm,int> reps; for(auto b:perms) reps[rep(b)]++;
 Table total{};
 for(auto kv:reps){
    auto hist=for_rows(p,l,kv.first);
    for(int i=0;i<5;i++)for(int j=0;j<5;j++)
      total[i][j]+=hist[i][j]*kv.second*24*24;
 }
 uint64_t total_orders=0;
 std::cout<<"C4-orbits on row- or column-block orders. Rows P, columns L, ranks 40,42,44,46,48.\n";
 for(auto row:total){
    for (std::size_t col = 0; col < row.size(); ++col) {
       auto count = row[col];
       assert(count % 2 == 0);
       if (col) std::cout << ' ';
       std::cout << count / 2;
       total_orders += count;
   }
    std::cout<<"\n";
 }
 assert(total_orders==2985984000000ull);
}

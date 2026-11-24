#include <iostream>
#include <array>
#include <map>
#include <vector>
#include <algorithm>
#include <functional>
#include <utility>
using namespace std;
using Perm=array<int,25>;
using Matrix=array<array<bool,25>,25>;
using Entry=pair<int,int>;
using Table=map<Entry,long long>;
const array<string,5> square={"01234","14320","23401","30142","42013"};
const Perm tau={7,10,3,24,16,14,13,11,21,1,22,12,6,8,23,2,4,9,5,17,18,20,0,15,19};
Perm compose(const Perm&a,const Perm&b){Perm c{};for(int i=0;i<25;++i)c[i]=a[b[i]];return c;}
vector<Perm> group(bool conjugate){
 Perm id{},s{},t{},g{};
 for(int i=0;i<25;++i){id[i]=i;int r=i/5,c=i%5;
     s[i]=5*((10-r-c)%5)+c;t[i]=5*((5-r)%5)+(r+c)%5;
     g[i]=5*((3*c)%5)+(3*r+4)%5;
 }
 vector<Perm> gens=conjugate?vector<Perm>({s,t}):vector<Perm>({g});
 vector<Perm> out={id};
 for(size_t k=0;k<out.size();++k)for(auto& a:gens){auto h=compose(out[k],a);if(find(out.begin(),out.end(),h)==out.end())out.push_back(h);}
 return out;
}
bool latinedge(int u,int v,bool cyclic){if(u==v)return false;auto sym=[&](int x){return cyclic?(x/5+x%5)%5:square[x/5][x%5]-'0';};return u/5==v/5||u%5==v%5||sym(u)==sym(v);}
int boundary(unsigned chords,int n){int M[8][8]={},t=0;
 for(int j=1;j<n;++j)for(int i=0;i<j;++i){bool x=(j==i+1)||(i==0&&j==n-1);if(!x) x=(chords>>t++)&1U;M[i][j]=M[j][i]=x;}
 for(int i=0;i<n;++i)M[i][n]=M[n][i]=M[i][0];
 int rows[8]={};
 for(int s=0;s<=n;++s)for(int i=0;i<n;++i)for(int j=0;j<n;++j)
     if(M[i+(i>=s)][j+(j>=s)])rows[i]^=1<<j;
 int piv[8]={},r=0;
 for(int i=0;i<n;++i){int x=rows[i];while(x){int b=__builtin_ctz(x);if(piv[b])x^=piv[b];else{piv[b]=x;++r;break;}}}
 return r;
}
Table enumerate(const Matrix&a,const Matrix&b,int n,const Perm&h){
 vector<vector<int>>adj(25);
 for(int u=0;u<25;++u)if(h[u]==u)for(int v=0;v<25;++v)if(h[v]==v&&a[u][v]&&b[u][v])adj[u].push_back(v);
 vector<pair<int,int>> chord;
 for(int j=1;j<n;++j)for(int i=0;i<j;++i)if(j!=i+1&&(i!=0||j!=n-1))chord.emplace_back(i,j);
 vector<int> rk(1u<<chord.size());for(unsigned c=0;c<rk.size();++c)rk[c]=boundary(c,n);
 Table res;int w[8]={};
 function<void(int)>visit=[&](int k){
     if(k==n){
        if(!a[w[k-1]][w[0]]||!b[w[k-1]][w[0]])return;
        unsigned ca=0,cb=0;for(size_t t=0;t<chord.size();++t){auto [i,j]=chord[t];ca|=a[w[i]][w[j]]<<t;cb|=b[w[i]][w[j]]<<t;}
        ++res[{rk[ca],rk[cb]}];return;}
     for(int v:adj[w[k-1]]){w[k]=v;visit(k+1);}
 };
 for(int u=0;u<25;++u)if(h[u]==u){w[0]=u;visit(1);}
 return res;
}
void print(const Table&T){long long tot=0;for(auto [x,c]:T){cout<<"("<<x.first<<","<<x.second<<")="<<c<<" ";tot+=c;}cout<<" total="<<tot<<endl;}
int main(){
 for(bool conjugate:{false,true}){
  auto grp=group(conjugate);Matrix a{},b{};
  for(int u=0;u<25;++u)for(int v=0;v<25;++v){a[u][v]=latinedge(u,v,true);b[u][v]=latinedge(conjugate?tau[u]:u,conjugate?tau[v]:v,false);}
  for(auto &g:grp)for(int u=0;u<25;++u)for(int v=0;v<25;++v)if(a[u][v]!=a[g[u]][g[v]]||b[u][v]!=b[g[u]][g[v]]) return 1;
  for(auto n:{4,6}){
   Table B;cout<<"H"<<grp.size()<<" n"<<n<<" label ";
   for(size_t k=0;k<grp.size();++k){auto T=enumerate(a,b,n,grp[k]);if(!k)print(T);for(auto [x,c]:T)B[x]+=c;}
   for(auto &[x,c]:B){if(c%grp.size())return 2;c/=grp.size();}
   cout<<"orbits ";print(B);
  }
 }
}

// Independently check the rank-zero distribution by induced subgraph census.
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <string>
using namespace std;
using Mask=unsigned;
struct Census {
 array<Mask,25> adj{};
 array<array<int,4>,4> complete{};
 int hexagons=0;
 explicit Census(string s){
  int bit=0;
  for(int j=1;j<25;j++)for(int i=0;i<j;i++,bit++)
   if(((s[1+bit/6]-63)>>(5-bit%6))&1){adj[i]|=1u<<j;adj[j]|=1u<<i;}
 }
 void examine(Mask S,int n) {
  Mask first=S & -S;
  Mask B=adj[__builtin_ctz(first)]&S, A=S^B;
  bool kb=B!=0; bool cycle=n==6;
  for(Mask p=S;p;p&=p-1){
   Mask bit=p&-p,N=adj[__builtin_ctz(p)]&S;
   kb &= N == ((bit&A)?B:A);
   cycle &= __builtin_popcount(N)==2;
  }
  if(kb){
   int a=__builtin_popcount(A),b=__builtin_popcount(B);
   if(a>b)swap(a,b);
   if(b<=3)++complete[a][b];
  }
  // A 2-regular six-vertex graph is C6 or the union of two triangles.
  if(cycle){
   Mask neighbor=adj[__builtin_ctz(first)]&S;
   Mask next=adj[__builtin_ctz(neighbor)]&S;
   if(!(next&neighbor)) ++hexagons;
  }
 }
 void visit(Mask prefix, int start,int n) {
  if(n>=2)examine(prefix,n);
  if(n<6)for(int v=start;v<25;v++)visit(prefix|(1u<<v),v+1,n+1);
 }
 void print(int row) {
  visit(0,0,0);int q[4]={0,1,6,6},total=12*hexagons;
  cout<<row<<","<<hexagons;
  for(int a=1;a<=3;a++)for(int b=a;b<=3;b++){
    cout<<","<<complete[a][b];total+=2*q[a]*q[b]*complete[a][b];
  }
  cout<<","<<total<<endl;
 }
};
int main(int argc,char**argv){
 if(argc!=2)return 1;ifstream in(argv[1]);string s;int i=0;
 cout<<"row,C6,K11,K12,K13,K22,K23,K33,rank_zero\n";
 while(getline(in,s))Census(s).print(++i);
}

// Enumerates rooted, oriented closed walks, allowing repeated vertices.
#include <array>
#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
struct Enumerator {
 const int k;
 array<unsigned,25> adj{};
 array<array<int,9>,9> chord{};
 array<int,9> word{};
 vector<unsigned char> rank;
 vector<unsigned long long> counts;
 Enumerator(int length,const string& code): k(length),counts(k+1) {
  int bit=0;
  for(int j=1;j<25;j++) for(int i=0;i<j;i++,bit++)
    if(((code[1+bit/6]-63)>>(5-bit%6))&1){adj[i]|=1u<<j;adj[j]|=1u<<i;}
  int num=0;
  for(int j=1;j<k;j++)for(int i=0;i<j;i++)
    if(j!=i+1 && !(i==0 && j==k-1)) chord[i][j]=1<<num++;
  rank.resize(1<<num);
  for(unsigned mask=0;mask<rank.size();mask++)rank[mask]=get_rank(mask);
 }
 int get_rank(unsigned mask)const {
  int rows[9]={};
  for(int del=0;del<=k;del++) {
   for(int j=1;j<k;j++)for(int i=0;i<j;i++){
    int a=(i+(i>=del))%k,b=(j+(j>=del))%k;
    if(a>b)swap(a,b);
    if(a==b)continue;
    if(b==a+1 || (a==0&&b==k-1) || (mask&chord[a][b])){
      rows[i]^=1<<j;rows[j]^=1<<i;
    }
   }
  }
  int piv=0;
  for(int col=0;col<k;col++) {
   int j=piv;
   for(;j<k;j++) if((rows[j]>>col)&1) break;
   if(j==k)continue;
   swap(rows[piv],rows[j]);
   for(int i=piv+1;i<k;i++)if((rows[i]>>col)&1)rows[i]^=rows[piv];
   piv++;
  }
  return piv;
 }
 void words(int depth,unsigned mask) {
   unsigned options=adj[word[depth-1]];
   if(depth==k-1)options&=adj[word[0]];
   for(;options;options&=options-1){
    int v=__builtin_ctz(options);
    unsigned next=mask;
    for(int i=(depth==k-1);i<depth-1;i++)
      if((adj[v]>>word[i])&1) next|=chord[i][depth];
    if(depth==k-1)++counts[rank[next]];
    else {word[depth]=v;words(depth+1,next);}
   }
 }
 void run(){for(int root=0;root<25;root++){word[0]=root;words(1,0);}}
};
int main(int argc,char**argv){
 if(argc<3) return 1;
 ifstream in(argv[1]); if(!in) return 2;
 int k=stoi(argv[2]); if(k<3||k>7) return 3;
 int row=0; string s; while(getline(in,s)) {
   Enumerator e(k,s); e.run();
   cout<<++row<<","<<k;for(int i=0;i<=k;i+=2)cout<<","<<e.counts[i];cout<<endl;
 }
}

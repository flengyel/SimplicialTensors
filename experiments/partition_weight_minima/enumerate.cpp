#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

constexpr int MAX_N = 12;
constexpr int MAX_CAP = 10000;
static_assert(std::numeric_limits<int>::max() >= 100000001,
              "int must support scores through MAX_CAP squared");

int read_integer(const char *arg, int low, int high, const char *name) {
    const std::string text(arg);
    int value = 0;
    const auto parsed = std::from_chars(text.data(), text.data()+text.size(), value);
    if(parsed.ec != std::errc{} || parsed.ptr != text.data()+text.size()
       || value < low || value > high) {
        throw std::invalid_argument(std::string(name) + " must be an integer in ["
                                    + std::to_string(low) + ", "
                                    + std::to_string(high) + "]");
    }
    return value;
}

// Independent exact enumeration: direct evaluation of the original N_w.
// Every set partition is represented by its disjoint nonempty block masks.
// Sum squared block sums directly, without the pair-score extension recurrence.
struct Partition { std::vector<unsigned> blocks; unsigned parent, joined; };
std::vector<std::vector<Partition>> partitions;
std::vector<std::vector<int>> scores;
std::vector<unsigned> stamps;
std::vector<int> weights, subset;
std::vector<unsigned long long> candidates, valid;
std::vector<std::vector<int>> witnesses;
unsigned stamp = 0;
int dimension, cap, best;
unsigned long long complete = 0;
std::chrono::steady_clock::time_point start;

void make_partitions(int n) {
    partitions.resize(n+1);
    partitions[0].push_back({{},0,0});
    for (int k=1; k<=n; ++k) {
        const auto& old = partitions[k-1];
        auto& out = partitions[k];
        for (unsigned p=0; p<old.size(); ++p) {
            Partition q{old[p].blocks,p,0};
            q.blocks.push_back(1u<<(k-1));
            out.push_back(q);
            for(unsigned b=0; b<old[p].blocks.size(); ++b) {
                Partition r{old[p].blocks,p,old[p].blocks[b]};
                r.blocks[b] |= (1u<<(k-1));
                out.push_back(r);
            }
        }
    }
}

bool distinct_scores(int k, int x) {
    (void)x;
    ++candidates[k];
    ++stamp;
    if (stamp==0) { std::fill(stamps.begin(),stamps.end(),0); ++stamp; }
    const auto& ps=partitions[k];
    for(unsigned p=0; p<ps.size(); ++p) {
        int value=0;
        for(unsigned block:ps[p].blocks) value+=subset[block]*subset[block];
        if(stamps[value]==stamp) return false;
        stamps[value]=stamp;
    }
    ++valid[k];
    return true;
}

void dfs(int k, int sum, int lower) {
    int left=dimension-k;
    if (left==0) {
        ++complete;
        if(sum<best) { best=sum; witnesses.clear(); }
        if(sum==best) {
            witnesses.push_back(weights);
            std::cerr<<"witness total="<<sum<<" weights=";
            for(int a: weights) std::cerr<<a<<",";
            std::cerr<<" elapsed="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"\n";
        }
        return;
    }
    int upper=(best-sum-left*(left-1)/2)/left;
    for(int x=lower;x<=upper;++x) {
        weights[k]=x;
        unsigned bit=1u<<k;
        for(unsigned m=0;m<bit;++m) subset[m|bit]=subset[m]+x;
        if(!distinct_scores(k+1,x)) continue;
        dfs(k+1,sum+x,x+1);
        // The best bound may have tightened inside this recursion.
        upper=(best-sum-left*(left-1)/2)/left;
    }
}

int main(int argc,char**argv) {
    if(argc!=3) { std::cerr<<"usage: enumerate n total_bound\n"; return 2; }
    try {
    dimension=read_integer(argv[1], 3, MAX_N, "n");
    cap=read_integer(argv[2], 1, MAX_CAP, "total bound"); best=cap;
    start=std::chrono::steady_clock::now();
    make_partitions(dimension);
    scores.resize(dimension+1);
    for(int k=0;k<=dimension;++k) scores[k].resize(partitions[k].size());
    weights.resize(dimension); subset.resize(1u<<dimension);
    stamps.resize(cap*cap+1);
    candidates.resize(dimension+1); valid.resize(dimension+1);
    dfs(0,0,1);
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::cout<<"{\n  \"n\": "<<dimension<<", \"input_bound\": "<<cap
             <<", \"minimum\": "<<(witnesses.empty()?"null":std::to_string(best))
             <<", \"exhaustive\": true, \"seconds\": "<<seconds<<",\n  \"witnesses\": [";
    for(unsigned j=0;j<witnesses.size();++j) {
        if(j) std::cout<<",";
        std::cout<<"[";
        for(int k=0;k<dimension;++k){if(k)std::cout<<",";std::cout<<witnesses[j][k];}
        std::cout<<"]";
    }
    std::cout<<"],\n  \"tested_by_length\": [";
    for(int k=1;k<=dimension;++k) {if(k>1)std::cout<<",";std::cout<<candidates[k];}
    std::cout<<"],\n  \"valid_by_length\": [";
    for(int k=1;k<=dimension;++k) {if(k>1)std::cout<<",";std::cout<<valid[k];}
    std::cout<<"]\n}\n";
    } catch(const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}

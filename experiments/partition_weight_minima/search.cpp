#include <algorithm>
#include <charconv>
#include <cmath>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// Exact search for positive weights distinguishing every set partition.
// N_w(pi) = sum_i w_i^2 + 2*r(pi), where
// r(pi) = sum_{i<j in the same block of pi} w_i*w_j.
// Appending x gives r or r+x*b for each old block sum b.
// No floating-point operation enters feasibility or the search bounds.

using Clock = std::chrono::steady_clock;
using U = std::uint64_t;
constexpr int MAX_N = 10;
constexpr int MAX_CAP = 10000;
static_assert(std::numeric_limits<unsigned>::max() >= 120000,
              "unsigned must support the bounded search arithmetic");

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

double read_seconds(const char *arg) {
    const std::string text(arg);
    std::size_t used = 0;
    double value = 0;
    try { value = std::stod(text, &used); }
    catch(const std::exception &) {
        throw std::invalid_argument("time limit must be finite and nonnegative");
    }
    if(used != text.size() || !std::isfinite(value) || value < 0) {
        throw std::invalid_argument("time limit must be finite and nonnegative");
    }
    return value;
}

struct Partition {
    U r = 0;
    std::array<unsigned, MAX_N> block{};
    unsigned count = 0;
};

struct LevelCounts {
    U candidates = 0;
    U subset_collision = 0;
    U reading_collision = 0;
    U identifying = 0;
};

struct Search {
    int n;
    unsigned original_cap, best;
    double seconds;
    bool stopped = false;
    std::array<std::vector<Partition>, MAX_N+1> states;
    std::array<std::vector<U>, MAX_N+1> subsets;
    std::array<LevelCounts, MAX_N+1> counts;
    std::vector<unsigned> weights;
    std::vector<std::vector<unsigned>> witnesses;
    std::vector<unsigned> seen;
    unsigned epoch = 0;
    U attempts = 0;
    Clock::time_point start = Clock::now(), last_log = start;

    Search(int n_, unsigned cap_, double seconds_)
        : n(n_), original_cap(cap_), best(cap_), seconds(seconds_) {
        if(n<1 || n>MAX_N) throw std::runtime_error("n outside supported range");
        if(cap_<1 || cap_>MAX_CAP) throw std::runtime_error("cap outside supported range");
        if(!std::isfinite(seconds_) || seconds_<0)
            throw std::runtime_error("time limit must be finite and nonnegative");
        seen.assign(static_cast<std::size_t>(cap_)*cap_/2+1,0);
        states[0].push_back(Partition{});
        subsets[0].push_back(1);
    }

    double elapsed() const {
        return std::chrono::duration<double>(Clock::now()-start).count();
    }

    bool time_check() {
        if ((++attempts & ((1U<<18)-1)) != 0) return false;
        auto now=Clock::now();
        if (std::chrono::duration<double>(now-last_log).count() >= 20) {
            std::cerr << "progress seconds=" << elapsed()
                      << " attempts=" << attempts << " best=" << best
                      << " witnesses=" << witnesses.size() << " prefix=";
            for(auto x:weights) std::cerr << x << ',';
            std::cerr << '\n'; last_log=now;
        }
        if(seconds>0 && elapsed()>=seconds) {stopped=true;return true;}
        return false;
    }

    // A proper prefix must have distinct subset sums: if disjoint nonempty
    // A,B have equal sums, appending a label c and putting c with A or B
    // gives two partitions with identical readings.
    bool extend_subsets(int k, unsigned x) const {
        const auto &old=subsets[k];
        std::size_t off=x/64;unsigned shift=x%64;
        for(std::size_t i=0;i+off<old.size();++i) {
            U moved=old[i+off]>>shift;
            if(shift && i+off+1<old.size()) moved|=old[i+off+1]<<(64-shift);
            if(moved & old[i]) return false;
        }
        return true;
    }

    void build_subsets(int k,unsigned x,unsigned sum) {
        const auto &old=subsets[k];auto &out=subsets[k+1];
        out.assign((sum+x)/64+1,0);
        std::size_t off=x/64;unsigned shift=x%64;
        for(std::size_t i=0;i<old.size();++i) {
            out[i]|=old[i];
            if(i+off<out.size()) out[i+off]|=old[i]<<shift;
            if(shift && i+off+1<out.size()) out[i+off+1]|=old[i]>>(64-shift);
        }
    }

    bool extend_partitions(int k, unsigned x, bool build) {
        if(++epoch==0) {std::fill(seen.begin(),seen.end(),0);++epoch;}
        const auto &old=states[k];
        for(const auto &p:old) {
            if(seen[p.r]==epoch) return false;
            seen[p.r]=epoch;
            for(unsigned j=0;j<p.count;++j) {
                U r=p.r+static_cast<U>(x)*p.block[j];
                if(seen[r]==epoch) return false;
                seen[r]=epoch;
            }
        }
        if(build) {
            auto &out=states[k+1];out.clear();
            for(const auto &p:old) {
                out.push_back(p);
                out.back().block[out.back().count++]=x;
                for(unsigned j=0;j<p.count;++j) {
                    out.push_back(p);out.back().r+=static_cast<U>(x)*p.block[j];
                    out.back().block[j]+=x;
                }
            }
        }
        return true;
    }

    void dfs(int k, unsigned sum) {
        if(stopped) return;
        unsigned lo=weights.empty()?1:weights.back()+(n>=3?1:0);
        unsigned remaining=n-k;
        // Future weights after x are at least x+1,... for n>=3.
        unsigned triangular=(n>=3)?remaining*(remaining-1)/2:0;
        if(sum+triangular>best) return;
        unsigned hi=(best-sum-triangular)/remaining;
        for(unsigned x=lo;x<=hi;++x) {
            // The incumbent can decrease inside earlier recursive calls.
            if(sum+remaining*x+triangular>best) break;
            if(time_check()) return;
            auto &c=counts[k+1];++c.candidates;
            bool final=k+1==n;
            if(!final && !extend_subsets(k,x)) {++c.subset_collision;continue;}
            if(!extend_partitions(k,x,!final)) {++c.reading_collision;continue;}
            if(!final) build_subsets(k,x,sum);
            ++c.identifying;weights.push_back(x);
            if(final) {
                unsigned total=sum+x;
                if(witnesses.empty() || total<best) {
                    best=total;witnesses.clear();
                    std::cerr << "incumbent seconds=" << elapsed()
                              << " total=" << best << " weights=";
                    for(auto a:weights) std::cerr << a << ',';
                    std::cerr << '\n';
                }
                witnesses.push_back(weights);
            } else dfs(k+1,sum+x);
            weights.pop_back();
            if(stopped) return;
        }
    }

    void output(std::ostream &out) const {
        out << "{\n  \"algorithm\": \"exact increasing-weight DFS, pair-sum recurrence, hereditary and proper-prefix subset-sum pruning\",\n"
            << "  \"s\": " << n << ",\n  \"initial_cap\": " << original_cap
            << ",\n  \"search_complete\": " << (stopped?"false":"true")
            << ",\n  \"elapsed_seconds\": " << elapsed()
            << ",\n  \"attempts\": " << attempts << ",\n  \"minimum_total\": ";
        if(!stopped && !witnesses.empty()) out << best;else out << "null";
        out << ",\n  \"upper_bound\": ";
        if(!witnesses.empty()) out << best;else out << "null";
        out << ",\n  \"proven_lower_bound\": ";
        if(!stopped) out << (witnesses.empty()?original_cap+1:best);else out << "null";
        out << ",\n  \"witnesses\": [";
        for(std::size_t i=0;i<witnesses.size();++i) {
            if(i) out << ',';
            out << "\n    [";
            for(std::size_t j=0;j<witnesses[i].size();++j) {
                if(j) out << ',';
                out << witnesses[i][j];
            }
            out << ']';
        }
        out << "\n  ],\n  \"counts_by_depth\": [";
        for(int k=1;k<=n;++k) {
            if(k>1) out << ',';
            const auto &c=counts[k];
            out << "\n    {\"depth\":" << k << ",\"candidates\":" << c.candidates
                << ",\"subset_collision\":" << c.subset_collision
                << ",\"reading_collision\":" << c.reading_collision
                << ",\"identifying\":" << c.identifying << '}';
        }
        out << "\n  ]\n}\n";
    }
};

int main(int argc,char **argv) {
    if(argc<3 || argc>4) {
        std::cerr << "Usage: search s total_cap [time_limit_seconds]\n";return 2;
    }
    try {
        const int n = read_integer(argv[1], 1, MAX_N, "n");
        const int cap = read_integer(argv[2], 1, MAX_CAP, "total cap");
        const double seconds = argc==4 ? read_seconds(argv[3]) : 0;
        Search search(n, static_cast<unsigned>(cap), seconds);
        search.dfs(0,0);search.output(std::cout);
    } catch(const std::exception &e) {std::cerr << e.what() << '\n';return 2;}
}

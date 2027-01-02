// Event loop of cc_n46/rowsim.py: every layer is a worker, one job = one output row. Same rules and same arithmetic as the Python reference.
#include <algorithm>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>
namespace {
struct Ev { double t; int k; bool operator>(const Ev& o) const { return t != o.t ? t > o.t : k > o.k; } };
}
// nj workers in name order; ne links (writer w, reader r, ring of `rows` rows, reader sees h rows per picture); off[e] = place of its rows in need / freeto.
// why: -1 running or free, -2 finished, 2e = waits for input e, 2e+1 = waits for room in ring e. Returns the number of finished pictures.
extern "C" int rowsim(int nj, int ne, int nf, int last, const double* d, const double* d0, const int* n, const int* lanes, const int* ho, const uint8_t* adds,
                      const int* w, const int* r, const int* rows, const int* h, const int* off, const int* need, const int* freeto,
                      double* fin, double* busy, double* wait, int* done, int* why, double* end) {
    std::vector<std::vector<int>> in(nj), out(nj), near(nj);
    for (int e = 0; e < ne; e++) { in[r[e]].push_back(e); out[w[e]].push_back(e); }
    for (int k = 0; k < nj; k++) {
        auto& z = near[k]; z.push_back(k);
        for (int e : in[k]) z.push_back(w[e]);
        for (int e : out[k]) z.push_back(r[e]);
        std::sort(z.begin(), z.end()); z.erase(std::unique(z.begin(), z.end()), z.end());
    }
    std::vector<int64_t> freed(ne, 0); std::vector<char> run(nj, 0); std::vector<double> since(nj, 0.);
    std::fill(done, done + nj, 0); std::fill(busy, busy + nj, 0.); std::fill(wait, wait + 2 * ne, 0.); std::fill(why, why + nj, -1);
    double t = 0; int nfin = 0; std::priority_queue<Ev, std::vector<Ev>, std::greater<Ev>> H;
    auto made = [&](int k, int64_t q) -> int64_t { return adds[k] ? q / n[k] * ho[k] : int64_t(lanes[k]) * q; };
    auto ask = [&](int k) -> int {
        int q = done[k]; if (q >= nf * n[k]) return -2;
        int f = q / n[k], y = q % n[k];
        for (int e : in[k]) if (made(w[e], done[w[e]]) < int64_t(f) * ho[w[e]] + need[off[e] + y]) return 2 * e;
        for (int e : out[k]) if (made(k, q + 1) - freed[e] > std::max(rows[e], lanes[k])) return 2 * e + 1;
        return -1;
    };
    auto go = [&](int k) {
        if (run[k]) return;
        int a = ask(k);
        if (why[k] >= 0 && a != why[k]) wait[why[k]] += t - since[k];
        if (a == -1) { run[k] = 1; H.push({t + (done[k] % n[k] ? d[k] : d0[k]), k}); }
        else if (a != why[k]) since[k] = t;
        why[k] = a;
    };
    for (int k = 0; k < nj; k++) go(k);
    while (!H.empty()) {
        Ev v = H.top(); H.pop(); t = v.t; int k = v.k; run[k] = 0;
        int f = done[k] / n[k], y = done[k] % n[k]; done[k]++; busy[k] += y ? d[k] : d0[k];
        for (int e : in[k]) freed[e] = int64_t(f) * h[e] + freeto[off[e] + y];
        if (k == last && done[k] % n[k] == 0) fin[nfin++] = t;
        for (int z : near[k]) go(z);
    }
    *end = t; return nfin;
}

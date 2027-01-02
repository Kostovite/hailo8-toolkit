// parter_fast: layers -> clusters, the question of parter.py answered by simulated annealing (RULES 309).
// Same rules as the model in parter.py. A fixed number of moves per thread, no clock: the same question always gets the same answer.
// stdin (numbers, written by parter.py):
//   C n  capL capSC capM capIN capOUT hostin bigw pair  threads moves seed
//   n x: sc extra
//   T tensors: writer(-1 = picture) blocks host_reads big heavy thru  nread reader.. [thru: w ring..]
//   G groups: reader n piece..      R near: m nd d.. np p..      B bad: need nb b.. nf f..
// stdout: cluster of every layer, or "none"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>
using std::vector;
struct Tensor { int w, blk, out, big, heavy, thru, tw; vector<int> rd, ring; };
struct Group { int k; vector<int> p; };
struct Near { int m; vector<int> d, p; };
struct Bad { int need; vector<int> b, f; };
struct Problem {
  int C, n, cap[5], hostin, bigw, pair; vector<int> sc, ex; vector<Tensor> T; vector<Group> G; vector<Near> N; vector<Bad> B;
  vector<vector<int>> tOf, rOf;   // tensors / side rules that change with a layer
};
static int rd() { int v; if (scanf("%d", &v) != 1) { fprintf(stderr, "parter_fast: input ends early\n"); exit(2); } return v; }
static vector<int> rl() { int n = rd(); vector<int> v(n); for (int& x : v) x = rd(); return v; }
struct State {
  const Problem& P; vector<int> c; int u[8][5] = {}; long ob = 0, side = 0;
  State(const Problem& p) : P(p), c(p.n) {}
  void tensor(const Tensor& t, int s) {   // s = +1 add, -1 take away
    int home = t.w < 0 ? -1 : c[t.w];
    if (t.thru) {
      u[home][4] += s; u[home][2] += s * t.tw;
      for (size_t i = 0; i < t.rd.size(); i++) { int q = c[t.rd[i]]; u[q][3] += s; u[q][2] += s * t.ring[i]; if (q != home) ob += 6 * s; }
      return;
    }
    int cnt[8] = {}; for (int r : t.rd) cnt[c[r]]++;
    int two = P.pair && t.big ? 2 : 1; bool far = false;
    for (int q = 0; q < P.C; q++) if (cnt[q]) {
      u[q][2] += s * t.blk * cnt[q]; int k = (cnt[q] + 1) / 2;
      if (home < 0) { u[q][3] += s * P.hostin * k; ob += 2 * k * s; }
      else if (q != home) { far = true; u[q][3] += s * two * k; ob += s * ((t.big ? P.bigw : 6) + k); }
    }
    if (home < 0) return;
    if (far && t.heavy) side += 4 * s;
    if (far || t.out) { u[home][4] += s * two; u[home][2] += s * t.blk; if (two == 2) ob += s * P.bigw; }
  }
  int rule(int i) const {
    int g = (int)P.G.size(), m = (int)P.N.size();
    if (i < g) { const Group& q = P.G[i]; int f = 0; for (int p : q.p) f += c[p] != c[q.k]; return std::max(0, f - (q.p.size() > 4 ? 0 : 2)); }
    if (i < g + m) { const Near& q = P.N[i - g]; int d[8] = {}, r = 0; for (int k : q.d) d[c[k]]++; for (int p : q.p) r += std::max(0, d[c[p]] - q.m); return r; }
    const Bad& q = P.B[i - g - m]; int d[8] = {}, r = 0; for (int k : q.b) d[c[k]]++; for (int k : q.f) d[c[k]]--; for (int a = 0; a < P.C; a++) r += std::max(0, d[a] - q.need); return r;
  }
  long over() const { static const int W[5] = {4, 1, 1, 3, 3}; long r = 0; for (int q = 0; q < P.C; q++) for (int i = 0; i < 5; i++) r += W[i] * std::max(0, u[q][i] - P.cap[i]); return r; }
  void build() { for (auto& a : u) for (int& b : a) b = 0; ob = side = 0; for (int k = 0; k < P.n; k++) own(k, 1); for (auto& t : P.T) tensor(t, 1); int m = P.G.size() + P.N.size() + P.B.size(); for (int i = 0; i < m; i++) side += 2 * rule(i); }
  void own(int k, int s) { u[c[k]][0] += s; u[c[k]][1] += s * P.sc[k]; u[c[k]][2] += s * P.ex[k]; }
  void move(const int* ks, const int* to, int n, vector<int>& mark, int& stamp) {
    static thread_local vector<int> ts, rs; ts.clear(); rs.clear(); stamp++; int nt = P.T.size();
    for (int i = 0; i < n; i++) { for (int t : P.tOf[ks[i]]) if (mark[t] != stamp) { mark[t] = stamp; ts.push_back(t); } for (int r : P.rOf[ks[i]]) if (mark[nt + r] != stamp) { mark[nt + r] = stamp; rs.push_back(r); } }
    for (int t : ts) tensor(P.T[t], -1);
    for (int r : rs) side -= 2 * rule(r);
    for (int i = 0; i < n; i++) { own(ks[i], -1); c[ks[i]] = to[i]; own(ks[i], 1); }
    for (int t : ts) tensor(P.T[t], 1);
    for (int r : rs) side += 2 * rule(r);
  }
};
struct Rng { uint64_t s; uint32_t operator()() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s >> 32); } int below(int n) { return int((uint64_t((*this)()) * n) >> 32); } double unit() { return (*this)() * 0x1p-32; } };
static void run(const Problem& P, uint64_t seed, long moves, vector<int>& best, long& score, vector<int>& near_, long& least) {
  Rng g{seed * 0x9E3779B97F4A7C15ull | 1}; for (int i = 0; i < 8; i++) g();
  State s(P); for (int k = 0; k < P.n; k++) s.c[k] = std::min(P.C - 1, k * P.C / std::max(1, P.n)); if (seed % 2) for (int& c : s.c) c = g.below(P.C);
  s.build(); int m = P.G.size() + P.N.size() + P.B.size(); vector<int> mark(P.T.size() + m), ks, to, back; int stamp = 0; score = -1;
  double lam = 12; long viol = s.over() + s.side; double cost = lam * viol + s.ob; least = viol; near_ = s.c;
  const int rounds = 4; long per = std::max<long>(1, moves / rounds);
  for (long it = 0; it < moves; it++) {
    double f = double(it % per) / per, T = 40 * std::pow(.4 / 40, f);   // four times from hot to cold
    ks.clear(); to.clear(); int a = g.below(P.n), q = g.below(P.C); uint32_t z = g() % 100;
    if (z < 55) { ks = {a}; to = {q}; }
    else if (z < 85) { int b = g.below(P.n); if (a == b) continue; ks = {a, b}; to = {s.c[b], s.c[a]}; }
    else if (!P.G.empty() && z < 93) { const Group& G = P.G[g.below(P.G.size())]; ks = G.p; if (std::find(ks.begin(), ks.end(), G.k) == ks.end()) ks.push_back(G.k); to.assign(ks.size(), q); }
    else { const Tensor& t = P.T[g.below(P.T.size())]; if (t.rd.empty()) continue; for (int r : t.rd) if (std::find(ks.begin(), ks.end(), r) == ks.end() && ks.size() < 8) ks.push_back(r); if (t.w >= 0 && std::find(ks.begin(), ks.end(), t.w) == ks.end()) ks.push_back(t.w); to.assign(ks.size(), q); }
    bool same = true; back.clear(); for (size_t i = 0; i < ks.size(); i++) { back.push_back(s.c[ks[i]]); same &= back[i] == to[i]; }
    if (same) continue;
    s.move(ks.data(), to.data(), (int)ks.size(), mark, stamp); long v = s.over() + s.side; double c2 = lam * v + s.ob;
    if (c2 <= cost || g.unit() < std::exp((cost - c2) / T)) { cost = c2; viol = v; if (v < least) { least = v; near_ = s.c; } if (!v && (score < 0 || s.ob < score)) { score = s.ob; best = s.c; } }
    else s.move(ks.data(), back.data(), (int)ks.size(), mark, stamp);
  }
}
int main() {
  Problem P; P.C = rd(); P.n = rd(); for (int& c : P.cap) c = rd(); P.hostin = rd(); P.bigw = rd(); P.pair = rd(); int nt = rd(); long moves = rd(); int seed = rd();
  if (P.C < 1 || P.C > 8 || P.n < 1 || nt < 1 || nt > 64) return 2;
  P.sc.resize(P.n); P.ex.resize(P.n); for (int i = 0; i < P.n; i++) { P.sc[i] = rd(); P.ex[i] = rd(); }
  P.T.resize(rd()); for (auto& t : P.T) { t.w = rd(); t.blk = rd(); t.out = rd(); t.big = rd(); t.heavy = rd(); t.thru = rd(); t.rd = rl(); t.tw = 0; if (t.thru) { t.tw = rd(); for (size_t i = 0; i < t.rd.size(); i++) t.ring.push_back(rd()); } }
  P.G.resize(rd()); for (auto& g : P.G) { g.k = rd(); g.p = rl(); }
  P.N.resize(rd()); for (auto& g : P.N) { g.m = rd(); g.d = rl(); g.p = rl(); }
  P.B.resize(rd()); for (auto& g : P.B) { g.need = rd(); g.b = rl(); g.f = rl(); }
  P.tOf.resize(P.n); P.rOf.resize(P.n); auto add = [](vector<int>& v, int i) { if (v.empty() || v.back() != i) v.push_back(i); };
  for (size_t i = 0; i < P.T.size(); i++) { if (P.T[i].w >= 0) add(P.tOf[P.T[i].w], i); for (int r : P.T[i].rd) add(P.tOf[r], i); }
  int r = 0; for (auto& g : P.G) { add(P.rOf[g.k], r); for (int p : g.p) add(P.rOf[p], r); r++; }
  for (auto& g : P.N) { for (int p : g.d) add(P.rOf[p], r); for (int p : g.p) add(P.rOf[p], r); r++; }
  for (auto& g : P.B) { for (int p : g.b) add(P.rOf[p], r); for (int p : g.f) add(P.rOf[p], r); r++; }
  vector<vector<int>> best(nt); vector<vector<int>> nr(nt); vector<long> sc(nt, -1), lst(nt); vector<std::thread> th;
  for (int i = 0; i < nt; i++) th.emplace_back(run, std::cref(P), uint64_t(seed) * 64 + i + 1, moves, std::ref(best[i]), std::ref(sc[i]), std::ref(nr[i]), std::ref(lst[i]));
  for (auto& t : th) t.join();
  int b = -1; for (int i = 0; i < nt; i++) if (sc[i] >= 0 && (b < 0 || sc[i] < sc[b])) b = i;
  if (b < 0) {   // what is left, for the log
    int a = int(std::min_element(lst.begin(), lst.end()) - lst.begin()); State s(P); s.c = nr[a]; s.build(); fprintf(stderr, "left %ld: side rules %ld;", lst[a], s.side);
    for (int q = 0; q < P.C; q++) { fprintf(stderr, " |"); for (int i = 0; i < 5; i++) fprintf(stderr, " %d%s", s.u[q][i], s.u[q][i] > P.cap[i] ? "!" : ""); }
    int m = P.G.size() + P.N.size() + P.B.size(); for (int i = 0; i < m; i++) if (int v = s.rule(i)) fprintf(stderr, " | rule %d (%zu groups, %zu near, %zu bad) %d over", i, P.G.size(), P.N.size(), P.B.size(), v);
    fprintf(stderr, " | caps"); for (int c : P.cap) fprintf(stderr, " %d", c); fprintf(stderr, "\n"); puts("none"); return 0;
  }
  for (int c : best[b]) printf("%d ", c);
  printf("\n%ld\n", sc[b]); return 0;
}

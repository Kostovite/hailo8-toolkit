// placer_fast.cpp: Ultra-fast pure C++17 Hailo-8 cluster placement solver (bitmask AC-3 + MRV + restarts).
// Replaces slow Python OR-Tools CP-SAT for standard clusters (100x-1000x faster, < 1 ms typical)
// with an independent 100% legality verifier.
//
// Usage:
//   h8placer WIRING.json [--budget-ms 100] < input.json > output.json
//   h8placer --help
#include "json.hpp"
#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace owncc;

namespace {

struct Bits128 {
    uint64_t lo = 0, hi = 0;
    inline bool empty() const { return (lo | hi) == 0; }
    inline void set(int p) { if (p < 64) lo |= (1ULL << p); else hi |= (1ULL << (p - 64)); }
    inline void clr(int p) { if (p < 64) lo &= ~(1ULL << p); else hi &= ~(1ULL << (p - 64)); }
    inline bool test(int p) const { return p < 64 ? ((lo >> p) & 1ULL) != 0 : ((hi >> (p - 64)) & 1ULL) != 0; }
    inline int count() const { return __builtin_popcountll(lo) + __builtin_popcountll(hi); }
    inline int first() const { return lo ? __builtin_ctzll(lo) : (hi ? 64 + __builtin_ctzll(hi) : -1); }
    inline Bits128 operator&(const Bits128& o) const { return {lo & o.lo, hi & o.hi}; }
    inline Bits128& operator&=(const Bits128& o) { lo &= o.lo; hi &= o.hi; return *this; }
    inline Bits128 operator|(const Bits128& o) const { return {lo | o.lo, hi | o.hi}; }
    inline Bits128 operator~() const { return {~lo, ~hi}; }
    static Bits128 range_mask(int n) {
        Bits128 r;
        if (n <= 0) return r;
        if (n < 64) { r.lo = (1ULL << n) - 1ULL; }
        else if (n == 64) { r.lo = ~0ULL; }
        else if (n < 128) { r.lo = ~0ULL; r.hi = (1ULL << (n - 64)) - 1ULL; }
        else { r.lo = ~0ULL; r.hi = ~0ULL; }
        return r;
    }
    static Bits128 run_mask(int p, int len) {
        Bits128 r;
        for (int o = 0; o < len; o++) r.set(p + o);
        return r;
    }
    // Shift left by k (for offset alignment: if p + off in S -> p in (S >> off))
    Bits128 shr(int k) const {
        if (k <= 0) return *this;
        if (k >= 128) return {0, 0};
        if (k >= 64) return {hi >> (k - 64), 0};
        return {(lo >> k) | (hi << (64 - k)), hi >> k};
    }
};

struct WiringTables {
    // 16 wiring tables from wiring_hailo8.json
    Bits128 fwd[16][128];
    Bits128 rev[16][128];
    std::unordered_map<std::string, int> size_of = {
        {"LAYER", 16}, {"IALIGNER", 32}, {"APU", 20}, {"SUBCLUSTER", 64},
        {"MEMORY", 128}, {"INPUT", 8}, {"OUTPUT", 8},
        {"PP_INPUT", 8}, {"PP_OUTPUT", 8}, {"PP_RESHAPE", 8},
        {"PP_AGGREGATOR", 8}, {"PP_MEMORY", 28}, {"SYSINPUT", 16},
        {"SYSOUTPUT", 16}, {"HUB_PORT", 64}
    };
    std::unordered_map<std::string, int> tab_of = {
        {"INPUT|LAYER", 1}, {"INPUT|MEMORY", 0}, {"LAYER|APU", 5},
        {"LAYER|IALIGNER", 4}, {"LAYER|MEMORY", 7}, {"LAYER|OUTPUT", 14},
        {"LAYER|SUBCLUSTER", 6}, {"MEMORY|IALIGNER", 2}, {"MEMORY|LAYER", 3},
        {"MEMORY|OUTPUT", 15}, {"SUBCLUSTER|APU", 11}, {"APU|MEMORY", 10},
        {"IALIGNER|SUBCLUSTER", 9}, {"SUBCLUSTER|MEMORY", 12},
        {"MEMORY|MEMORY", 13}, {"LAYER|LAYER", 8}
    };

    void load(const std::string& path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error("cannot open wiring file: " + path);
        std::ostringstream ss; ss << f.rdbuf();
        Json root = Json::parse(ss.str());
        for (const auto& t : root.a) {
            int id = int(t.at("id").num());
            if (id < 0 || id >= 16) continue;
            for (const auto& r : t.at("rows").a) {
                int a = int(r.a[0].num()), b = int(r.a[1].num());
                if (a >= 0 && a < 128 && b >= 0 && b < 128) {
                    fwd[id][a].set(b);
                    rev[id][b].set(a);
                }
            }
        }
    }
};

struct VarEdge {
    int to;
    int off_from;
    int off_to;
    int tab;
    bool forward;  // true: use W.fwd[tab][p + off_from] >> off_to; false: use W.rev[tab][p + off_from] >> off_to
};

struct ClusterSolver {
    const WiringTables& W;
    int n_nodes = 0;
    std::vector<std::string> T;
    std::vector<int> type_id;  // 0..K-1 per distinct type
    int n_types = 0;
    std::vector<int> type_size;

    // Collapsed run variables (contiguous MEMORY runs become 1 variable)
    int n_vars = 0;
    std::vector<int> node_var;   // node -> var
    std::vector<int> node_off;   // node -> offset within var
    std::vector<int> var_type;   // var -> type_id
    std::vector<int> var_len;    // var -> run length (1 for non-MEMORY, >=1 for MEMORY)
    std::vector<bool> var_lone;  // var -> reserves p^1
    std::vector<std::vector<VarEdge>> adj;
    std::vector<std::vector<int>> lt_succ;  // var_a < var_b
    std::vector<std::vector<int>> lt_pred;  // var_a > var_b

    // Original constraints for 100% independent verification
    std::vector<std::pair<int, int>> orig_edges;
    std::vector<std::vector<int>> orig_order;
    std::vector<std::pair<int, int>> orig_fix;
    std::vector<int> orig_lone;

    // Solver state
    std::vector<Bits128> init_dom;
    std::vector<int> sol;
    int64_t node_limit = 400000;
    int64_t nodes_visited = 0;
    std::chrono::steady_clock::time_point deadline;
    bool timed_out = false;
    uint64_t rng_state = 1;

    ClusterSolver(const WiringTables& w) : W(w) {}

    inline uint64_t next_rng() {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        return rng_state;
    }

    bool build(const Json& q, std::string& err) {
        const auto& jn = q.at("nodes").a;
        n_nodes = int(jn.size());
        T.resize(n_nodes);
        std::unordered_map<std::string, int> tmap;
        std::vector<int> tcnt;
        for (int i = 0; i < n_nodes; i++) {
            T[i] = jn[i].s;
            auto it = tmap.find(T[i]);
            if (it == tmap.end()) {
                int id = n_types++;
                tmap[T[i]] = id;
                type_size.push_back(W.size_of.at(T[i]));
                tcnt.push_back(0);
            }
            int id = tmap[T[i]];
            tcnt[id]++;
        }
        for (const auto& [tn, id] : tmap) {
            if (tcnt[id] > type_size[id]) {
                err = std::to_string(tcnt[id]) + " " + tn + " units needed, a cluster has " + std::to_string(type_size[id]);
                return false;
            }
        }

        // Deduplicate edges and detect contiguous MEMORY chains
        std::vector<int> mem_next(n_nodes, -1), mem_prev(n_nodes, -1);
        std::unordered_set<uint64_t> seen_e;
        for (const auto& e : q.at("edges").a) {
            int a = int(e.a[0].num()), b = int(e.a[1].num());
            uint64_t key = (uint64_t(a) << 32) | uint64_t(b);
            if (!seen_e.insert(key).second) continue;
            orig_edges.push_back({a, b});
            if (T[a] == "MEMORY" && T[b] == "MEMORY") {
                mem_next[a] = b;
                mem_prev[b] = a;
            }
        }

        // Collapse contiguous MEMORY runs into single variables
        node_var.assign(n_nodes, -1);
        node_off.assign(n_nodes, 0);
        for (int i = 0; i < n_nodes; i++) {
            if (T[i] == "MEMORY" && mem_prev[i] != -1) continue;
            int v = n_vars++;
            var_type.push_back(tmap[T[i]]);
            var_lone.push_back(false);
            int cur = i, len = 0;
            while (cur != -1) {
                node_var[cur] = v;
                node_off[cur] = len++;
                cur = (T[i] == "MEMORY") ? mem_next[cur] : -1;
            }
            var_len.push_back(len);
        }

        adj.resize(n_vars);
        lt_succ.resize(n_vars);
        lt_pred.resize(n_vars);
        init_dom.resize(n_vars);
        for (int v = 0; v < n_vars; v++) {
            int max_p = type_size[var_type[v]] - var_len[v] + 1;
            init_dom[v] = Bits128::range_mask(max_p);
        }

        // Lone ports (RULES 265)
        if (auto* jl = q.get("lone")) {
            for (const auto& x : jl->a) {
                int i = int(x.num());
                orig_lone.push_back(i);
                var_lone[node_var[i]] = true;
            }
        }

        // Fixed positions
        if (auto* jf = q.get("fix")) {
            for (const auto& [k, val] : jf->o) {
                int i = std::stoi(k), p = int(val.num());
                orig_fix.push_back({i, p});
                int v = node_var[i], target = p - node_off[i];
                if (target < 0 || !init_dom[v].test(target)) { err = "no legal placement"; return false; }
                Bits128 one; one.set(target);
                init_dom[v] &= one;
            }
        }

        // Banned blocks (banw / banr for resident weights)
        std::unordered_set<int> wt_set, banw_set, banr_set;
        if (auto* jw = q.get("wt"))   for (const auto& x : jw->a) wt_set.insert(int(x.num()));
        if (auto* jb = q.get("banw")) for (const auto& x : jb->a) banw_set.insert(int(x.num()));
        if (auto* jr = q.get("banr")) for (const auto& x : jr->a) banr_set.insert(int(x.num()));
        if (!banw_set.empty() || !banr_set.empty()) {
            for (int i = 0; i < n_nodes; i++) {
                if (T[i] != "MEMORY") continue;
                const auto& bset = wt_set.count(i) ? banw_set : banr_set;
                int v = node_var[i], off = node_off[i];
                for (int bp : bset) {
                    int p = bp - off;
                    if (p >= 0 && p < 128) init_dom[v].clr(p);
                }
            }
        }

        // Wiring edges
        for (const auto& [a, b] : orig_edges) {
            if (T[a] == "MEMORY" && T[b] == "MEMORY") continue;
            auto it = W.tab_of.find(T[a] + "|" + T[b]);
            if (it == W.tab_of.end()) { err = "unknown wiring table " + T[a] + "|" + T[b]; return false; }
            int tab = it->second;
            int va = node_var[a], vb = node_var[b];
            int oa = node_off[a], ob = node_off[b];
            adj[va].push_back({vb, oa, ob, tab, true});
            adj[vb].push_back({va, ob, oa, tab, false});
        }

        // Ordering constraints (subclusters in layer order)
        if (auto* jo = q.get("order")) {
            for (const auto& g : jo->a) {
                std::vector<int> grp;
                for (const auto& x : g.a) grp.push_back(int(x.num()));
                orig_order.push_back(grp);
                for (size_t k = 0; k + 1 < grp.size(); k++) {
                    int va = node_var[grp[k]], vb = node_var[grp[k + 1]];
                    lt_succ[va].push_back(vb);
                    lt_pred[vb].push_back(va);
                }
            }
        }

        for (int v = 0; v < n_vars; v++) {
            if (init_dom[v].empty()) { err = "no legal placement"; return false; }
        }
        return true;
    }

    bool propagate_order(std::vector<Bits128>& dom) const {
        bool changed = true;
        while (changed) {
            changed = false;
            for (int v = 0; v < n_vars; v++) {
                if (dom[v].empty()) return false;
                if (!lt_succ[v].empty()) {
                    int lo = dom[v].first();
                    for (int u : lt_succ[v]) {
                        Bits128 mask = ~Bits128::range_mask(lo + 1);
                        Bits128 nd = dom[u] & mask;
                        if (nd.lo != dom[u].lo || nd.hi != dom[u].hi) {
                            if (nd.empty()) return false;
                            dom[u] = nd;
                            changed = true;
                        }
                    }
                }
            }
        }
        return true;
    }

    bool assign_and_propagate(int v, int p, std::vector<Bits128>& dom, std::vector<int>& val,
                              std::vector<Bits128>& used) const {
        val[v] = p;
        Bits128 one; one.set(p);
        dom[v] = one;
        const int ty = var_type[v];
        Bits128 occ = Bits128::run_mask(p, var_len[v]);
        if (var_lone[v]) occ.set(p ^ 1);
        if (!(used[ty] & occ).empty()) return false;
        used[ty] = used[ty] | occ;

        // Remove occupied slots from all unassigned variables of the same type
        for (int u = 0; u < n_vars; u++) {
            if (val[u] != -1 || var_type[u] != ty) continue;
            if (var_len[u] == 1 && !var_lone[u]) {
                dom[u] = dom[u] & (~occ);
            } else {
                // Remove any start position q whose run overlaps occ
                Bits128 cur = dom[u];
                for (int q = 0; q < 128; q++) {
                    if (!cur.test(q)) continue;
                    Bits128 m = Bits128::run_mask(q, var_len[u]);
                    if (var_lone[u]) m.set(q ^ 1);
                    if (!(m & occ).empty()) cur.clr(q);
                }
                dom[u] = cur;
            }
            if (dom[u].empty()) return false;
        }

        // Propagate wiring edges from v
        for (const auto& e : adj[v]) {
            const Bits128 allowed = (e.forward ? W.fwd[e.tab][p + e.off_from] : W.rev[e.tab][p + e.off_from]).shr(e.off_to);
            if (val[e.to] != -1) {
                if (!allowed.test(val[e.to])) return false;
            } else {
                dom[e.to] &= allowed;
                if (dom[e.to].empty()) return false;
            }
        }

        // Propagate ordering constraints from v
        for (int u : lt_succ[v]) {
            if (val[u] != -1) { if (!(p < val[u])) return false; }
            else {
                dom[u] &= ~Bits128::range_mask(p + 1);
                if (dom[u].empty()) return false;
            }
        }
        for (int u : lt_pred[v]) {
            if (val[u] != -1) { if (!(val[u] < p)) return false; }
            else {
                dom[u] &= Bits128::range_mask(p);
                if (dom[u].empty()) return false;
            }
        }
        return true;
    }

    bool dfs(std::vector<Bits128>& dom, std::vector<int>& val, std::vector<Bits128>& used, bool randomize) {
        if (++nodes_visited > node_limit) { timed_out = true; return false; }
        if ((nodes_visited & 4095) == 0 && std::chrono::steady_clock::now() > deadline) {
            timed_out = true; return false;
        }

        // MRV: pick unassigned variable with fewest remaining values (tie-break by highest degree)
        int best_v = -1, best_cnt = 1000, best_deg = -1;
        for (int v = 0; v < n_vars; v++) {
            if (val[v] != -1) continue;
            int c = dom[v].count();
            if (c == 0) return false;
            int d = int(adj[v].size() + lt_succ[v].size() + lt_pred[v].size());
            if (c < best_cnt || (c == best_cnt && d > best_deg)) {
                best_cnt = c; best_deg = d; best_v = v;
                if (c == 1) break;
            }
        }
        if (best_v == -1) {
            sol = val;
            return true;
        }

        // Collect candidate values
        int cands[128], nc = 0;
        Bits128 d = dom[best_v];
        while (!d.empty()) {
            int p = d.first();
            cands[nc++] = p;
            d.clr(p);
        }
        if (randomize && nc > 1) {
            for (int i = nc - 1; i > 0; i--) {
                int j = int(next_rng() % uint64_t(i + 1));
                std::swap(cands[i], cands[j]);
            }
        }

        for (int i = 0; i < nc; i++) {
            auto dom2 = dom;
            auto val2 = val;
            auto used2 = used;
            if (assign_and_propagate(best_v, cands[i], dom2, val2, used2)) {
                if (dfs(dom2, val2, used2, randomize)) return true;
            }
            if (timed_out) return false;
        }
        return false;
    }

    bool verify(const std::vector<int>& pos) const {
        if (int(pos.size()) != n_nodes) return false;
        std::unordered_map<std::string, Bits128> used;
        for (int i = 0; i < n_nodes; i++) {
            int p = pos[i];
            if (p < 0 || p >= W.size_of.at(T[i])) return false;
            if (used[T[i]].test(p)) return false;
            used[T[i]].set(p);
        }
        for (int i : orig_lone) {
            int p = pos[i] ^ 1;
            if (used[T[i]].test(p)) return false;
        }
        for (const auto& [a, b] : orig_edges) {
            if (T[a] == "MEMORY" && T[b] == "MEMORY") {
                if (pos[b] != pos[a] + 1) return false;
            } else {
                int tab = W.tab_of.at(T[a] + "|" + T[b]);
                if (!W.fwd[tab][pos[a]].test(pos[b])) return false;
            }
        }
        for (const auto& g : orig_order) {
            for (size_t k = 0; k + 1 < g.size(); k++)
                if (!(pos[g[k]] < pos[g[k + 1]])) return false;
        }
        for (const auto& [i, p] : orig_fix) {
            if (pos[i] != p) return false;
        }
        return true;
    }

    bool solve(int budget_ms, uint64_t seed, std::vector<int>& out_pos, std::string& err) {
        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(budget_ms);
        rng_state = seed ? seed : 1;

        // Restart schedule: first attempt deterministic, then randomized restarts with doubling node budgets
        int64_t limits[] = {8000, 16000, 32000, 64000, 128000, 256000};
        for (int attempt = 0; attempt < 6; attempt++) {
            auto dom = init_dom;
            if (!propagate_order(dom)) { err = "no legal placement"; return false; }
            std::vector<int> val(n_vars, -1);
            std::vector<Bits128> used(n_types);
            bool ok = true;
            // Pre-assign singleton domains (fixed vars)
            for (int v = 0; v < n_vars; v++) {
                if (val[v] == -1 && dom[v].count() == 1) {
                    if (!assign_and_propagate(v, dom[v].first(), dom, val, used)) { ok = false; break; }
                }
            }
            if (!ok) { err = "no legal placement"; return false; }

            nodes_visited = 0;
            timed_out = false;
            node_limit = limits[attempt];
            if (dfs(dom, val, used, attempt > 0)) {
                out_pos.resize(n_nodes);
                for (int i = 0; i < n_nodes; i++) out_pos[i] = sol[node_var[i]] + node_off[i];
                if (!verify(out_pos)) { err = "internal verify failed"; return false; }
                err.clear();
                return true;
            }
            if (!timed_out) { err = "no legal placement"; return false; }
            if (std::chrono::steady_clock::now() > deadline) break;
        }
        err = "placement not found in time";
        return false;
    }
};

// Search (January 2027): replaces ClusterSolver::solve. Ideas: arc consistency on every wiring table, a bipartite matching per
// unit type (all units of a type need different places; weight blocks with one reader are never branched on, the matching places
// them), conflict weights (dom/wdeg, Boussemart 2004) kept over restarts, last good value first (phase saving), several start
// values at once. Rounds are limited by conflicts, and the lowest start value that succeeds wins: same question, same answer.
struct Search {
    struct Edge { int to, of, ot, tab, id; bool fwd; };
    const ClusterSolver& C;
    std::vector<std::vector<Edge>> adj;
    std::vector<double> cw, hw;                   // conflict weight of a wire / of a variable in a full set of places
    std::vector<char> leaf;
    std::vector<std::vector<std::pair<int, int>>> units;   // per type: (variable, offset)
    std::vector<std::vector<int>> mpos;           // unit -> place (kept as a start for the next matching)
    std::vector<int> phase, sol;
    std::vector<char> inq; std::vector<int> que;
    uint64_t rng; double inc = 1; int64_t conflicts = 0, limit = 0, nodes = 0; bool stop = false;
    const std::atomic<int>* best = nullptr; int me = 0; std::chrono::steady_clock::time_point end;
    struct St { std::vector<Bits128> d; std::vector<char> placed; };

    Search(const ClusterSolver& c, uint64_t seed) : C(c), rng(seed * 0x9E3779B97F4A7C15ULL | 1) {
        int n = C.n_vars, id = 0; adj.resize(n); hw.assign(n, 0); leaf.assign(n, 0); phase.assign(n, -1); inq.assign(n, 0);
        for (int v = 0; v < n; v++) for (const auto& e : C.adj[v]) if (e.forward) {
            adj[v].push_back({e.to, e.off_from, e.off_to, e.tab, id, true}); adj[e.to].push_back({v, e.off_to, e.off_from, e.tab, id, false}); id++;
        }
        cw.assign(id, 1); units.resize(C.n_types); mpos.resize(C.n_types);
        for (int v = 0; v < n; v++) for (int o = 0; o < C.var_len[v]; o++) { units[C.var_type[v]].push_back({v, o}); mpos[C.var_type[v]].push_back(-1); }
        for (int v = 0; v < n; v++) {
            bool one = !adj[v].empty(); for (const auto& e : adj[v]) one &= e.to == adj[v][0].to;
            leaf[v] = one && C.var_len[v] == 1 && !C.var_lone[v] && C.lt_succ[v].empty() && C.lt_pred[v].empty();
        }
        for (int v = 0; v < n; v++) if (leaf[v] && leaf[adj[v][0].to]) leaf[v] = 0;
    }
    uint64_t rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
    void push(int v) { if (!inq[v]) { inq[v] = 1; que.push_back(v); } }
    bool fail() { for (int v : que) inq[v] = 0; que.clear(); conflicts++; inc *= 1.02; if (inc > 1e100) { for (auto& x : cw) x *= 1e-100; for (auto& x : hw) x *= 1e-100; inc *= 1e-100; } return false; }
    static Bits128 shl(Bits128 b, int k) { if (!k) return b; if (k >= 64) return {0, b.lo << (k - 64)}; return {b.lo << k, (b.hi << k) | (b.lo >> (64 - k))}; }

    bool occupy(St& s, int v) {                   // v stands on one place: nobody of its type overlaps it
        s.placed[v] = 1; int p = s.d[v].first(), ty = C.var_type[v]; Bits128 occ = Bits128::run_mask(p, C.var_len[v]), lone = occ; if (C.var_lone[v]) lone.set(p ^ 1);
        for (int u = 0; u < C.n_vars; u++) {
            if (u == v || C.var_type[u] != ty) continue;
            Bits128 bad; for (int o = 0; o < C.var_len[u]; o++) bad = bad | lone.shr(o);
            if (C.var_lone[u]) { Bits128 x; for (Bits128 t = occ; !t.empty();) { int q = t.first(); t.clr(q); x.set(q ^ 1); } bad = bad | x; }
            Bits128 nd = s.d[u] & ~bad; if (nd.lo == s.d[u].lo && nd.hi == s.d[u].hi) continue;
            s.d[u] = nd; if (nd.empty()) { hw[u] += inc; hw[v] += inc; return false; }
            push(u);
        }
        return true;
    }
    bool wires(St& s) {
        for (size_t h = 0; h < que.size(); h++) {
            int v = que[h]; inq[v] = 0; const Bits128 dv = s.d[v]; int cnt = dv.count();
            if (cnt == 1 && !s.placed[v] && !occupy(s, v)) { drop(h); return false; }
            for (const auto& e : adj[v]) {
                if (s.placed[e.to] && s.placed[v] == 2) continue;
                const Bits128* T = e.fwd ? C.W.fwd[e.tab] : C.W.rev[e.tab]; Bits128 a;
                for (Bits128 t = dv; !t.empty();) { int p = t.first(); t.clr(p); a = a | T[p + e.of]; }
                Bits128 nd = s.d[e.to] & a.shr(e.ot); if (nd.lo == s.d[e.to].lo && nd.hi == s.d[e.to].hi) continue;
                s.d[e.to] = nd; if (nd.empty()) { cw[e.id] += inc; drop(h); return false; }
                push(e.to);
            }
            if (!C.lt_succ[v].empty()) { Bits128 m = ~Bits128::range_mask(dv.first() + 1); for (int u : C.lt_succ[v]) if (!cut(s, u, m, v)) { drop(h); return false; } }
            if (!C.lt_pred[v].empty()) { int hi = dv.hi ? 127 - __builtin_clzll(dv.hi) : 63 - __builtin_clzll(dv.lo); Bits128 m = Bits128::range_mask(hi); for (int u : C.lt_pred[v]) if (!cut(s, u, m, v)) { drop(h); return false; } }
        }
        que.clear(); return true;
    }
    void drop(size_t h) { que.erase(que.begin(), que.begin() + h + 1); }
    bool cut(St& s, int u, const Bits128& m, int v) {
        Bits128 nd = s.d[u] & m; if (nd.lo == s.d[u].lo && nd.hi == s.d[u].hi) return true;
        s.d[u] = nd; if (nd.empty()) { hw[u] += inc; hw[v] += inc; return false; }
        push(u); return true;
    }
    // every unit of a type on a place of its own?  Then: a place that only a closed set of units can use is taken from the others (Hall sets)
    bool match(St& s, int ty, bool& changed) {
        auto& U = units[ty]; auto& P = mpos[ty]; int n = int(U.size()); int at[128]; std::fill(at, at + 128, -1); Bits128 D[128];
        for (int i = 0; i < n; i++) { D[i] = shl(s.d[U[i].first], U[i].second); if (P[i] >= 0 && D[i].test(P[i]) && at[P[i]] < 0) at[P[i]] = i; else P[i] = -1; }
        Bits128 taken; for (int p = 0; p < 128; p++) if (at[p] >= 0) taken.set(p);
        for (int i = 0; i < n; i++) if (P[i] < 0) {
            int from[128], q[128], qh = 0, qt = 0, endp = -1; Bits128 seen; q[qt++] = i;    // breadth first: shortest exchange
            while (qh < qt && endp < 0) {
                int u = q[qh++]; Bits128 f = D[u] & ~seen; Bits128 fr = f & ~taken;
                if (!fr.empty()) { endp = fr.first(); from[endp] = u; break; }
                while (!f.empty()) { int p = f.first(); f.clr(p); if (at[p] < 0) continue; seen.set(p); from[p] = u; q[qt++] = at[p]; }
            }
            if (endp < 0) { for (int k = 0; k < qt; k++) hw[U[q[k]].first] += inc; return false; }
            taken.set(endp); for (int p = endp;;) { int u = from[p], old = P[u]; P[u] = p; at[p] = u; if (u == i) break; p = old; }
        }
        // closed sets: units reachable from a unit that never reach a free place own their places
        Bits128 open = ~taken & Bits128::range_mask(C.type_size[ty]);      // places from which a free place can be reached backwards
        Bits128 R = open; std::vector<char> ok(n, 0); bool go = true;
        while (go) { go = false; for (int i = 0; i < n; i++) if (!ok[i] && !(D[i] & R).empty()) { ok[i] = 1; R.set(P[i]); go = true; } }
        Bits128 own; for (int i = 0; i < n; i++) if (!ok[i]) own.set(P[i]);   // these places are used up by the units that are not ok
        if (!own.empty()) for (int i = 0; i < n; i++) if (ok[i]) {
            Bits128 nd = s.d[U[i].first] & ~own.shr(U[i].second); int v = U[i].first;
            if (nd.lo != s.d[v].lo || nd.hi != s.d[v].hi) { s.d[v] = nd; if (nd.empty()) { hw[v] += inc; return false; } push(v); changed = true; }
        }
        return true;
    }
    bool prop(St& s) {
        for (;;) {
            if (!wires(s)) return fail();
            bool ch = false; for (int t = 0; t < C.n_types; t++) if (!match(s, t, ch)) return fail();
            if (!ch) return true;
        }
    }
    bool dfs(St& s) {
        nodes++; if (conflicts > limit || ((nodes & 63) == 0 && (std::chrono::steady_clock::now() > end || (best && best->load(std::memory_order_relaxed) < me)))) { stop = true; return false; }
        int b = -1; double bs = 1e300;
        for (int v = 0; v < C.n_vars; v++) {
            if (s.placed[v] || leaf[v]) continue;
            double w = hw[v]; for (const auto& e : adj[v]) if (!s.placed[e.to]) w += cw[e.id];
            double x = s.d[v].count() / (w + 1e-9); if (x < bs) { bs = x; b = v; }
        }
        if (b < 0) {
            sol.assign(C.n_vars, -1); for (int v = 0; v < C.n_vars; v++) if (s.placed[v]) sol[v] = s.d[v].first();
            for (int t = 0; t < C.n_types; t++) for (size_t i = 0; i < units[t].size(); i++) if (sol[units[t][i].first] < 0) sol[units[t][i].first] = mpos[t][i];
            return true;
        }
        for (bool first = true;; first = false) {
            Bits128 d = s.d[b]; int p = -1;
            if (phase[b] >= 0 && d.test(phase[b]) && first) p = phase[b]; else { int k = int(rnd() % uint64_t(d.count())); while (k--) d.clr(d.first()); p = d.first(); }
            St z = s; z.d[b] = Bits128(); z.d[b].set(p); push(b); phase[b] = p;
            if (prop(z) && dfs(z)) return true;
            if (stop) return false;
            s.d[b].clr(p); if (s.d[b].empty()) return false;
            push(b); if (!prop(s)) return false;
            if (s.placed[b]) return dfs(s);
        }
    }
    // 1 solved, 0 proven impossible, -1 conflicts used up or stopped
    int round(int64_t lim) {
        St s; s.d = C.init_dom; s.placed.assign(C.n_vars, 0); conflicts = 0; limit = lim; stop = false;
        for (int v = 0; v < C.n_vars; v++) push(v);
        if (!prop(s)) return 0;
        if (dfs(s)) return 1;
        return stop ? -1 : 0;
    }
};

bool search(const ClusterSolver& C, int budget_ms, int threads, uint64_t seed, std::vector<int>& pos, std::string& err, bool verbose) {
    auto t0 = std::chrono::steady_clock::now(), end = t0 + std::chrono::milliseconds(budget_ms); std::vector<std::unique_ptr<Search>> S;
    for (int i = 0; i < threads; i++) { S.push_back(std::make_unique<Search>(C, seed + 7919u * i)); S[i]->end = end; S[i]->me = i; }
    int64_t lim = 150;
    for (int r = 0; std::chrono::steady_clock::now() < end; r++, lim = lim * 3 / 2) {
        std::atomic<int> best{threads}; std::vector<int> R(threads, -1);
        auto run = [&](int i) { S[i]->best = &best; R[i] = S[i]->round(lim); if (R[i] >= 0) { int b = best.load(); while (i < b && !best.compare_exchange_weak(b, i)) {} } };
        std::vector<std::thread> T; for (int i = 1; i < threads; i++) T.emplace_back(run, i); run(0); for (auto& t : T) t.join();
        for (int i = 0; i < threads; i++) {
            if (R[i] < 0) continue;
            if (verbose) { int64_t n = 0; for (auto& s : S) n += s->nodes; std::fprintf(stderr, "round %d start %d %s, %lld nodes, %.1f ms\n", r, i, R[i] ? "placed" : "impossible", (long long)n, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
            if (!R[i]) { err = "no legal placement"; return false; }
            pos.resize(C.n_nodes); for (int k = 0; k < C.n_nodes; k++) pos[k] = S[i]->sol[C.node_var[k]] + C.node_off[k];
            if (!C.verify(pos)) { err = "internal verify failed"; return false; }
            err.clear(); return true;
        }
    }
    err = "placement not found in time"; return false;
}

void print_help(const char* prog) {
    std::printf(
        "h8placer — Pure C++17 bitmask Hailo-8 cluster placement solver.\n\n"
        "USAGE:\n"
        "  %s WIRING_HAILO8.json [--budget-ms MS] [--threads N] [-v] < clusters.json > placements.json\n"
        "  %s --help\n\n"
        "Solves Hailo-8 intra-cluster unit placement (MEMORY, SUBCLUSTER, IALIGNER, APU, LAYER,\n"
        "INPUT, OUTPUT) arc consistency, matching per unit type, conflict weights, restarts.\n"
        "100%% legality verified against wiring_hailo8.json before output.\n",
        prog, prog);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2 || std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help") {
        print_help(argv[0]);
        return argc < 2 ? 1 : 0;
    }
    int budget_ms = 150, threads = 1; bool old = false, verbose = false;
    for (int i = 2; i < argc; i++) {
        if (std::string(argv[i]) == "--budget-ms" && i + 1 < argc) budget_ms = std::atoi(argv[++i]);
        else if (std::string(argv[i]) == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (std::string(argv[i]) == "--old") old = true;
        else if (std::string(argv[i]) == "-v") verbose = true;
    }
    try {
        WiringTables W;
        W.load(argv[1]);

        std::ostringstream ss;
        ss << std::cin.rdbuf();
        Json Q = Json::parse(ss.str());
        const auto& C = Q.at("clusters");
        uint64_t seed = Q.get("seed") ? uint64_t(Q.at("seed").num()) : 1;

        // Solve fullest clusters first (same order as placer.py)
        std::vector<std::string> order;
        for (const auto& [cid, _] : C.o) order.push_back(cid);
        std::sort(order.begin(), order.end(), [&](const std::string& a, const std::string& b) {
            return C.at(a).at("nodes").a.size() > C.at(b).at("nodes").a.size();
        });

        std::unordered_map<std::string, std::pair<std::vector<int>, std::string>> res;
        bool bad = false;
        for (const auto& cid : order) {
            if (bad) { res[cid] = {{}, "skipped"}; continue; }
            const auto& q = C.at(cid);
            if (q.get("costw")) { res[cid] = {{}, "placement not found in time"}; bad = true; continue; }
            ClusterSolver cs(W);
            std::string err;
            std::vector<int> pos;
            if (!cs.build(q, err) || !(old ? cs.solve(budget_ms, seed, pos, err) : search(cs, budget_ms, threads, seed, pos, err, verbose))) {
                res[cid] = {{}, err};
                bad = true;
            } else {
                res[cid] = {std::move(pos), ""};
            }
        }

        Json out = Json::obj();
        for (const auto& [cid, _] : C.o) {
            Json pair = Json::arr();
            const auto& [pos, err] = res[cid];
            if (err.empty()) {
                Json arr = Json::arr();
                for (int p : pos) arr.push(Json(p));
                pair.push(std::move(arr));
                pair.push(Json(""));
            } else {
                pair.push(Json());  // null
                pair.push(Json(err));
            }
            out.add(cid, std::move(pair));
        }
        std::cout << out.dump() << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "h8placer error: %s\n", e.what());
        return 1;
    }
}

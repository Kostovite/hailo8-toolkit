// Program generator, order col (3x3, full-width buffers): passes 0 .. ho + 1 of blocks x rounds cells.
#include "library.hpp"

namespace owncc {
namespace {
struct Kd { const char* name; std::vector<const char*> key; size_t pass; std::vector<const char*> idle; std::vector<size_t> edges; };
// key = features of a phrase, pass = place of the pass class, idle = places whose value often does not matter, edges = places for the parallelogram
const std::vector<Kd>& kinds() {
    static const std::vector<Kd> k = {
        {"cl", {"G", "R", "pa", "v", "pz"}, 2, {"R"}, {4, 1}},
        {"ca", {"G", "pa", "va", "w8", "pz", "R1"}, 1, {"w8"}, {3, 4, 1}},
        {"cb", {"G", "pb", "va", "w8", "c4", "pz"}, 1, {"w8"}, {3, 5, 1}},
        {"cc", {"G", "p", "pz", "N3"}, 1, {"N3"}, {3, 2}},
        {"head", {"p", "R", "v"}, 0, {"R"}, {}},
        {"tail", {"p", "v"}, 0, {}, {}}};
    return k;
}
const Kd& of(const std::string& n) { for (auto& k : kinds()) if (n == k.name) return k; fail("phrase kind " + n); }
std::string pass_class(i64 p, i64 ho) { return p == 0 ? "0" : p == ho + 1 ? "F" : ho == 1 ? "o" : p == 1 ? "1" : p == ho ? "L" : "m"; }
Key key(const Spec& e, const Kd& kd, i64 p, i64 v) {
    const i64 V = e.V;
    const bool vl = v == V - 1;
    const std::string P = pass_class(p, e.ho), vv = V == 1 ? "o" : v == 0 ? "f" : vl ? "l" : "m", pa = P == "1" || P == "L" ? "m" : P;
    Key k;
    for (std::string f : kd.key) {
        if (f == "G") k.push_back(e.G);
        else if (f == "R") k.push_back(e.R);
        else if (f == "R1") k.push_back(V == 1 ? std::min<i64>(e.R, 2) : 0);
        else if (f == "pa") k.push_back(code(pa));
        else if (f == "pb") k.push_back(code(P == "1" && (vv == "f" || vv == "o") ? P : pa));
        else if (f == "p") k.push_back(code(P));
        else if (f == "va") k.push_back(code(vv));
        else if (f == "v") k.push_back(code(vl && V == 2 ? "l2" : vv));
        else if (f == "w8") k.push_back(vl ? e.w % e.LN * 8 / e.LN : 0);
        else if (f == "c4") k.push_back(std::min<i64>(e.c, 4));
        else if (f == "N3") k.push_back(std::min<i64>(e.nsc, 3));
        else if (f == "pz") k.push_back(e.pz);
        else fail("feature " + f);
    }
    return k;
}
Seq fill(const Seq& t, const std::vector<i64>& n) {
    std::vector<Node> o;
    for (auto& x : t->v) o.push_back(x.t == Node::LOOP ? Node::loop(n.at(x.a - 1), fill(x.b, n)) : x);
    return seq(std::move(o));
}
i64 count(const ColCount& q, const Spec& e) { return q.k + (q.t == 'c' ? e.c : q.t == '3' ? 3 * e.c : q.t == 'N' ? e.nsc : 0); }
Seq value(const ColPhrase& p, const Spec& e) {   // null when a count is open
    std::vector<i64> n;
    for (auto& q : p.n) { if (!q.t || (q.t == '?' && q.c != e.c)) return nullptr; n.push_back(count(q, e)); }
    for (i64 v : n) if (v < 2) return nullptr;
    return fill(p.t, n);
}
bool rest(const Key& a, const Key& b, size_t e) { for (size_t i = 0; i < a.size(); i++) if (i != e && a[i] != b[i]) return false; return true; }
// key whose number of groups was not seen: same phrase at two or more others with counts linear in it
bool between(const ColBook::Kind& d, const Key& k, ColPhrase* out) {
    const i64 G = k[0];
    struct Group { Seq t; std::string a; std::vector<std::pair<i64, std::vector<i64>>> l; };
    std::vector<Group> T;
    for (auto& q : d.v) {
        if (!rest(q.first, k, 0) || q.first[0] <= 1) continue;
        std::string a;
        std::vector<i64> n;
        bool ok = true;
        for (auto& z : q.second.n) { ok = ok && z.t && z.t != '?'; a += z.t; n.push_back(z.k); }
        if (!ok) continue;
        auto g = std::find_if(T.begin(), T.end(), [&](const Group& z) { return z.a == a && same(z.t, q.second.t); });
        if (g == T.end()) { T.push_back({q.second.t, a, {}}); g = T.end() - 1; }
        g->l.emplace_back(q.first[0], n);
    }
    std::stable_sort(T.begin(), T.end(), [](const Group& a, const Group& b) { return a.l.size() > b.l.size(); });
    for (auto& t : T) {
        std::sort(t.l.begin(), t.l.end());
        if (t.l.size() < 2 || G < 2 || G < t.l[0].first) continue;
        const i64 g0 = t.l[0].first, g1 = t.l.back().first;
        const auto &x = t.l[0].second, &y = t.l.back().second;
        ColPhrase o;
        o.t = t.t;
        bool ok = true;
        for (size_t i = 0; i < x.size() && ok; i++) {
            const i64 r = fdiv(y[i] - x[i], g1 - g0);
            ok = r * (g1 - g0) == y[i] - x[i];
            for (auto& g : t.l) ok = ok && g.second[i] == x[i] + r * (g.first - g0);
            o.n.push_back({t.a[i], x[i] + r * (G - g0), 0});
        }
        if (ok) { *out = o; return true; }
    }
    return false;
}
}  // namespace

const Phrases& ColBook::known(const std::string& n, const Spec& e) const {
    auto& p = memo[{n, {e.c, e.nsc}}];
    if (!p) { p = std::make_shared<Phrases>(); for (auto& q : kind.at(n).v) if (Seq s = value(q.second, e)) p->set(q.first, s); }
    return *p;
}
Seq ColBook::derive(const std::string& n, const Key& k, const Spec& e, bool deep) const {
    const Kd& kd = of(n);
    const Phrases& d = known(n, e);
    const Key z{e.c, e.nsc};
    const bool groups = std::string(kd.key[0]) == "G", edge = k[kd.pass] == CODE("0") || k[kd.pass] == CODE("F");
    auto it = found.find({n, z, k});
    Seq r;
    if (it != found.end()) r = it->second;
    else {
        if (edge || n == "cl" || n == "head" || n == "cc") for (std::string a : kd.idle) {   // the same phrase for every other value of that place
            const size_t i = size_t(std::find_if(kd.key.begin(), kd.key.end(), [&](const char* s) { return a == s; }) - kd.key.begin());
            size_t cnt = 0;
            std::vector<Seq> v;
            const bool R = a == "R";
            for (auto& q : d.v) {
                if (!rest(q.first, k, i) || q.first == k || (R && std::min<i64>(q.first[i], 2) != std::min<i64>(k[i], 2))) continue;
                cnt++;
                if (std::none_of(v.begin(), v.end(), [&](const Seq& s) { return same(s, q.second); })) v.push_back(q.second);
            }
            if (cnt >= size_t(R ? 2 : 3) && v.size() == 1) { found[{n, z, k}] = v[0]; return v[0]; }
        }
        Phrases o;
        for (auto& q : d.v) if (q.first != k) o.set(q.first, q.second);
        for (size_t i : kd.edges) {
            if (k[kd.pass] == CODE("0") && std::string(kd.key[i]) != "w8") continue;   // the prefetch pass has padding phrases of its own
            std::vector<Seq> R;
            corner(o, false, k, i, R);
            if (R.size() == 1) r = R[0];
            if (!R.empty()) break;
        }
        found[{n, z, k}] = r;
    }
    if (!r && deep && groups && k[0] > 1) {
        std::vector<std::pair<i64, Seq>> l;
        for (i64 g = 2; g < 9; g++) {
            if (g == k[0]) continue;
            Key q = k;
            q[0] = g;
            const Seq* s = d.get(q);
            Seq x = s && !(*s)->v.empty() ? *s : derive(n, q, e, false);
            if (x) l.emplace_back(g, x);
        }
        return line(l, k[0]);
    }
    return r;
}
Seq ColBook::phrase(const std::string& n, const Key& k, const Spec& e) const {
    std::lock_guard<std::recursive_mutex> g(m);
    const Kd& kd = of(n);
    const Kind& d = kind.at(n);
    auto i = d.ix.find(k);
    ColPhrase q;
    bool have = i != d.ix.end();
    if (have) q = d.v[i->second].second; else if (std::string(kd.key[0]) == "G") have = between(d, k, &q);
    Seq x = have ? value(q, e) : nullptr;
    if (!x && n != "tail") x = derive(n, k, e, true);
    if (!x) throw Refused((have ? "count " : "phrase ") + n);
    return x;
}
Seq gen_columns(const ColBook& B, const Spec& e) {
    const i64 V = e.V, R = e.R, NP = e.ho + 2;
    std::map<std::tuple<std::string, std::string, int>, Seq> mem;   // a phrase depends only on the class of the pass and of the block
    auto get = [&](const char* n, i64 p, i64 v) -> Seq {
        auto& s = mem[{n, pass_class(p, e.ho), v == 0 ? 0 : v == V - 1 ? 2 : 1}];
        if (!s) s = B.phrase(n, key(e, of(n), p, v), e);
        return s;
    };
    const Node dot = Node::word(0, 0, 0, 0);
    auto rep = [](i64 n, const Seq& x) { return n == 1 ? x : seq({Node::loop(n, x)}); };
    std::vector<Seq> out;
    for (i64 p = 0; p < NP; p++) {
        std::vector<Seq> C;
        for (i64 v = 0; v < V; v++) { std::vector<Node> o; for (const char* n : {"cl", "ca", "cb", "cc"}) add(o, get(n, p, v)); C.push_back(seq(std::move(o))); }
        const Seq h = get("head", p, 0), t = get("tail", p, 0);
        std::vector<Node> o;
        add(o, h);
        const bool edge = p == 0 || p == NP - 1, eq = std::all_of(C.begin(), C.end(), [&](const Seq& s) { return same(s, C[0]); });
        if (edge && eq) add(o, rep(V * R, C[0]));
        else if (edge) { std::vector<Seq> q; for (auto& c : C) q.push_back(rep(R, c)); add(o, runs(q)); }
        else {
            std::vector<Seq> q;
            for (size_t i = 0; i + 1 < C.size(); i++) { std::vector<Node> z; add(z, rep(R, C[i])); z.push_back(dot); q.push_back(seq(std::move(z))); }
            add(o, runs(q));
            add(o, rep(R, C.back()));
        }
        add(o, t);
        out.push_back(seq(std::move(o)));
    }
    return runs(out);
}
}  // namespace owncc

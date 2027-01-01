#include "tree.hpp"

namespace owncc {
u64 hash(const Node& n) {
    u64 h = mix(u64(n.t) + 1, n.a);
    if (n.t == Node::LOOP) return mix(h, n.b->h);
    h = mix(h, u64(n.w[0]) << 32 | n.w[1]);
    return mix(h, u64(n.w[2]) << 32 | n.lab);
}
bool operator==(const Node& a, const Node& b) {
    if (a.t != b.t || a.a != b.a) return false;
    if (a.t == Node::LOOP) return same(a.b, b.b);
    return a.w[0] == b.w[0] && a.w[1] == b.w[1] && a.w[2] == b.w[2] && a.lab == b.lab;
}
bool same(const Seq& a, const Seq& b) { return a == b || (a->h == b->h && a->v == b->v); }
Seq seq(std::vector<Node> v) {
    auto r = std::make_shared<SeqRep>();
    u64 h = 1469598103934665603ull;
    for (auto& n : v) h = mix(h, hash(n));
    r->v = std::move(v);
    r->h = h;
    return r;
}
const Seq& nothing() { static const Seq e = seq({}); return e; }
i64 steps(const Seq& s) {
    i64 n = 0;
    for (auto& x : s->v) n += x.t == Node::LOOP ? i64(x.a) * steps(x.b) : 1 + i64(x.a);
    return n;
}
i64 rows(const Seq& s) {
    i64 n = 0;
    for (auto& x : s->v) n += x.t == Node::LOOP ? rows(x.b) : 1;
    return n;
}
Seq strip(const Seq& s, std::vector<i64>* c) {
    std::vector<Node> o;
    o.reserve(s->v.size());
    for (auto& x : s->v) {
        if (x.t != Node::LOOP) { o.push_back(x); continue; }
        if (c) c->push_back(x.a);
        o.push_back(Node::loop(0, strip(x.b, c)));
    }
    return seq(std::move(o));
}
Seq runs(const std::vector<Seq>& l) {
    std::vector<std::pair<Seq, i64>> m;
    for (auto& x : l) { if (!m.empty() && same(m.back().first, x)) m.back().second++; else m.emplace_back(x, 1); }
    std::vector<Node> o;
    for (auto& p : m) { if (p.second == 1) add(o, p.first); else o.push_back(Node::loop(p.second, p.first)); }
    return seq(std::move(o));
}
bool holds(const Seq& s, u32 a, u32 b, u32 c) {
    for (auto& x : s->v) if (x.t == Node::LOOP ? holds(x.b, a, b, c) : x.isword(a, b, c)) return true;
    return false;
}
}  // namespace owncc

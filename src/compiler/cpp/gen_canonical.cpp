// Canonical programs: template of the class + counts by formula.
#include "library.hpp"

namespace owncc {
namespace {
Seq fill(const Seq& t, const std::vector<i64>& c, size_t& i) {
    std::vector<Node> o;
    o.reserve(t->v.size());
    for (auto& x : t->v) {
        if (x.t != Node::LOOP) { o.push_back(x); continue; }
        const i64 n = c[i++];
        if (n < 1) throw Refused("counter range");   // 0 turns = another form of the program
        Seq b = fill(x.b, c, i);
        if (n == 1) add(o, b); else o.push_back(Node::loop(n, b));
    }
    return seq(std::move(o));
}
}  // namespace
Seq canonical(const Library& M, const Spec& e) {
    Key k;
    for (int f : M.key) { auto& x = e.f.all(f); k.insert(k.end(), x.begin(), x.end()); }
    auto i = M.map.find(k);
    if (i == M.map.end()) throw Refused("program class");
    if (i->second < 0) throw Refused("class not decided");
    const auto& t = M.tpl[size_t(i->second)];
    std::vector<i64> c;
    for (auto& q : t.q) {
        if (q.empty()) throw Refused("counter without formula");
        const i64 v = q[0].value(e);
        for (auto& z : q) if (z.value(e) != v) throw Refused("ambiguous counter");
        c.push_back(v);
    }
    for (i64 v : c) if (v < 0) throw Refused("counter range");
    size_t n = 0;
    return fill(t.t, c, n);
}
}  // namespace owncc

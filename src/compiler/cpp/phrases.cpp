// Phrases that are not in a book but follow from the known ones: linear in the number of groups, or by a parallelogram of three known phrases.
#include "library.hpp"

namespace owncc {
namespace {
struct Tok { char k; i64 n; Node x; };   // 'w' word, '(' loop start with count, ')' loop end
bool operator==(const Tok& a, const Tok& b) { return a.k == b.k && a.n == b.n && (a.k != 'w' || a.x == b.x); }
using Toks = std::vector<Tok>;
void tok(const Seq& s, Toks& o) {
    for (auto& x : s->v) {
        if (x.t != Node::LOOP) { o.push_back({'w', 0, x}); continue; }
        o.push_back({'(', x.a, {}});
        tok(x.b, o);
        o.push_back({')', 0, {}});
    }
}
Toks tok(const Seq& s) { Toks o; tok(s, o); return o; }
Seq untok(const Toks& t) {
    std::vector<std::vector<Node>> st(1);
    std::vector<i64> n;
    for (auto& x : t) {
        if (x.k == '(') { st.emplace_back(); n.push_back(x.n); }
        else if (x.k == ')') {
            if (n.empty()) return nullptr;
            Seq b = seq(std::move(st.back()));
            st.pop_back();
            st.back().push_back(Node::loop(n.back(), b));
            n.pop_back();
        } else st.back().push_back(x.x);
    }
    return n.empty() ? seq(std::move(st[0])) : nullptr;
}
Toks part(const Toks& a, i64 i, i64 j) { const i64 n = i64(a.size()); i = std::min(i, n); j = std::min(std::max(i, j), n); return Toks(a.begin() + i, a.begin() + j); }
Toks cat(Toks a, const Toks& b, const Toks& c) { a.insert(a.end(), b.begin(), b.end()); a.insert(a.end(), c.begin(), c.end()); return a; }
// a : b = c : ?   the place where c differs from a, put into b; it must be found there exactly once
Seq swap(const Toks& a, const Toks& b, const Toks& c) {
    const i64 A = i64(a.size()), B = i64(b.size()), C = i64(c.size()), N = std::min(A, C);
    i64 i = 0, j = 0;
    while (i < N && a[size_t(i)] == c[size_t(i)]) i++;
    while (j < N - i && a[size_t(A - 1 - j)] == c[size_t(C - 1 - j)]) j++;
    const Toks m = part(a, i, A - j), n = part(c, i, C - j);
    for (i64 l = 0; l < 4; l++) {   // widen until the place is unique
        if (i - l < 0 || (m.empty() && !l)) continue;
        const Toks x = cat(part(a, i - l, i), m, part(a, A - j, A - j + l)), y = cat(part(c, i - l, i), n, part(c, C - j, C - j + l));
        const i64 X = i64(x.size());
        std::vector<i64> h;
        for (i64 q = 0; q + X <= B; q++) if (std::equal(x.begin(), x.end(), b.begin() + q)) h.push_back(q);
        if (h.size() == 1) return untok(cat(part(b, 0, h[0]), y, part(b, h[0] + X, B)));
        if (h.empty()) return nullptr;
    }
    return nullptr;
}
bool rest(const Key& a, const Key& b, size_t e) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++) if (i != e && a[i] != b[i]) return false;
    return true;
}
void insert(std::vector<Seq>& r, const Seq& s) { for (auto& x : r) if (same(x, s)) return; r.push_back(s); }
Seq fill(const Seq& t, const std::vector<i64>& c, size_t& i) {
    std::vector<Node> o;
    for (auto& x : t->v) { if (x.t != Node::LOOP) { o.push_back(x); continue; } const i64 n = c[i++]; o.push_back(Node::loop(n, fill(x.b, c, i))); }
    return seq(std::move(o));
}
Key with(Key k, size_t e, i64 v) { k[e] = v; return k; }
bool filled(const Seq& s) { return s && !s->v.empty(); }

Seq analog(const Phrases& d, const std::string& a, const Key& k) {
    std::vector<Seq> r;
    if (a == "iter") corner(d, false, k, 4, r);        // right edge
    else if (a == "tail") corner(d, true, k, 1, r);    // number of subclusters
    return r.size() == 1 ? r[0] : nullptr;
}
// tail = store part (groups, subclusters) + end part (last round and block; first block, first row): each is taken from the keys that have it
Seq store(const Phrases& d, const Key& k) {
    auto last = [](const Key& q) { return q[2] && q[3]; };
    auto head = [](const Key& q) { return Key(q.begin(), q.begin() + 3); };
    auto tail = [](const Key& q) { return Key(q.begin() + 2, q.end()); };
    auto sub = [](const Seq& p, size_t a, size_t b) { return seq(std::vector<Node>(p->v.begin() + i64(a), p->v.begin() + i64(b))); };
    std::map<Key, std::vector<Seq>> S, E;
    for (auto& q : d.v) if (!last(q.first)) insert(S[head(q.first)], q.second);
    for (auto& q : d.v) {
        if (!last(q.first)) continue;
        for (auto& s : S[head(q.first)]) {
            const size_t n = s->v.size();
            if (q.second->v.size() >= n && std::equal(s->v.begin(), s->v.end(), q.second->v.begin())) insert(E[tail(q.first)], sub(q.second, n, q.second->v.size()));
        }
    }
    for (auto* m : {&S, &E}) for (auto& z : *m) if (z.second.size() > 1) return nullptr;
    for (auto& q : d.v) {
        if (!last(q.first) || !S[head(q.first)].empty()) continue;
        const auto& p = q.second->v;
        for (auto& z : E[tail(q.first)]) {
            const size_t n = z->v.size();
            if (n && p.size() >= n && std::equal(z->v.begin(), z->v.end(), p.end() - i64(n))) insert(S[head(q.first)], sub(q.second, 0, p.size() - n));
        }
    }
    const Key hk = head(k);
    Seq s;
    if (!S[hk].empty()) s = S[hk][0];
    if (!s) {
        std::vector<std::pair<i64, Seq>> l;
        for (auto& z : S) if (z.first[1] == k[1] && z.first[2] == k[2] && z.second.size() == 1) l.emplace_back(z.first[0], z.second[0]);
        s = line(l, k[0]);
    }
    if (!s && k[1] > 2) {
        std::vector<std::pair<i64, Seq>> l;
        for (auto& z : S) if (z.first[0] == k[0] && z.first[2] == k[2] && z.first[1] > 2 && z.second.size() == 1) l.emplace_back(z.first[1], z.second[0]);
        s = line(l, k[1]);
    }
    if (!s) return nullptr;
    if (!last(k)) return s;
    auto& e = E[tail(k)];
    if (e.size() != 1) return nullptr;
    std::vector<Node> o = s->v;
    add(o, e[0]);
    return seq(std::move(o));
}
}  // namespace

Seq line(const std::vector<std::pair<i64, Seq>>& known, i64 G) {
    auto P = known;
    P.erase(std::remove_if(P.begin(), P.end(), [](auto& p) { return p.first <= 1; }), P.end());
    std::stable_sort(P.begin(), P.end(), [](auto& a, auto& b) { return a.first < b.first; });
    struct Group { Seq t; std::vector<std::pair<i64, std::vector<i64>>> l; };
    std::vector<Group> T;
    for (auto& p : P) {
        std::vector<i64> c;
        Seq t = strip(p.second, &c);
        auto g = std::find_if(T.begin(), T.end(), [&](const Group& z) { return same(z.t, t); });
        if (g == T.end()) { T.push_back({t, {}}); g = T.end() - 1; }
        g->l.emplace_back(p.first, std::move(c));
    }
    std::stable_sort(T.begin(), T.end(), [](const Group& a, const Group& b) { return a.l.size() > b.l.size(); });
    for (auto& t : T) {
        if (t.l.size() < 2 || G < 2 || G < t.l[0].first) continue;
        const i64 a = t.l[0].first, b = t.l.back().first;
        const auto &x = t.l[0].second, &y = t.l.back().second;
        std::vector<i64> o;
        bool ok = true;
        for (size_t i = 0; i < x.size() && ok; i++) {
            const i64 s = fdiv(y[i] - x[i], b - a);
            ok = s * (b - a) == y[i] - x[i];
            for (auto& g : t.l) ok = ok && g.second[i] == x[i] + s * (g.first - a);
            o.push_back(x[i] + s * (G - a));
            ok = ok && o.back() >= 2;
        }
        size_t i = 0;
        if (ok) return fill(t.t, o, i);
    }
    return nullptr;
}
void corner(const Phrases& d, bool tail, const Key& k, size_t e, std::vector<Seq>& r) {
    for (auto& q : d.v) {
        if (q.first[e] == k[e] || !rest(q.first, k, e)) continue;
        if (tail && std::min<i64>(q.first[1], 3) != std::min<i64>(k[1], 3)) continue;
        Toks tb;
        bool have = false;
        for (auto& u : d.v) {
            if (u.first[e] != k[e] || u.first == k) continue;
            const Seq* z = d.get(with(u.first, e, q.first[e]));
            if (!z) continue;
            if (same(*z, u.second)) { insert(r, q.second); continue; }
            if (!have) { tb = tok(q.second); have = true; }
            if (Seq p = swap(tok(*z), tb, tok(u.second))) insert(r, p);
        }
    }
}
Seq Book::look(const std::string& a, const Key& k) const {
    const Phrases& d = at(a);
    if (auto p = d.get(k)) return *p;
    std::lock_guard<std::mutex> g(m);
    auto it = memo.find({a, k});
    Seq p;
    if (it != memo.end()) p = it->second;
    else {
        if (a == "load" || a == "iter" || a == "tail") {
            std::vector<std::pair<i64, Seq>> l;
            for (auto& q : d.v) if (rest(q.first, k, 0)) l.emplace_back(q.first[0], q.second);
            p = line(l, k[0]);
        }
        if (!p && (a == "iter" || a == "tail")) {
            if (a == "tail") p = store(d, k);
            if (!filled(p)) p = analog(d, a, k);
            if (!p && k[0] > 1) {   // the same for the other numbers of groups, then linear
                std::vector<std::pair<i64, Seq>> l;
                for (i64 G = 2; G < 9; G++) {
                    if (G == k[0]) continue;
                    const Key q = with(k, 0, G);
                    const Seq* z = d.get(q);
                    Seq s = z && filled(*z) ? *z : analog(d, a, q);
                    if (filled(s)) l.emplace_back(G, s);
                }
                p = line(l, k[0]);
            }
        }
        memo[{a, k}] = p;
    }
    if (!p) throw Refused("phrase " + a);
    return p;
}
Seq Book::look16(const std::string& a, const Key& k) const {
    const Phrases& d = at(a);
    if (auto p = d.get(k)) return *p;
    if (a == "iter") return look(a, k);
    if (a == "tail") {   // the book of the same bias repeat, then the rules of the 8-bit book
        std::shared_ptr<Book> b;
        {
            std::lock_guard<std::mutex> g(m);
            auto& s = tails[k.back()];
            if (!s) {
                s = std::make_shared<Book>();
                Phrases& q = s->kind["tail"];
                for (auto& z : d.v) if (z.first.back() == k.back()) q.set(Key(z.first.begin(), z.first.end() - 1), z.second);
            }
            b = s;
        }
        return b->look("tail", Key(k.begin(), k.end() - 1));
    }
    if (a == "sfirst" || a == "srest") throw Refused("phrase sum");
    Seq p;
    if (a == "mid") {
        std::vector<std::pair<i64, Seq>> l;
        for (auto& q : d.v) if (rest(q.first, k, 0)) l.emplace_back(q.first[0], q.second);
        p = line(l, k[0]);
    }
    if (!p) throw Refused("phrase " + a);
    return p;
}
}  // namespace owncc

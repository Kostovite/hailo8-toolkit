// Program generator, order r1: PRO, rows; row = cells (output block x round), row change; cell = LOAD, channels x ITER, TAIL.
// 16-bit data: a cell first sums its input window over all channels (for the zero point of the weights): SFIRST, (c - 1) x SREST, MID, c x ITER, TAIL.
#include "library.hpp"

namespace owncc {
namespace {
struct Keys {
    Key load, iter, tail, nxt, sum, mid;
    bool operator==(const Keys& o) const { return load == o.load && iter == o.iter && tail == o.tail && nxt == o.nxt && sum == o.sum && mid == o.mid; }
};
struct Gen {
    const Book& B;
    const Spec& e;
    bool wide;   // 16 bit
    i64 G, R, V, ho, c;
    Gen(const Book& b, const Spec& s, bool w) : B(b), e(s), wide(w), G(s.G), R(s.R), V(s.V), ho(s.ho), c(s.c) {}
    Keys keys(i64 r, i64 v, i64 q) const {
        const bool rl = r == ho - 1, vl = v == V - 1, ql = q == R - 1;
        const i64 h2 = e.h % 2, wr = e.w % e.LN * 8 / e.LN;
        Keys k;
        k.load = {G, v == 0 ? CODE("f") : vl && v > 1 ? CODE("l") : CODE("m")};
        k.tail = {G, e.nsc, ql, vl, v == 0, r == 0};
        if (ho == e.h) {   // stride 1
            k.load.push_back(e.nsc > 1);
            k.iter = {G, r == 0, rl, v == 0, vl ? (wr ? wr : 8) : 0, e.fr};
            k.nxt = {rl ? CODE("e") : r == ho - 2 ? CODE("l") : CODE("m")};
        } else {
            k.iter = {G, r == 0, rl ? h2 : 0, v == 0, vl ? e.w * 8 / e.LN % 16 : 0, e.fr};
            if (rl) k.nxt = {CODE("e"), h2}; else k.nxt = {r == ho - 2 && h2 ? CODE("l") : CODE("m")};
        }
        if (wide) {
            const i64 b = e.br ? e.br : 1;
            k.sum = k.iter;
            k.sum[0] = 1;
            k.sum.push_back(vl); k.sum.push_back(vl && v == 1);
            k.mid = {G, b, r == 0 && v == 0};
            k.tail.push_back(b);
        }
        return k;
    }
    Seq look(const char* a, const Key& k) const { return wide ? B.look16(a, k) : B.look(a, k); }
    Seq cell(i64 r, i64 v, i64 q) const {
        const Keys k = keys(r, v, q);
        std::vector<Node> o;
        if (wide) {
            add(o, look("sfirst", k.sum));
            o.push_back(Node::loop(c - 1, look("srest", k.sum)));
            add(o, look("mid", k.mid));
        } else add(o, look("load", k.load));
        o.push_back(Node::loop(c, look("iter", k.iter)));
        add(o, look("tail", k.tail));
        return seq(std::move(o));
    }
    template <class FN, class EQ> Seq run(i64 n, FN f, EQ eq) const {   // neighbours that are equal become one loop
        std::vector<std::pair<Seq, i64>> m;
        for (i64 i = 0; i < n;) {
            i64 j = i + 1;
            Seq x = f(i);
            while (j < n && eq(i, j)) j++;
            if (!m.empty() && same(m.back().first, x)) m.back().second += j - i; else m.emplace_back(x, j - i);
            i = j;
        }
        std::vector<Node> o;
        for (auto& p : m) { if (p.second > 1) o.push_back(Node::loop(p.second, p.first)); else add(o, p.first); }
        return seq(std::move(o));
    }
    Seq block(i64 r, i64 v) const {   // the rounds are one loop (its count is an operand), the words that end the block follow it
        if (R == 1) return cell(r, v, 0);
        const Seq a = look("tail", keys(r, v, 0).tail), z = look("tail", keys(r, v, R - 1).tail);
        const size_t n = a->v.size();
        if (z->v.size() < n || !std::equal(a->v.begin(), a->v.end(), z->v.begin())) throw Refused("round tail");
        std::vector<Node> o{Node::loop(R, cell(r, v, 0))};
        o.insert(o.end(), z->v.begin() + i64(n), z->v.end());
        return seq(std::move(o));
    }
    Seq row(i64 r) const {
        return run(V, [&](i64 v) { return block(r, v); }, [&](i64 i, i64 j) {
            if (wide) return keys(r, i, 0) == keys(r, j, 0) && keys(r, i, R - 1) == keys(r, j, R - 1);
            for (i64 q = 0; q < R; q++) if (!(keys(r, i, q) == keys(r, j, q))) return false;
            return true;
        });
    }
    Seq pre(i64 r) const { return r == 0 ? nothing() : look("nxt", keys(r - 1, 0, 0).nxt); }
    Seq all() const {
        std::vector<Node> o;
        add(o, look("pro", {0}));
        add(o, run(ho, [&](i64 r) { std::vector<Node> q; add(q, pre(r)); add(q, row(r)); return seq(std::move(q)); },
                   [&](i64 i, i64 j) { return 0 < i && same(pre(i), pre(j)) && keys(i, V - 1, 0) == keys(j, V - 1, 0) && keys(i, 0, 0) == keys(j, 0, 0); }));
        add(o, look("nxt", keys(ho - 1, 0, 0).nxt));
        return seq(std::move(o));
    }
};
}  // namespace
Seq gen_rows(const Book& B, const Spec& e) { return Gen(B, e, false).all(); }
Seq gen_rows16(const Book& B, const Spec& e) { if (e.c < 3) throw Refused("few channels"); return Gen(B, e, true).all(); }
}  // namespace owncc

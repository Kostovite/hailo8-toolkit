#include "program.hpp"

#include <array>
#include <map>
#include <optional>

namespace owncc {
namespace {
const i64 MAXROW = 700;
const size_t MAXLAB = 15;
const int MAXLEV = 7;
struct Broken : std::runtime_error { using std::runtime_error::runtime_error; };   // this tree cannot be written as it is: another split is tried
void must(bool ok) { if (!ok) throw Broken("loop form the encoder cannot write"); }

// ---- check byte: xor of the positions of the set data bits (3,5,6,7,9 ..: powers of two are left out), bit 7 = parity over all
struct Ecc {
    u8 s[15][256], p[15][256];
    Ecc() {
        int pos[120], n = 0;
        for (int i = 1; i < 128 && n < 120; i++) if (i & (i - 1)) pos[n++] = i;
        for (int b = 0; b < 15; b++) for (int v = 0; v < 256; v++) {
            int x = 0, q = 0;
            for (int k = 0; k < 8; k++) if (v >> k & 1) { x ^= pos[8 * b + k]; q ^= 1; }
            s[b][v] = u8(x); p[b][v] = u8(q);
        }
    }
};

// ---- encoder
bool isrow(const Node& x) { return x.t != Node::LOOP; }
using Nodes = std::vector<Node>;
// one turn of a loop written out behind it
Nodes peel_last(const Node& x) {
    Nodes o;
    if (x.a > 2) o.push_back(Node::loop(x.a - 1, x.b)); else if (x.a == 2) add(o, x.b);
    add(o, x.b);
    return o;
}
// make every loop writable: a row on its own level, at most two loops that end together
Seq fix(const Seq& t) {
    Nodes out;
    for (const Node& x : t->v) {
        if (x.t != Node::LOOP) { out.push_back(x); continue; }
        i64 n = x.a;
        Seq b = fix(x.b);
        for (;;) {
            const Nodes& v = b->v;
            if (v.size() == 1 && v[0].t == Node::LOOP) { n *= v[0].a; Seq q = v[0].b; b = q; continue; }
            bool own = false;
            for (auto& y : v) own |= isrow(y);
            if (!own) {   // open one turn of the shortest inner loop
                must(!v.empty());
                size_t i = 0;
                for (size_t j = 1; j < v.size(); j++) if (rows(v[j].b) < rows(v[i].b)) i = j;
                Nodes q(v.begin(), v.begin() + i64(i)), p = peel_last(v[i]);
                q.insert(q.end(), p.begin(), p.end());
                q.insert(q.end(), v.begin() + i64(i) + 1, v.end());
                b = fix(seq(std::move(q)));
                continue;
            }
            if (v.back().t == Node::LOOP) {
                const Nodes& z = v.back().b->v;
                bool before = false;
                for (size_t j = 0; j + 1 < z.size(); j++) before |= isrow(z[j]);
                bool ok = isrow(z.back()) && (z.size() == 1 || isrow(z[z.size() - 2]) || !before);
                if (!ok) { Nodes q(v.begin(), v.end() - 1), p = peel_last(v.back()); q.insert(q.end(), p.begin(), p.end()); b = fix(seq(std::move(q))); continue; }
            }
            break;
        }
        must(n <= 32768);
        out.push_back(Node::loop(n, b));
    }
    return seq(std::move(out));
}
struct Row { int c, L, B, E, a; i64 n; const Node* x; };
void emit(const Seq& t, int lev, std::vector<Row>& o) {
    for (const Node& x : t->v) {
        if (x.t != Node::LOOP) { o.push_back({lev, 0, 0, 0, 0, 1, &x}); continue; }
        size_t s = o.size(), f = s;
        emit(x.b, lev + 1, o);
        must(o.size() > s);
        o[s].L = 1;
        while (f < o.size() && o[f].c != lev + 1) f++;
        must(f < o.size() && !o[f].B);
        o[f].B = 1; o[f].n = x.a; o.back().E++;
        must(lev < MAXLEV);
    }
}
std::vector<Row> lin(const Seq& t, int end = 0) {
    std::vector<Row> r;
    emit(t, 0, r);
    must(!r.empty());
    r.back().E += end;   // end of the program = one more end, also on the row that closes a last loop
    const i64 N = i64(r.size());
    for (i64 i = 0; i < N; i++) {
        must(r[i].E <= 2 && !(r[i].x->t == Node::CALL && (r[i].E || r[i].L)));
        if (r[i].E != 2 || r[i].B) continue;
        bool found = false;
        for (i64 j : {i - 1, i - 2}) {   // the rows in front announce the double end
            Row& q = r[size_t((j + N) % N)];
            must(q.c == r[i].c && !q.E && q.x->t != Node::CALL);
            q.a = 1;
            if (q.B) { found = true; break; }
        }
        if (!found) throw Refused("double loop end behind more than two rows");
    }
    return r;
}
void put_row(Bytes& o, u32 w0, const u32* d, u32 w1or = 0) {
    u32 w[4] = {w0, d[0] | w1or, d[1], d[2]};
    u8 b[16];
    for (int i = 0; i < 16; i++) b[i] = u8(w[i / 4] >> 8 * (i % 4));
    b[15] = check_byte(b);
    o.append(reinterpret_cast<char*>(b), 16);
}
void put_row(Bytes& o, const Row& r, bool ret = false) {
    const Node& x = *r.x;
    bool call = x.t == Node::CALL;
    u32 w = x.a | u32(r.c) << 4 | u32(r.L) << 8 | u32(r.B) << 10 | u32(r.n - 1) << 11 | u32(r.E > 0) << 9 | u32(r.E > 1 || r.a) << 26 | u32(ret) << 28;
    if (call) w |= 1u << 27 | (x.lab & 7) << 29;
    put_row(o, w, x.w, call ? x.lab >> 3 : 0);
}

// ---- subroutines: a piece S + z that is found several times, each time behind two plain rows
struct Use { size_t path, i, j; };
struct Piece { i64 gain; Seq s; u32 z[3]; std::vector<Use> uses; };
bool has_call(const Node& x) {
    if (x.t != Node::LOOP) return x.t == Node::CALL;
    for (auto& y : x.b->v) if (has_call(y)) return true;
    return false;
}
struct Finder {
    struct Cand { const Node* p; size_t n; i64 rows; u32 z[3]; std::vector<Use> u; };
    std::vector<Cand> c;
    std::unordered_map<u64, std::vector<size_t>> ix;
    std::vector<std::vector<size_t>> paths;
    i64 cap;
    void walk(const Seq& s, const std::vector<size_t>& path) {
        const Nodes& b = s->v;
        const size_t id = paths.size(), N = b.size();
        paths.push_back(path);
        std::vector<i64> nr(N);
        std::vector<u64> hv(N);
        for (size_t i = 0; i < N; i++) { nr[i] = isrow(b[i]) ? 1 : rows(b[i].b); hv[i] = hash(b[i]); }
        for (size_t i = 0; i < N; i++) {
            if (b[i].t == Node::LOOP) { auto q = path; q.push_back(i); walk(b[i].b, q); }
            if (!(i + 3 < N && (i || path.empty()) && b[i].t == Node::WORD && b[i + 1].t == Node::WORD && b[i + 1].a == 0)) continue;
            i64 n = 0;
            u64 h = 7;
            for (size_t j = i + 2; j + 1 < N; j++) {
                n += nr[j];
                if (n > cap || b[j].t == Node::CALL || (b[j].t == Node::LOOP && has_call(b[j]))) break;
                h = mix(h, hv[j]);
                if (b[j].t != Node::WORD) continue;
                const Node& y = b[j + 1];
                const Node* z = y.t == Node::WORD ? &y : y.t == Node::LOOP && y.b->v.size() == 1 && y.b->v[0].t == Node::WORD ? &y.b->v[0] : nullptr;
                if (!z) continue;
                const size_t len = j - i - 1;
                u64 k = mix(mix(mix(h, z->w[0]), z->w[1]), z->w[2]);
                auto& l = ix[k];
                size_t f = SIZE_MAX;
                for (size_t q : l) if (c[q].n == len && std::equal(z->w, z->w + 3, c[q].z) && std::equal(c[q].p, c[q].p + len, &b[i + 2])) { f = q; break; }
                if (f == SIZE_MAX) { f = c.size(); l.push_back(f); c.push_back({&b[i + 2], len, n, {z->w[0], z->w[1], z->w[2]}, {}}); }
                c[f].u.push_back({id, i, j});
            }
        }
    }
    std::vector<Piece> best(const Seq& t) {
        walk(t, {});
        std::vector<Piece> o;
        for (auto& q : c) {
            if (q.u.size() < 2) continue;
            std::vector<Use> v;
            for (auto& p : q.u) {   // no overlaps in one list
                bool hit = false;
                for (auto& r : v) hit |= r.path == p.path && p.i <= r.j + 1 && r.i <= p.j + 1;
                if (!hit) v.push_back(p);
            }
            i64 g = (i64(v.size()) - 1) * q.rows - 1;
            if (g > 3) o.push_back({g, seq(Nodes(q.p, q.p + q.n)), {q.z[0], q.z[1], q.z[2]}, v});
        }
        std::stable_sort(o.begin(), o.end(), [](const Piece& a, const Piece& b) { return a.gain > b.gain; });
        return o;
    }
};
Seq replace(const Seq& t, std::vector<size_t>& path, const Piece& p, const std::vector<std::vector<size_t>>& paths, u32 lab) {
    std::map<size_t, size_t> here;
    for (auto& u : p.uses) if (paths[u.path] == path) here[u.i] = u.j;
    Nodes o;
    for (size_t i = 0; i < t->v.size();) {
        const Node& x = t->v[i];
        auto h = here.find(i);
        if (h != here.end()) {
            const Node &b = t->v[i + 1], &y = t->v[h->second + 1];
            Node c = x;
            c.t = Node::CALL; c.lab = lab;
            o.push_back(c);
            if (y.t == Node::WORD) o.push_back(Node::word(y.a, b.w[0], b.w[1], b.w[2]));
            else o.push_back(Node::loop(y.a, seq({Node::word(y.b->v[0].a, b.w[0], b.w[1], b.w[2])})));
            i = h->second + 2;
            continue;
        }
        if (x.t == Node::LOOP) { path.push_back(i); o.push_back(Node::loop(x.a, replace(x.b, path, p, paths, lab))); path.pop_back(); }
        else o.push_back(x);
        i++;
    }
    return seq(std::move(o));
}
// Mersenne twister seeded by an array of one word, 53-bit numbers (the reference uses this generator for its shuffled orders)
struct Rnd {
    u32 m[624]; int k = 624;
    void init(u32 s) { m[0] = s; for (u32 i = 1; i < 624; i++) m[i] = 1812433253u * (m[i - 1] ^ m[i - 1] >> 30) + i; }
    explicit Rnd(u32 seed) {
        init(19650218u);
        u32 i = 1;
        for (int q = 0; q < 624; q++) { m[i] = (m[i] ^ (m[i - 1] ^ m[i - 1] >> 30) * 1664525u) + seed; if (++i >= 624) { m[0] = m[623]; i = 1; } }
        for (int q = 0; q < 623; q++) { m[i] = (m[i] ^ (m[i - 1] ^ m[i - 1] >> 30) * 1566083941u) - i; if (++i >= 624) { m[0] = m[623]; i = 1; } }
        m[0] = 0x80000000u;
    }
    u32 next() {
        if (k >= 624) {
            for (int i = 0; i < 624; i++) { u32 y = (m[i] & 0x80000000u) | (m[(i + 1) % 624] & 0x7fffffffu); m[i] = m[(i + 397) % 624] ^ y >> 1 ^ (y & 1 ? 0x9908b0dfu : 0); }
            k = 0;
        }
        u32 y = m[k++];
        y ^= y >> 11; y ^= y << 7 & 0x9d2c5680u; y ^= y << 15 & 0xefc60000u;
        return y ^ y >> 18;
    }
    double real() { u32 a = next() >> 5, b = next() >> 6; return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0); }
};
Program encode1(const Seq& t0, i64 limit, i64 cap, u32 seed = 0) {
    struct Sub { Seq s; u32 z[3]; };
    Seq t = fix(t0);
    std::vector<Sub> subs;
    for (;;) {
        i64 n = rows(t) + 1;
        for (auto& s : subs) n += rows(s.s) + 1;
        if (n <= limit || subs.size() >= MAXLAB) break;
        Finder f;
        f.cap = cap;
        auto c = f.best(t);
        if (seed) {
            Rnd r(seed * 100 + u32(subs.size()));
            std::vector<std::pair<double, size_t>> o;
            for (size_t i = 0; i < c.size(); i++) o.emplace_back(-double(c[i].gain) * (1 + r.real() * (1 + seed % 3)), i);
            std::stable_sort(o.begin(), o.end(), [](auto& a, auto& b) { return a.first < b.first; });
            std::vector<Piece> d;
            for (auto& q : o) d.push_back(c[q.second]);
            c = std::move(d);
        }
        bool done = false;
        for (size_t i = 0; i < c.size() && i < 40; i++) {
            std::vector<size_t> path;
            Seq u = replace(t, path, c[i], f.paths, u32(subs.size()));
            try { lin(u); } catch (const Broken&) { continue; }
            subs.push_back({c[i].s, {c[i].z[0], c[i].z[1], c[i].z[2]}});
            t = u;
            done = true;
            break;
        }
        if (!done) break;
    }
    Program p;
    const u32 zero[3] = {0, 0, 0};
    for (auto& r : lin(t, 1)) put_row(p.code, r);
    put_row(p.code, subs.empty() ? 0x200 : 0, zero);
    p.labels.assign(20, 0);
    for (size_t k = 0; k < subs.size(); k++) {
        p.labels[k] = u32(p.code.size() / 16);
        auto s = lin(subs[k].s);
        must(s.back().c == 0);
        for (size_t i = 0; i < s.size(); i++) put_row(p.code, s[i], i + 1 == s.size());
        put_row(p.code, k + 1 == subs.size() ? 1u << 28 : 0, subs[k].z);
    }
    if (!same(decode(p.code, p.labels), t0)) throw Refused("loop form the encoder cannot write");   // counts are operands: nothing may be folded or opened
    p.rows = i64(p.code.size() / 16);
    if (p.rows > MAXROW) throw Refused("program too long " + std::to_string(p.rows));
    return p;
}

// ---- decoder
struct Dec {
    std::vector<std::array<u32, 4>> R;
    Words lab;
    [[noreturn]] static void bad(size_t j, const char* m) { fail("program row " + std::to_string(j) + ": " + m); }
    static Node data(u32 sync, const std::array<u32, 4>& d) { return Node::word(sync, d[1] & ~1u, d[2], d[3]); }
    // rows from a until the return / the end of the program; next = row whose data belong to the row behind the call
    Nodes sect(size_t a, bool sub, size_t* next) {
        std::vector<Nodes> st(1);
        std::vector<i64> ns;   // 0 = count not read yet
        size_t j = a;
        i64 over = -1;
        bool fin = false, ret = false;
        while (j < R.size()) {
            const auto& w = R[j];
            const auto& d = over < 0 ? w : R[size_t(over)];
            over = -1;
            const u32 s = w[0];
            const size_t c = s >> 4 & 15;
            int E = int(s >> 9 & 1) + int(s >> 26 & 1);
            const i64 n = i64(s >> 11 & 0x7fff) + 1;
            if (s >> 8 & 1) { if (c <= ns.size()) bad(j, "loop start at an open level"); while (ns.size() < c) { st.emplace_back(); ns.push_back(0); } }
            if (c != ns.size()) bad(j, "level");
            if (s >> 10 & 1) { if (ns.empty() || ns.back()) bad(j, "count without a new level"); ns.back() = n; }
            else if (n != 1) bad(j, "count without B");
            if (E == 1 && c && j + 1 < R.size()) {
                const u32 x = R[j + 1][0];
                if (!(x >> 8 & 1) && (x >> 4 & 15) == c && (x >> 26 & 1) && !(x >> 10 & 1)) E = 0;   // announces the double end of the next row
            }
            st.back().push_back(data(s & 15, d));
            if (s >> 27 & 1) {
                if (E) bad(j, "call and end");
                if (j + 1 >= R.size()) bad(j, "call at the end");
                st.back().push_back(data(0, R[j + 1]));
                size_t nx = 0;
                Nodes b = sect(lab.at((s >> 29) + 8 * (w[1] & 1)), true, &nx);
                over = i64(nx);
                st.back().insert(st.back().end(), b.begin(), b.end());
            }
            for (; E > 0; E--) {
                if (ns.empty()) { fin = true; break; }
                if (!ns.back()) bad(j, "loop without count");
                Seq b = seq(std::move(st.back()));
                st.pop_back();
                st.back().push_back(Node::loop(ns.back(), b));
                ns.pop_back();
            }
            ret = s >> 28 & 1;
            if (ret || fin) break;
            j++;
        }
        if (!ns.empty()) bad(j, "open loops");
        if (j >= R.size() || (sub ? !ret : !fin)) bad(j, "no end");
        if (sub) { if (j + 1 >= R.size()) bad(j, "no row behind the return"); *next = j + 1; }
        return std::move(st[0]);
    }
};
}  // namespace

u8 check_byte(const u8* r) {
    static const Ecc e;
    int s = 0, p = 0;
    for (int b = 0; b < 15; b++) { s ^= e.s[b][r[b]]; p ^= e.p[b][r[b]]; }
    return u8(s | (p ^ (__builtin_popcount(unsigned(s)) & 1)) << 7);
}
Seq decode(const Bytes& code, const Words& labels) {
    Dec d;
    d.lab = labels;
    for (size_t i = 0; i + 16 <= code.size(); i += 16) {
        std::array<u32, 4> w{};
        for (int k = 0; k < 15; k++) w[size_t(k / 4)] |= u32(u8(code[i + size_t(k)])) << 8 * (k % 4);
        d.R.push_back(w);
    }
    return seq(d.sect(0, false, nullptr));
}
Program encode(const Seq& t, i64 limit) {
    std::optional<Program> o;
    std::string why;
    for (i64 cap : {190, 120, 80, 50, 30, 20}) {   // the longest shared piece first, or only pieces up to a cap
        try {
            Program r = encode1(t, limit, cap);
            if (!o || r.rows < o->rows) o = std::move(r);
        } catch (const Refused& e) { why = e.what(); continue; }
        if (o->rows <= limit) break;
    }
    if (!o || o->rows > 480) {   // the greedy choice misled: weighted random orders with fixed seeds
        for (u32 k = 1; k < 25; k++) {
            const i64 caps[3] = {50, 120, 30};
            try {
                Program r = encode1(t, limit, caps[k % 3], k);
                if (!o || r.rows < o->rows) o = std::move(r);
            } catch (const Refused& e) { why = e.what(); continue; } catch (const Broken& e) { why = e.what(); continue; }
            if (o->rows <= 450) break;
        }
    }
    if (!o) throw Refused(why);
    return *o;
}
}  // namespace owncc

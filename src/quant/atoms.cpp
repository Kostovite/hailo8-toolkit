// atoms.cpp: tensors of any rank on c x h x w maps (reference: atoms.py).  Every axis is a list of small factors (atoms); a tensor = a map + which atoms lie on its channels, rows and columns
// + which atoms make up its own axes.  Reshape, Transpose, Squeeze, Unsqueeze, Flatten only rename.  An operation that needs an axis on the channels asks for it: the cheapest chain of data movers is searched
#include "rewrite.hpp"
#include <queue>

namespace oq {
namespace {

using At = std::vector<int>;             // atoms, slowest first
using Axs = std::vector<At>;             // one list per axis
using Want = std::function<bool(const Axs&)>;
constexpr i64 MAPOK = 20 * 512 * 8;      // values (16 bit) a buffer may hold
struct No : Unsupported { using Unsupported::Unsupported; };

At operator+(At a, const At& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
bool sameset(const At& a, const At& b) { return std::set<int>(a.begin(), a.end()) == std::set<int>(b.begin(), b.end()); }
bool inside(const At& a, const At& b) { for (int q : a) if (std::find(b.begin(), b.end(), q) == b.end()) return false; return true; }
At flat(const Axs& A) { At o; for (auto& q : A) o = o + q; return o; }

struct Mv { Str kind; i64 a = 0, b = 0; At p; };
struct Loc { Str t; Axs M, A; };         // map, atoms of c h w, axes of the tensor
struct Score { Str q, k; double mul = 1; bool soft = false, tr = false; };

struct Atoms : Build {
    Graph& g;
    const Vals& V;
    const std::map<Str, Cst>& C;
    const bool free_;
    std::vector<i64> Z;
    std::map<int, At> kids;
    std::map<Str, Loc> R;
    std::map<Str, Score> QK;
    std::set<Str> real_;
    Atoms(Graph& g_, const Vals& V_, const std::map<Str, Cst>& C_, bool f) : g(g_), V(V_), C(C_), free_(f) { mark = "a__"; init = g.init; }

    const Nd* con(const Str& t) const { auto q = C.find(t); return t.empty() || q == C.end() ? nullptr : q->second.get(); }
    Ints dim(const Str& t) const { auto q = V.find(t); if (q == V.end()) throw No("tensor " + t + " has no value"); return q->second.at(0).d; }
    // ---- atoms
    int fresh(i64 n) { Z.push_back(n); return int(Z.size()) - 1; }
    At one(i64 n) { return n > 1 ? At{fresh(n)} : At{}; }
    At ex(const At& L) const { At o; for (int a : L) { auto q = kids.find(a); if (q == kids.end()) o.push_back(a); else o = o + ex(q->second); } return o; }
    Axs ex(const Axs& L) const { Axs o; for (auto& q : L) o.push_back(ex(q)); return o; }
    i64 size(const At& L) const { i64 n = 1; for (int a : ex(L)) n *= Z[size_t(a)]; return n; }
    At split(int a, i64 n) { const At q{fresh(n), 0}; const int b = fresh(Z[size_t(a)] / n); return kids[a] = {q[0], b}; }
    Axs group(const At& L_, const Ints& S) {   // the atoms in order, dealt to axes of sizes S
        const At e = ex(L_);
        std::vector<int> L(e.rbegin(), e.rend());
        Axs o;
        for (i64 n : S) {
            At q;
            while (n > 1) {
                if (L.empty()) throw No("sizes");
                const int a = L.back();
                L.pop_back();
                const i64 z = Z[size_t(a)];
                if (n % z == 0) { q.push_back(a); n /= z; }
                else if (z % n == 0) { const At p = split(a, n); q.push_back(p[0]); L.push_back(p[1]); n = 1; }
                else throw No("sizes " + str(z) + " and " + str(n) + " have no common step");
            }
            o.push_back(q);
        }
        if (!L.empty()) throw No("sizes");
        return o;
    }
    Loc get(const Str& t) {
        if (!R.count(t)) {
            const Ints d = dim(t);
            if (d.size() != 4 || d[0] != 1) throw No(t + ": no map");
            Axs q;
            for (size_t i = 1; i < 4; i++) q.push_back(one(d[i]));
            R[t] = {t, q, {{}, q[0], q[1], q[2]}};
        }
        Loc& l = R[t];
        l.M = ex(l.M); l.A = ex(l.A);
        return l;
    }
    // ---- movers
    template <class F> void moves(const Axs& M, F f) const {
        const At &c = M[0], &h = M[1], &w = M[2];
        const i64 c_ = size(c), h_ = size(h), w_ = size(w);
        auto fits = [&](i64 k_, i64 W, i64 D) { return 2 * k_ * W * std::min<i64>(up(D, 4) * 4, 8) <= MAPOK; };
        auto cutat = [](const At& a, size_t i) { return std::pair<At, At>{At(a.begin(), a.begin() + i64(i)), At(a.begin() + i64(i), a.end())}; };
        f(1., Mv{"cw", 0, 0, {}}, Axs{w, h, c});
        if (fits(up(h_, 4) * 4, w_, c_)) f(2., Mv{"hw", 0, 0, {}}, Axs{c, w, h});
        for (size_t i = 0; i < h.size(); i++) { const auto [a, b] = cutat(h, i); const i64 q = size(b); if (w_ * q % 4 == 0 && fits(q, w_, c_)) f(2., Mv{"merge", q, 0, {}}, Axs{c, a, b + w}); }
        for (size_t i = 1; i <= w.size(); i++) { const auto [a, b] = cutat(w, i); const i64 q = size(a); if (w_ / q % 4 == 0) f(2., Mv{"split", q, 0, {}}, Axs{c, h + a, b}); }
        for (size_t i = 0; i <= h.size(); i++) for (size_t j = 0; j <= w.size(); j++) {
            const auto [h0, h1] = cutat(h, i);
            const auto [w0, w1] = cutat(w, j);
            const i64 a = size(h1), b = size(w1);
            if (a * b > 1 && a * b * c_ <= 1024 && std::max(a, b) <= 16) f(1.5, Mv{"s2d", a, b, {}}, Axs{h1 + w1 + c, h0, w0});
        }
        if (c.size() > 5) return;
        i64 all = 1;
        for (size_t i = 0; i < c.size(); i++) all *= 3;
        for (i64 v = 0; v < all; v++) {
            At p[3];
            i64 q = v, z = all;
            for (int a : c) { z /= 3; p[q / z].push_back(a); q %= z; }
            const i64 y = size(p[1]), x = size(p[2]);
            if (y * x > 1 && w_ * x % 4 == 0 && size(p[0]) % 4 == 0) f(2.5, Mv{"d2s", y, x, p[1] + p[2] + p[0]}, Axs{p[0], h + p[1], w + p[2]});
        }
    }
    std::pair<Str, Axs> go(Str x, const Axs& M, const Want& want) {   // moves map x (atoms M) until want(M)
        struct St { double d; i64 n; Axs a; std::vector<std::pair<Mv, Axs>> path; };
        auto later = [](const St& a, const St& b) { return a.d != b.d ? a.d > b.d : a.n > b.n; };
        std::priority_queue<St, std::vector<St>, decltype(later)> heap(later);
        std::set<Axs> seen;
        i64 n = 0;
        heap.push({0, 0, ex(M), {}});
        while (true) {
            if (heap.empty()) throw No("no chain of moves");
            const St s = heap.top();
            heap.pop();
            if (!seen.insert(s.a).second) continue;
            if (want(s.a)) {
                for (auto& [mv, src] : s.path) x = act(x, mv, src);
                return {x, s.a};
            }
            if (s.path.size() > 5 || seen.size() > 4000) continue;
            moves(s.a, [&](double z, const Mv& mv, const Axs& b) {
                if (seen.count(b)) return;
                St t{s.d + z, ++n, b, s.path};
                t.path.push_back({mv, s.a});
                heap.push(std::move(t));
            });
        }
    }
    Str act(const Str& x, const Mv& m, const Axs& src) {
        if (m.kind == "cw" || m.kind == "hw") return op("Move", {x}, "", {{"kind", as(m.kind)}}, "own");
        if (m.kind == "merge" || m.kind == "split") return op("Move", {x}, "", {{"kind", as(m.kind)}, {"k", ai(m.a)}}, "own");
        if (m.kind == "d2s") return op("Move", {perm(x, src[0], m.p)}, "", {{"kind", as("d2s")}, {"sh", ai(m.a)}, {"sw", ai(m.b)}}, "own");
        const i64 c = size(src[0]), y = m.a, z = m.b;
        Nd K = arr({y * z * c, c, y, z});
        for (i64 p = 0; p < y * z; p++) for (i64 i = 0; i < c; i++) K.v[size_t(((p * c + i) * c + i) * y * z + p)] = 1;
        return conv(x, K, nullptr, {{"strides", aii({y, z})}});
    }
    Ints order(const At& a, const At& b) const {   // places in a list of atoms a of the numbers in the order b
        Ints d, p;
        for (int q : a) d.push_back(Z[size_t(q)]);
        for (int q : b) { const auto f = std::find(a.begin(), a.end(), q); if (f == a.end()) throw No("atoms"); p.push_back(f - a.begin()); }
        if (p.size() != d.size()) throw No("atoms");
        const Ints r = range(0, prod(d));
        const Nd o = turn(arr(d, Vec(r.begin(), r.end())), p);
        return Ints(o.v.begin(), o.v.end());
    }
    Str take(const Str& x, const Ints& idx, i64 c) { Mat K(i64(idx.size()), c); for (i64 i = 0; i < K.r; i++) K[i][idx[size_t(i)]] = 1; return point(x, K); }
    Str perm(const Str& x, const At& a_, const At& b_) { const At a = ex(a_), b = ex(b_); return a == b ? x : take(x, order(a, b), size(a)); }
    std::pair<Str, Axs> on(const Str& t, const At& L_, bool exact = false) {   // tensor t with exactly the atoms L on the channels
        const Loc l = get(t);
        const At L = ex(L_);
        auto [x, M] = go(l.t, l.M, [&](const Axs& a) { return sameset(a[0], L); });
        if (exact) { x = perm(x, M[0], L); M[0] = L; }
        return {x, M};
    }
    std::map<int, int> same(const Str& t, const Axs& A) {   // axes of tensor t in the atoms of A (same sizes): the finer cut of both -> atom of t: atom of A
        const Axs B = get(t).A;
        const size_t r = std::min(A.size(), B.size());
        for (size_t v = 0; v < r; v++) {
            At p = ex(A[v]), q = ex(B[v]);
            if (p.empty() || q.empty()) continue;
            if (size(p) != size(q)) throw No("different sizes");
            for (size_t i = 0; i < p.size(); i++) {
                if (p[i] == q[i]) continue;
                const i64 a = Z[size_t(p[i])], b = Z[size_t(q[i])];
                if (a == b) continue;
                At& w = a % b == 0 ? p : q;
                if (a % b && b % a) throw No("axes cut in different places");
                const At two = split(w[i], std::min(a, b));
                w[i] = two[0];
                w.insert(w.begin() + i64(i) + 1, two[1]);
            }
        }
        const Axs D = get(t).A;
        std::map<int, int> d;
        for (size_t v = 0; v < r; v++) { const At p = ex(A[v]), q = ex(D[v]); if (!p.empty() && !q.empty()) for (size_t i = 0; i < p.size(); i++) d[q.at(i)] = p[i]; }
        return d;
    }
    static Axs named(Axs M, const std::map<int, int>& d) { for (auto& p : M) for (int& q : p) if (auto f = d.find(q); f != d.end()) q = f->second; return M; }
    Nd fixed(const Nd& a_, const Axs& A, const Axs& M) const {   // constant broadcast to the axes A, as a map [1, c, h, w] (1 where it does not change)
        Ints S, d, p;
        for (auto& q : A) S.push_back(size(q));
        Nd a = a_;
        if (a.size() == 1) a.d = {};
        a = bcast(a, S);
        At fl = ex(flat(A)), tg = ex(flat(M));
        for (int q : fl) d.push_back(Z[size_t(q)]);
        for (int q : tg) { const auto f = std::find(fl.begin(), fl.end(), q); if (f == fl.end()) throw No("atoms"); p.push_back(f - fl.begin()); }
        a.d = d;
        a = turn(a, p);
        const Ints whole{1, size(M[0]), size(M[1]), size(M[2])};
        a.d = whole;
        for (size_t i = 1; i < 4; i++) {
            if (a.d[i] == 1) continue;
            i64 in = 1, o = 1;
            for (size_t j = i + 1; j < 4; j++) in *= a.d[j];
            for (size_t j = 0; j < i; j++) o *= a.d[j];
            Nd b = a;
            b.d[i] = 1;
            b.v.clear();
            bool eq = true;
            for (i64 u = 0; u < o; u++) { const auto s = a.v.begin() + u * a.d[i] * in; for (i64 v = 1; v < a.d[i]; v++) eq = eq && std::equal(s, s + in, s + v * in); b.v.insert(b.v.end(), s, s + in); }
            if (eq) a = b;
        }
        if ((a.d[2] != a.d[3] && (a.d[2] == 1 || a.d[3] == 1)) || (a.d[1] == 1 && a.size() > 1)) a = bcast(a, whole);
        return a;
    }
    void put(const Str& y, const Str& x, const Axs& M, const Axs& A) { R[y] = {x, M, A}; }
    void real(const Str& t) {   // output of a tensor in its own order
        if (!R.count(t) || R[t].t == t || real_.count(t)) return;
        const Loc l = get(t);
        real_.insert(t);
        const Ints d = dim(t);
        if (d.size() != 4 || d[0] != 1) throw No(t + ": not a map");
        auto [x, M] = go(l.t, l.M, [&](const Axs& a) { return sameset(a[0], l.A[1]) && a[1] == l.A[2] && a[2] == l.A[3]; });
        op("Identity", {perm(x, M[0], l.A[1])}, t);
        R[t] = {t, {l.A[1], l.A[2], l.A[3]}, l.A};
    }

    // ---- nodes
    void node(const Node& n) {
        const Str &o = n.op, &y = n.out[0];
        Strs I;
        std::vector<const Nd*> nums;
        for (size_t i = 0; i < n.inp.size(); i++) if (!n.inp[i].empty()) { if (!con(n.inp[i])) I.push_back(n.inp[i]); else if (i) nums.push_back(con(n.inp[i])); }
        if (o == "MatMul" && I.size() == 2) return matmul(n);
        if (QK.count(I[0])) return score(n);
        for (auto& t : I) if (QK.count(t)) throw No("product of tokens used otherwise");
        Loc l = get(I[0]);
        const i64 r = i64(l.A.size());
        const At last = l.A.back();
        if (o == "Reshape" || o == "Flatten" || o == "Squeeze" || o == "Unsqueeze" || o == "Identity") { const Axs A = group(flat(l.A), dim(y)); return put(y, l.t, l.M, A); }
        if (o == "Transpose") { Ints p = n.ints("perm"); if (p.empty()) p = range(r - 1, -1, -1); Axs A; for (i64 i : p) A.push_back(l.A[size_t(i)]); return put(y, l.t, l.M, A); }
        if (o == "Split" || o == "Slice" || o == "Gather") return part(n, l, nums);
        const Nd* W_ = n.inp.size() > 1 ? con(n.inp[1]) : nullptr;
        const bool gemm = o == "Gemm";
        if (W_ && W_->d.size() == 2 && ((o == "MatMul") || (gemm && !n.num("transA", 0) && r == 2))) {
            Mat W = gemm ? mul(mat(*W_), n.real("alpha", 1)) : mat(*W_);
            if (!(gemm && n.num("transB", 0))) W = flip(W);
            Vec b(size_t(W.r), 0.);
            if (gemm && n.inp.size() > 2 && !n.inp[2].empty()) { const Vec& v = con(n.inp[2])->v; for (size_t i = 0; i < b.size(); i++) b[i] = v[v.size() == 1 ? 0 : i] * n.real("beta", 1); }
            if (gemm && size(last) != size(l.M[0]) && l.A[0].empty()) {   // Flatten + dense: a window as large as the map
                Ints d{W.r}, p{0};
                for (int q : last) d.push_back(Z[size_t(q)]);
                for (int q : flat(l.M)) p.push_back(1 + (std::find(last.begin(), last.end(), q) - last.begin()));
                Nd K = turn(arr(d, W.v), p);
                K.d = {W.r, size(l.M[0]), size(l.M[1]), size(l.M[2])};
                const At nw{fresh(W.r)};
                return put(y, conv(l.t, K, &b), {nw, {}, {}}, {{}, nw});
            }
            auto [x, M] = on(I[0], last);
            const Ints i = order(last, M[0]);
            Mat K(W.r, W.c);
            for (i64 a = 0; a < W.r; a++) for (i64 c = 0; c < W.c; c++) K[a][c] = W[a][i[size_t(c)]];
            const At nw = one(W.r);
            Axs A = l.A;
            A.back() = nw;
            return put(y, point(x, K, b), {nw, M[1], M[2]}, A);
        }
        const i64 ax_ = n.num("axis", -1);
        if (o == "LayerNormalization" && (ax_ == -1 || ax_ == r - 1)) {
            for (size_t i = 1; i < n.out.size(); i++) if (!n.out[i].empty()) throw No(o);
            auto [x, M] = on(I[0], last, true);
            Strs J = n.inp;
            J[0] = op("Transpose", {x}, "", {{"perm", aii({0, 2, 3, 1})}});
            return put(y, op("Transpose", {op("LayerNormalization", J, "", {{"axis", ai(-1)}, {"epsilon", af(n.real("epsilon", 1e-5))}})}, "", {{"perm", aii({0, 3, 1, 2})}}), M, l.A);
        }
        if (o == "Softmax" || o == "LogSoftmax" || o == "Hardmax") { auto [x, M] = on(I[0], l.A[size_t(mod(ax_, r))]); return put(y, op(o, {x}, "", {{"axis", ai(1)}}), M, l.A); }
        if (o.rfind("Reduce", 0) == 0) {
            Ints ax = n.ints("axes");
            if (ax.empty()) { if (!nums.empty()) for (double v : nums[0]->v) ax.push_back(i64(v)); else ax = range(0, r); }
            std::set<i64> a;
            for (i64 v : ax) a.insert(mod(v, r));
            At L;
            Axs B;
            for (i64 i = 0; i < r; i++) { if (a.count(i)) L = L + l.A[size_t(i)]; if (n.num("keepdims", 1) || !a.count(i)) B.push_back(a.count(i) ? At{} : l.A[size_t(i)]); }
            Str x = l.t;
            Axs M;
            Ints mx{2, 3};
            if (sameset(L, l.M[1] + l.M[2])) M = {l.M[0], {}, {}};
            else { auto [x2, M2] = on(I[0], L); x = x2; M = {{}, M2[1], M2[2]}; mx = {1}; }
            Strs J{x};
            Atts T{{"keepdims", ai(1)}};
            if ((o == "ReduceSum" && g.ops() >= 13) || g.ops() >= 18) J.push_back(cst(list(mx))); else T.push_back({"axes", aii(mx)});
            return put(y, op(o, J, "", T), M, B);
        }
        if (o == "Conv") return convs(n, l);
        if (o == "Concat") return concat(n);
        if (has(UN, o) || has(BI, o)) return elementwise(n, I);
        throw No(o);
    }
    void elementwise(const Node& n, const Strs& I) {
        const Ints S = dim(n.out[0]);
        Str big = I[0];
        for (auto& t : I) if (prod(dim(t)) > prod(dim(big))) big = t;
        Axs A = get(big).A;
        if (dim(big) != S) throw No("spread");
        for (auto& t : I) if (t != big) { if (dim(t).size() != S.size()) throw No("spread"); same(t, A); }
        const Loc l = get(big);
        Strs J;
        for (auto& t : n.inp) {
            if (t.empty()) { J.push_back(t); continue; }
            if (auto a = con(t)) { if (a->size() == 1) { Nd q = *a; q.d = {}; J.push_back(cst(q)); } else J.push_back(cst(fixed(*a, l.A, l.M))); continue; }
            if (t == big) { J.push_back(l.t); continue; }
            const auto d = same(t, l.A);
            const Loc u = get(t);
            const Axs N = named(u.M, d);
            const At h = flat(N);
            Axs tg;
            for (auto& p : l.M) { At q; for (int v : p) if (std::find(h.begin(), h.end(), v) != h.end()) q.push_back(v); tg.push_back(q); }
            if (flat(l.M) != flat(tg)) for (size_t i = 0; i < 3; i++) if (!tg[i].empty() && tg[i] != l.M[i]) throw No("spread");
            auto [x, N2] = go(u.t, N, [&](const Axs& a) { return sameset(a[0], tg[0]) && a[1] == tg[1] && a[2] == tg[2]; });
            J.push_back(perm(x, N2[0], tg[0]));
        }
        put(n.out[0], op(n.op, J, "", n.attr), l.M, l.A);
    }
    void part(const Node& n, const Loc& l, const std::vector<const Nd*>& nums) {   // some places of one axis; the axis lies on the channels, else it goes there
        const i64 r = i64(l.A.size());
        struct J_ { Ints i; bool drop; Str t; };
        std::vector<J_> J;
        i64 a = mod(n.num("axis", 0), r);
        if (n.op == "Gather") {
            Ints i;
            for (double v : nums.at(0)->v) i.push_back(mod(i64(v), std::max<i64>(1, size(l.A[size_t(a)]))));
            J.push_back({i, nums[0]->d.empty(), n.out[0]});
        } else if (n.op == "Split") {
            Ints z = n.ints("split");
            if (z.empty() && !nums.empty()) for (double v : nums[0]->v) z.push_back(i64(v));
            if (z.empty()) z.assign(n.out.size(), size(l.A[size_t(a)]) / i64(n.out.size()));
            i64 p = 0;
            for (size_t k_ = 0; k_ < n.out.size(); k_++) { J.push_back({range(p, p + z.at(k_)), false, n.out[k_]}); p += z[k_]; }
        } else {
            if (nums.size() < 2 || nums[0]->size() != 1 || (nums.size() > 2 && nums[2]->size() != 1)) throw No("Slice of several axes");
            a = nums.size() > 2 ? mod(i64(nums[2]->v[0]), r) : 0;
            const i64 z = size(l.A[size_t(a)]), s = nums.size() > 3 ? i64(nums[3]->v[0]) : 1;
            const double e_ = nums[1]->v[0];
            const bool none = std::fabs(e_) >= std::ldexp(1., 40);
            i64 b = i64(clip(nums[0]->v[0], -1e12, 1e12)), e = none ? 0 : i64(e_);
            if (b < 0) b += z;
            if (e < 0) e += z;
            auto lim = [](i64 v, i64 lo, i64 hi) { return std::min(std::max(v, lo), hi); };
            J.push_back({s > 0 ? range(lim(b, 0, z), none ? z : lim(e, 0, z), s) : range(lim(b, -1, z - 1), none ? -1 : lim(e, -1, z - 1), s), false, n.out[0]});
        }
        const At L = l.A[size_t(a)];
        Str x = l.t;
        Axs M = l.M;
        if (!inside(L, M[0])) std::tie(x, M) = go(x, M, [&](const Axs& q) { return inside(L, q[0]); });
        At ot;
        for (int q : M[0]) if (std::find(L.begin(), L.end(), q) == L.end()) ot.push_back(q);
        const Ints idx = order(M[0], L + ot);
        const i64 c = size(M[0]), w = c / size(L);
        for (auto& [i, drop, t] : J) {
            Ints j;
            for (i64 v : i) j.insert(j.end(), idx.begin() + v * w, idx.begin() + (v + 1) * w);
            const At nw = one(i64(i.size()));
            Axs A;
            for (i64 q = 0; q < r; q++) if (q != a) A.push_back(l.A[size_t(q)]); else if (!drop) A.push_back(nw);
            put(t, take(x, j, c), {nw + ot, M[1], M[2]}, A);
        }
    }
    static Axs without(Axs A, size_t a) { A[a] = {}; return A; }
    void concat(const Node& n) {
        for (auto& t : n.inp) if (con(t)) throw No("join with a constant");
        const Axs A0 = get(n.inp[0]).A;
        const size_t a = size_t(mod(n.num("axis", 0), i64(A0.size())));
        for (size_t i = 1; i < n.inp.size(); i++) same(n.inp[i], without(A0, a));
        const Axs A = get(n.inp[0]).A;
        auto [x, M] = on(n.inp[0], A[a], true);
        Strs J{x};
        i64 tot = size(A[a]);
        const At m1 = M[1], m2 = M[2];
        for (size_t i = 1; i < n.inp.size(); i++) {
            const auto d = same(n.inp[i], without(A, a));
            const Loc u = get(n.inp[i]);
            const At L = u.A[a];
            auto [z, N] = go(u.t, named(u.M, d), [&](const Axs& q) { return sameset(q[0], L) && q[1] == m1 && q[2] == m2; });
            J.push_back(perm(z, N[0], L));
            tot += size(L);
        }
        const At nw{fresh(tot)};
        Axs B = A;
        B[a] = nw;
        put(n.out[0], op("Concat", J, "", {{"axis", ai(1)}}), {nw, m1, m2}, B);
    }
    void convs(const Node& n, const Loc& l) {   // one axis of pixels: along the rows or columns; three axes: the depth joins the channels
        const Nd* W_ = con(n.inp[1]);
        const Str ap = n.text("auto_pad", "NOTSET");
        if (!W_ || (ap != "NOTSET" && !ap.empty()) || !l.A[0].empty()) throw No("Conv");
        const Nd& W = *W_;
        const size_t r = W.d.size() - 2;
        const i64 G = n.num("group", 1);
        const Ints st = n.ints("strides", Ints(r, 1)), d = n.ints("dilations", Ints(r, 1)), p = n.ints("pads", Ints(2 * r, 0)), S = dim(n.out[0]);
        const bool hb = n.inp.size() > 2 && !n.inp[2].empty();
        const Axs& A = l.A;
        if (r == 1) {
            auto [x, M] = go(l.t, l.M, [&](const Axs& a) { return sameset(a[0], A[1]) && (a[1] == A[2] || a[2] == A[2]); });
            x = perm(x, M[0], A[1]);
            const bool w = M[2] == A[2];
            auto f = [&](i64 v, i64 z) { return aii(w ? Ints{z, v} : Ints{v, z}); };
            Nd K = W;
            K.d = w ? Ints{W.d[0], W.d[1], 1, W.d[2]} : Ints{W.d[0], W.d[1], W.d[2], 1};
            Strs J{x, cst(K)};
            if (hb) J.push_back(n.inp[2]);
            const At o = one(S[1]), q = one(S[2]);
            const Str y = op("Conv", J, "", {{"kernel_shape", f(W.d[2], 1)}, {"strides", f(st[0], 1)}, {"dilations", f(d[0], 1)}, {"group", ai(G)}, {"pads", aii(w ? Ints{0, p[0], 0, p[1]} : Ints{p[0], 0, p[1], 0})}});
            return put(n.out[0], y, {o, w ? M[1] : q, w ? q : M[2]}, {{}, o, q});
        }
        if (r != 3 || G != 1) throw No("Conv");
        auto [x, M] = go(l.t, l.M, [&](const Axs& a) { return sameset(a[0], A[1] + A[2]) && a[1] == A[3] && a[2] == A[4]; });
        x = perm(x, M[0], A[1] + A[2]);
        const i64 c = size(A[1]), D = size(A[2]), o = S[1], Do = S[2], kh = W.d[3], kw = W.d[4];
        Nd K = arr({o * Do, c * D, kh, kw});
        for (i64 i = 0; i < Do; i++) for (i64 e = 0; e < W.d[2]; e++) {
            const i64 j = i * st[0] + e * d[0] - p[0];
            if (j < 0 || j >= D) continue;
            for (i64 u = 0; u < o; u++) for (i64 v = 0; v < c; v++) std::copy_n(W.v.begin() + (((u * c + v) * W.d[2] + e) * kh * kw), kh * kw, K.v.begin() + (((u * Do + i) * c * D + v * D + j) * kh * kw));
        }
        Vec B(size_t(o * Do), 0.);
        if (hb) for (i64 u = 0; u < o; u++) for (i64 i = 0; i < Do; i++) B[size_t(u * Do + i)] = con(n.inp[2])->v[size_t(u)];
        Axs N;
        for (size_t i = 1; i < S.size(); i++) N.push_back(one(S[i]));
        put(n.out[0], conv(x, K, &B, {{"strides", aii({st[1], st[2]})}, {"dilations", aii({d[1], d[2]})}, {"pads", aii({p[1], p[2], p[4], p[5]})}}), {N[0] + N[1], N[2], N[3]}, {{}, N[0], N[1], N[2], N[3]});
    }

    // ---- attention
    void matmul(const Node& n) {
        const Str &a = n.inp[0], &b = n.inp[1], &y = n.out[0];
        if (QK.count(a) || QK.count(b)) {
            const bool left = !QK.count(a);
            const Score z = QK[left ? b : a];
            if (!z.soft || z.tr != left) throw No("attention: order of the last product");
            return attend(z, left ? a : b, y, left);
        }
        if (!softmaxed(y)) return product(a, b, y);
        QK[y] = {a, b, 1., false, false};
    }
    bool softmaxed(const Str& t0) const {   // does this product become the scores of an attention?  free: written with plain products at 16 bit instead (the attention layer of the chip has 8 bits)
        if (free_) return false;
        static const std::set<Str> pass{"Mul", "Div", "Transpose", "Dropout", "Identity"};
        Strs todo{t0};
        while (!todo.empty()) {
            const Str t = todo.back();
            todo.pop_back();
            for (auto& n : g.nodes) if (std::find(n.inp.begin(), n.inp.end(), t) != n.inp.end()) { if (n.op == "Softmax") return true; if (has(pass, n.op)) todo.push_back(n.out[0]); }
        }
        return false;
    }
    static Axs swapped(Axs A) { std::swap(A[A.size() - 1], A[A.size() - 2]); return A; }
    void product(const Str& a, const Str& b, const Str& y) {   // [.., n, f] x [.., f, m]: a copied along the columns, b along the rows of an n x m map, product place by place, sum over f
        const Axs A0 = get(a).A;
        const Loc lb = get(b);
        const size_t r = A0.size();
        if (lb.A.size() != r || r < 2) throw No("product of tensors of different rank");
        R["#b"] = {lb.t, lb.M, swapped(lb.A)};
        const auto d = same("#b", without(A0, r - 2));
        const Loc la = get(a), l2 = get("#b");
        Str xa = la.t, xb = l2.t;
        Axs Ma = la.M, Mb = named(l2.M, d);
        At L;
        for (size_t i = 0; i + 2 < r; i++) L = L + la.A[i];
        const At F = la.A[r - 1], W = L + F;
        At An = la.A[r - 2], Bm = l2.A[r - 2];
        if (size(W) * size(Bm) > 2048 || size(Bm) % 4) { std::swap(xa, xb); std::swap(Ma, Mb); std::swap(An, Bm); }   // the longer side on the rows
        const i64 n = size(An), m = size(Bm), G = size(L), f = size(F), c = G * f;
        if (m % 4 || c % 4 || c * m > 2048) throw No("product of two tensors: " + str(c) + " channels x " + str(n) + " x " + str(m));
        std::tie(xa, Ma) = go(xa, Ma, [&](const Axs& q) { return sameset(q[0], W) && q[1] == An && q[2].empty(); });
        xa = perm(xa, Ma[0], W);
        std::tie(xb, Mb) = go(xb, Mb, [&](const Axs& q) { return sameset(q[0], W) && q[1].empty() && q[2] == Bm; });
        xb = perm(xb, Mb[0], W);
        auto T = [&](const Str& x, i64 k_, bool row) { Mat K(k_ * c, c); for (i64 i = 0; i < k_ * c; i++) K[i][i % c] = 1; return op("Move", {point(x, K)}, "", {{"kind", as("d2s")}, {"sh", ai(row ? k_ : 1)}, {"sw", ai(row ? 1 : k_)}}, "own"); };
        for (i64 left = n; left > 1;) {   // rows in steps: a mover holds two input rows with all the copies
            i64 k_ = 0;
            for (i64 v = 2; v <= left; v++) if (left % v == 0 && c * v * m <= 13000) k_ = v;
            if (!k_) throw No("copies of " + str(c) + " channels x " + str(m) + " on " + str(n) + " rows");
            xb = T(xb, k_, true);
            left /= k_;
        }
        const Str p = op("Mul", {T(xa, m, false), xb});
        Mat K(G, G * f);
        for (i64 i = 0; i < G * f; i++) K[i / f][i] = 1;
        Axs A = la.A;
        A[r - 1] = l2.A[r - 2];
        put(y, point(p, K), {L, An, Bm}, A);
    }
    void score(const Node& n) {
        Score z = QK[QK.count(n.inp[0]) ? n.inp[0] : n.inp[1]];
        const Nd* v = nullptr;
        for (auto& t : n.inp) if (!v) v = con(t);
        const i64 r = i64(dim(n.out[0]).size()), ax = n.num("axis", -1);
        Ints sw = range(0, r);
        std::swap(sw[size_t(r - 1)], sw[size_t(r - 2)]);
        if ((n.op == "Mul" || (n.op == "Div" && con(n.inp[1]))) && v && v->size() == 1 && !z.soft) z.mul *= n.op == "Mul" ? v->v[0] : 1 / v->v[0];
        else if (n.op == "Softmax" && (ax == -1 || ax == r - 1) && !z.tr) z.soft = true;
        else if (n.op == "Transpose" && n.ints("perm") == sw) z.tr = !z.tr;
        else if (n.op != "Dropout" && n.op != "Identity") throw No("attention: " + n.op + " on the scores");
        QK[n.out[0]] = z;
    }
    void attend(const Score& z, const Str& v, const Str& y, bool left) {   // softmax(q k) v.  Leading axes (heads, windows) and features on the channels, tokens on the pixels, in the same order for k and v
        Axs Aq = get(z.q).A;
        const size_t r = Aq.size();
        const Loc k0 = get(z.k), v0 = get(v);
        R["#k"] = {k0.t, k0.M, swapped(k0.A)};
        R["#v"] = {v0.t, v0.M, left ? swapped(v0.A) : v0.A};   // both as [.., tokens, features]
        auto lead = [&](bool f) { Axs a = Aq; a[r - 2] = {}; if (!f) a[r - 1] = {}; return a; };
        auto token = [&](const At& t) { Axs a(r); a[r - 2] = t; return a; };
        same("#k", lead(true)); same("#v", lead(false));
        if (size(get("#k").A[r - 2]) != size(Aq[r - 2])) throw No("attention: other number of tokens in k");   // the unit wants one map size for q, k, v
        for (int i = 0; i < 2; i++) { same("#k", token(get(z.q).A[r - 2])); same("#v", token(get("#k").A[r - 2])); }
        Aq = get(z.q).A;
        At L;
        for (size_t i = 0; i + 2 < r; i++) L = L + Aq[i];
        const i64 G = size(L), f = size(Aq[r - 1]), fv = size(get("#v").A[r - 1]);
        auto [xq, Mq] = on(z.q, L + Aq[r - 1], true);
        const auto dk = same("#k", lead(true));
        const Loc lk = get("#k");
        const At tok = ex(lk.A[r - 2]), want = L + Aq[r - 1], tq = ex(Aq[r - 2]);
        std::map<int, int> own;
        if (tq.size() != tok.size()) throw No("attention: tokens cut in different places");
        for (size_t i = 0; i < tq.size(); i++) { if (Z[size_t(tq[i])] != Z[size_t(tok[i])]) throw No("attention: tokens cut in different places"); own[tq[i]] = tok[i]; }
        Axs tg{Mq[1], Mq[2]};
        for (auto& a : tg) for (int& p : a) p = own.at(p);
        auto [xk, Mk] = go(lk.t, named(lk.M, dk), [&](const Axs& a) { return sameset(a[0], want) && a[1] == tg[0] && a[2] == tg[1]; });
        xk = perm(xk, Mk[0], want);
        auto dv = same("#v", lead(false));
        for (auto& [a, b] : same("#v", token(lk.A[r - 2]))) dv[a] = b;
        const Loc lv = get("#v");
        const At fe = ex(lv.A[r - 1]), wv = L + fe;
        auto [xv, Mv] = go(lv.t, named(lv.M, dv), [&](const Axs& a) { return sameset(a[0], wv) && a[1] == tg[0] && a[2] == tg[1]; });
        xv = perm(xv, Mv[0], wv);
        const i64 h = size(Mq[1]), w = size(Mq[2]), n = h * w;
        auto R4 = [&](const Str& x, i64 q) { return op("Reshape", {x, cst(list({1, G, q, n}))}); };
        const Atts sw{{"perm", aii({0, 1, 3, 2})}};
        const Str q4 = op("Transpose", {R4(xq, f)}, "", sw), k4 = R4(xk, f);
        Str t = op("MatMul", {q4, k4});
        t = op("Mul", {t, cst(num(z.mul))});
        t = op("Transpose", {op("Softmax", {t}, "", {{"axis", ai(-1)}})}, "", sw);
        const Str o = op("MatMul", {R4(xv, fv), t});
        Axs A = Aq;
        A[r - 1] = fe;
        put(y, op("Reshape", {o, cst(list({1, G * fv, h, w}))}), {wv, Mq[1], Mq[2]}, left ? swapped(A) : A);
    }

    // ---- the graph
    void run() {
        auto map4 = [&](const Str& t) { auto q = V.find(t); return q != V.end() && q->second[0].d.size() == 4 && q->second[0].d[0] == 1; };
        for (auto& n : g.nodes) {
            Strs I;
            bool fixed_ = true, four = true, plain = true, score_ = false;
            for (auto& t : n.inp) if (!t.empty() && !con(t)) I.push_back(t);
            for (auto& t : n.out) if (!t.empty()) { fixed_ &= con(t) != nullptr; four &= map4(t); }
            if (I.empty() || fixed_) { out.push_back(n); continue; }
            for (auto& t : I) { four &= map4(t); plain &= map4(t) && (!R.count(t) || R[t].t == t); score_ |= QK.count(t) > 0; }
            const bool two = (n.op == "MatMul" && I.size() == 2) || score_;
            if (plain && four && !two && n.op != "Transpose" && n.op != "Reshape") { out.push_back(n); continue; }
            static const std::set<Str> here{"Reshape", "Transpose", "Identity", "Concat"};
            if (four && !two && !has(UN, n.op) && !has(BI, n.op) && !has(here, n.op)) {   // a layer for maps: its inputs in their own order
                for (auto& t : I) real(t);
                out.push_back(n);
                continue;
            }
            node(n);
        }
        for (auto& o : g.out) real(o.name);
        prune(g, out, init);
    }
};

}  // namespace

void atoms(Graph& g, const Vals& V, const std::map<Str, Cst>& C, bool f) { Atoms(g, V, C, f).run(); }

}  // namespace oq

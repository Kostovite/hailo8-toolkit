#include <memory>
#include "quant.hpp"
#include <chrono>
#include <cstdlib>
#include <exception>
#include <optional>
#include <set>

namespace oq {
namespace {

const std::set<Str> WORK{"conv", "dw", "ew_add"}, MOVE{"maxpool", "concat", "resize", "shuffle", "s2d", "d2s", "bcast", "tokens", "omove"}, NARROW{"s2d", "d2s", "mul", "attn"};
constexpr double PRODVAR[5] = {0., .125, .094, .086, .084};
size_t sz(i64 v) { return size_t(v); }

bool factor_ok(const Vec& b, double need, i64 f) {
    (void)need;
    for (double v : b) {
        const i64 a = std::llabs(lrint2(v / double(f)));
        if ((a >> 8) * (f & 255) + (a & 255) * (f >> 8) + (((a & 255) * (f & 255)) >> 8) >= 65536) return false;
    }
    return true;
}

struct Slopes { double l = 1, r = 1; };
Slopes slopes(const Fn* f) { return f ? Slopes{-(*f)(-1.), (*f)(1.)} : Slopes{}; }

struct Form { Vec s; i64 z = 0; bool wide = false; };  // value = s[c] * (code - z)
struct In { Str name; const IMap* X; const Form* t; };

struct Quantizer {
    Opt o;
    Net net;
    Bits given;
    Log log;
    Maps F, Z;
    std::map<Str, int> B, M;
    std::map<Str, bool> wide, one, host;
    std::map<Str, Str> root;
    std::map<std::pair<Str, bool>, i64> zp;
    std::map<Str, i64> tie;
    std::map<Str, Vec> G, Gz;
    std::map<Str, IMap> X;
    std::map<Str, Form> t;
    IntNet q;

    std::vector<Str> names() const { std::vector<Str> k; for (auto& x : net.L) k.push_back(x.name); return k; }

    Quantizer(const Net& n, const FMap& calib, const Bits& bits, const Opt& opt, bool only_gains = false) : o(opt), net(n), given(bits) {
        if (only_gains) { forward(net, calib, F, &Z); gains(); return; }
        for (auto& x : net.L) {
            if (WORK.count(x.op)) B[x.name] = only16(x) || (o.small16 && x.op == "conv" && x.h == 1 && x.w == 1) ? 16 : bits(x.name);
            if (x.op == "mul") M[x.name] = bits(x.name);
        }
        wideadd();
        if (o.small16) repack();
        for (auto& x : net.L) {
            const Str full = "_full";
            const bool filled = x.name.size() > 5 && x.name.compare(x.name.size() - 5, 5, full) == 0;
            if (filled || (B.count(x.name) && far(x)) || x.sign) B[x.name] = 8;
        }
        const bool prof = std::getenv("OQ_PROFILE") != nullptr;
        auto clk = [] { return std::chrono::steady_clock::now(); };
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        auto t0 = clk();
        forward(net, calib, F, &Z);
        auto t1 = clk();
        for (auto& x : net.L)
            if (x.op == "attn") {
                Layer& y = net.at(x.inp[1]);
                FMap& f = F[y.name];
                Vec lo(sz(f.c), INF), hi(sz(f.c), -INF);
                for (i64 p = 0; p < f.px(); p++) for (i64 c = 0; c < f.c; c++) lo[sz(c)] = std::min(lo[sz(c)], double(f.at(p)[c])), hi[sz(c)] = std::max(hi[sz(c)], double(f.at(p)[c]));
                for (i64 c = 0; c < f.c; c++) {
                    const double m = (lo[sz(c)] + hi[sz(c)]) / 2;
                    y.b[sz(c)] -= m;
                    for (i64 p = 0; p < f.px(); p++) f.at(p)[c] = float(double(f.at(p)[c]) - m);
                }
                Z[y.name] = f;
            }
        gains();
        auto t2 = clk();
        forms();
        auto t3 = clk();
        if (prof) std::fprintf(stderr, "[OQ_PROFILE] forward=%.1f ms  gains=%.1f ms  forms=%.1f ms\n", ms(t0, t1), ms(t1, t2), ms(t2, t3));
        q.name = net.name;
    }

    void wideadd() {  // 16-bit add = join + 1x1 convolution with two diagonals
        std::vector<Layer> L;
        for (Layer x : net.L) {
            if (x.op == "ew_add" && B[x.name] == 16) {
                Layer c = x;
                c.name = x.name + "_cat", c.op = "concat", c.act = nullptr, c.c = c.o = 2 * x.c, c.t.clear();
                L.push_back(c);
                const i64 n = x.o;
                x.op = "conv", x.inp = {c.name}, x.c = x.ci = 2 * x.c, x.b.assign(sz(n), 0.), x.W.assign(sz(2 * n * n), 0.);
                for (i64 i = 0; i < 2 * n; i++) x.W[sz(i * n + i % n)] = 1;
            }
            L.push_back(x);
        }
        net.L = std::move(L);
    }

    bool mul16(const Layer& x) const { const auto i = M.find(x.name); return x.op == "mul" && i != M.end() && i->second == 16; }

    // surely 8 channels (16 bit: 4) per word all the way from a mean: means and plain layers on 1 x 1 maps with one width in and out
    bool packed(const Str& k, int w) const {
        const Layer& x = net.at(k);
        if (x.op == "gap") return w == 16;
        const auto i = B.find(k);
        return x.op == "conv" && x.h == 1 && x.w == 1 && i != B.end() && i->second == w && packed(x.inp[0], w);
    }
    // a layer on a 1 x 1 map whose result is spread over a map writes one channel per word, the spreading needs full words: a mean over that one pixel packs it without any loss
    void repack() {
        std::vector<Layer> L;
        for (Layer x : net.L) {
            if (x.op == "bcast") {
                int w = 8;
                for (auto* y : net.readers(x.name)) if (mul16(*y)) w = 16;
                if (!packed(x.inp[0], w)) {
                    Layer y;
                    y.name = x.name + "_pack", y.op = "gap", y.t = x.inp[0] + "_pack", y.inp = {x.inp[0]}, y.h = y.w = y.ho = y.wo = 1, y.c = y.o = x.c, y.pack = w;
                    x.inp = {y.name};
                    L.push_back(y);
                }
            }
            L.push_back(x);
        }
        net.L = std::move(L);
    }

    static Mat rows(const FMap& a, const Ints& idx) {
        Mat y(i64(idx.size()), a.c);
        for (size_t i = 0; i < idx.size(); i++) for (i64 c = 0; c < a.c; c++) y[i64(i)][c] = double(a.at(idx[i])[c]);
        return y;
    }
    static Mat rows(const IMap& a, const Ints& idx) {
        Mat y(i64(idx.size()), a.c);
        for (size_t i = 0; i < idx.size(); i++) for (i64 c = 0; c < a.c; c++) y[i64(i)][c] = double(a.at(idx[i])[c]);
        return y;
    }
    static Vec sq(const FMap& f) {  // mean square per channel
        Vec s(sz(f.c), 0.);
        for (i64 p = 0; p < f.px(); p++) for (i64 c = 0; c < f.c; c++) s[sz(c)] += double(f.at(p)[c]) * double(f.at(p)[c]);
        for (auto& v : s) v /= double(f.px());
        return s;
    }

    void gains() {
        for (auto& x : net.L) G[x.name].assign(sz(x.o), 0.);
        for (auto& k : net.outputs) {
            const double m = 1 / std::max(mean(sq(F[k])), 1e-12) / double(net.at(k).o);
            for (auto& v : G[k]) v += m;
        }
        for (size_t at = net.L.size(); at-- > 0;) {
            const Layer& x = net.L[at];
            const Str& k = x.name;
            const Vec g = G[k];
            if (WORK.count(x.op)) {
                Vec d2(sz(x.o), 1.);
                if (x.act) {
                    const FMap& a = Z[k];
                    const Mat z = rows(a, sample(a.px(), 1024));
                    for (i64 c = 0; c < x.o; c++) {
                        Vec v(sz(z.r)), u(sz(z.r));
                        for (i64 i = 0; i < z.r; i++) v[sz(i)] = z[i][c];
                        const double h = dev(v) * .02 + 1e-6;
                        for (auto& p : v) p += h;
                        const Vec hi = (*x.act)(v);
                        for (i64 i = 0; i < z.r; i++) v[sz(i)] = z[i][c] - h;
                        const Vec lo = (*x.act)(v);
                        for (size_t i = 0; i < v.size(); i++) { const double p = (hi[i] - lo[i]) / (2 * h); u[i] = p * p; }
                        d2[sz(c)] = mean(u) + 1e-4;
                    }
                }
                Vec gz(sz(x.o));
                for (size_t c = 0; c < gz.size(); c++) gz[c] = g[c] * d2[c];
                Gz[k] = gz;
                if (x.op == "ew_add") { for (auto& a : x.inp) for (size_t c = 0; c < gz.size(); c++) G[a][c] += gz[c]; continue; }
                Vec& a = G[x.inp[0]];
                const i64 grp = x.c / x.ci, co = x.o / grp;
                for (i64 h = 0; h < grp; h++)
                    for (i64 i = 0; i < x.ci; i++) {
                        double s = 0;
                        for (i64 c = h * co; c < h * co + co; c++) {
                            double w = 0;
                            for (i64 p = 0; p < x.k * x.k; p++) { const double v = x.W[sz((p * x.ci + i) * x.o + c)]; w += v * v; }
                            s += w * gz[sz(c)];
                        }
                        a[sz(h * x.ci + i)] += s;
                    }
            } else if (x.op == "concat") {
                size_t p = 0;
                for (auto& a : x.inp) for (auto& v : G[a]) v += g[p++];
            } else if (x.op == "shuffle") {
                const Ints p = perm(x);
                for (size_t c = 0; c < g.size(); c++) G[x.inp[0]][sz(p[c])] += g[c];
            } else if (x.op == "omove" && x.c != x.o) {
                const double s = psum(g) / double(x.c);
                for (auto& v : G[x.inp[0]]) v += s;
            } else if (x.op == "s2d") {
                const i64 n = x.s * x.s;
                for (i64 c = 0; c < x.o; c++) G[x.inp[0]][sz(c / n)] += g[sz(c)];
            } else if (x.op == "d2s") {
                const i64 n = x.s * x.s;
                for (i64 c = 0; c < x.c; c++) G[x.inp[0]][sz(c)] += g[sz(c / n)] / double(n);
            } else if (x.op == "attn") {
                const FMap &a = F[x.inp[0]], &b = F[x.inp[1]], &y = F[k];
                const Heads qh = heads(a, x.groups), kh = heads(b, x.groups), v = heads(F[x.inp[2]], x.groups), p = softmax(x, qh, kh);
                for (i64 h = 0; h < p.g; h++) {
                    double s = 0;
                    for (i64 i = 0; i < p.n; i++) for (i64 u = 0; u < p.T; u++) for (i64 j = 0; j < p.f; j++) { const double e = p.at(i, h, u)[j]; s += e * e; }
                    s /= double(p.n * p.T);
                    for (i64 j = 0; j < v.f; j++) G[x.inp[2]][sz(h * v.f + j)] += g[sz(h * v.f + j)] * s;
                }
                for (int w = 0; w < 2; w++) {
                    Map<double> I[2];
                    for (int j = 0; j < 2; j++) { const FMap& f = j ? b : a; I[j] = Map<double>(f.n, f.h, f.w, f.c); std::copy(f.v.begin(), f.v.end(), I[j].v.begin()); }
                    double m = 0;  // spread in 32 bits, as stored
                    const FMap& f = w ? b : a;
                    m = float32_std(f);
                    const double d = m * .02 + 1e-9;
                    for (size_t i = 0; i < I[w].v.size(); i++) I[w].v[i] += d * double(1 - 2 * (bits(i64(i)) & 1));
                    const Heads r = softmax(x, heads(I[0], x.groups), heads(I[1], x.groups));
                    Vec e(sz(x.o), 0.);
                    for (i64 i = 0; i < r.n; i++) for (i64 h = 0; h < r.g; h++) for (i64 u = 0; u < r.T; u++) for (i64 j = 0; j < v.f; j++) {
                        double s = 0;
                        for (i64 z = 0; z < v.T; z++) s += r.at(i, h, u)[z] * v.at(i, h, z)[j];
                        const double c = s - double(y.at(i * x.w + u)[h * v.f + j]);
                        e[sz(h * v.f + j)] += c * c;
                    }
                    double s = 0;
                    for (size_t c = 0; c < e.size(); c++) s += e[c] / double(r.n * r.T) * g[c];
                    Vec& to = G[x.inp[sz(w)]];
                    const double add = s / (d * d) / double(to.size());
                    for (auto& c : to) c += add;
                }
            } else if (x.op == "gap") {
                for (size_t c = 0; c < g.size(); c++) G[x.inp[0]][c] += g[c] * (1 / double(x.h * x.w) + .02);
            } else if (x.op == "mul") {
                for (int j = 0; j < 2; j++) { const Vec s = sq(F[x.inp[sz(1 - j)]]); for (size_t c = 0; c < g.size(); c++) G[x.inp[sz(j)]][c] += g[c] * s[c]; }
            } else if (!x.inp.empty()) for (size_t c = 0; c < g.size(); c++) G[x.inp[0]][c] += g[c];
        }
        if (!o.gains)
            for (auto& [k, g] : G) {
                g = sq(F[k]);
                for (auto& v : g) v = 1 / std::max(v, 1e-12);
                if (Gz.count(k)) { Gz[k] = sq(Z[k]); for (auto& v : Gz[k]) v = 1 / std::max(v, 1e-12); }
            }
    }

    static double dev(const Vec& v) {
        const double m = mean(v);
        Vec u(v.size());
        for (size_t i = 0; i < v.size(); i++) u[i] = (v[i] - m) * (v[i] - m);
        return std::sqrt(mean(u));
    }
    static double float32_std(const FMap& f) { return dev(Vec(f.v.begin(), f.v.end())); }

    // ---------------------------------------------- widths, zero points
    i64 tie_of(const Str& k) const {
        i64 m = 1;
        for (auto* y : net.readers(k)) if (y->op == "d2s") m = std::max(m, y->s * y->s * tie_of(y->name));
        return m;
    }

    void forms() {
        std::map<Str, Str> up;
        const auto N = names();
        for (size_t i = N.size(); i-- > 0;) {
            const Layer& x = net.at(N[i]);
            bool w = (B.count(x.name) && B[x.name] == 16) || mul16(x);
            if (o.out >= 2 && net.is_output(x.name) && x.op != "input") w = true;
            for (auto* y : net.readers(x.name)) w = w || mul16(*y) || (!NARROW.count(y->op) && (MOVE.count(y->op) || y->op == "gap" ? wide[y->name] : B.count(y->name) && B[y->name] == 16));
            wide[x.name] = x.op == "omove" || (x.op == "gap" && o.small16 && x.pack == 16) || ((!NARROW.count(x.op) || mul16(x)) && !far(x) && w);
        }
        for (auto& x : net.L)
            if (MOVE.count(x.op) && !NARROW.count(x.op) && net.is_output(x.name)) {
                bool all = true;
                for (auto& a : x.inp) all = all && wide[a];
                if (all) wide[x.name] = true;
            }
        for (auto& x : net.L) if (x.op == "input") wide[x.name] = false;
        const std::function<Str(Str)> find = [&](Str k) { while (up.count(k) && up[k] != k) k = up[k]; return k; };
        for (auto& x : net.L) one[x.name] = (net.is_output(x.name) && int(o.out) % 2 == 0) || (B.count(x.name) && x.act && !x.act->homog);
        for (auto& x : net.L) if (x.op == "input") one[x.name] = true;
        for (auto& x : net.L) if (x.op == "attn") for (int j = 0; j < 2; j++) one[x.inp[sz(j)]] = host[x.inp[sz(j)]] = true;
        for (size_t i = N.size(); i-- > 0;) {
            const Layer& x = net.at(N[i]);
            const bool h = net.is_output(x.name) || host[x.name];
            if (MOVE.count(x.op)) { for (auto& a : x.inp) { up[find(a)] = find(x.name); if (h || (x.op == "omove" && (x.mv.kind == "cw" || x.mv.kind == "d2s"))) one[a] = host[a] = true; } }
            else if (x.op == "gap" || x.op == "mul" || x.op == "attn") { if (h) for (auto& a : x.inp) one[a] = host[a] = true; }
        }
        for (auto& k : N) host[k] = net.is_output(k) || host[k], root[k] = find(k), tie[k] = tie_of(k);
    }

    void tied(const Str& k, Vec& v) const {
        const size_t n = sz(tie.at(k));
        if (n == 1) return;
        for (size_t i = 0; i < v.size(); i += n) { const double m = *std::max_element(v.begin() + i64(i), v.begin() + i64(i + n)); std::fill_n(v.begin() + i64(i), n, m); }
    }

    i64 zero(const Str& k) {
        if (net.at(k).sign) return 0;
        const Str r = root[k];
        const auto key = std::make_pair(r, bool(wide[k]));
        if (zp.count(key)) return zp[key];
        const i64 top = wide[k] ? 32767 : 255;
        std::vector<Str> S;
        for (auto& x : net.L) if (root[x.name] == r && !MOVE.count(x.op)) S.push_back(x.name);
        for (auto& a : S) if (net.at(a).op == "input" && a != k) return zp[key] = t[a].z * (wide[k] ? 128 : 1);   // joined inputs have one step and zero point (see run)
        for (auto& a : S) if (net.at(a).plus) return zp[key] = 0;
        if (wide[k]) for (auto& x : net.L) if (root[x.name] == r && !wide[x.name]) return zp[key] = zero(x.name) * 128;
        Vec lo, hi, g;
        for (auto& a : S) {
            const FMap& f = F[a];
            const Mat m = rows(f, sample(f.px(), 200000));
            Vec l(sz(f.c)), h(sz(f.c));
#pragma omp parallel for schedule(static)
            for (i64 c = 0; c < f.c; c++) {
                Vec p(sz(m.r));
                for (i64 i = 0; i < m.r; i++) p[sz(i)] = m[i][c];
                if (o.clip && !wide[k]) {
                    const i64 n = m.r, j = n / 2000;
                    std::nth_element(p.begin(), p.begin() + j, p.end());
                    const double q0 = p[sz(j)], a0 = *std::min_element(p.begin(), p.begin() + j + 1);
                    std::nth_element(p.begin(), p.begin() + (n - 1 - j), p.end());
                    const double q1 = p[sz(n - 1 - j)], a1 = *std::max_element(p.begin() + (n - 1 - j), p.end());
                    l[sz(c)] = (std::min(q0, 0.) + std::min(a0, 0.)) / 2, h[sz(c)] = (std::max(q1, 0.) + std::max(a1, 0.)) / 2;
                } else l[sz(c)] = minv(p), h[sz(c)] = maxv(p);
                l[sz(c)] = std::min(l[sz(c)], 0.), h[sz(c)] = std::max(h[sz(c)], 0.);
            }
            if (one[a]) lo.push_back(minv(l)), hi.push_back(maxv(h)), g.push_back(psum(G[a]));
            else lo.insert(lo.end(), l.begin(), l.end()), hi.insert(hi.end(), h.begin(), h.end()), g.insert(g.end(), G[a].begin(), G[a].end());
        }
        if (minv(lo) >= -1e-9 * std::max(maxv(hi), 1e-30)) return zp[key] = 0;
        const double gm = 1e-30 * maxv(g);
        double best = INF;
        i64 z = 0, last = -1;
        bool first = true;
        for (double v : linspace(0, double(top), 256)) {
            const i64 c = lrint2(v);
            if (c == last) continue;
            last = c;
            double s2 = 0;
            for (size_t i = 0; i < lo.size(); i++) {
                const double s = std::max(lo[i] < 0 ? -lo[i] / double(c) : 0., hi[i] > 0 ? hi[i] / double(top - c) : 0.);
                s2 += std::isfinite(s) ? (g[i] + gm) * s * s : INF;
            }
            if (first || s2 < best) best = s2, z = c, first = false;
        }
        return zp[key] = z;
    }

    // ---------------------------------------------- steps
    struct Curve { Vec s0; int i0; Mat E; int n() const { return int(E.c); } double at(int j) const { return p2((i0 + j) / 8.); } };

    Curve out_curve(const Str& k, const Mat& y, i64 z, i64 top, bool single) const {
        const FMap& f = F.at(k);
        const i64 C = y.c;
        Vec lo(sz(C), 0.), hi(sz(C), 0.), s0(sz(C));
        for (i64 p = 0; p < f.px(); p++) for (i64 c = 0; c < C; c++) lo[sz(c)] = std::min(lo[sz(c)], double(f.at(p)[c])), hi[sz(c)] = std::max(hi[sz(c)], double(f.at(p)[c]));
        for (size_t c = 0; c < s0.size(); c++) s0[c] = std::max(lo[c] < 0 && z ? -lo[c] / double(z) : 0., hi[c] > 0 ? hi[c] / double(std::max<i64>(top - z, 1)) : 0.);
        const double m = 1e-6 * std::max(maxv(s0), 1e-12);
        for (auto& v : s0) v = std::max(v, m);
        if (single) std::fill(s0.begin(), s0.end(), maxv(s0)); else tied(k, s0);
        const bool cl = o.clip && top == 255;
        Curve r;
        r.i0 = cl ? -12 : 0;
        r.E = Mat(C, 49 - r.i0);
#pragma omp parallel for schedule(static)
        for (i64 c = 0; c < C; c++) {
            Vec e(sz(y.r));
            for (int j = 0; j < r.n(); j++) {
                const double u = r.at(j), s = s0[sz(c)] * u;
                if (cl && u < 4) {
                    for (i64 i = 0; i < y.r; i++) { const double v = y[i][c], d = (clip(rint2(v / s) + double(z), 0, double(top)) - double(z)) * s - v; e[sz(i)] = d * d; }
                    r.E[c][j] = mean(e);
                } else r.E[c][j] = s * s / 12;
            }
        }
        if (top > 255) { const double v = o.floor * maxv(s0); for (auto& s : s0) s = std::max(s, v) * o.wide; }
        r.s0 = std::move(s0);
        return r;
    }

    void store(const Str& n, Q x, Form f, const std::vector<const IMap*>& in) {
        const i64 c = i64(f.s.size());
        Vec s(f.s);
        for (auto& v : s) v = double(float(v));
        x.P["layer_params/output_scales"] = arr('f', {1, c}, s);
        x.P["layer_params/output_zero_points"] = arr('f', {1, c}, Vec(sz(c), double(f.z)));
        if (!x.P.count("zero_point_out")) x.P["zero_point_out"] = num(double(f.z));
        x.name = n;
        IMap y = one_(x, in);
        q.L.push_back(std::move(x));
        t[n] = std::move(f);
        X[n] = std::move(y);
    }
    static IMap one_(const Q& x, const std::vector<const IMap*>& in) { return oq::one(x, in); }

    In tensor(const Str& a, bool to16) {
        if (t.at(a).wide == to16) return {a, &X.at(a), &t.at(a)};
        const Str n = a + (to16 ? "_to16" : "_to8");
        if (!q.find(n)) {
            const Layer& x = net.at(a);
            const Form f = t.at(a);
            Q y;
            y.op = "activation", y.h = y.ho = x.ho, y.w = y.wo = x.wo, y.c = y.o = x.o, y.cs = {x.o}, y.inp = {a}, y.act = "linear";
            Form u;
            if (to16) {
                y.bits = "a8_w8_a16";
                u = {f.s, f.z * 128, true};
                for (auto& s : u.s) s /= 128;
                y.P = {{"kernel", arr('b', {1, 1, x.o, 1}, Vec(sz(x.o), 64.))}, {"bias", arr('i', {x.o}, Vec(sz(x.o), 0.))}, {"bias_factor", num(0)}, {"bias_feed_repeat", num(1)}, {"zero_point_in", num(0)}, {"zero_point_out", num(double(u.z))}, {"output_stage/mult_shift", num(1)}};
                constants(y.P, {{}, {512}, {1}, {0}}, false);
            } else {
                y.bits = "a16_w16_a8";
                const auto low = zp.find({root[a], false});  // joined with an 8-bit tensor: exactly its zero point (z / 128.5 would be one off from 129 on)
                const i64 z = low != zp.end() ? low->second : f.z ? i64(clip(rint2(double(f.z) / 32767 * 255), 0, 255)) : 0;
                const FMap& v = F.at(a);
                const Mat m = rows(v, sample(v.px(), 4096));
                double hi = -INF, lo = INF;
                {
                    Vec h(sz(v.c), -INF), l(sz(v.c), INF);
                    for (i64 p = 0; p < v.px(); p++) for (i64 c = 0; c < v.c; c++) h[sz(c)] = std::max(h[sz(c)], double(v.at(p)[c])), l[sz(c)] = std::min(l[sz(c)], double(v.at(p)[c]));
                    for (size_t c = 0; c < h.size(); c++) hi = std::max(hi, h[c] / f.s[c]), lo = std::min(lo, l[c] / f.s[c]);
                }
                const double r0 = std::max({hi / double(255 - z), z ? -lo / double(z) : 0., 1e-9});
                const Unit U = unit("a16_w16_a8");
                double best = INF;
                bool first = true;
                std::pair<i64, i64> me;
                for (int i = o.clip ? -10 : 0; i < 3; i++) {
                    const auto w = mant(32767. / 32767 * 1024 / (r0 * p2(i / 16.)) / 32767, U);
                    const double r = 1024 / (double(w.first) / p2(double(w.second + 11)) * 32767);
                    double c = 0;
                    Vec e(sz(m.r)), s(f.s);
                    for (i64 j = 0; j < m.c; j++) {
                        const double g = f.s[sz(j)] * r;
                        for (i64 p = 0; p < m.r; p++) { const double d = (clip(rint2(m[p][j] / g) + double(z), 0, 255) - double(z)) * g - m[p][j]; e[sz(p)] = d * d; }
                        c += mean(e) * G.at(a)[sz(j)];
                        s[sz(j)] = g;
                    }
                    if (first || c < best) best = c, me = w, u.s = s, first = false;
                }
                u.z = z;
                y.P = {{"kernel", arr('h', {1, 1, x.o, 1}, Vec(sz(x.o), 32767.))}, {"bias", arr('i', {x.o}, Vec(sz(x.o), f.z ? -32767. : 0.))}, {"bias_factor", num(double(f.z))}, {"bias_feed_repeat", num(1)}, {"zero_point_in", num(double(f.z))}, {"zero_point_out", num(double(z))}, {"zp_kernel", num(0)}, {"output_stage/mult_shift", num(0)}};
                constants(y.P, {{}, {me.first}, {me.second}, {z * 1024}}, true);
            }
            store(n, y, u, {&X.at(a)});
        }
        return {n, &X.at(n), &t.at(n)};
    }

    static double at_step(const Curve& E, i64 c, double AR) {
        const double pos = std::log2(AR / E.s0[sz(c)]) * 8 - E.i0;
        const int n = E.n();
        if (pos < 0) return INF;
        if (pos > n - 1) return AR * AR / 12;
        const int j = std::min(std::max(int(std::floor(pos)), 0), n - 2);
        const double u = clip(pos - j, 0, 1);
        return E.E[c][j] * (1 - u) + E.E[c][j + 1] * u;
    }

    struct Steps { double v; int s; double R; Vec A; };
    Steps search(const Curve& E, const std::map<int, Mat>& Ew, const Vec& g, const Vec& gz, const std::map<int, Vec>& need, const Vec& nz, bool w16, i64 tie_, int small) const {
        const i64 c = i64(g.size());
        constexpr int J = 57;
        std::optional<Steps> best;
        for (auto& [s, nd] : need) {
            const int lo = (w16 ? -3 : 0) - small, hi = w16 ? 26 : 9;
            std::vector<Steps> all(sz((hi - lo) * 8));
            const Mat& W = Ew.at(s);
            const Vec& ND = nd;
            const int S = s;
#pragma omp parallel for schedule(static)
            for (size_t r = 0; r < all.size(); r++) {
                const double R = p2(lo + double(r) * .125);
                Mat cost(c, J);
                for (i64 i = 0; i < c; i++)
                    for (int j = 0; j < J; j++) {
                        const double A = ND[sz(i)] * p2(j / 8.), e0 = at_step(E, i, A * R), w = w16 ? W[i][j] : W[i][j] + PRODVAR[S] * nz[sz(i)] * A * A;
                        const double v = g[sz(i)] * e0 + gz[sz(i)] * w;
                        cost[i][j] = std::isfinite(e0) && std::isfinite(w) ? v : INF;
                    }
                if (tie_ > 1)
                    for (i64 i = 0; i < c; i += tie_)
                        for (int j = 0; j < J; j++) { double v = 0; for (i64 q = i; q < i + tie_; q++) v += cost[q][j]; for (i64 q = i; q < i + tie_; q++) cost[q][j] = v / double(tie_); }
                Vec v(sz(c)), A(sz(c));
                for (i64 i = 0; i < c; i++) { const i64 m = std::min_element(cost[i], cost[i] + J) - cost[i]; v[sz(i)] = cost[i][m]; A[sz(i)] = ND[sz(i)] * p2(double(m) / 8); }
                all[r] = {psum(v), S, R, A};
            }
            for (auto& a : all) if (std::isfinite(a.v) && (!best || a.v < best->v)) best = std::move(a);
        }
        if (!best) {   // channels that are 0 everywhere: any step is right, so they take one that fits the others
            auto median = [](Vec v) { std::sort(v.begin(), v.end()); const size_t n = v.size(); return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2; };
            Vec r(sz(c), 0.);
            for (auto& [s, nd] : need) for (i64 i = 0; i < c; i++) r[sz(i)] = std::max(r[sz(i)], nd[sz(i)] / E.s0[sz(i)]);
            const double lim = 1e-3 * median(r); std::vector<char> dead(sz(c)); i64 nd_ = 0;
            for (i64 i = 0; i < c; i++) nd_ += dead[sz(i)] = r[sz(i)] < lim;
            if (!nd_ || nd_ == c) throw Unsupported("no steps found for a layer");
            std::map<int, Vec> need2 = need;
            for (auto& [s, nd] : need2) {
                Vec live; for (i64 i = 0; i < c; i++) if (!dead[sz(i)]) live.push_back(nd[sz(i)] / E.s0[sz(i)]);
                const double m = median(live); for (i64 i = 0; i < c; i++) if (dead[sz(i)]) nd[sz(i)] = m * E.s0[sz(i)];
            }
            return search(E, Ew, g, gz, need2, nz, w16, tie_, small);
        }
        return *best;
    }

    // inputs under the kernel at output positions, without the zero point: [positions, k k c]
    static Mat taps_at(const IMap& a, const Ints& idx, const Layer& x, i64 z) {
        const i64 kk = x.k * x.k, p = x.top(), pl = x.left(), sw = x.across();
        Mat y(i64(idx.size()), kk * a.c);
#pragma omp parallel for schedule(static)
        for (size_t e = 0; e < idx.size(); e++) {
            const i64 q = idx[e] % x.wo, r = idx[e] / x.wo % x.ho, i = idx[e] / x.wo / x.ho;
            for (i64 u = 0; u < x.k; u++) for (i64 v = 0; v < x.k; v++) {
                const i64 b = r * x.s + u * x.d - p, c = q * sw + v * x.d - pl;
                double* o_ = y[i64(e)] + (u * x.k + v) * a.c;
                if (b < 0 || b >= a.h || c < 0 || c >= a.w) { std::fill_n(o_, a.c, 0.); continue; }
                const int32_t* s = a.at((i * a.h + b) * a.w + c);
                for (i64 j = 0; j < a.c; j++) o_[j] = double(s[j] - z);
            }
        }
        return y;
    }

    typedef std::vector<Mat> Covs;  // one covariance per group: fitting makes them, rounding uses them again
    struct Group { Mat D, w, C; i64 h; };  // inputs without mean, weights, covariance
    static Group group(const Layer& x, const Mat& tp, const Vec& W, i64 h, i64 cg, Mat* known = nullptr) {
        const i64 kk = x.k * x.k, ci = x.ci;
        Group r{Mat(known ? 0 : tp.r, kk * ci), Mat(kk * ci, cg), {}, h};
        for (i64 i = 0; i < kk * ci; i++) for (i64 c = 0; c < cg; c++) r.w[i][c] = W[sz(i * x.o + h * cg + c)];
        if (known) { r.C = std::move(*known); return r; }
        Vec m(sz(kk * ci), 0.);
        double* ms = m.data();
        const i64 dd = kk * ci;
#pragma omp parallel for schedule(static) reduction(+ : ms[:dd]) if (dd > 256)
        for (i64 i = 0; i < tp.r; i++) for (i64 a = 0; a < kk; a++) for (i64 j = 0; j < ci; j++) { const double v = tp[i][a * x.c + h * ci + j]; r.D[i][a * ci + j] = v; ms[a * ci + j] += v; }  // whole numbers: exact in any order
        r.C = tmul(r.D, r.D, true);  // codes are integers: every sum is exact
#pragma omp parallel for schedule(static) if (r.C.r > 256)
        for (i64 i = 0; i < r.C.r; i++) for (i64 j = 0; j < r.C.c; j++) r.C[i][j] = (double(tp.r) * r.C[i][j] - m[sz(i)] * m[sz(j)]) / (double(tp.r) * double(tp.r));
#pragma omp parallel for schedule(static) if (r.C.r > 256)
        for (i64 i = 0; i < tp.r; i++) for (i64 j = 0; j < r.D.c; j++) r.D[i][j] -= m[sz(j)] / double(tp.r);
        return r;
    }

    void fit_weights(const Layer& x, const Mat& tp, const Mat& target, Vec& W, i64 grp, i64 cg, Covs& cov) const {
        cov.resize(sz(grp));
#pragma omp parallel for schedule(dynamic, 1) if (grp > 4)
        for (i64 h = 0; h < grp; h++) {
            Group g = group(x, tp, W, h, cg);
            cov[sz(h)] = g.C;
            const i64 n = tp.r, d = g.w.r;
            Mat y(n, cg);
            Vec m(sz(cg), 0.);
            for (i64 i = 0; i < n; i++) for (i64 c = 0; c < cg; c++) m[sz(c)] += target[i][h * cg + c];
            for (i64 i = 0; i < n; i++) for (i64 c = 0; c < cg; c++) y[i][c] = target[i][h * cg + c] - m[sz(c)] / double(n);
            Mat b = tmul(g.D, y);
            const Mat e = mul(g.C, g.w);
            double v = 0;
            for (i64 i = 0; i < d; i++) { v += g.C[i][i]; for (i64 c = 0; c < cg; c++) b[i][c] = b[i][c] / double(n) - e[i][c]; }
            v = v / double(d) + 1e-9;
            const double lam = o.ridge * v * (.02 + double(d) / double(n));
            for (i64 i = 0; i < d; i++) g.C[i][i] += lam;
            solve(std::move(g.C), b);
            for (i64 i = 0; i < d; i++) for (i64 c = 0; c < cg; c++) W[sz(i * x.o + h * cg + c)] += b[i][c];
        }
    }

    Vec round_weights(const Layer& x, const Mat& tp, const Vec& W, double wt, i64 grp, i64 cg, Covs& cov) const {
        Vec out(W.size());
        for (size_t i = 0; i < W.size(); i++) out[i] = clip(rint2(W[i]), -wt, wt);
        if (!o.second || double(x.k * x.k * x.ci) > o.maxd || wt > 127) return out;
#pragma omp parallel for schedule(dynamic, 1) if (grp > 4)
        for (i64 h = 0; h < grp; h++) {
            const Group g = group(x, tp, W, h, cg, cov.empty() ? nullptr : &cov[sz(h)]);
            const i64 d = g.w.r;
            const Mat r = refine(g.w, g.C, wt, .01 + .2 * double(d) / double(tp.r));
            Mat e(d, 2 * cg);  // differences of both ways to round
            for (i64 i = 0; i < d; i++) for (i64 c = 0; c < cg; c++) e[i][c] = r[i][c] - g.w[i][c], e[i][cg + c] = out[sz(i * x.o + h * cg + c)] - g.w[i][c];
            const Mat f = mul(g.C, e);
#pragma omp parallel for schedule(static) if (cg > 16)
            for (i64 c = 0; c < cg; c++) {
                double a = 0, b = 0;
                for (i64 i = 0; i < d; i++) a += e[i][c] * f[i][c], b += e[i][cg + c] * f[i][cg + c];
                if (a <= b) for (i64 i = 0; i < d; i++) out[sz(i * x.o + h * cg + c)] = r[i][c];
            }
        }
        return out;
    }

    // weighted mean of the errors, reduced by the share that chance explains
    Vec believe(const Mat& r, const Mat* w) const {
        Vec o_(sz(r.c));
#pragma omp parallel for schedule(static)
        for (i64 c = 0; c < r.c; c++) {
            double n = 0, m = 0, v = 0, w2 = 0;
            for (i64 i = 0; i < r.r; i++) { const double a = w ? (*w)[i][c] : 1; n += a, m += r[i][c] * a, w2 += a * a; }
            m /= n;
            for (i64 i = 0; i < r.r; i++) { const double a = w ? (*w)[i][c] : 1, d = r[i][c] - m; v += d * d * a; }
            v = v / n * o.shrink * w2 / (n * n);
            o_[sz(c)] = m * std::max(0., 1 - v / std::max(m * m, 1e-30));
        }
        return o_;
    }

    void weight_layer(const Str& k) {
        const Layer& x = net.at(k);
        const bool w16 = B[k] == 16, sg = x.sign;
        const Str bits = w16 ? "a16_w16_a16" : wide[k] ? "a8_w8_a16" : "a8_w8_a8";
        const Unit U = unit(bits);
        const i64 top = wide[k] ? 32767 : 255, c = x.o, kk = x.k * x.k, ci = x.ci, grp = x.c / ci, cg = c / grp;
        const In in = tensor(x.inp[0], w16);
        const Form ti = *in.t;
        Vec g = G[k], gz = Gz[k];
        for (auto& v : g) v += 1e-30;
        for (auto& v : gz) v += 1e-30;
        const Ints idx = sample(in.X->n * x.ho * x.wo, i64(o.pos));
        const Mat tp = taps_at(*in.X, idx, x, ti.z), ztrue = rows(Z[k], idx), ytrue = rows(F[k], idx);
        Vec W(x.W);
        for (i64 a = 0; a < kk; a++) for (i64 i = 0; i < ci; i++) for (i64 j = 0; j < c; j++) W[sz((a * ci + i) * c + j)] *= ti.s[sz(j / cg * ci + i)];
        Vec var(sz(tp.c)), msq(sz(tp.c));
        {
            Vec m(sz(tp.c), 0.);
            for (i64 i = 0; i < tp.r; i++) for (i64 j = 0; j < tp.c; j++) m[sz(j)] += tp[i][j], msq[sz(j)] += tp[i][j] * tp[i][j];
            for (auto& v : m) v /= double(tp.r);
            for (i64 i = 0; i < tp.r; i++) for (i64 j = 0; j < tp.c; j++) { const double d = tp[i][j] - m[sz(j)]; var[sz(j)] += d * d; }
            for (size_t j = 0; j < var.size(); j++) var[j] = var[j] / double(tp.r) + 1e-9, msq[j] /= double(tp.r);
        }
        auto tap = [&](i64 a, i64 i, i64 j) { return sz(a * x.c + j / cg * ci + i); };
        Covs cov;
        if (o.refit && !w16 && double(kk * ci) <= o.maxd) {
            Mat y = ztrue;
            for (i64 i = 0; i < y.r; i++) for (i64 j = 0; j < c; j++) y[i][j] -= x.b[sz(j)];
            fit_weights(x, tp, y, W, grp, cg, cov);
        }
        const double wt = w16 ? 16383 : 127, lim = w16 ? 2147483648. : 32768.;
        Vec amax(sz(c), 0.), wmax(sz(c), 0.), sum(sz(c), 0.), base(sz(c)), nz(sz(c), 0.);
        {
            const FMap& zk = Z[k];
#pragma omp parallel
            {
                Vec m(sz(c), 0.);
#pragma omp for schedule(static)
                for (i64 p = 0; p < zk.px(); p++) { const float* v = zk.at(p); for (i64 j = 0; j < c; j++) m[sz(j)] = std::max(m[sz(j)], std::fabs(double(v[j]))); }
#pragma omp critical
                for (i64 j = 0; j < c; j++) amax[sz(j)] = std::max(amax[sz(j)], m[sz(j)]);
            }
        }
        for (i64 i = 0; i < kk * ci; i++) for (i64 j = 0; j < c; j++) { const double v = W[sz(i * c + j)]; wmax[sz(j)] = std::max(wmax[sz(j)], std::fabs(v)), sum[sz(j)] += v; }
        for (size_t j = 0; j < base.size(); j++) base[j] = std::max(std::max(amax[j] * o.room, std::fabs(x.b[j] - double(ti.z) * sum[j]) * 1.1) / lim, 1e-12);
        const bool homog = !x.act || x.act->homog, single = one[k] || !homog || !o.perch;
        const i64 z = zero(k);
        for (i64 a = 0; a < kk; a++) for (i64 i = 0; i < ci; i++) for (i64 j = 0; j < c; j++) nz[sz(j)] += msq[tap(a, i, j)] > .05 && rint2(W[sz((a * ci + i) * c + j)] / std::max(wmax[sz(j)] / 127, 1e-30)) != 0;
        const Curve E = out_curve(k, ytrue, sg ? 128 : z, top, one[k] || !homog);
        constexpr int J = 57;
        std::map<int, Vec> need;
        std::map<int, Mat> EW;
        const double f = o.wclip && !w16 ? 1 / 2.4 : 1., wm = maxv(wmax);
        const std::vector<int> shifts = w16 ? std::vector<int>{0} : std::vector<int>{1, 2, 3, 4};
        for (int s : shifts) {
            Vec n(sz(c));
            double all = maxv(base);
            for (size_t j = 0; j < n.size(); j++) n[j] = std::max(base[j], std::max(wmax[j], 1e-12 + 1e-7 * wm) / wt * double(1 << s) * f), all = std::max(all, wmax[j] / wt * double(1 << s) * f);
            if (single) { const double v = f == 1 ? maxv(n) : all; std::fill(n.begin(), n.end(), v); }
            tied(k, n);
            need[s] = n;
        }
        {
            std::map<Vec, Vec> cache;
            std::vector<const Vec*> todo;
            for (int s : shifts) for (int j = 0; j < J; j++) { Vec st = need[s]; for (auto& v : st) v = v * p2(j / 8.) / double(1 << s); cache.emplace(std::move(st), Vec()); }
            for (auto& [st, e] : cache) todo.push_back(&st);
            Vec vs(sz(c), 0.);
            if (w16) for (i64 a = 0; a < kk; a++) for (i64 i = 0; i < ci; i++) for (i64 j = 0; j < c; j++) vs[sz(j)] += var[tap(a, i, j)];
#pragma omp parallel for schedule(dynamic, 1)
            for (size_t n = 0; n < todo.size(); n++) {
                const Vec& st = *todo[n];
                Vec e(sz(c), 0.);
                if (w16) for (size_t j = 0; j < e.size(); j++) e[j] = st[j] * st[j] / 12 * vs[j];
                else {
                    for (i64 a = 0; a < kk; a++) for (i64 i = 0; i < ci; i++) {
                        const double* w = W.data() + (a * ci + i) * c;
                        for (i64 h = 0; h < grp; h++) {
                            const double v = var[sz(a * x.c + h * ci + i)];
                            for (i64 j = h * cg; j < h * cg + cg; j++) { const double q_ = clip(rint2(w[j] / st[sz(j)]), -wt, wt) * st[sz(j)] - w[j]; e[sz(j)] += v * q_ * q_; }
                        }
                    }
                    for (auto& v : e) v *= o.second ? .45 : 1.;
                }
                cache.find(st)->second = std::move(e);
            }
            for (int s : shifts) {
                Mat e(c, J);
                for (int j = 0; j < J; j++) { Vec st = need[s]; for (auto& v : st) v = v * p2(j / 8.) / double(1 << s); const Vec& r = cache.at(st); for (i64 i = 0; i < c; i++) e[i][j] = r[sz(i)]; }
                EW[s] = std::move(e);
            }
        }
        int s = 0;
        double R = 0;
        Vec A;
        if (homog && !single) {
            const Steps b = search(E, EW, g, gz, need, nz, w16, tie[k], wide[k] && !w16 ? 4 : 0);
            s = b.s, R = b.R, A = b.A;
        } else {
            const double so = out_step(E, g);
            double best = INF;
            for (int u : shifts)
                for (int j = 0; j < J; j++) {
                    double v = 0;
                    for (i64 i = 0; i < c; i++) { const double a = need[u][sz(i)] * p2(j / 8.); v += gz[sz(i)] * (EW[u][i][j] + (w16 ? 0 : PRODVAR[u] * nz[sz(i)] * a * a)); }
                    if (A.empty() || v < best) { best = v, s = u, A = need[u]; for (auto& a : A) a *= p2(j / 8.); }
                }
            R = so / A[0];
        }
        Vec sw(A);
        for (auto& v : sw) v /= double(1 << s);
        for (size_t i = 0; i < W.size(); i++) W[i] /= sw[i % sz(c)];
        const Vec Wq = round_weights(x, tp, W, wt, grp, cg, cov);
        // ---- bias from the measured sums
        const double kz = w16 ? 16384 : 0;
        Q y;
        y.op = x.op, y.h = x.h, y.w = x.w, y.c = x.c, y.cs = {x.c}, y.ho = x.ho, y.wo = x.wo, y.o = c, y.k = x.k, y.s = x.s, y.sw = x.sw, y.pads = x.pads, y.d = x.d, y.groups = x.op == "conv" ? x.groups : 1, y.inp = {in.name}, y.bits = bits, y.act = x.act ? x.act->name : "linear", y.orig = x.t, y.sign = sg;
        y.P = {{"output_stage/mult_shift", num(s)}, {"zero_point_in", num(double(ti.z))}, {"padding_const_value", num(double(ti.z))}, {"bias_feed_repeat", num(1)}, {"zp_kernel", num(kz)}};
        Vec Ks(Wq);
        for (auto& v : Ks) v += kz;
        y.P["kernel"] = arr(w16 ? 'h' : 'b', x.op == "dw" ? Ints{x.k, x.k, c, 1} : Ints{x.k, x.k, ci, c}, std::move(Ks));
        // Compute bit-exact pre-bias accumulator ONLY at sampled idx positions (using already-extracted tp)
        // instead of running full-frame oq::one(y, {in.X}, true) and discarding 99.8% of pixels.
        Mat acc(tp.r, c);
        {
            const int wbits = w16 ? 32 : 16;
            const int64_t h_sh = s > 0 ? (int64_t(1) << (s - 1)) : 0;
            const int64_t m_sh = s > 0 ? ((int64_t(1) << s) - 1) : 0;
            std::vector<int32_t> Wq_i(Wq.size());
            for (size_t i = 0; i < Wq.size(); i++) Wq_i[i] = int32_t(lrint2(Wq[i]));
            double big = 1;
            for (i64 e = 0; e < tp.r; e++) for (i64 j = 0; j < tp.c; j++) big = std::max(big, std::fabs(tp[e][j] + double(ti.z)));
            if (!w16 && s > 0 && (big * wt + double(h_sh)) * double(kk * ci) < 2147483647.) {  // all sums fit into 32 bits: one input times a whole row of weights
                const int32_t hs = int32_t(h_sh), ms = int32_t(m_sh);
#pragma omp parallel
                {
                    std::vector<int32_t> sum(sz(c));
#pragma omp for schedule(dynamic, 32)
                    for (i64 e = 0; e < tp.r; e++) {
                        std::fill(sum.begin(), sum.end(), 0);
                        for (i64 a = 0; a < kk; a++) for (i64 i = 0; i < ci; i++) {
                            const int32_t* w = Wq_i.data() + (a * ci + i) * c;
                            const double* ta = tp[e] + a * x.c + i;
                            int32_t* S = sum.data();
                            if (cg == 1) {
#pragma omp simd
                                for (i64 j = 0; j < c; j++) { const int32_t p = (int32_t(ta[j * ci]) + int32_t(ti.z)) * w[j], q_ = (p + hs) >> s; S[j] += q_ - ((q_ & 1) & int32_t((p & ms) == hs)); }
                                continue;
                            }
                            for (i64 h = 0; h < grp; h++) {
                                const int32_t v = int32_t(ta[h * ci]) + int32_t(ti.z);
                                if (!v) continue;
#pragma omp simd
                                for (i64 j = h * cg; j < h * cg + cg; j++) { const int32_t p = v * w[j], q_ = (p + hs) >> s; S[j] += q_ - ((q_ & 1) & int32_t((p & ms) == hs)); }
                            }
                        }
                        for (i64 j = 0; j < c; j++) acc[e][j] = wrap(double(sum[sz(j)]), wbits);
                    }
                }
            } else
#pragma omp parallel for schedule(static)
            for (i64 e = 0; e < tp.r; e++) {
                const double* trow = tp[e];
                double* arow = acc[e];
                for (i64 j = 0; j < c; j++) {
                    const i64 g0 = (j / cg) * ci;
                    int64_t sum_v = 0;
                    for (i64 a = 0; a < kk; a++) {
                        const double* ta = trow + a * x.c + g0;
                        const int32_t* wa = Wq_i.data() + a * ci * c + j;
                        for (i64 i = 0; i < ci; i++) {
                            const int32_t m = wa[i * c];
                            if (!m) continue;
                            const int64_t prod = (int64_t(ta[i]) + ti.z) * int64_t(m);
                            if (s <= 0) sum_v += prod << (-s);
                            else {
                                const int64_t qv = (prod + h_sh) >> s;
                                sum_v += qv - ((qv & 1) & int64_t((prod & m_sh) == h_sh));
                            }
                        }
                    }
                    arow[j] = wrap(double(sum_v), wbits);
                }
            }
        }
        const double M = w16 ? 4294967296. : 65536.;
        Vec b(sz(c), 0.);
        for (size_t i = 0; i < Wq.size(); i++) b[i % sz(c)] += Wq[i];
        for (size_t j = 0; j < b.size(); j++) b[j] = x.b[j] / A[j] - double(ti.z) * b[j] / double(1 << s);
        if (o.biasfix) {
            Mat w(ztrue.r, c), r(ztrue.r, c);
#pragma omp parallel for schedule(static)
            for (i64 j = 0; j < c; j++) {
                Vec v(sz(w.r));
                for (i64 i = 0; i < w.r; i++) v[sz(i)] = ztrue[i][j], r[i][j] = wrap(v[sz(i)] / A[sz(j)] - acc[i][j] - b[sz(j)], w16 ? 32 : 16);
                if (!x.act) continue;
                const double h = dev(v) * .05 + 1e-9;
                Vec p(v), m(v);
                for (auto& e : p) e += h;
                for (auto& e : m) e -= h;
                p = (*x.act)(p), m = (*x.act)(m);
                for (i64 i = 0; i < w.r; i++) { const double d = (p[sz(i)] - m[sz(i)]) / (2 * h); w[i][j] = d * d + .02; }
            }
            (void)M;
            const Vec e = believe(r, x.act ? &w : nullptr);
            for (size_t j = 0; j < b.size(); j++) b[j] += e[j];
        }
        i64 bf = i64(1) << s, again = 1;
        if (w16) {
            double m = 0;
            for (double v : b) m = std::max(m, std::fabs(v));
            const i64 rep = m <= 65000. * 32767 ? 1 : i64(std::ceil(m / 32767 / 32767));  // added several times, as stock does
            for (auto& v : b) v /= double(rep);
            bf = std::max<i64>(1, i64(std::ceil(m / double(rep) / 32767)));
            while (bf < 65536 && !factor_ok(b, 0, bf)) bf++;
            if (bf > 65535 || rep > 255) throw Unsupported(k + ": bias too large");
            for (auto& v : b) v = rint2(v / double(bf));
            y.P["bias_feed_repeat"] = num(double(rep));
            again = rep;
        } else for (auto& v : b) v = clip(rint2(v), -32767, 32767);
        y.P["bias_factor"] = num(double(bf));
        for (i64 i = 0; i < acc.r; i++) for (i64 j = 0; j < c; j++) acc[i][j] = wrap(acc[i][j] + b[sz(j)] * (w16 ? double(bf * again) : 1), w16 ? 32 : 16);
        y.P["bias"] = arr('i', {c}, std::move(b));
        finish(k, std::move(y), x, A, R, z, U, homog, acc, {in.X});
    }

    double out_step(const Curve& E, const Vec& g) const {  // one step for all channels
        int at = 0;
        double best = INF;
        for (int j = 0; j < E.n(); j++) { double v = 0; for (i64 i = 0; i < E.E.r; i++) v += g[sz(i)] * E.E[i][j]; if (j == 0 || v < best) best = v, at = j; }
        return E.s0[0] * E.at(at);
    }

    void finish(const Str& k, Q y, const Layer& x, Vec A, double R, i64 z, const Unit& U, bool homog, const Mat& a, const std::vector<const IMap*>& in) {
        const bool w16 = y.bits == "a16_w16_a16";
        Table T;
        const double fs = double(1 << U.fin);
        if (homog) {
            const Slopes v = slopes(x.act.get());
            if (std::min(v.l, v.r) < 0) throw Unsupported(k + ": activation " + x.act->name + " is not a rising function");
            const double big = std::max(v.l, v.r);
            const auto me = mant(big * fs / R, U);
            R = big * fs * p2(double(me.second + U.base)) / double(me.first);
            if (v.l == v.r) T = {{}, {me.first}, {me.second}, {z << U.fin}};
            else {
                const auto l = v.l == big ? me : mant(v.l * fs / R, U), r = v.r == big ? me : mant(v.r * fs / R, U);
                T = {{0}, {l.first, r.first}, {l.second, r.second}, {z << U.fin, z << U.fin}};
            }
        } else {
            Vec al;
            T = curve(k, x, A[0], R * A[0], z, U, w16, a, al);
            for (size_t c = 0; c < A.size(); c++) A[c] /= al[c];
        }
        constants(y.P, T, w16);
        for (auto& v : A) v *= R;
        store(k, std::move(y), {A, z, wide[k]}, in);
    }

    bool padded(const Str& k) const {
        for (auto* y : net.readers(k)) if (MOVE.count(y->op) || y->op == "gap" ? padded(y->name) : y->k > 1 || y->op == "mul") return true;
        return false;
    }

    // table that follows al[c] * f + be[c]; the readers take up level and size of every channel; see quant.py
    Table curve(const Str& k, const Layer& x, double A, double so, i64 z, const Unit& U, bool w16, const Mat& a0, Vec& al) {
        const int free = !host[k] && tie[k] == 1 ? int(o.levels) : 0;
        const bool level = free && !padded(k);
        const i64 n = a0.r, c = a0.c;
        const size_t N = sz(n * c);
        Ints a(N);
        Vec f(N), g(G[k]);
        for (auto& v : g) v += 1e-30;
        for (size_t i = 0; i < N; i++) a[i] = lrint2(a0.v[i]), f[i] = double(a[i]) * A;
        f = (*x.act)(f);
        for (auto& v : f) v /= so;
        al.assign(sz(c), 1.);
        Vec be(sz(c), 0.);
        Ints vs(a);
        std::sort(vs.begin(), vs.end());
        vs.erase(std::unique(vs.begin(), vs.end()), vs.end());
        std::vector<uint32_t> at(N);
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < N; i++) at[i] = uint32_t(std::lower_bound(vs.begin(), vs.end(), a[i]) - vs.begin());
        Vec w(vs.size(), 0.);
        for (size_t i = 0; i < N; i++) w[at[i]] += g[i % sz(c)];
        const double lim = w16 ? 2147483647. : 32767., sw = psum(w);
        const FMap& zz = Z[k];
        const double lo = *std::min_element(zz.v.begin(), zz.v.end()), hi = *std::max_element(zz.v.begin(), zz.v.end());
        Ints u;
        for (double v : linspace(lo - .15 * (hi - lo), hi + .15 * (hi - lo), 600)) { const i64 q_ = i64(clip(rint2(v / A), -lim, lim)); if (u.empty() || u.back() != q_) u.push_back(q_); }
        Vec yu;
        for (i64 v : u) yu.push_back((*x.act)(double(v) * A) / so + double(z));
        double best = INF;
        bool first = true;
        Table keep;
        Vec bal;
        for (int turn = 0; turn < 1 + free; turn++) {
            Vec y(vs.size(), 0.);
            for (size_t i = 0; i < N; i++) { const size_t j = i % sz(c); y[at[i]] += g[j] * (al[j] * f[i] + be[j]); }
            for (size_t i = 0; i < y.size(); i++) y[i] = y[i] / w[i] + double(z);
            Ints v = vs;
            Vec wv(w);
            for (auto& q_ : wv) q_ /= sw;
            if (v.size() > 6000) {
                Ints j;
                for (double q_ : linspace(0, double(v.size()), 6001)) if (j.empty() || j.back() != i64(q_)) j.push_back(i64(q_));
                Ints v2;
                Vec y2, w2;
                for (size_t b = 0; b + 1 < j.size(); b++) {
                    double s = 0, p = 0;
                    for (i64 q_ = j[b]; q_ < j[b + 1]; q_++) s += wv[sz(q_)], p += wv[sz(q_)] * y[sz(q_)];
                    w2.push_back(s), y2.push_back(p / s), v2.push_back(v[sz((j[b] + j[b + 1]) / 2)]);
                }
                v = v2, y = y2, wv = w2;
            }
            Ints V;
            Vec Y, WV;
            for (size_t i = 0, j = 0; i < v.size() || j < u.size();) {  // joined; a sum that is in both lists counts as measured
                if (j == u.size() || (i < v.size() && v[i] <= u[j])) { if (j < u.size() && v[i] == u[j]) j++; V.push_back(v[i]), Y.push_back(y[i]), WV.push_back(wv[i]), i++; }
                else V.push_back(u[j]), Y.push_back(yu[j]), WV.push_back(.01 / double(u.size())), j++;
            }
            const Table T = fit(V, WV, Y, U);
            if (!free) return T;
            Vec q_(vs.size());
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < vs.size(); i++) q_[i] = double(lookup(vs[i], T, U) - z);
            double e = 0;
            Vec nal(sz(c)), nbe(sz(c));
            for (size_t j = 0; j < sz(c); j++) {
                double fm = 0, tm = 0, vt = 0, tf = 0, ee = 0;
                if (level) { for (size_t i = j; i < N; i += sz(c)) fm += f[i], tm += q_[at[i]]; fm /= double(n), tm /= double(n); }
                for (size_t i = j; i < N; i += sz(c)) { const double p = q_[at[i]] - tm; vt += p * p, tf += p * (f[i] - fm); }
                const double r = clip((tf / double(n) + 1e-3) / (vt / double(n) + 1e-3), .5, 2);
                for (size_t i = j; i < N; i += sz(c)) { const double p = (q_[at[i]] - tm) * r - (f[i] - fm); ee += p * p; }
                e += ee / double(n) * g[j];
                nal[j] = 1 / r, nbe[j] = tm - fm / r;
            }
            if (first || e < best) best = e, keep = T, bal = nal, first = false;
            al = nal, be = nbe;
        }
        al = bal;
        return keep;
    }

    void add_layer(const Str& k) {  // a * ka / 2 + b * kb / 2
        const Layer& x = net.at(k);
        const Str bits = wide[k] ? "a8_w8_a16" : "a8_w8_a8";
        const Unit U = unit(bits);
        const i64 c = x.o, z = zero(k);
        tensor(x.inp[0], false);
        const In in[2] = {tensor(x.inp[0], false), tensor(x.inp[1], false)};
        const Ints idx = sample(in[0].X->n * x.ho * x.wo, i64(o.pos));
        const Mat ztrue = rows(Z[k], idx), ytrue = rows(F[k], idx);
        Vec g = G[k], gz = Gz[k];
        for (auto& v : g) v += 1e-30;
        for (auto& v : gz) v += 1e-30;
        const bool homog = !x.act || x.act->homog, single = one[k] || !homog;
        Mat V(2, c);
        for (int j = 0; j < 2; j++) {
            const Mat v = rows(*in[j].X, idx);
            for (i64 e = 0; e < c; e++) { Vec q_(sz(v.r)); for (i64 i = 0; i < v.r; i++) { const double d = (v[i][e] - double(in[j].t->z)) * in[j].t->s[sz(e)]; q_[sz(i)] = d * d; } V[j][e] = mean(q_); }
        }
        const Curve E = out_curve(k, ytrue, z, wide[k] ? 32767 : 255, single);
        const Vec &S0 = in[0].t->s, &S1 = in[1].t->s;
        const double all = std::max(maxv(S0), maxv(S1));
        constexpr int J = 103;
        Mat A(c, J), W(c, J), K0(c, J), K1(c, J);
        for (i64 e = 0; e < c; e++)
            for (int j = 0; j < J; j++) {
                const double a = A[e][j] = 2 * (single ? all : std::max(S0[sz(e)], S1[sz(e)])) / (127 - j);
                double w = 0;
                for (int i = 0; i < 2; i++) { const double s = in[i].t->s[sz(e)], q_ = clip(rint2(2 * s / a), 1, 127), d = (q_ * a / 2 - s) / s; (i ? K1 : K0)[e][j] = q_; w += d * d * V[i][e]; }
                W[e][j] = w + 2 * .125 * a * a;
            }
        double R = 0;
        Vec a(sz(c));
        Mat KA(2, c);
        auto take = [&](i64 e, i64 j) { a[sz(e)] = A[e][j], KA[0][e] = K0[e][j], KA[1][e] = K1[e][j]; };
        if (single) {
            int at = 0;
            double best = INF;
            for (int j = 0; j < J; j++) { double v = 0; for (i64 e = 0; e < c; e++) v += gz[sz(e)] * W[e][j]; if (!j || v < best) best = v, at = j; }
            for (i64 e = 0; e < c; e++) take(e, at);
            R = out_step(E, g) / a[0];
        } else {
            double best = INF;
            Ints bm;
            const double from = wide[k] ? -9 : 0;
            for (int r = 0; r < int((9 - from) * 16); r++) {
                const double q_ = p2(from + r * .0625);
                Vec v(sz(c));
                Ints m(sz(c));
                for (i64 e = 0; e < c; e++) { v[sz(e)] = INF; for (int j = 0; j < J; j++) { const double t_ = g[sz(e)] * at_step(E, e, A[e][j] * q_) + gz[sz(e)] * W[e][j]; if (t_ < v[sz(e)]) v[sz(e)] = t_, m[sz(e)] = j; } }
                const double s = psum(v);
                if (std::isfinite(s) && s < best) best = s, R = q_, bm = m;
            }
            if (bm.empty()) throw Unsupported(k + ": no steps found");
            for (i64 e = 0; e < c; e++) take(e, bm[sz(e)]);
        }
        Q y;
        y.op = "ew_add", y.h = x.h, y.w = x.w, y.c = y.o = c, y.cs = {c, c}, y.ho = x.ho, y.wo = x.wo, y.inp = {in[0].name, in[1].name}, y.bits = bits, y.act = x.act ? x.act->name : "linear", y.orig = x.t;
        y.P = {{"output_stage/mult_shift", num(1)}, {"zero_point_in", num(0)}, {"bias_feed_repeat", num(1)}, {"bias_factor", num(2)}, {"kernel", arr('b', {2 * c}, KA.v)}, {"zp_kernel", num(0)}};
        Mat acc = rows(oq::one(y, {in[0].X, in[1].X}, true), idx);
        Vec b(sz(c));
        for (i64 e = 0; e < c; e++) b[sz(e)] = -(KA[0][e] * double(in[0].t->z) + KA[1][e] * double(in[1].t->z)) / 2;
        if (o.biasfix) {
            Mat r(acc.r, c);
            for (i64 i = 0; i < acc.r; i++) for (i64 e = 0; e < c; e++) r[i][e] = wrap(ztrue[i][e] / a[sz(e)] - acc[i][e] - b[sz(e)], 16);
            const Vec e = believe(r, nullptr);
            for (size_t j = 0; j < b.size(); j++) b[j] += e[j];
        }
        for (auto& v : b) v = clip(rint2(v), -32767, 32767);
        for (i64 i = 0; i < acc.r; i++) for (i64 e = 0; e < c; e++) acc[i][e] = wrap(acc[i][e] + b[sz(e)], 16);
        y.P["bias"] = arr('i', {c}, b);
        finish(k, std::move(y), x, a, R, z, U, homog, acc, {in[0].X, in[1].X});
    }

    void move_layer(const Str& k) {
        const Layer& x = net.at(k);
        for (auto& a : x.inp) tensor(a, wide[k]);
        std::vector<In> in;
        for (auto& a : x.inp) in.push_back(tensor(a, wide[k]));
        Vec s;
        for (auto& v : in) { if (v.t->z != in[0].t->z) throw Unsupported(k + ": inputs with different zero points: " + x.inp[0] + " " + str(in[0].t->z) + (in[0].t->wide ? " (16 bit), " : ", ") + str(v.t->z) + (v.t->wide ? " (16 bit)" : "")); s.insert(s.end(), v.t->s.begin(), v.t->s.end()); }
        const i64 n = x.s * x.s;
        if (x.op == "shuffle") { Vec u; for (i64 p : perm(x)) u.push_back(s[sz(p)]); s = u; }
        else if (x.op == "s2d") { Vec u; for (double v : s) u.insert(u.end(), sz(n), v); s = u; }
        else if (x.op == "d2s") { Vec u; for (size_t i = 0; i < s.size(); i += sz(n)) u.push_back(s[i]); s = u; }
        else if (x.op == "omove" && x.c != x.o) s.assign(sz(x.o), Vec(s)[0]);
        static const std::map<Str, Str> N{{"shuffle", "feature_shuffle"}, {"s2d", "space_to_depth"}, {"d2s", "depth_to_space"}, {"tokens", "format_conversion"}};
        Q y;
        const Form f = *in[0].t;
        y.op = N.count(x.op) ? N.at(x.op) : x.op, y.h = x.h, y.w = x.w, y.c = x.op == "concat" ? in[0].X->c : x.c, y.ho = x.ho, y.wo = x.wo, y.o = x.o, y.k = x.k, y.s = x.s, y.groups = x.groups, y.mv = x.mv, y.bits = f.wide ? "a16_w16_a16" : "a8_w8_a8";
        std::vector<const IMap*> X_;
        for (auto& v : in) y.inp.push_back(v.name), y.cs.push_back(v.X->c), X_.push_back(v.X);
        store(k, std::move(y), {s, f.z, f.wide}, X_);
    }

    // 8-bit table with one slope for all channels; output scale per channel; y: wanted values, a: sums (both [positions, c])
    template <class Y, class Sum> Vec one_slope(const Str& k, i64 rows_, const Vec& A, i64 z, const Vec& G_, Y y_, Sum a_, Params& P, double least = 0, bool wd = false) const {
        const Unit U = unit(wd ? "a16_w16_a16" : "a8_w8_a8");
        const i64 top = wd ? 32767 : 255;
        const i64 c = i64(A.size());
        const Ints idx = sample(rows_, i64(o.pos));
        const i64 n = i64(idx.size());
        Mat ty(n, c), a(n, c);
        double hi = -INF, lo = INF;
        for (i64 i = 0; i < n; i++) for (i64 j = 0; j < c; j++) { const double v = ty[i][j] = y_(idx[sz(i)], j) / A[sz(j)]; a[i][j] = a_(idx[sz(i)], j); hi = std::max(hi, v), lo = std::min(lo, v); }
        double r0 = std::max({z < top ? hi / double(top - z) : 0., z ? -lo / double(z) : 0., 1e-9});
        r0 = std::max(r0, least / A[0] * (o.clip ? p2(12 / 16.) : 1.));
        double best = INF, R = 0;
        bool first = true;
        std::pair<i64, i64> me;
        for (int j = o.clip && !wd ? -12 : 0; j < (wd ? 1 : 3); j++) {  // 16 bit: room above the calibration images costs nothing
            const auto w = mant(double(1 << U.fin) / (r0 * (wd ? o.wide : p2(j / 16.))), U);
            if (!w.first) continue;
            const double r = double(1 << U.fin) * p2(double(w.second + U.base)) / double(w.first);
            double v = 0;
            for (i64 e = 0; e < c; e++) {
                Vec q_(sz(n));
                for (i64 i = 0; i < n; i++) { const double t_ = ty[i][e], d = (clip(rint2(t_ / r) + double(z), 0, double(top)) - double(z)) * r - t_; q_[sz(i)] = d * d * A[sz(e)] * A[sz(e)]; }
                v += mean(q_) * (G_[sz(e)] + 1e-30);
            }
            if (first || v < best) best = v, me = w, R = r, first = false;
        }
        double num_ = 0, den = 0;
        for (i64 e = 0; e < c; e++) {
            double s = 0;
            for (i64 i = 0; i < n; i++) s += ty[i][e] - a[i][e];
            const double w = (G_[sz(e)] + 1e-30) * A[sz(e)] * A[sz(e)];
            num_ += s / double(n) * w, den += w;
        }
        auto offset = [&] { return lrint2((double(z) + num_ / den / R) * double(1 << U.fin)); };
        i64 off = offset();
        for (int turn = 0; std::llabs(off) > reach(U) && turn < 40; turn++) {  // the constant part does not fit into the offset word: a coarser step, just enough
            me = mant(double(1 << U.fin) / (R * std::max(double(std::llabs(off)) / double(reach(U)), 1.005)), U);
            if (!me.first) break;
            R = double(1 << U.fin) * p2(double(me.second + U.base)) / double(me.first);
            off = offset();
        }
        if (std::llabs(off) > reach(U)) throw Unsupported(k + ": offset " + str(off) + " too large");
        constants(P, {{}, {me.first}, {me.second}, {off}}, wd);
        Vec s(A);
        for (auto& v : s) v *= R;
        return s;
    }

    void gap_layer(const Str& k) {
        const Layer& x = net.at(k);
        const In in = tensor(x.inp[0], wide[k]);
        const IMap& a = *in.X;
        const i64 px = x.h * x.w;
        if (wide[k]) {  // 32-bit sum of value times K, one constant for the zero point
            Mat s(a.n, a.c);
            double m = 0;
            for (i64 i = 0; i < a.n; i++) for (i64 c = 0; c < a.c; c++) { i64 v = 0; for (i64 p = 0; p < px; p++) v += a.at(i * px + p)[c]; s[i][c] = double(v), m = std::max(m, std::fabs(double(v))); }
            const i64 zi = in.t->z, most = std::max<i64>(1, std::min<i64>(32767, i64(p2(30.9) / std::max({m * o.room, double(std::llabs(zi) * px), 1.}))));
            // the sum is exact, so a small K loses nothing: the largest one that is safe for EVERY image; more only where the sum would have fewer than 18 bits
            const i64 K = std::min(most, std::max({i64(1), i64(p2(30.9) / (65535. * double(px))), i64(std::ceil(p2(18) / std::max(m, 1.)))}));
            const double c = -double(zi) * double(K) * double(px);
            i64 f = 0;
            if (c != 0) { f = std::max<i64>(1, i64(std::ceil(std::fabs(c) / 32767))); while (f < 65536 && !factor_ok({c}, 0, f)) f++; }
            if (f > 65535) throw Unsupported(k + ": mean: constant too large");
            const double b = f ? rint2(c / double(f)) : 0;
            Q y;
            y.op = "gap", y.h = x.h, y.w = x.w, y.c = x.c, y.cs = {x.c}, y.ho = y.wo = 1, y.o = x.o, y.inp = {in.name}, y.bits = "a16_w16_a16", y.act = "linear", y.orig = x.t;
            y.P = {{"kernel", arr('h', {x.h, x.w, 1, x.c}, Vec(sz(px * x.c), double(K)))}, {"zp_kernel", num(0)}, {"output_stage/mult_shift", num(0)}, {"bias", arr('i', {x.c}, Vec(sz(x.c), b))}, {"bias_factor", num(double(f))}, {"bias_feed_repeat", num(1)}, {"zero_point_in", num(double(zi))}, {"padding_const_value", num(double(zi))}};
            Vec A(in.t->s);
            for (auto& v : A) v = v / double(K) / double(px);
            const i64 z = zero(k);
            const FMap& w = F[k];
            const Vec so = one_slope(k, a.n, A, z, G[k], [&](i64 i, i64 j) { return double(w.at(i)[j]); }, [&](i64 i, i64 j) { return s[i][j] * double(K) + b * double(f); }, y.P, 0, true);
            store(k, std::move(y), {so, z, true}, {in.X});
            return;
        }
        double big = 0;
        Mat total(a.n, a.c);
        for (i64 i = 0; i < a.n; i++) { for (i64 p = 0; p < px; p++) for (i64 c = 0; c < a.c; c++) total[i][c] += a.at(i * px + p)[c]; for (i64 c = 0; c < a.c; c++) big = std::max(big, total[i][c] / double(px)); }
        const double top = std::max(big * o.room, 1.) * double(px) / 32767;
        i64 K = 0;
        int s = 0;
        double f = -1;
        for (int u = 1; u <= 4; u++) for (i64 q_ = 1; q_ < 128; q_++) { const double v = double(q_) / double(1 << u); if (v * top <= 1 && v > f) f = v, K = q_, s = u; }
        if (!K) throw Unsupported(k + ": mean over " + str(x.h) + " x " + str(x.w) + " pixels does not fit into the sum");
        Q y;
        y.op = "gap", y.h = x.h, y.w = x.w, y.c = x.c, y.cs = {x.c}, y.ho = y.wo = 1, y.o = x.o, y.inp = {in.name}, y.act = "linear", y.orig = x.t;
        y.P = {{"kernel", arr('b', {x.h, x.w, 1, x.c}, Vec(sz(px * x.c), double(K)))}, {"zp_kernel", num(0)}, {"output_stage/mult_shift", num(s)}, {"bias", arr('i', {x.c}, Vec(sz(x.c), 0.))}, {"bias_factor", num(0)}, {"bias_feed_repeat", num(1)}, {"zero_point_in", num(double(in.t->z))}, {"padding_const_value", num(0)}};
        Mat sum(a.n, a.c);
        for (i64 i = 0; i < a.n; i++) for (i64 c = 0; c < a.c; c++) { i64 v = 0; for (i64 p = 0; p < px; p++) v += even(i64(a.at(i * px + p)[c]) * K, s); sum[i][c] = wrap(double(v), 16); }
        Vec A(in.t->s);
        for (auto& v : A) v = v * double(1 << s) / double(K) / double(px);
        const i64 z = zero(k);
        const FMap& f_ = F[k];
        const Vec so = one_slope(k, a.n, A, z, G[k], [&](i64 i, i64 c) { return double(f_.at(i)[c]); }, [&](i64 i, i64 c) { return sum[i][c]; }, y.P);
        store(k, std::move(y), {so, z, false}, {in.X});
    }

    void mul_layer(const Str& k) {  // (a - za) * (b - zb) / 4
        const Layer& x = net.at(k);
        tensor(x.inp[0], wide[k]);
        const In a = tensor(x.inp[0], wide[k]), b = tensor(x.inp[1], wide[k]);
        if (wide[k]) {  // a * b - a * zb - b * za + za * zb
            const i64 za = a.t->z, zb = b.t->z;
            Q y;
            y.op = "ew_mult", y.h = x.h, y.w = x.w, y.c = y.o = x.o, y.cs = {x.o, x.o}, y.ho = x.ho, y.wo = x.wo, y.inp = {a.name, b.name}, y.bits = "a16_w16_a16", y.act = "linear", y.orig = x.t;
            y.P = {{"zero_point_in_0", num(double(za))}, {"zero_point_in_1", num(double(zb))}, {"zero_point_in", num(double(za))}, {"bias", arr('i', {x.o}, Vec(sz(x.o), double(za * zb)))}, {"bias_factor", num(1)}, {"bias_feed_repeat", num(1)}, {"output_stage/mult_shift", num(0)}, {"precision_split_zp", num(0, '?')}};
            Vec A(a.t->s);
            for (size_t c = 0; c < A.size(); c++) A[c] *= b.t->s[c];
            const i64 z = zero(k);
            const FMap& f = F[k];
            const Vec so = one_slope(k, f.px(), A, z, G[k], [&](i64 i, i64 c) { return double(f.at(i)[c]); }, [&](i64 i, i64 c) { return double((i64(a.X->at(i)[c]) - za) * (i64(b.X->at(i)[c]) - zb)); }, y.P, 0, true);
            store(k, std::move(y), {so, z, true}, {a.X, b.X});
            return;
        }
        const Arr two = arr('b', {1, 1, x.o, 1}, Vec(sz(x.o), 2.));
        const i64 za = a.t->z, zb = b.t->z;
        Q y;
        y.op = "ew_mult", y.h = x.h, y.w = x.w, y.c = y.o = x.o, y.cs = {x.o, x.o}, y.ho = x.ho, y.wo = x.wo, y.inp = {a.name, b.name}, y.act = "linear", y.orig = x.t;
        y.P = {{"kernel_a", two}, {"kernel_b", two}, {"zp_kernel_a", num(0)}, {"zp_kernel_b", num(0)}, {"output_stage/mult_shift", num(1)}, {"ew_mult_apu_shift", num(2)}, {"bias_factor", num(2)}, {"bias_feed_repeat", num(1)}, {"bias_in_a", num(double(-za))}, {"bias_in_b", num(double(-zb))}, {"zero_point_in", num(double(za))}};
        Vec A(a.t->s);
        for (size_t c = 0; c < A.size(); c++) A[c] = A[c] * b.t->s[c] * 4;
        const i64 z = zero(k);
        const FMap& f = F[k];
        const Vec so = one_slope(k, f.px(), A, z, G[k], [&](i64 i, i64 c) { return double(f.at(i)[c]); }, [&](i64 i, i64 c) { return double(even((a.X->at(i)[c] - za) * (b.X->at(i)[c] - zb), 2)); }, y.P);
        store(k, std::move(y), {so, z, false}, {a.X, b.X});
    }

    void attn_layer(const Str& k);
    IntNet run();
};

// six layers: products q k, largest of every row, exp of the difference, 1 / sum, product, products with v
void Quantizer::attn_layer(const Str& k) {
    const Layer& x = net.at(k);
    const Unit U = unit("a8_w8_a8");
    for (auto& a : x.inp) tensor(a, false);
    const In q_ = tensor(x.inp[0], false), k_ = tensor(x.inp[1], false), v_ = tensor(x.inp[2], false);
    const i64 g = x.groups, T = x.w, n = q_.X->n, c = g * T, zq = q_.t->z;
    const Heads p0 = softmax(x, heads(F[x.inp[0]], g), heads(F[x.inp[1]], g));
    const Params no{{"zp_kernel", num(0)}, {"bias_factor", num(2)}, {"bias_feed_repeat", num(1)}, {"output_stage/mult_shift", num(1)}};
    auto put = [&](const Str& name, const char* op, std::vector<Str> inp, Ints cs, i64 o_, Params P, Form f, bool tr = false) -> const IMap& {
        Q y;
        y.op = op, y.h = y.ho = 1, y.w = y.wo = T, y.c = cs[0], y.cs = cs, y.o = o_, y.inp = inp, y.P = std::move(P), y.groups = g, y.act = "linear", y.orig = x.t, y.tr = tr;
        std::vector<const IMap*> in;
        for (auto& a : inp) in.push_back(&X.at(a));
        store(name, std::move(y), std::move(f), in);
        return X.at(name);
    };
    // products A[t, j] B[u, j] over j (turn: A[t, j] B[j, u]), smallest shift that fits
    auto product = [&](const Heads& a, const Heads& b, bool turn_, int& s) {
        const i64 J = a.f, M = turn_ ? b.f : b.T;
        Heads y{n, g, T, M, Vec(sz(n * g * T * M))};
        for (s = 1; s <= 4; s++) {
            double big = 0;
#pragma omp parallel for collapse(2) schedule(static) reduction(max : big)
            for (i64 i = 0; i < n; i++) for (i64 h = 0; h < g; h++) for (i64 t_ = 0; t_ < T; t_++) for (i64 u = 0; u < M; u++) {
                i64 r = 0;
                for (i64 j = 0; j < J; j++) r += even(i64(a.at(i, h, t_)[j]) * i64(turn_ ? b.at(i, h, j)[u] : b.at(i, h, u)[j]), s);
                y.at(i, h, t_)[u] = double(r);
                big = std::max(big, std::fabs(double(r)));
            }
            if (big * 1.25 < 32767 || s == 4) break;
        }
        return y;
    };
    int s = 1;
    const Heads Kh = heads(*k_.X, g);
    Heads Kf{Kh.n, g, Kh.T, x.c / g, {}};
    Kf.v.resize(sz(Kf.n * g * Kf.T * Kf.f));
    for (i64 i = 0; i < n; i++) for (i64 h = 0; h < g; h++) for (i64 u = 0; u < Kh.T; u++) std::copy_n(Kh.at(i, h, u), Kf.f, Kf.at(i, h, u));
    const Heads qk = product(heads(*q_.X, g), Kf, false, s);
    const double A = double(q_.t->s[0] * k_.t->s[0]) * double(1 << s) * x.mul;
    const Ints rows_ = sample(n * g * T, 3000);
    Mat ar(i64(rows_.size()), T);
    double hi = -INF, lo = INF;
    for (size_t i = 0; i < rows_.size(); i++) for (i64 u = 0; u < T; u++) { const double v = ar[i64(i)][u] = wrap(qk.v[sz(rows_[i] * T + u)], 16); hi = std::max(hi, v), lo = std::min(lo, v); }
    double best = INF, R = 0;
    bool first = true;
    i64 bm = 0, be = 0, bo = 0;
    for (int i = 0; i < 49; i++) {
        const auto [m, e] = mant(8. * p2(i / 8.) * 255 / (hi - lo + 1e-9), U);
        if (!m) continue;
        const double r = p2(double(e + U.base + U.fin)) / double(m);
        const i64 of = lrint2((255 - hi / r) * 8);
        if (std::llabs(of) > reach(U)) continue;
        Vec d(ar.v.size()), row(sz(T));
        for (i64 a = 0; a < ar.r; a++) {
            for (i64 u = 0; u < T; u++) row[sz(u)] = double(piece(i64(ar[a][u]), m, int(e) + U.base, of, U)) * r * A;
            softrow(row.data(), T);
            for (i64 u = 0; u < T; u++) { const double w = row[sz(u)] - p0.v[sz(rows_[sz(a)] * T + u)]; d[sz(a * T + u)] = w * w; }
        }
        const double v = mean(d);
        if (first || v < best) best = v, bm = m, be = e, bo = of, R = r, first = false;
    }
    if (first) throw Unsupported(k + ": no scale for the products");
    Params P = no;
    P.erase("bias_factor");
    P["kernel"] = arr('b', {0}, {}), P["output_stage/mult_shift"] = num(s), P["zp_feed_repeat"] = arr('l', {1}, {4}), P["zp_x_vals"] = arr('l', {2}, {double(zq), double(zq)}), P["zero_point_in"] = num(double(zq));
    constants(P, {{}, {bm}, {be}, {bo}}, false);
    const i64 zt = std::min<i64>(std::max<i64>(bo >> 3, 0), 255);
    const double st = R * A;
    const Heads L = heads(put(k + "_qk", "matmul", {q_.name, k_.name}, {x.c, k_.X->c}, c, P, {Vec(sz(c), st), zt, false}, true), g);
    // ---- exp(a - largest a)
    const Heads M = heads(put(k + "_max", "reduce_max", {k + "_qk"}, {c}, g, {}, {Vec(sz(g), st), zt, false}), g);
    Vec w(256, 1e-3), full(256);
    double most = 0;
    {
        Vec cnt(256, 0.);
        for (i64 i = 0; i < n * g * T; i++) {
            Vec e;
            for (i64 u = 0; u < T; u++) { const double d = L.v[sz(i * T + u)] - M.v[sz(i)]; cnt[sz(i64(d) + 255)]++; e.push_back(std::exp(d * R * A)); }
            most = std::max(most, psum(e));
        }
        for (size_t i = 0; i < 256; i++) w[i] += cnt[i] / double(n * g * T * T), full[i] = double(i) - 255;
    }
    const i64 f = most * 256 < 32000 ? 2 : 1, peak = std::min<i64>(255, i64(64000. / double(f) / most));
    {
        Ints a;
        Vec y;
        for (double v : full) a.push_back(63 * i64(v)), y.push_back(double(peak) * std::exp(v * R * A));
        P = no, P["kernel"] = arr('b', {2 * c}, {}), P["bias"] = arr('i', {c}, Vec(sz(c), 0.)), P["zero_point_in"] = num(double(zt));
        Vec& K = P["kernel"].v;
        K.assign(sz(2 * c), 126.), std::fill(K.begin() + c, K.end(), -126.);
        constants(P, fit(a, w, y, U), false);
    }
    const Heads S = heads(put(k + "_exp", "ew_sub", {k + "_qk", k + "_max"}, {c, g}, c, P, {Vec(sz(c), 1 / double(peak)), 0, false}), g);
    // ---- 1 / sum
    double sr = 0;
    {
        std::map<i64, double> W;
        const double half = double(peak * f) / 2;
        for (i64 i = 0; i < n * g * T; i++) {
            i64 a = 0;
            double r = 0;
            for (i64 u = 0; u < T; u++) { const i64 v = i64(S.v[sz(i * T + u)]); a -= even(v * f, 1), r += double(v * v); }
            W[a] += r, sr = std::max(sr, half / double(-a));
        }
        sr /= 255;
        Vec v, wn, wr;
        for (auto& [a, r] : W) v.push_back(double(a)), wr.push_back(r);
        const double tot = psum(wr);
        for (auto& r : wr) r /= tot;
        const double from = std::max(-v.back() * .7, double(peak) * .4 * double(f) / 2), to = std::min(-v.front() * 1.3, 32767.);
        Vec G0 = linspace(std::log10(from), std::log10(to), 300);
        std::set<i64> g0;
        for (size_t i = 0; i < 300; i++) g0.insert(lrint2(i == 0 ? from : i == 299 ? to : std::pow(10., G0[i])));
        std::map<i64, double> all;
        for (size_t i = 0; i < v.size(); i++) all[i64(v[i])] = wr[i];
        for (i64 a : g0) all.emplace(-a, .02 / double(g0.size()) * (interp(double(-a), v, wr) * double(v.size()) + .1));
        Ints a;
        Vec y;
        for (auto& [q, r] : all) a.push_back(q), wn.push_back(r), y.push_back(half / double(-q) / sr);
        P = no, P["kernel"] = arr('b', {1, 1, T, g}, Vec(sz(T * g), double(-f))), P["bias"] = arr('i', {g}, Vec(sz(g), 0.)), P["zero_point_in"] = num(0);
        constants(P, fit(a, wn, y, U), false);
    }
    const Heads I = heads(put(k + "_inv", "reduce_sum", {k + "_exp"}, {c}, g, P, {Vec(sz(g), sr), 0, false}), g);
    // ---- the weights of the tokens
    const Heads V = heads(*v_.X, g), Vf = heads(F[x.inp[2]], g);
    Vec g2(sz(c));
    double mix = 0;
    for (i64 h = 0; h < g; h++) {
        double r = 0;
        for (i64 i = 0; i < n; i++) for (i64 u = 0; u < T; u++) for (i64 j = 0; j < Vf.f; j++) { const double e = Vf.at(i, h, u)[j]; r += e * e; }
        for (i64 u = 0; u < T; u++) g2[sz(h * T + u)] = r / double(n * T * Vf.f);
        for (i64 i = 0; i < n; i++) for (i64 t_ = 0; t_ < T; t_++) for (i64 j = 0; j < V.f; j++) { double e = 0; for (i64 u = 0; u < T; u++) e += p0.at(i, h, t_)[u] * V.at(i, h, u)[j]; mix = std::max(mix, std::fabs(e)); }
    }
    P = no;
    P["kernel_a"] = arr('b', {1, 1, g, 1}, Vec(sz(g), 2.)), P["kernel_b"] = arr('b', {1, 1, c, 1}, Vec(sz(c), 2.)), P["ew_mult_apu_shift"] = num(2);
    for (auto* m : {"zp_kernel_a", "zp_kernel_b", "bias_in_a", "bias_in_b", "zero_point_in"}) P[m] = num(0);
    Vec so = one_slope(k, n * T, Vec(sz(c), sr / double(peak) * 4), 0, g2,
        [&](i64 r, i64 j) { return p0.at(r / T, j / T, r % T)[j % T]; },
        [&](i64 r, i64 j) { return double(even(i64(I.at(r / T, j / T, r % T)[0]) * i64(S.at(r / T, j / T, r % T)[j % T]), 2)); }, P, mix * 1.3 / 16 / 32767);
    const Heads W = heads(put(k + "_soft", "ew_mult", {k + "_inv", k + "_exp"}, {g, c}, c, P, {so, 0, false}), g);
    // ---- products with v
    const Heads pv = product(W, V, true, s);
    const i64 z = zero(k);
    Vec Av(v_.t->s);
    for (auto& e : Av) e = so[0] * e * double(1 << s);
    P = no;
    P.erase("bias_factor");
    P["kernel"] = arr('b', {0}, {}), P["output_stage/mult_shift"] = num(s), P["zp_feed_repeat"] = arr('l', {1}, {1}), P["zp_x_vals"] = arr('l', {2}, {0, 0}), P["zero_point_in"] = num(0);
    const FMap& fy = F[k];
    so = one_slope(k, n * T, Av, z, G[k], [&](i64 r, i64 j) { return double(fy.at(r)[j]); }, [&](i64 r, i64 j) { return wrap(pv.at(r / T, j / pv.f, r % T)[j % pv.f], 16); }, P);
    put(k, "matmul", {k + "_soft", v_.name}, {c, v_.X->c}, x.o, P, {so, z, false});
}

IntNet Quantizer::run() {
    std::map<Str, std::pair<double, double>> span;   // inputs that are only moved into one tensor share their range
    for (auto& i : net.L) {
        if (i.op != "input") continue;
        const FMap& f = F[i.name];
        auto& [lo, hi] = span.emplace(root[i.name], std::make_pair(0., 0.)).first->second;
        lo = std::min(double(*std::min_element(f.v.begin(), f.v.end())), lo), hi = std::max(double(*std::max_element(f.v.begin(), f.v.end())), hi);
    }
    for (auto& i : net.L) {
        if (i.op != "input") continue;
        const FMap& f = F[i.name];
        const auto [lo, hi] = span.at(root[i.name]);
        double s = (hi - lo) / 255;
        if (s == 0) s = 1;
        const i64 z = i64(clip(rint2(-lo / s), 0, 255));
        s = std::max(z ? -lo / double(z) : 0., z < 255 ? hi / double(255 - z) : 0.);
        if (s == 0) s = 1;
        Q y;
        y.name = i.name, y.op = "input_layer", y.h = y.ho = i.h, y.w = y.wo = i.w, y.c = i.c, y.cs = {i.c}, y.o = i.o, y.orig = net.t_ins.at(size_t(std::stoi(i.name.substr(5))) - 1);
        const double s32 = double(float(s));
        y.P = {{"layer_params/output_scales", arr('f', {1, i.o}, Vec(sz(i.o), s32))}, {"layer_params/output_zero_points", arr('f', {1, i.o}, Vec(sz(i.o), double(z)))}, {"zero_point_out", num(double(z))}};
        q.L.push_back(y);
        t[i.name] = {Vec(sz(i.o), s), z, false};
        IMap a(f.n, f.h, f.w, f.c);
        for (size_t j = 0; j < a.v.size(); j++) a.v[j] = int32_t(clip(rint2(double(f.v[j]) / s32 + double(z)), 0, 255));
        X[i.name] = std::move(a);
    }
    std::map<Str, int> left;
    for (auto& x : net.L) for (auto& a : x.inp) left[a]++;
    for (auto& x : net.L) {
        const Str& k = x.name;
        if (x.op == "input") continue;
        if (MOVE.count(x.op)) move_layer(k);
        else if (x.op == "ew_add") add_layer(k);
        else if (x.op == "gap") gap_layer(k);
        else if (x.op == "mul") mul_layer(k);
        else if (x.op == "attn") attn_layer(k);
        else weight_layer(k);
        if (log) {
            const FMap& y = F[k];
            const Form& f = t[k];
            double e = 0, p = 0;
#pragma omp parallel for schedule(static) reduction(+ : e, p)
            for (i64 r = 0; r < y.px(); r++) for (i64 c = 0; c < y.c; c++) { const double v = y.at(r)[c], d = double(X[k].at(r)[c] - f.z) * f.s[sz(c)] - v; e += d * d, p += v * v; }
            char b[160];
            std::snprintf(b, sizeof b, "%-14s %s %6.1f dB", k.c_str(), q.at(k).bits.c_str(), 10 * std::log10(std::max(p / double(y.v.size()), 1e-30) / std::max(e / double(y.v.size()), 1e-30)));
            log(b);
        }
        Z.erase(k);
        for (auto& a : x.inp)
            if (!--left[a] && !net.is_output(a))
                for (auto* e : {"", "_to8", "_to16", "_qk", "_max", "_exp", "_inv", "_soft"}) X.erase(a + e), F.erase(a + e), Z.erase(a + e);
    }
    for (size_t j = 0; j < net.outputs.size(); j++) {
        const Layer& x = net.at(net.outputs[j]);
        const Form& f = t[x.name];
        Q y;
        y.name = "output" + str(i64(j + 1)), y.op = "output_layer", y.h = y.ho = x.ho, y.w = y.wo = x.wo, y.c = y.o = x.o, y.cs = {x.o}, y.inp = {x.name}, y.bits = q.at(x.name).bits, y.orig = net.t_out[j];
        Vec s32(f.s);  // a join of branches: every branch has its own scale
        for (auto& v : s32) v = double(float(v));
        for (auto* a : {"input", "output"}) y.P[Str("layer_params/") + a + "_scales"] = arr('f', {1, x.o}, s32), y.P[Str("layer_params/") + a + "_zero_points"] = arr('f', {1, x.o}, Vec(sz(x.o), double(f.z)));
        q.L.push_back(y);
    }
    return std::move(q);
}

double db(const FMap& y, const Map<double>& e) {
    double a = 0, b = 0;
    for (size_t i = 0; i < y.v.size(); i++) { const double v = y.v[i], d = v - e.v[i]; a += v * v, b += d * d; }
    return 10 * std::log10(std::max(a, 1e-300) / std::max(b, 1e-300));
}

Str stem(Str k) {  // layer a new layer was made from
    for (;;) {
        size_t i = k.size();
        while (i && std::isdigit(static_cast<unsigned char>(k[i - 1]))) i--;
        if (i == k.size() || i < 2 || k[i - 2] != '_' || !std::strchr("pqu", k[i - 1])) return k;
        k.resize(i - 2);
        const bool more = [&] { size_t j = k.size(); while (j && std::isdigit(static_cast<unsigned char>(k[j - 1]))) j--; return j < k.size() && j >= 2 && k[j - 2] == '_' && std::strchr("pqu", k[j - 1]); }();
        if (!more && k.size() > 3 && k.compare(k.size() - 3, 3, "_in") == 0) { k.resize(k.size() - 3); return k; }
    }
}
}  // namespace

IntNet quantize(const Net& net, const FMap& calib, const Bits& bits, const Opt& o, const Parts& parts, const Log& log) {
    Count which;
    if (parts.pick) {
        Quantizer G(net, calib, bits, o, true);
        which = choose_parts(net, G.F, G.Z, bits, G.G, parts.gain, parts.cap, log);
    } else if (parts.all > 1) for (auto& x : net.L) which[x.name] = parts.all;
    for (auto& [k, m] : parts.of) which[k] = m;
    Net n = widen(plus(split(net, calib, which), calib, log), bits, log);
    Bits b = bits;
    if (b.list) for (auto& x : n.L) b.of[x.name] = bits.of.count(x.name) ? bits.of.at(x.name) : bits(stem(x.name));
    Quantizer q(n, calib, b, o);
    q.log = log;
    return q.run();
}

// like db, but only what changes counts as signal: the mean of every channel is taken off (a nearly constant output looks perfect in db)
double cdb(const FMap& y, const Map<double>& e) {
    Vec m(sz(y.c), 0.);
    for (i64 p = 0; p < y.px(); p++) for (i64 c = 0; c < y.c; c++) m[sz(c)] += double(y.at(p)[c]);
    for (auto& v : m) v /= double(y.px());
    double a = 0, b = 0;
    for (size_t i = 0; i < y.v.size(); i++) { const double v = y.v[i], d = v - e.v[i], u = v - m[i % sz(y.c)]; a += u * u, b += d * d; }
    return 10 * std::log10(std::max(a, 1e-300) / std::max(b, 1e-300));
}

Vec score(const Net& net, const IntNet& q, const FMap& given, bool centred) {
    const auto starts = q.ends("input_layer");
    std::vector<IMap> xs;
    FMap all;
    for (size_t k = 0; k < starts.size(); k++) {
    const Q& i = q.at(starts[k]);
    const FMap& img = k ? given.more.at(k - 1) : given;
    const double s = i.P.at("layer_params/output_scales").v[0], z = i.P.at("layer_params/output_zero_points").v[0];
    IMap x(img.n, img.h, img.w, img.c);
    FMap y(img.n, img.h, img.w, img.c);
    for (size_t j = 0; j < x.v.size(); j++) x.v[j] = int32_t(clip(rint2(double(img.v[j]) / s + z), 0, 255)), y.v[j] = float((x.v[j] - z) * s);
    xs.push_back(std::move(x));
    if (k) all.more.push_back(std::move(y)); else all = std::move(y);
    }
    std::vector<const IMap*> in;
    for (auto& x : xs) in.push_back(&x);
    Maps F;
    forward(net, all, F, nullptr, false);
    const auto R = build(q).run(in);
    const auto ends = q.ends("output_layer");
    Vec r;
    for (size_t j = 0; j < net.outputs.size(); j++) {
        const Params& P = q.at(ends[j]).P;
        const Vec& a = P.at("layer_params/output_scales").v;
        const double b = P.at("layer_params/output_zero_points").v[0];
        Map<double> e(R[j].n, R[j].h, R[j].w, R[j].c);
        for (size_t c = 0; c < e.v.size(); c++) e.v[c] = (R[j].v[c] - b) * a[c % a.size()];
        r.push_back(centred ? cdb(F.at(net.outputs[j]), e) : db(F.at(net.outputs[j]), e));
    }
    return r;
}

IntNet choose(const Net& net, const FMap& calib, double target, const Opt& o, const Parts& parts, Bits& used, const Log& log, bool centred, i64 most) {
    FMap fit_ = calib, held = calib;
    if (calib.n > 1) {
        const i64 n = std::max<i64>(1, calib.n / 4);
        fit_ = some(calib, 0, calib.n - n), held = some(calib, calib.n - n, n);
    }
    std::vector<Str> names;
    for (auto& x : net.L) if (WORK.count(x.op)) names.push_back(x.name);
    auto err = [&](const Bits& b) { double s = 0; const Vec v = score(net, quantize(net, fit_, b, o, parts), held, centred); for (double d : v) s += std::pow(10., -d / 10); return s / double(v.size()); };
    auto say = [&](const char* f, double a, double b, double c) { if (log) { char t_[160]; std::snprintf(t_, sizeof t_, f, a, b, c); log(t_); } };
    Bits full;
    full.list = true;
    for (auto& k : names) full.of[k] = 16;
    const double want = std::pow(10., -target / 10), base = err(full);
    if (base > want) say("target %.1f dB is out of reach on the held-out images: all 16 bit gives %.1f dB", target, -10 * std::log10(base), 0);
    const size_t step = (names.size() + sz(most) - 1) / sz(most);  // large net: groups of neighbours are judged together
    std::vector<std::vector<Str>> grp;
    for (size_t i = 0; i < names.size(); i += step) grp.emplace_back(names.begin() + i64(i), names.begin() + i64(std::min(i + step, names.size())));
    Vec harm(grp.size());
    // Run sequentially so peak RAM stays 1x (OpenMP + GPU parallelize inside each quantize() call)
    for (size_t i = 0; i < grp.size(); i++) {
        Bits b = full;
        for (auto& k : grp[i]) b.of[k] = 8;
        harm[i] = err(b) - base;
    }
    std::vector<size_t> order(grp.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return harm[a] > harm[b]; });
    auto pick = [&](int m) { Bits b = full; for (size_t i = 0; i < order.size(); i++) for (auto& k : grp[order[i]]) b.of[k] = int(i) < m ? 16 : 8; return b; };
    int lo = -1, hi = int(grp.size());
    while (hi - lo > 1) {
        const int m = (lo + hi) / 2;
        const double e = err(pick(m));
        say("%.0f of %.0f groups of layers at 16 bit: %.1f dB", m, double(grp.size()), -10 * std::log10(e));
        (e <= want ? hi : lo) = m;
    }
    used = pick(hi);
    return quantize(net, calib, used, o, parts, log);
}

}  // namespace oq

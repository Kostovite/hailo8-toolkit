#include "curves.hpp"

namespace oq {
namespace {

struct Part : Fn {  // sign * (f(x held inside a .. b) - f(start)): rises from 0
    std::shared_ptr<Fn> f;
    double a, b, sign, at0 = 0;
    Part(std::shared_ptr<Fn> f_, double a_, double b_, double s, int i, double lo) : f(std::move(f_)), a(a_), b(b_), sign(s) { name = f->name + "_" + str(i); at0 = (*this)(std::max(a, lo)); }
    using Fn::operator();
    void run(const double* x, double* y, i64 n) const override {
        Vec t(static_cast<size_t>(n));
        for (i64 i = 0; i < n; i++) t[size_t(i)] = clip(x[i], a, b);
        f->run(t.data(), y, n);
        for (i64 i = 0; i < n; i++) y[i] = sign * y[i] - at0;
    }
};

struct Half : Fn {  // what f has above zero, or what -f has above zero as a function of the negated sum
    std::shared_ptr<Fn> f;
    double sign;
    Half(std::shared_ptr<Fn> f_, double s) : f(std::move(f_)), sign(s) { homog = !f || f->homog; name = (f ? f->name : Str("x")) + (s > 0 ? "_plus" : "_minus"); }
    using Fn::operator();
    void run(const double* x, double* y, i64 n) const override {
        Vec t(static_cast<size_t>(n));
        for (i64 i = 0; i < n; i++) t[size_t(i)] = sign * x[i];
        if (f) f->run(t.data(), y, n); else std::copy(t.begin(), t.end(), y);
        for (i64 i = 0; i < n; i++) y[i] = std::max(sign * y[i], 0.);
    }
};

Vec cuts(const Fn& f, const Vec& z, int m) {
    const double lo = minv(z) - 1e-6, hi = maxv(z) + 1e-6;
    const i64 n = 20001;
    const Vec x = linspace(lo, hi, n), y = f(x);
    double big = 0;
    for (double v : y) big = std::max(big, std::fabs(v));
    std::vector<std::pair<i64, int>> d;
    for (i64 i = 0; i + 1 < n; i++) { const double t = y[size_t(i + 1)] - y[size_t(i)]; if (std::fabs(t) > 1e-7 * big / 100) d.push_back({i, t > 0 ? 1 : -1}); }
    Vec B{lo};
    int turns = 0;
    for (size_t i = 0; i + 1 < d.size(); i++) if (d[i].second != d[i + 1].second && turns < m - 1) { B.push_back(x[size_t((d[i].first + d[i + 1].first + 1) / 2)]); turns++; }
    B.push_back(hi);
    const i64 nb = n - 2;
    const Vec ed = linspace(lo, hi, nb + 1);
    Vec h(size_t(nb), 0.);
    for (double v : z) {
        if (v < lo || v > hi) continue;
        i64 j = i64((v - lo) / (hi - lo) * double(nb));
        if (j == nb) j--;
        if (v < ed[size_t(j)]) j--;
        else if (v >= ed[size_t(j + 1)] && j != nb - 1) j++;
        h[size_t(j)] += 1;
    }
    const double tot = psum(h);
    for (auto& v : h) v /= tot;
    Vec c{0.};
    double s = 0;
    const double eps = (1e-10 * big) * (1e-10 * big);
    for (i64 i = 0; i < nb; i++) {
        double t = 0;
        for (i64 j = std::max<i64>(0, i - 200); j <= std::min(nb - 1, i + 200); j++) t += h[size_t(j)] * (1 / 401.);
        t += 1e-6 / double(n);
        const double q = y[size_t(i + 2)] - y[size_t(i + 1)] - (y[size_t(i + 1)] - y[size_t(i)]);
        s += std::pow((q * q + eps) * t, .2);
        c.push_back(s);
    }
    const Vec x1(x.begin() + 1, x.end());
    const Vec X1(x1.begin(), x1.begin() + i64(c.size()));
    auto C = [&](double v) { return interp(v, X1, c); };
    while (int(B.size()) - 1 < m) {
        Vec v;
        for (size_t i = 0; i + 1 < B.size(); i++) v.push_back(C(B[i + 1]) - C(B[i]));
        const double top = maxv(v);
        for (auto& e : v) e = rint2(e / top * 1e6);  // the halves of a stretch are equal: the first one counts
        const size_t k = size_t(std::max_element(v.begin(), v.end()) - v.begin());
        B.insert(B.begin() + i64(k) + 1, interp((C(B[k]) + C(B[k + 1])) / 2, c, X1));
    }
    const double g = p2(std::floor(std::log2(hi - lo)) - 10);
    for (auto& b : B) b = rint2(b / g) * g;
    return Vec(B.begin() + 1, B.end() - 1);
}

Vec thin(const FMap& a, i64 most = 400000) {
    const size_t st = size_t(std::max<i64>(1, i64(a.v.size()) / most));
    Vec z;
    for (size_t i = 0; i < a.v.size(); i += st) z.push_back(double(a.v[i]));
    return z;
}

Vec borders(const Fn& f, const Vec& z, int m) {
    Vec b{-INF};
    if (m > 1) { const Vec c = cuts(f, z, m); b.insert(b.end(), c.begin(), c.end()); }
    b.push_back(INF);
    return b;
}

bool has(const std::vector<Str>& v, const Str& k) { return std::find(v.begin(), v.end(), k) != v.end(); }
bool whole(const Layer& y) { return y.op == "conv" && y.groups == 1; }

Layer joined(const Layer& x, const Str& name, i64 m) {
    Layer c = x;
    c.name = name, c.op = "concat", c.act = nullptr, c.inp.clear(), c.t.clear(), c.c = c.o = m * x.o, c.h = x.ho, c.w = x.wo;
    c.k = c.s = c.groups = c.d = 1;
    c.sw = 0, c.pads.clear();
    c.ci = 0, c.W.clear(), c.b.clear();
    return c;
}

// weights [k, k, ci, o] -> [g0 W, g1 W, ..] along the inputs
void stack(Layer& y, const Vec& sign) {
    const i64 K = y.k * y.k, r = y.ci * y.o;
    Vec W;
    for (i64 a = 0; a < K; a++) for (double g : sign) for (i64 i = 0; i < r; i++) W.push_back(g * y.W[size_t(a * r + i)]);
    y.W = std::move(W), y.ci *= i64(sign.size()), y.c = y.ci;
}

void eye(Layer& y, i64 c, i64 o) {
    y.op = "conv", y.k = y.s = y.d = y.groups = 1, y.sw = 0, y.pads.clear(), y.c = y.ci = c, y.o = o;
    y.W.assign(size_t(c * o), 0.), y.b.assign(size_t(o), 0.);
    for (i64 i = 0; i < o; i++) y.W[size_t(i % c * o + i)] = 1;
}
}  // namespace

Net split(const Net& net, const FMap& img, const Count& parts) {
    if (parts.empty()) return net;
    Maps F, Z;
    forward(net, img, F, &Z);
    Net out = net;
    std::vector<Layer> L;
    std::map<Str, Str> moved;  // reader fed by joined parts
    std::vector<std::pair<Str, std::pair<Str, Vec>>> todo;
    for (auto& x0 : net.L) {
        Layer x = x0;
        for (auto& [r, q] : todo) if (r == x.name) { x.inp = {q.first}; stack(x, q.second); }
        const auto it = parts.find(x.name);
        const int m = it == parts.end() ? 1 : it->second;
        if (m < 2 || !x.act || x.act->homog) { L.push_back(x); continue; }
        const Vec z = thin(Z.at(x.name)), b = borders(*x.act, z, m);
        const double lo = minv(z), hi = maxv(z);
        std::vector<std::shared_ptr<Part>> P;
        Vec sg;
        double at0 = (*x.act)(0.);
        for (int i = 0; i < m; i++) {
            const double l = b[size_t(i)], r = b[size_t(i + 1)], u = (*x.act)(std::max(l, lo)), v = (*x.act)(std::min(r, hi));
            P.push_back(std::make_shared<Part>(x.act, l, r, v >= u ? 1. : -1., i, lo));
            sg.push_back(P.back()->sign);
        }
        double s = 0;
        for (auto& p : P) s += p->sign * (*p)(0.);
        P.back()->at0 -= P.back()->sign * (at0 - s);
        Layer cat = joined(x, x.name + "_parts", m);
        for (int i = 0; i < m; i++) {
            Layer y = x;
            y.name = x.name + "_p" + str(i), y.act = P[size_t(i)], y.t.clear();
            cat.inp.push_back(y.name);
            L.push_back(y);
        }
        L.push_back(cat);
        const auto R = net.readers(x.name);
        bool all = !net.is_output(x.name) && !R.empty();
        for (auto* r : R) all = all && whole(*r);
        if (all) for (auto* r : R) todo.push_back({r->name, {cat.name, sg}});
        else {
            Layer y = cat;
            const i64 c = x.o;
            y.name = x.name, y.op = "conv", y.inp = {cat.name}, y.t = x.t, y.o = c, y.ci = y.c = m * c;
            y.b.assign(size_t(c), 0.), y.W.assign(size_t(m * c * c), 0.);
            for (i64 i = 0; i < m; i++) for (i64 j = 0; j < c; j++) y.W[size_t((i * c + j) * c + j)] = sg[size_t(i)];
            L.push_back(y);
        }
    }
    out.L = std::move(L);
    return out;
}

Net plus(const Net& net, const FMap& img, const Log& log) {
    Maps F, Z;
    auto pads = [](const Layer& y) { return y.op == "conv" && y.groups > 1 && (y.k > 3 || (y.d > 1 && y.k > 1)); };  // whole and depthwise layers have any zero point now (RULES 102, 36, 57, 61, 62)
    for (auto& x : net.L) {
        const Str k = x.name;
        std::vector<Str> R;
        bool bad = false, alone = !net.is_output(k);
        for (auto* y : net.readers(k)) { bad = bad || pads(*y); alone = alone && whole(*y); }
        if (!bad) continue;
        if (F.empty()) forward(net, img, F, &Z);
        const FMap& f = F.at(k);
        if (*std::min_element(f.v.begin(), f.v.end()) >= 0) continue;
        for (auto* y : net.readers(k)) if (alone || pads(*y)) R.push_back(y->name);
        struct P { double g, s; std::shared_ptr<Fn> f; };
        std::vector<P> parts;
        if (x.op == "conv" || x.op == "dw" || (x.op == "ew_add" && x.act)) {
            const FMap& a = Z.at(k);
            const double lo = *std::min_element(a.v.begin(), a.v.end()), hi = *std::max_element(a.v.begin(), a.v.end());
            Vec y = linspace(lo, hi, 20001);
            if (x.act) y = (*x.act)(y);
            const double r = maxv(y) - minv(y);
            double fall = INF;
            for (size_t i = 0; i + 1 < y.size(); i++) fall = std::min(fall, y[i + 1] - y[i]);
            if (fall >= -1e-6 * r) {
                if (x.op != "ew_add") parts = {{1, 1, std::make_shared<Half>(x.act, 1.)}, {-1, -1, std::make_shared<Half>(x.act, -1.)}};
            } else if (std::fabs(y[0]) < .002 * r) {
                const Vec b = borders(*x.act, Vec(a.v.begin(), a.v.end()), 2);
                for (int i = 0; i < 2; i++) {
                    const double s = (*x.act)(std::min(b[size_t(i + 1)], hi)) >= (*x.act)(std::max(b[size_t(i)], lo)) ? 1. : -1.;
                    parts.push_back({s, 1, std::make_shared<Part>(x.act, b[size_t(i)], b[size_t(i + 1)], s, i, lo)});
                }
            }
        }
        const bool own = parts.empty();
        if (own) parts = {{1, 1, std::make_shared<Half>(nullptr, 1.)}, {-1, -1, std::make_shared<Half>(nullptr, -1.)}};
        const Str stem = own ? R[0] + "_in" : k;
        const i64 m = i64(parts.size());
        std::vector<Layer> fresh;
        Layer cat = joined(x, stem + "_signed", m);
        Vec sg;
        for (i64 i = 0; i < m; i++) {
            Layer y = x;
            const P& p = parts[size_t(i)];
            if (own) { y.inp = {k}, y.h = x.ho, y.w = x.wo; eye(y, x.o, x.o); }
            y.name = stem + "_u" + str(i), y.act = p.f, y.t.clear(), y.plus = true;
            for (auto& v : y.W) v *= p.s;
            for (auto& v : y.b) v *= p.s;
            cat.inp.push_back(y.name), sg.push_back(p.g);
            fresh.push_back(y);
        }
        bool any = false;
        for (auto& r : R) any = any || whole(net.at(r));
        if (any) fresh.push_back(cat);
        Net out = net;
        out.L.clear();
        for (auto& v : net.L) {
            if (v.name == k) {
                if (!alone || own) out.L.push_back(v);
                out.L.insert(out.L.end(), fresh.begin(), fresh.end());
            } else if (!has(R, v.name)) out.L.push_back(v);
            else if (whole(v)) { Layer y = v; y.inp = {cat.name}; stack(y, sg); out.L.push_back(y); }
            else {
                Layer s = v;
                s.op = "ew_add", s.inp.clear(), s.h = v.ho, s.w = v.wo, s.c = v.o, s.k = s.s = s.d = s.groups = 1, s.sw = 0, s.pads.clear(), s.ci = 0, s.W.clear(), s.b.clear();
                for (i64 i = 0; i < m; i++) {
                    Layer u = v;
                    u.name = v.name + "_q" + str(i), u.inp = {stem + "_u" + str(i)}, u.act = nullptr, u.t.clear();
                    for (auto& w : u.W) w *= sg[size_t(i)];
                    if (i) std::fill(u.b.begin(), u.b.end(), 0.);
                    s.inp.push_back(u.name);
                    out.L.push_back(u);
                }
                out.L.push_back(s);
            }
        }
        if (log) { Str t; for (auto& r : R) t += (t.empty() ? "" : ", ") + r; log(k + ": stored as " + str(m) + " parts with zero point 0 for " + t); }
        return plus(out, img, log);
    }
    return net;
}

Net widen(const Net& net, const Bits& bits, const Log& log) {
    Net out = net;
    auto need = [&](const Layer& x) { return whole(x) && x.ho * x.wo > 1 && bits(x.name) == 16; };
    std::vector<Str> names;
    for (auto& x : net.L) names.push_back(x.name);
    for (auto& k : names) {
        const Layer x = out.at(k);
        std::vector<Str> R;
        for (auto* y : out.readers(k)) if (need(*y)) R.push_back(y->name);
        if ((x.op != "input" && x.op != "s2d") || x.o % 8 == 0 || x.o % 8 == 3 || R.empty()) continue;
        const i64 o = (x.o + 7) / 8 * 8;
        Layer y = out.at(R[0]);
        y.name = k + "_full", y.inp = {k}, y.act = nullptr, y.t.clear(), y.h = y.ho = x.ho, y.w = y.wo = x.wo;
        eye(y, x.o, o);
        for (auto& r : R) {
            Layer& v = out.at(r);
            Vec W;
            for (i64 a = 0; a < v.k * v.k; a++) { const auto b = v.W.begin() + a * v.ci * v.o; W.insert(W.end(), b, b + v.ci * v.o); W.insert(W.end(), size_t((o - x.o) * v.o), 0.); }
            v.inp = {y.name}, v.c = v.ci = o, v.W = std::move(W);
        }
        for (size_t i = 0; i < out.L.size(); i++) if (out.L[i].name == k) { out.L.insert(out.L.begin() + i64(i) + 1, y); break; }
        if (log) log(k + ": " + str(x.o) + " channels filled up to " + str(o) + " for 16 bit");
    }
    return out;
}

namespace {
double table_error(const Layer& x, const Mat& z, const Vec& g, bool wide, int m) {
    const Unit U = unit(wide ? "a16_w16_a16" : "a8_w8_a8");
    const size_t n = z.v.size();
    const Vec y0 = (*x.act)(z.v);
    std::vector<uint32_t> i(n);
    std::iota(i.begin(), i.end(), 0u);
    std::stable_sort(i.begin(), i.end(), [&](uint32_t a, uint32_t b) { return z.v[a] < z.v[b]; });
    double big = 0;
    for (double t : z.v) big = std::max(big, std::fabs(t));
    Ints j;
    for (double t : linspace(0, double(n), i64(std::min<size_t>(3001, n)))) if (j.empty() || j.back() != i64(t)) j.push_back(i64(t));
    const double A = 1.5 * big / (wide ? 2147483648. : 32768.) + 1e-30;
    Vec W, v;
    for (size_t b = 0; b + 1 < j.size(); b++) {
        double s = 0, t = 0;
        for (i64 q = j[b]; q < j[b + 1]; q++) { const size_t at = i[size_t(q)]; const double w = g[at % size_t(z.c)] + 1e-30; s += w; t += w * z.v[at]; }
        W.push_back(s), v.push_back(t / s);
    }
    const Vec b = borders(*x.act, z.v, m);
    Ints a;
    std::vector<size_t> u;
    {
        std::map<i64, size_t> first;
        for (size_t q = 0; q < v.size(); q++) first.emplace(lrint2(v[q] / A), q);
        for (auto& [k, q] : first) a.push_back(k), u.push_back(q);
    }
    double E = 0;
    for (size_t p = 0; p + 1 < b.size(); p++) {
        Vec t = v;
        for (auto& q : t) q = clip(q, b[p], b[p + 1]);
        Vec f = (*x.act)(t);
        const double f0 = f[0], s = f.back() >= f0 ? 1 : -1;
        for (auto& q : f) q = s > 0 ? q - f0 : f0 - q;
        const double lo = std::min(minv(f), 0.), so = std::max(maxv(f) - lo, 1e-9) / double((1 << U.ob) - 1) * (wide ? 1.5 : 1.);
        Vec c, w;
        for (size_t q : u) c.push_back((f[q] - lo) / so), w.push_back(W[q]);
        double e;
        fit(a, w, c, U, &e);
        E += e * so * so;
    }
    return E * psum(g);
}
}  // namespace

Count choose_parts(const Net& net, const Maps& F, const Maps& Z, const Bits& bits, const std::map<Str, Vec>& gains, double gain, double cap, const Log& log) {
    (void)F;
    constexpr int most = 4;
    constexpr i64 limit = 512;
    auto wide = [&](const Str& k) { return bits(k) == 16; };
    std::map<Str, double> mac;
    double rest = 0, base = 0;
    std::vector<const Layer*> C;
    for (auto& x : net.L) {
        mac[x.name] = x.ci ? double(x.W.size()) / double(x.op == "dw" ? x.groups : 1) * double(x.ho * x.wo) : double(x.ho * x.wo * x.o);
        base += mac[x.name];
        const bool w = x.op == "conv" || x.op == "dw" || x.op == "ew_add";
        if (w && x.act && !x.act->homog) C.push_back(&x);
        if (w) rest += wide(x.name) ? 3e-7 : 3e-4;
    }
    const size_t n = C.size();
    std::vector<Vec> E(n, Vec(most + 1, INF));
#pragma omp parallel for collapse(2) schedule(dynamic, 1)
    for (size_t i = 0; i < n; i++)
        for (int m = 1; m <= most; m++) {
            const Layer& x = *C[i];
            if (m > 1 && m * x.o > limit) continue;
            const FMap& a = Z.at(x.name);
            const i64 st = std::max<i64>(1, a.px() / 4096);
            Mat z((a.px() + st - 1) / st, a.c);
            for (i64 r = 0; r < z.r; r++) for (i64 c = 0; c < z.c; c++) z[r][c] = double(a.at(r * st)[c]);
            E[i][size_t(m)] = table_error(x, z, gains.at(x.name), wide(x.name), m);
        }
    using P = std::vector<int>;
    std::vector<double> more(n), once(n);
    for (size_t i = 0; i < n; i++) {
        const Layer& x = *C[i];
        const auto R = net.readers(x.name);
        bool direct = !net.is_output(x.name) && !R.empty();
        double s = 0;
        for (auto* y : R) { direct = direct && whole(*y); s += mac[y->name]; }
        more[i] = mac[x.name] + (direct ? s : 0), once[i] = direct ? 0 : double(x.o * x.o * x.ho * x.wo);
    }
    auto work = [&](const P& p) { double w = base; for (size_t i = 0; i < n; i++) if (p[i] > 1) w += (p[i] - 1) * more[i] + p[i] * once[i]; return w; };
    auto db = [&](const P& p) { double e = 0; for (size_t i = 0; i < n; i++) e += E[i][size_t(p[i])]; return -10 * std::log10(rest + e); };
    struct Step { double d, w; P p; };
    P p(n, 1);
    std::vector<Step> path{{db(p), work(p), p}};
    for (;;) {
        Step best{0, 0, {}};
        double top = -INF;
        for (size_t i = 0; i < n; i++)
            for (int m = p[i] + 1; m <= most; m++) {
                if (E[i][size_t(m)] == INF) continue;
                P q = p;
                q[i] = m;
                const double d = db(q), w = work(q);
                if (!(d > path.back().d)) continue;
                const double r = (d - path.back().d) / std::log2(w / path.back().w);
                if (r > top) top = r, best = {d, w, q};
            }
        if (best.p.empty()) break;
        path.push_back(best), p = best.p;
    }
    const Step* v = nullptr;
    for (auto& s : path) if (s.w <= cap * path[0].w && (!v || s.d - gain * std::log2(s.w) > v->d - gain * std::log2(v->w))) v = &s;
    Count o;
    Str t;
    for (size_t i = 0; i < n; i++) if (v->p[i] > 1) { o[C[i]->name] = v->p[i]; t += (t.empty() ? "" : ", ") + C[i]->name + ": " + str(v->p[i]); }
    if (log) { char b[120]; std::snprintf(b, sizeof b, " (expected %.1f -> %.1f dB for %.2f x the work)", path[0].d, v->d, v->w / path[0].w); log("tables per curve: " + (t.empty() ? Str("one everywhere") : t) + b); }
    return o;
}

}  // namespace oq

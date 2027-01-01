#include "pwl.hpp"

namespace oq {

Unit unit(const Str& b) {
    if (b == "a8_w8_a8") return {7, 3, false, 13, 11, 8};
    if (b == "a8_w8_a16") return {3, 3, true, 20, 18, 15};
    return {11, b == "a16_w16_a8" ? 10 : 3, true, 20, 18, b == "a16_w16_a8" ? 8 : 15};
}

std::pair<i64, i64> mant(double r, const Unit& U) {
    if (r <= 0) return {0, 1};
    i64 e = 9 - i64(std::floor(std::log2(r))), m = lrint2(r * std::pow(2., double(e)));
    if (m == 1024) { m = 512; e--; }
    const i64 lo = U.base, hi = U.base + 15;
    if (e > hi || e < lo) {
        e = std::min(std::max(e, lo), hi);
        m = std::min<i64>(lrint2(r * std::pow(2., double(e))), 1023);
    }
    return {m, e - U.base};
}

namespace {
Vec gradient(const Vec& y, const Vec& x) {
    const size_t L = x.size();
    Vec h(L - 1), g(L);
    bool same = true;
    for (size_t i = 0; i + 1 < L; i++) { h[i] = x[i + 1] - x[i]; same = same && h[i] == h[0]; }
    for (size_t i = 1; i + 1 < L; i++) {
        if (same) { g[i] = (y[i + 1] - y[i - 1]) / (2. * h[0]); continue; }
        const double p = h[i - 1], q = h[i];
        g[i] = -q / (p * (p + q)) * y[i - 1] + (q - p) / (p * q) * y[i] + p / (q * (p + q)) * y[i + 1];
    }
    g[0] = (y[1] - y[0]) / h[0];
    g[L - 1] = (y[L - 1] - y[L - 2]) / h[L - 2];
    return g;
}

struct Lines { Ints cut; Vec slope, off; };

Lines lines(const Vec& x, const Vec& y, const Vec& w, int K, double far) {
    const i64 L = i64(x.size()), n = 220;
    const double sw = psum(w);
    Vec q(size_t(L + 1)), ds(size_t(std::max<i64>(L - 1, 0)), 0.), cv(1, 0.);
    double s = 0;
    for (i64 i = 0; i < L; i++) { s += w[size_t(i)]; q[size_t(i + 1)] = s; }
    for (auto& v : q) v /= sw;
    if (L > 3) { const Vec g = gradient(y, x); for (size_t i = 0; i + 1 < size_t(L); i++) ds[i] = std::fabs(g[i + 1] - g[i]); }
    s = 0;
    for (double v : ds) { s += std::sqrt(v + 1e-12); cv.push_back(s); }
    if (cv.back() > 0) { const double t = cv.back(); for (auto& v : cv) v /= t; }
    Ints g{0, L};
    const Vec u = linspace(0, 1, n / 3), ux = linspace(x.front(), x.back(), n / 3);
    for (i64 i = 0; i < n / 3; i++) { g.push_back(lower(q, u[size_t(i)])); g.push_back(lower(x, ux[size_t(i)])); g.push_back(lower(cv, u[size_t(i)])); }
    std::sort(g.begin(), g.end());
    g.erase(std::unique(g.begin(), g.end()), g.end());
    for (auto& v : g) v = std::min(v, L);
    const double x0 = mean(x);
    double xs = 1e-300;
    for (double v : x) xs = std::max(xs, std::fabs(v - x0));
    const i64 G = i64(g.size()), M = G - 1;
    Vec c[6];
    {
        Vec z(static_cast<size_t>(L));
        for (size_t i = 0; i < size_t(L); i++) z[i] = (x[i] - x0) / xs;
        for (int t = 0; t < 6; t++) {
            Vec a(size_t(L + 1));
            double r = 0;
            for (size_t i = 0; i < size_t(L); i++) {
                const double wi = w[i], zi = z[i], yi = y[i];
                r += t == 0 ? wi : t == 1 ? wi * zi : t == 2 ? wi * yi : t == 3 ? wi * zi * zi : t == 4 ? wi * zi * yi : wi * yi * yi;
                a[i + 1] = r;
            }
            for (i64 i : g) c[t].push_back(a[size_t(i)]);
        }
    }
    Mat C(G, G, INF), S(G, G);
    auto D = [&](int t, i64 i, i64 j) { return c[t][size_t(j)] - c[t][size_t(i)]; };
    for (i64 i = 0; i < G; i++)
        for (i64 j = 0; j < G; j++) {
            const double X = D(1, i, j), Y = D(2, i, j), W1 = std::max(D(0, i, j), 1e-15 * sw);
            const double vx = D(3, i, j) - X * X / W1, vxy = D(4, i, j) - X * Y / W1, vy = D(5, i, j) - Y * Y / W1;
            double sl = std::max(vx > 1e-13 * sw ? vxy / vx : 0., 0.);
            const double mx = x0 / xs + X / W1, my = Y / W1;
            if (mx > 0) sl = std::min(sl, (my + far) / mx);
            else if (mx < 0) sl = std::min(sl, (my - far) / mx);
            sl = std::max(sl, 0.);
            S[i][j] = sl;
            if (j > i) C[i][j] = std::max(vy - 2 * sl * vxy + sl * sl * vx, 0.);
        }
    const double step = p2(std::floor(std::log2(std::max(C[0][M], 1e-300))) - 32);  // equal costs stay equal in spite of rounding noise
    for (auto& v : C.v) if (v != INF) v = rint2(v / step) * step;
    Vec best(C[0], C[0] + G);
    std::vector<Ints> B;
    for (int k = 1; k < K; k++) {
        Vec T(size_t(G), INF);
        Ints b(size_t(G), 0);
        for (i64 i = 0; i < G; i++)
            for (i64 j = 0; j < G; j++) { const double v = best[size_t(i)] + C[i][j]; if (v < T[size_t(j)]) { T[size_t(j)] = v; b[size_t(j)] = i; } }
        for (size_t j = 0; j < size_t(G); j++) { if (!(T[j] < best[j])) b[j] = -1; best[j] = std::min(best[j], T[j]); }
        B.push_back(b);
    }
    i64 j = M;
    Ints cut{0, M};
    for (size_t k = B.size(); k-- > 0;) if (B[k][size_t(j)] >= 0) { j = B[k][size_t(j)]; cut.push_back(j); }
    std::sort(cut.begin(), cut.end());
    cut.erase(std::unique(cut.begin(), cut.end()), cut.end());
    Lines o;
    for (size_t k = 0; k + 1 < cut.size(); k++) {
        const i64 a = cut[k], b = cut[k + 1];
        if (k) o.cut.push_back(g[size_t(a)]);
        const double W1 = std::max(D(0, a, b), 1e-15 * sw);
        o.slope.push_back(S[a][b] / xs);
        o.off.push_back((D(2, a, b) - S[a][b] * D(1, a, b)) / W1 - S[a][b] / xs * x0);
    }
    return o;
}
}  // namespace

Table fit(const Ints& a, const Vec& weight, Vec y, const Unit& U, double* error) {
    const double fs = std::ldexp(1., U.fin);
    const i64 far = reach(U), n = i64(a.size());
    const int K = 9;
    for (auto& v : y) v = rint2(clip(v, 0, double((i64(1) << U.ob) - 1)) * 1048576.) / 1048576.;  // the last bits of a curve differ between maths libraries
    Vec w(weight);
    const double top = maxv(w);
    for (auto& v : w) v = std::max(rint2(v / top * 1099511627776.), 1.) / 1099511627776.;
    const Lines l = lines(Vec(a.begin(), a.end()), y, w, K, double(far) / fs);
    Ints ed{0}, of;
    ed.insert(ed.end(), l.cut.begin(), l.cut.end());
    ed.push_back(n);
    std::vector<std::pair<i64, i64>> me;
    for (double v : l.slope) me.push_back(mant(v * fs, U));
    for (double v : l.off) of.push_back(i64(clip(rint2(v * fs), double(-far), double(far))));
    Vec tmp;
    auto err = [&](i64 i, i64 j, i64 m, i64 e, i64 o) -> const Vec& {
        tmp.resize(size_t(j - i));
        for (i64 q = i; q < j; q++) { const double d = double(piece(a[size_t(q)], m, int(e) + U.base, o, U)) - y[size_t(q)]; tmp[size_t(q - i)] = w[size_t(q)] * (d * d); }
        return tmp;
    };
    const i64 big = U.ob == 8 ? 1 : 16;
    Vec t2;
    for (int round = 0; round < 3; round++) {
        for (size_t k = 0; k < me.size(); k++) {
            const i64 i = ed[k], j = ed[k + 1];
            if (j <= i) continue;
            i64 m = me[k].first, e = me[k].second;
            const double W = psum(w.data() + i, j - i);
            t2.resize(size_t(j - i));
            for (i64 q = i; q < j; q++) t2[size_t(q - i)] = w[size_t(q)] * double(a[size_t(q)]);
            const double c = psum(t2) / W;
            if (m == 0) {
                for (i64 q = i; q < j; q++) t2[size_t(q - i)] = w[size_t(q)] * (y[size_t(q)] * fs - double(of[k]));
                of[k] += lrint2(psum(t2) / W);
            }
            of[k] = std::min(std::max(of[k], -far), far);
            double b = psum(err(i, j, m, e, of[k]));
            if (m)
                for (i64 dm : {-4, -2, -1, 1, 2, 4})
                    if (1 <= m + dm && m + dm <= 1023) {
                        const i64 o = lrint2(double(of[k]) - double(dm) * c * std::pow(2., -double(e + U.base)));
                        const double v = std::llabs(o) <= far ? psum(err(i, j, m + dm, e, o)) : INF;
                        if (v < b) { b = v; m += dm; me[k] = {m, e}; of[k] = o; }
                    }
            for (i64 d : {-4 * big, -2 * big, -big, i64(-1), i64(1), big, 2 * big, 4 * big}) {
                const double v = std::llabs(of[k] + d) <= far ? psum(err(i, j, me[k].first, me[k].second, of[k] + d)) : INF;
                if (v < b) { b = v; of[k] += d; }
            }
        }
        for (size_t k = 0; k + 1 < me.size(); k++) {
            const i64 i = ed[k], j = ed[k + 2];
            const Vec p = err(i, j, me[k].first, me[k].second, of[k]);
            const Vec& q = err(i, j, me[k + 1].first, me[k + 1].second, of[k + 1]);
            const size_t c = size_t(j - i);
            double s = 0, low = 0;
            size_t at = 0;
            for (size_t z = 0; z < c; z++) { s += p[z] - q[z]; if (s < low) low = s, at = z + 1; }
            ed[k + 1] = i + i64(at);
        }
    }
    Table T;
    for (size_t k = 0; k < me.size(); k++)
        if (ed[k + 1] > ed[k]) {
            if (!T.m.empty()) T.t.push_back(a[size_t(ed[k])]);
            T.m.push_back(me[k].first), T.e.push_back(me[k].second), T.o.push_back(of[k]);
        }
    if (error) {
        Vec z(a.size());
        for (size_t i = 0; i < a.size(); i++) { const double d = double(lookup(a[i], T, U)) - y[i]; z[i] = w[i] * (d * d); }
        *error = psum(z) / psum(w);
    }
    return T;
}

}  // namespace oq

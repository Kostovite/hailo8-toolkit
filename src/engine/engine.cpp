// Exact integer model of the Hailo-8 data path (see engine.hpp).  Every rule here was measured on the chip; the Python reference is verify/hailo_verify/engine.
#include "engine.hpp"
#ifdef OQ_CUDA
#include "../quant/quant_gpu.hpp"
#endif

#include <algorithm>
#include <memory>
#include <omp.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace hve {
namespace {

using std::int32_t;
using std::int64_t;

enum Kind { GATHER = 1, CONV, ADDTERM, BIAS, APU, MOCK, EWADD, EWMULT, EWMAC, MATMUL, REDMAX, REDSUM, AVGPOOL, MAXPOOL, BILPPU, BILMAC, ARGMAX, CONST, LOWBITS, HIGHBITS };

[[noreturn]] void fail(const std::string& s) { throw std::runtime_error(s); }

inline int64_t wrap(int64_t x, int bits, bool sign) {
    if (bits >= 63) return x;
    const int64_t m = int64_t(1) << bits, lo = sign ? -(m >> 1) : 0;
    return ((x - lo) & (m - 1)) + lo;
}
inline int64_t fit(int64_t x, const Lossy& q) {
    if (q.wrap) x = wrap(x, q.bits, q.sign);
    const int64_t hi = q.sign ? (int64_t(1) << (q.bits - 1)) - 1 : (int64_t(1) << q.bits) - 1, lo = q.sign ? -hi - (q.sym ? 0 : 1) : 0;
    return x < lo ? lo : x > hi ? hi : x;
}
inline int32_t narrow(int64_t x, std::atomic<bool>& wide) {  // called inside parallel loops: nothing may be thrown there
    if (x != int32_t(x)) wide = true;
    return int32_t(x);
}
// x / 2^s, ties to even
inline int64_t even(int64_t x, int s) {
    if (s <= 0) return x << -s;
    const int64_t h = int64_t(1) << (s - 1), q = (x + h) >> s;
    return q - ((q & 1) & int64_t((x & ((int64_t(1) << s) - 1)) == h));
}
// the activation unit's shifter: bits below the top `keep` dropped ones are cut off, then ties to even; two's complement or magnitude
inline int64_t shifter(int64_t x, int s, int keep, bool sign) {
    const int b = std::min(s, keep);
    if (sign) return even(x >> (s - b), b);
    const int64_t r = even((x < 0 ? -x : x) >> (s - b), b);
    return x < 0 ? -r : r;
}
Lossy lossy(const std::vector<int64_t>& p, size_t i) { return {int(p.at(i)), p.at(i + 1) != 0, p.at(i + 2) != 0, false}; }

using Buf = std::vector<int32_t>;
template <class T> struct Raw {  // memory that is not set to 0 first: the threads that fill it touch it first
    std::unique_ptr<T[]> p;
    explicit Raw(size_t n) : p(new T[n]) {}
    T& operator[](size_t i) { return p[i]; }
    const T* data() const { return p.get(); }
};

// The sums of a convolution with narrow products.  N: type of one product (|x| * |m| + half fits), A: type of the whole sum.
// Rounded products are added up in N as long as their largest possible sum fits, then moved to A: 4 weights per pass, many places at once.
template <class N, class A> void sums(const int32_t* X, const int32_t* K, int64_t c, int64_t H, int64_t W, int64_t co, int64_t ci, int64_t cg, int64_t kh, int64_t kw, int64_t sh, int64_t sw, int64_t dh, int64_t dw,
                                      int64_t ho, int64_t wo, int s, int64_t xm, const Lossy& q, Buf& y) {
    if (kh * kw == 1 && sh * sw == 1) W *= H, wo *= ho, H = ho = 1;  // one long row
    const int64_t w1 = (W + sw - 1) / sw, B = 2048 / int64_t(sizeof(N));  // columns of one phase (a stride reads every sw-th column); places per block
    Raw<N> P(size_t(c * H * w1 * sw + 64));  // whole vectors are read: up to 63 values behind the last row
#pragma omp parallel for schedule(static) if (c * H * W > 400000)
    for (int64_t i = 0; i < c * H; i++)
        for (int64_t f = 0; f < sw; f++) for (int64_t n = 0, e = (W - f + sw - 1) / sw; n < e; n++) P[size_t((i * sw + f) * w1 + n)] = N(X[i * W + n * sw + f]);
    const N half = s ? N(N(1) << (s - 1)) : N(0), mask = s ? N((int64_t(1) << s) - 1) : N(0);
    const int64_t room = std::numeric_limits<N>::max();
    struct Tap { int64_t at; int32_t most; N m; };
    typedef N V __attribute__((vector_size(64)));
    constexpr int64_t L = 64 / int64_t(sizeof(N));
    const V vh = V{} + half, vm = V{} + mask, v1 = V{} + N(1);
    auto get = [](const N* z) { V v; std::memcpy(&v, z, 64); return v; };
    auto put = [](N* z, V v) { std::memcpy(z, &v, 64); };
    auto cut = [=](V t) { const V d = (t + vh) >> s; return d - (d & v1 & V((t & vm) == vh)); };  // / 2^s, ties to even
    const bool big = co * ho * wo * ci * kh * kw > 8000000;  // starting the threads costs more than a small convolution
    // The taps of all outputs first; then one block of places for every output, so the input block stays in the cache.
    const int64_t per = ci * kh * kw, many = std::max<int64_t>(1, per / std::max<int64_t>(1, std::min<int64_t>(per, 256)));
    const int64_t Q = std::max<int64_t>(L, B / many / L * L);  // places per block: input block = per x Q values
    const bool pack = ci == c && co >= 16;  // every output reads the same inputs: one block of them is put together once, in the order they are read
    Raw<Tap> all_taps(size_t(co * per));
    std::vector<int64_t> cnt(static_cast<size_t>(co));
#pragma omp parallel for schedule(static) if (co * per > 300000)
    for (int64_t k = 0; k < co; k++) {
        const int32_t* f = K + k * per;
        Tap* T = &all_taps[size_t(k * per)];
        int64_t n = 0;
        for (int64_t i = 0; i < ci; i++) for (int64_t u = 0; u < kh; u++) for (int64_t v = 0; v < kw; v++, f++)
            if (*f) T[n++] = {pack ? ((i * kh + u) * kw + v) * Q : ((((k / cg) * ci + i) * H + u * dh) * sw + (v * dw) % sw) * w1 + (v * dw) / sw, int32_t((xm * std::abs(int64_t(*f)) + half) >> s), N(*f)};
        cnt[size_t(k)] = n;
    }
    // small inputs per output (depthwise) gain nothing from sharing a block: then a task is a few outputs, else all outputs
    const int64_t nb = (wo + Q - 1) / Q, threads = omp_get_max_threads(), kt = std::max<int64_t>(1, std::min(co, std::max<int64_t>(pack ? 16 : 1, (co * ho * nb + threads * 8 - 1) / (threads * 8) )));
    const int64_t kb = (co + kt - 1) / kt;
#pragma omp parallel if (big)
    {
        std::vector<N> part(static_cast<size_t>(Q));
        std::vector<A> all(static_cast<size_t>(Q));
        Raw<N> block(pack ? size_t(per * Q) : 0);
#pragma omp for collapse(3) schedule(dynamic, 1)
        for (int64_t r = 0; r < ho; r++) for (int64_t h0 = 0; h0 < nb; h0++) for (int64_t kg = 0; kg < kb; kg++) {
            if (pack) {
                const N* from = P.data() + r * sh * sw * w1 + h0 * Q;
                N* to = &block[0];
                const int64_t here = std::min(Q, wo - h0 * Q);
                for (int64_t i = 0; i < ci; i++) for (int64_t u = 0; u < kh; u++) for (int64_t v = 0; v < kw; v++, to += Q)
                    std::memcpy(to, from + ((i * H + u * dh) * sw + (v * dw) % sw) * w1 + (v * dw) / sw, size_t(here) * sizeof(N)), std::fill(to + here, to + Q, N(0));
            }
            for (int64_t k = kg * kt; k < std::min(co, kg * kt + kt); k++) {
                const Tap* T = &all_taps[size_t(k * per)];
                const int64_t nt = cnt[size_t(k)], n0 = h0 * Q, n1 = std::min(Q, wo - n0);
                const N* base = pack ? &block[0] : P.data() + r * sh * sw * w1 + n0;
                N* a = part.data();
                A* b = all.data();
                std::fill_n(a, Q, N(0));
                std::fill_n(b, Q, A(0));
                int64_t sum = 0;
                auto flush = [&] { for (int64_t n = 0; n < n1; n++) b[n] = A(b[n] + a[n]); std::fill_n(a, Q, N(0)); sum = 0; };
                int64_t j = 0;
                for (; j + 4 <= nt; j += 4) {
                    const Tap* t = T + j;
                    const int64_t need = int64_t(t[0].most) + t[1].most + t[2].most + t[3].most;
                    if (need > room) break;
                    if (sum + need > room) flush();
                    sum += need;
                    const N *z0 = base + t[0].at, *z1 = base + t[1].at, *z2 = base + t[2].at, *z3 = base + t[3].at;
                    const V m0 = V{} + t[0].m, m1 = V{} + t[1].m, m2 = V{} + t[2].m, m3 = V{} + t[3].m;
                    if (!s) for (int64_t n = 0; n < n1; n += L) put(a + n, get(a + n) + get(z0 + n) * m0 + get(z1 + n) * m1 + get(z2 + n) * m2 + get(z3 + n) * m3);
                    else for (int64_t n = 0; n < n1; n += L) put(a + n, get(a + n) + cut(get(z0 + n) * m0) + cut(get(z1 + n) * m1) + cut(get(z2 + n) * m2) + cut(get(z3 + n) * m3));
                }
                for (; j < nt; j++) {
                    const Tap& t = T[j];
                    if (sum + t.most > room) flush();
                    sum += t.most;
                    const N* z = base + t.at;
                    const V m = V{} + t.m;
                    if (!s) for (int64_t n = 0; n < n1; n += L) put(a + n, get(a + n) + get(z + n) * m);
                    else for (int64_t n = 0; n < n1; n += L) put(a + n, get(a + n) + cut(get(z + n) * m));
                }
                flush();
                int32_t* out = &y[size_t((k * ho + r) * wo + n0)];
                for (int64_t n = 0; n < n1; n++) out[n] = int32_t(fit(b[n], q));
            }
        }
    }
}

// p: c h w | co kh kw | sh sw | dh dw | top bottom left right | pad value | groups | shift | lossy          a: kernel co x c/groups x kh x kw
void conv(const Op& o, const Buf& x, Buf& y) {
    const auto& p = o.p;
    const int64_t c = p[0], h = p[1], w = p[2], co = p[3], kh = p[4], kw = p[5], sh = p[6], sw = p[7], dh = p[8], dw = p[9], pt = p[10], pb = p[11], pl = p[12], pr = p[13], g = p[15];
    const int32_t pv = int32_t(p[14]);
    const int s = int(p[16]);
    const Lossy q = lossy(p, 17);
    const int64_t H = h + pt + pb, W = w + pl + pr, ho = (H - dh * (kh - 1) - 1) / sh + 1, wo = (W - dw * (kw - 1) - 1) / sw + 1, ci = c / g, cg = co / g;
    const int32_t* K = o.a[0].v.data();
    if (int64_t(y.size()) != co * ho * wo) fail("convolution: wrong output size");
    const int32_t* X = x.data();
    Raw<int32_t> padded((pt | pb | pl | pr) ? size_t(c * H * W) : 0);
    if (pt | pb | pl | pr) {
#pragma omp parallel for schedule(static) if (c * H * W > 400000)
        for (int64_t i = 0; i < c; i++)
            for (int64_t R = 0; R < H; R++) {
                int32_t* o_ = &padded[size_t((i * H + R) * W)];
                if (R < pt || R >= pt + h) { std::fill_n(o_, W, pv); continue; }
                std::fill_n(o_, pl, pv), std::memcpy(o_ + pl, &x[size_t((i * h + R - pt) * w)], size_t(w) * 4), std::fill_n(o_ + pl + w, pr, pv);
            }
        X = padded.data();
    }
    // products fit into int32 (at most 65,535 x 32,768); sums are kept in int32 as long as that is provably enough
    int64_t xm = 1;
#pragma omp parallel for schedule(static) reduction(max : xm) if (c * H * W > 400000)
    for (int64_t i = 0; i < c * H * W; i++) xm = std::max<int64_t>(xm, X[i] < 0 ? -int64_t(X[i]) : X[i]);
    const int32_t half = s ? 1 << (s - 1) : 0, mask = s ? (1 << s) - 1 : 0;
#ifdef OQ_CUDA
    if (s == 0 && ci > 1 && cg > 1 && xm > 0 && xm <= 256) {
        int64_t km_gpu = 1;
        const int64_t kn_tot = co * ci * kh * kw;
        for (int64_t i = 0; i < kn_tot; i++) {
            const int64_t v = K[i] < 0 ? -int64_t(K[i]) : int64_t(K[i]);
            if (v > km_gpu) km_gpu = v;
        }
        if (xm * km_gpu <= 32768 && oq_gpu::conv_int32(X, c, H, W, K, co, ci, cg, kh, kw, sh, sw, dh, dw, ho, wo, s, xm, km_gpu, q.bits, q.sign, q.wrap, q.sym, y.data())) return;
    }
#endif
    if (s >= 0 && s < 31) {
        int64_t km = 1, most = 0;  // largest weight, largest possible sum
        const int64_t n = ci * kh * kw;
#pragma omp parallel for schedule(static) reduction(max : km, most) if (co * n > 300000)
        for (int64_t k = 0; k < co; k++) {
            int64_t t = 0;
            for (int64_t i = 0; i < n; i++) { const int64_t m = std::abs(int64_t(K[k * n + i])); km = std::max(km, m); t += (xm * m + half) >> s; }
            most = std::max(most, t);
        }
        if (s < 15 && xm * km + half <= std::numeric_limits<int16_t>::max() && most <= std::numeric_limits<int32_t>::max()) return sums<int16_t, int32_t>(X, K, c, H, W, co, ci, cg, kh, kw, sh, sw, dh, dw, ho, wo, s, xm, q, y);
        if (xm * km + half <= std::numeric_limits<int32_t>::max()) return sums<int32_t, int64_t>(X, K, c, H, W, co, ci, cg, kh, kw, sh, sw, dh, dw, ho, wo, s, xm, q, y);
    }
#pragma omp parallel
    {
        std::vector<int32_t> a32(static_cast<size_t>(wo));
        std::vector<int64_t> a64(static_cast<size_t>(wo));
#pragma omp for schedule(static)
        for (int64_t k = 0; k < co; k++) {
            const int64_t g0 = k / cg * ci;
            const int32_t* kk = K + k * ci * kh * kw;
            int64_t sum = 0, km = 0;
            for (int64_t t = 0; t < ci * kh * kw; t++) { const int64_t v = kk[t] < 0 ? -int64_t(kk[t]) : kk[t]; sum += v; km = std::max(km, v); }
            const bool small = sum * xm + ci * kh * kw * (int64_t(half) + 1) < std::numeric_limits<int32_t>::max(), prod = xm * km + half <= std::numeric_limits<int32_t>::max();
            for (int64_t r = 0; r < ho; r++) {
                if (small) std::fill(a32.begin(), a32.end(), 0);
                else std::fill(a64.begin(), a64.end(), 0);
                const int32_t* f = kk;
                for (int64_t i = 0; i < ci; i++)
                    for (int64_t u = 0; u < kh; u++) {
                        const int32_t* row = X + ((g0 + i) * H + r * sh + u * dh) * W;
                        for (int64_t v = 0; v < kw; v++, f++) {
                            const int32_t m = *f, *z = row + v * dw;
                            if (!m) continue;
                            if (small) {
                                int32_t* A = a32.data();
                                if (sw == 1) {
                                    if (!s) for (int64_t n = 0; n < wo; n++) A[n] += z[n] * m;
                                    else for (int64_t n = 0; n < wo; n++) { const int32_t t = z[n] * m, d = (t + half) >> s; A[n] += d - ((d & 1) & int32_t((t & mask) == half)); }
                                } else for (int64_t n = 0; n < wo; n++) A[n] += int32_t(even(z[n * sw] * m, s));
                            } else if (prod && sw == 1) {
                                int64_t* A = a64.data();
                                if (!s) for (int64_t n = 0; n < wo; n++) A[n] += int64_t(z[n] * m);
                                else for (int64_t n = 0; n < wo; n++) { const int32_t t = z[n] * m, d = (t + half) >> s; A[n] += int64_t(d - ((d & 1) & int32_t((t & mask) == half))); }
                            } else for (int64_t n = 0; n < wo; n++) a64[size_t(n)] += even(int64_t(z[n * sw]) * m, s);
                        }
                    }
                int32_t* out = &y[size_t((k * ho + r) * wo)];
                for (int64_t n = 0; n < wo; n++) out[n] = int32_t(fit(small ? a32[size_t(n)] : a64[size_t(n)], q));
            }
        }
    }
}

// p: channels, final shift, arithmetic?, clip1, clip2, out, segments        a: thresholds (segments - 1) x c, mantissa, shift, offset (segments x c)
void apu(const Op& o, const Buf& x, Buf& y) {
    const auto& p = o.p;
    const int64_t c = p[0], n = int64_t(x.size()) / c, S = p[12];
    const int fin = int(p[1]);
    const bool sign = p[2] != 0;
    const Lossy c1 = lossy(p, 3), c2 = lossy(p, 6);
    Lossy q = lossy(p, 9);
    q.sym = q.sign;
    const int32_t *T = o.a[0].v.data(), *M = o.a[1].v.data(), *E = o.a[2].v.data(), *F = o.a[3].v.data();
    auto one = [&](int64_t k, int64_t v) {
        int64_t i = S - 1;  // the last breakpoint at or below the value wins (breakpoints can be out of order)
        while (i > 0 && T[(i - 1) * c + k] > v) i--;
        i = i * c + k;
        const int64_t r = fit(shifter(M[i] * v, E[i], 6, sign), c1);
        return int32_t(fit(shifter(fit(r + F[i], c2), fin, fin, false), q));
    };
#pragma omp parallel
    {
        std::vector<int32_t> lut;
#pragma omp for schedule(static)
        for (int64_t k = 0; k < c; k++) {
            const int32_t* a = &x[size_t(k * n)];
            int32_t* b = &y[size_t(k * n)];
            const auto mm = std::minmax_element(a, a + n);
            const int64_t lo = *mm.first, len = int64_t(*mm.second) - lo + 1;
            if (len * 2 < n) {  // few different values: a table
                lut.resize(size_t(len));
                for (int64_t v = 0; v < len; v++) lut[size_t(v)] = one(k, lo + v);
                for (int64_t i = 0; i < n; i++) b[i] = lut[size_t(a[i] - lo)];
            } else for (int64_t i = 0; i < n; i++) b[i] = one(k, a[i]);
        }
    }
}

int32_t dot(const int32_t* d, const int32_t* m, int64_t n, int s) {
    int32_t A = 0;
    if (!s) { for (int64_t k = 0; k < n; k++) A += d[k] * m[k]; return A; }
    const int32_t half = 1 << (s - 1), mask = (1 << s) - 1;
    for (int64_t k = 0; k < n; k++) { const int32_t v = d[k] * m[k], q = (v + half) >> s; A += q - ((q & 1) & int32_t((v & mask) == half)); }
    return A;
}

// p: c0 h0 w0 | c1 h1 w1 | groups | transposed | compensation channels | zero point | shift | lossy | windows h w | second operand read as int8        a: repeats of the compensation
void matmul(const Op& o, const Buf& x0, const Buf& x1, Buf& y) {
    const auto& p = o.p;
    const int64_t c0 = p[0], h0 = p[1], w0 = p[2], c1 = p[3], h1 = p[4], w1 = p[5], g = p[6], zr = p[8], zp = p[9], wh = p[14], ww = p[15];
    const bool tr = p[7] != 0, i8 = p[16] != 0;
    const int s = int(p[10]);
    const Lossy q = lossy(p, 11);
    const int64_t f0 = c0 / g, f1 = c1 / g - zr, hh = h0 / wh, wd = w0 / ww, T = hh * wd, h2 = h1 / wh, w2 = w1 / ww, T2 = h2 * w2, Kd = tr ? f1 : T2, J = tr ? T2 : f1;
    if (Kd != f0) fail("matmul: inner sizes differ");
    if (int64_t(y.size()) != g * J * h0 * w0) fail("matmul: wrong output size");
    auto most = [](const std::vector<int32_t>& v) { int64_t m = 0; for (int32_t x : v) m = std::max<int64_t>(m, x < 0 ? -int64_t(x) : x); return m; };
    for (int64_t G = 0; G < g; G++)
        for (int64_t a = 0; a < wh; a++)
            for (int64_t b = 0; b < ww; b++) {
                std::vector<int32_t> D(size_t(T * Kd)), M(size_t(J * Kd));
                std::vector<int64_t> Z(size_t(J), 0);
                for (int64_t t = 0; t < T; t++)
                    for (int64_t k = 0; k < Kd; k++) D[size_t(t * Kd + k)] = x0[size_t(((G * f0 + k) * h0 + a * hh + t / wd) * w0 + b * wd + t % wd)];
                for (int64_t j = 0; j < J; j++)
                    for (int64_t k = 0; k < Kd; k++) {
                        const int64_t t = tr ? j : k, f = tr ? k : j;
                        const int32_t v = x1[size_t(((G * (f1 + zr) + f) * h1 + a * h2 + t / w2) * w1 + b * w2 + t % w2)];
                        M[size_t(j * Kd + k)] = i8 ? int32_t(wrap(v, 8, true)) : v;
                    }
                for (int64_t r = 0; r < zr; r++)
                    for (int64_t j = 0; j < J; j++) {
                        const int64_t v = x1[size_t(((G * (f1 + zr) + f1 + r) * h1 + a * h2 + j / w2) * w1 + b * w2 + j % w2)];
                        const auto& R = o.a[0].v;
                        Z[size_t(j)] += fit(even(zp * v, s), q) * R[R.size() > 1 ? size_t(r) : 0];
                    }
                const int64_t bound = most(D) * most(M), half = s ? int64_t(1) << (s - 1) : 0;
                const bool small = Kd * (bound + half + 1) <= std::numeric_limits<int32_t>::max();  // products and their sum fit into 32 bits
#pragma omp parallel for collapse(2) schedule(static)
                for (int64_t t = 0; t < T; t++)
                    for (int64_t j = 0; j < J; j++) {
                        const int32_t *d = &D[size_t(t * Kd)], *m = &M[size_t(j * Kd)];
                        int64_t A = Z[size_t(j)];
                        if (small) A += dot(d, m, Kd, s);
                        else for (int64_t k = 0; k < Kd; k++) { const int64_t v = int64_t(d[k]) * m[k]; A += s ? even(v, s) : v; }
                        y[size_t(((G * J + j) * h0 + a * hh + t / wd) * w0 + b * wd + t % wd)] = int32_t(fit(A, q));
                    }
            }
}

// largest value / sum over groups of channels, rows, columns.  p: c h w | groups | over rows? | over columns?
template <class F> void reduce(const Op& o, const F& f) {
    const auto& p = o.p;
    const int64_t c = p[0], h = p[1], w = p[2], g = p[3], n = c / g, ho = p[4] ? 1 : h, wo = p[5] ? 1 : w;
#pragma omp parallel for schedule(static)
    for (int64_t G = 0; G < g; G++)
        for (int64_t r = 0; r < ho; r++)
            for (int64_t q = 0; q < wo; q++)
                f((G * ho + r) * wo + q, G * n, (G + 1) * n, p[4] ? 0 : r, p[4] ? h : r + 1, p[5] ? 0 : q, p[5] ? w : q + 1, h, w);
}

void step(const Op& o, const std::vector<const Buf*>& X, Buf& y) {
    const auto& p = o.p;
    const Buf& x = X.empty() ? y : *X[0];
    const int64_t N = int64_t(y.size());
    std::atomic<bool> wide{false};
    auto per = [&](const Array& a, int64_t c) { return a.v.size() == 1 ? int64_t(0) : (int64_t(a.v.size()) == c ? int64_t(1) : (fail("a table has the wrong number of channels"), int64_t(0))); };
    auto need = [&](size_t n) { if (X.size() != n) fail("wrong number of operands"); };
    auto same = [&](const Buf& b) { if (int64_t(b.size()) != N) fail("operands of different size"); };
    switch (o.kind) {
    case GATHER: {  // a: index (-1 = constant), constants
        const int32_t *I = o.a[0].v.data(), *C = o.a[1].v.data();
        if (X.size() == 1) {
            const int32_t* s = x.data();
#pragma omp parallel for if (N > 65536)
            for (int64_t i = 0; i < N; i++) y[size_t(i)] = I[i] < 0 ? C[o.a[1].v.size() > 1 ? i : 0] : s[I[i]];
        } else {
            size_t n = 0;
            for (auto* b : X) n += b->size();
            Raw<int32_t> all(n);
            n = 0;
            for (auto* b : X) std::memcpy(&all[n], b->data(), b->size() * 4), n += b->size();
#pragma omp parallel for if (N > 65536)
            for (int64_t i = 0; i < N; i++) y[size_t(i)] = I[i] < 0 ? C[o.a[1].v.size() > 1 ? i : 0] : all[size_t(I[i])];
        }
        break;
    }
    case CONV: conv(o, x, y); break;
    case ADDTERM: {  // p: c shift feed lossy(term) lossy(sum)   a: factor
        need(2); same(x); same(*X[1]);
        const int64_t c = p[0], n = N / c, d = per(o.a[0], c);
        const Lossy t = lossy(p, 3), q = lossy(p, 6);
#pragma omp parallel for
        for (int64_t k = 0; k < c; k++)
            for (int64_t i = k * n; i < (k + 1) * n; i++) y[size_t(i)] = int32_t(fit(x[size_t(i)] + fit(even(int64_t((*X[1])[size_t(i)]) * o.a[0].v[size_t(k * d)], int(p[1])), t) * p[2], q));
        break;
    }
    case BIAS: {  // p: c lossy
        same(x);
        const int64_t c = p[0], n = N / c, d = per(o.a[0], c);
        const Lossy q = lossy(p, 1);
#pragma omp parallel for
        for (int64_t k = 0; k < c; k++)
            for (int64_t i = k * n, b = o.a[0].v[size_t(k * d)]; i < (k + 1) * n; i++) y[size_t(i)] = int32_t(fit(x[size_t(i)] + b, q));
        break;
    }
    case APU: same(x); apu(o, x, y); break;
    case MOCK: {  // p: c shift lossy   a: factor
        same(x);
        const int64_t c = p[0], n = N / c, d = per(o.a[0], c);
        const Lossy q = lossy(p, 2);
#pragma omp parallel for
        for (int64_t k = 0; k < c; k++)
            for (int64_t i = k * n, m = o.a[0].v[size_t(k * d)]; i < (k + 1) * n; i++) y[size_t(i)] = int32_t(fit(shifter(x[size_t(i)] * m, int(p[1]), 3, true), q));
        break;
    }
    case EWADD: {  // p: c shift lossy   a: factors of both
        need(2); same(x); same(*X[1]);
        const int64_t c = p[0], n = N / c, d = per(o.a[0], c), e = per(o.a[1], c);
        const Lossy q = lossy(p, 2);
#pragma omp parallel for
        for (int64_t k = 0; k < c; k++)
            for (int64_t i = k * n; i < (k + 1) * n; i++)
                y[size_t(i)] = narrow(fit(shifter(int64_t(x[size_t(i)]) * o.a[0].v[size_t(k * d)], int(p[1]), 3, true), q) + fit(shifter(int64_t((*X[1])[size_t(i)]) * o.a[1].v[size_t(k * e)], int(p[1]), 3, true), q), wide);
        break;
    }
    case EWMULT: {  // p: shift lossy
        need(2); same(x); same(*X[1]);
        const Lossy q = lossy(p, 1);
        for (int64_t i = 0; i < N; i++) y[size_t(i)] = int32_t(fit(even(int64_t(x[size_t(i)]) * (*X[1])[size_t(i)], int(p[0])), q));
        break;
    }
    case EWMAC: {  // p: shift, zero points
        need(2); same(x); same(*X[1]);
        for (int64_t i = 0; i < N; i++) { const int64_t a = x[size_t(i)], b = (*X[1])[size_t(i)]; y[size_t(i)] = narrow(even(a * b - a * p[2] - b * p[1], int(p[0])), wide); }
        break;
    }
    case MATMUL: need(2); matmul(o, x, *X[1], y); break;
    case REDMAX:
        reduce(o, [&](int64_t at, int64_t c0, int64_t c1, int64_t h0, int64_t h1, int64_t w0, int64_t w1, int64_t h, int64_t w) {
            int32_t m = std::numeric_limits<int32_t>::min();
            for (int64_t c = c0; c < c1; c++) for (int64_t r = h0; r < h1; r++) for (int64_t q = w0; q < w1; q++) m = std::max(m, x[size_t((c * h + r) * w + q)]);
            y.at(size_t(at)) = m;
        });
        break;
    case REDSUM: {  // ... | shift lossy | plain?   a: factor
        const int64_t d = per(o.a[0], p[0]);
        const Lossy q = lossy(p, 7);
        reduce(o, [&](int64_t at, int64_t c0, int64_t c1, int64_t h0, int64_t h1, int64_t w0, int64_t w1, int64_t h, int64_t w) {
            int64_t m = 0;
            for (int64_t c = c0; c < c1; c++)
                for (int64_t r = h0; r < h1; r++)
                    for (int64_t z = w0; z < w1; z++) { const int64_t v = x[size_t((c * h + r) * w + z)]; m += p[10] ? v : fit(even(v * o.a[0].v[size_t(c * d)], int(p[6])), q); }
            y.at(size_t(at)) = int32_t(p[10] ? wrap(m, 32, true) : fit(m, q));
        });
        break;
    }
    case AVGPOOL:  // p: c h w | kh kw sh sw | shift lossy   a: factor
    case MAXPOOL: {  // p: c h w | kh kw sh sw | top left | rows and columns of the output
        const int64_t c = p[0], h = p[1], w = p[2], kh = p[3], kw = p[4], sh = p[5], sw = p[6];
        const bool mx = o.kind == MAXPOOL;
        const int64_t pt = mx ? p[7] : 0, pl = mx ? p[8] : 0, ho = mx ? p[9] : (h - kh) / sh + 1, wo = mx ? p[10] : (w - kw) / sw + 1, d = mx ? 0 : per(o.a[0], c);
        const Lossy q = mx ? Lossy{} : lossy(p, 8);
        if (N != c * ho * wo) fail("pooling: wrong output size");
#pragma omp parallel for
        for (int64_t k = 0; k < c; k++)
            for (int64_t r = 0; r < ho; r++)
                for (int64_t t = 0; t < wo; t++) {
                    int64_t m = mx ? std::numeric_limits<int32_t>::min() : 0;
                    for (int64_t u = std::max<int64_t>(0, r * sh - pt); u < std::min(h, r * sh - pt + kh); u++)
                        for (int64_t v = std::max<int64_t>(0, t * sw - pl); v < std::min(w, t * sw - pl + kw); v++) {
                            const int64_t z = x[size_t((k * h + u) * w + v)];
                            if (mx) m = std::max(m, z);
                            else m += fit(even(z * o.a[0].v[size_t(k * d)], int(p[7])), q);
                        }
                    y[size_t((k * ho + r) * wo + t)] = narrow(m, wide);
                }
        break;
    }
    case BILPPU:    // p: c h w ho wo          a: y0 y1 fy x0 x1 fx (sixteenths)
    case BILMAC: {  // p: c h w ho wo shift clip? lossy   a: y0 y1 x0 x1 weights (ho x wo x 4)
        const int64_t c = p[0], h = p[1], w = p[2], ho = p[3], wo = p[4];
        const bool mac = o.kind == BILMAC;
        const int32_t *y0 = o.a[0].v.data(), *y1 = o.a[1].v.data(), *fy = o.a[2].v.data(), *x0 = o.a[mac ? 2 : 3].v.data(), *x1 = o.a[mac ? 3 : 4].v.data(), *fx = o.a[mac ? 4 : 5].v.data();
        if (N != c * ho * wo) fail("resize: wrong output size");
        const Lossy q = mac && p[6] ? lossy(p, 7) : Lossy{};
#pragma omp parallel for
        for (int64_t k = 0; k < c; k++)
            for (int64_t r = 0; r < ho; r++)
                for (int64_t t = 0; t < wo; t++) {
                    auto P = [&](int64_t a, int64_t b) { return int64_t(x[size_t((k * h + a) * w + b)]); };
                    const int64_t a = P(y0[r], x0[t]), b = P(y0[r], x1[t]), e = P(y1[r], x0[t]), f = P(y1[r], x1[t]);
                    int64_t v;
                    if (mac) { const int32_t* g = fx + (r * wo + t) * 4; const int s = int(p[5]); v = even(a * g[0], s) + even(b * g[1], s) + even(e * g[2], s) + even(f * g[3], s); if (p[6]) v = fit(v, q); }
                    else v = even(a * (16 - fy[r]) * (16 - fx[t]) + b * (16 - fy[r]) * fx[t] + e * fy[r] * (16 - fx[t]) + f * fy[r] * fx[t], 8);
                    y[size_t((k * ho + r) * wo + t)] = narrow(v, wide);
                }
        break;
    }
    case ARGMAX: {  // p: c, last one wins?
        const int64_t c = p[0], n = N;
        for (int64_t i = 0; i < n; i++) {
            int64_t b = p[1] ? c - 1 : 0;
            for (int64_t j = 1; j < c; j++) { const int64_t k = p[1] ? c - 1 - j : j; if (x[size_t(k * n + i)] > x[size_t(b * n + i)]) b = k; }
            y[size_t(i)] = int32_t(b);
        }
        break;
    }
    case CONST: if (int64_t(o.a[0].v.size()) != N) fail("constant: wrong size"); y = o.a[0].v; break;
    case LOWBITS: same(x); for (int64_t i = 0; i < N; i++) y[size_t(i)] = x[size_t(i)] & int32_t((1u << p[0]) - 1); break;
    case HIGHBITS: same(x); for (int64_t i = 0; i < N; i++) y[size_t(i)] = x[size_t(i)] >> p[0]; break;
    default: fail("unknown operation " + std::to_string(o.kind));
    }
    if (wide) fail("a sum does not fit into the 32 bits of the chip");
}

struct Reader {
    std::ifstream f;
    explicit Reader(const std::string& path) : f(path, std::ios::binary) { if (!f) fail("cannot open " + path); }
    void raw(void* d, size_t n) { f.read(static_cast<char*>(d), std::streamsize(n)); if (size_t(f.gcount()) != n) fail("the plan file is cut off"); }
    int64_t i() { int64_t v; raw(&v, 8); return v; }
    int64_t n(int64_t most) { const int64_t v = i(); if (v < 0 || v > most) fail("the plan file is damaged"); return v; }
    std::vector<int64_t> list() { std::vector<int64_t> v(size_t(n(1 << 20))); if (!v.empty()) raw(v.data(), v.size() * 8); return v; }
    std::string text() { std::string s(size_t(n(1 << 16)), ' '); if (!s.empty()) raw(&s[0], s.size()); return s; }
};

}  // namespace

Plan Plan::load(const std::string& path) {
    Reader r(path);
    char m[8];
    r.raw(m, 8);
    if (std::memcmp(m, "HVEPLAN1", 8)) fail(path + " is not a plan of this version");
    Plan P;
    P.size = r.list();
    const int64_t T = int64_t(P.size.size());
    for (auto v : P.size) if (v < 0 || v > (int64_t(1) << 32)) fail("the plan file is damaged");
    auto id = [&](int64_t v) { if (v < 0 || v >= T) fail("the plan file is damaged"); return int(v); };
    for (auto* L : {&P.inputs, &P.outputs})
        for (int64_t k = r.n(4096); k > 0; k--) { Port q; q.name = r.text(); q.id = id(r.i()); q.dims = r.list(); L->push_back(q); }
    for (int64_t k = r.n(1 << 24); k > 0; k--) {
        Op o;
        o.kind = int(r.i());
        for (auto v : r.list()) o.in.push_back(id(v));
        o.out = id(r.i());
        o.p = r.list();
        for (int64_t j = r.n(16); j > 0; j--) { Array a; a.v.resize(size_t(r.n(int64_t(1) << 32))); if (!a.v.empty()) r.raw(a.v.data(), a.v.size() * 4); o.a.push_back(std::move(a)); }
        P.ops.push_back(std::move(o));
    }
    return P;
}

std::vector<Buf> Plan::run(const std::vector<const int32_t*>& in) const {
    if (in.size() != inputs.size()) fail("wrong number of inputs");
    std::vector<Buf> a;
    for (size_t k = 0; k < in.size(); k++) a.emplace_back(in[k], in[k] + size[size_t(inputs[k].id)]);
    return run(std::move(a));
}

std::vector<Buf> Plan::run(std::vector<Buf>&& in) const {
    if (in.size() != inputs.size()) fail("wrong number of inputs");
    std::vector<Buf> t(size.size());
    std::vector<int> last(size.size(), -1);
    for (size_t k = 0; k < ops.size(); k++) for (int i : ops[k].in) last[size_t(i)] = int(k);
    for (auto& q : outputs) last[size_t(q.id)] = int(ops.size());
    static const bool show = std::getenv("HVE_TIME") != nullptr;  // HVE_TIME=1: time of every operation
    for (size_t k = 0; k < in.size(); k++) { const auto i = size_t(inputs[k].id); if (in[k].size() != size_t(size[i])) fail("wrong size of an input"); t[i] = std::move(in[k]); }
    std::vector<Buf> spare;  // finished tensors: their memory is used again
    for (size_t k = 0; k < ops.size(); k++) {
        const Op& o = ops[k];
        std::vector<const Buf*> X;
        for (int i : o.in) { if (t[size_t(i)].size() != size_t(size[size_t(i)])) fail("a tensor is used before it exists"); X.push_back(&t[size_t(i)]); }
        const size_t want = static_cast<size_t>(size[size_t(o.out)]);
        Buf y;
        if (o.kind == CONV || o.kind == BIAS || o.kind == APU || o.kind == GATHER)  // these write every value, so old values may stay in the memory
            for (size_t j = 0; j < spare.size(); j++) if (spare[j].size() >= want) { y = std::move(spare[j]); spare.erase(spare.begin() + std::ptrdiff_t(j)); break; }
        y.resize(want);
        const auto t0 = std::chrono::steady_clock::now();
        try { step(o, X, y); } catch (const std::exception& e) { fail("operation " + std::to_string(k) + " (kind " + std::to_string(o.kind) + "): " + e.what()); }
        if (show) std::fprintf(stderr, "op %4zu kind %2d %10zu values %9.3f ms\n", k, o.kind, y.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        t[size_t(o.out)] = std::move(y);
        for (int i : o.in) if (last[size_t(i)] == int(k) && !t[size_t(i)].empty()) { spare.push_back(std::move(t[size_t(i)])); t[size_t(i)] = Buf(); if (spare.size() > 4) spare.erase(spare.begin()); }
    }
    std::vector<Buf> R;
    for (size_t k = 0; k < outputs.size(); k++) {
        bool again = false;
        for (size_t j = k + 1; j < outputs.size(); j++) again = again || outputs[j].id == outputs[k].id;
        if (again) R.push_back(t[size_t(outputs[k].id)]); else R.push_back(std::move(t[size_t(outputs[k].id)]));
    }
    return R;
}

}  // namespace hve

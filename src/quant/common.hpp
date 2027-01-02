// common.hpp: small arrays, rounding, reproducible sampling, threads
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace oq {

using i64 = int64_t;
using Vec = std::vector<double>;
using Ints = std::vector<i64>;
using Str = std::string;
constexpr double INF = std::numeric_limits<double>::infinity();

struct Unsupported : std::runtime_error { using std::runtime_error::runtime_error; };

inline Str str(i64 v) { return std::to_string(v); }
inline double p2(double x) { return std::pow(2., x); }
inline double rint2(double x) { return std::nearbyint(x); }  // ties to even
inline i64 lrint2(double x) { return i64(std::nearbyint(x)); }
inline double clip(double x, double lo, double hi) { return x < lo ? lo : x > hi ? hi : x; }

struct Nd {  // constant of the ONNX file; every type is held as double
    Ints d;
    Vec v;
    bool isint = false;
    int ty = 1;  // number of the ONNX data type
    i64 size() const { return i64(v.size()); }
    i64 dim(int i) const { return d[size_t(i < 0 ? i + int(d.size()) : i)]; }
};

template <class T> struct Map {  // images x rows x columns x channels
    i64 n = 0, h = 0, w = 0, c = 0;
    std::vector<T> v;
    std::vector<Map> more;  // images of the second, third .. input of the net
    Map() = default;
    Map(i64 n_, i64 h_, i64 w_, i64 c_) : n(n_), h(h_), w(w_), c(c_), v(size_t(n_ * h_ * w_ * c_)) {}
    i64 px() const { return n * h * w; }
    T* at(i64 p) { return v.data() + p * c; }
    const T* at(i64 p) const { return v.data() + p * c; }
};
template <class T> Map<T> some(const Map<T>& a, i64 from, i64 n) {  // n images, of every input
    Map<T> y(n, a.h, a.w, a.c);
    std::copy_n(a.v.begin() + from * a.h * a.w * a.c, y.v.size(), y.v.begin());
    for (auto& m : a.more) y.more.push_back(some(m, from, n));
    return y;
}
using FMap = Map<float>;
using IMap = Map<int32_t>;

struct Mat {  // rows x columns
    i64 r = 0, c = 0;
    Vec v;
    Mat() = default;
    Mat(i64 r_, i64 c_, double x = 0) : r(r_), c(c_), v(size_t(r_ * c_), x) {}
    double* operator[](i64 i) { return v.data() + i * c; }
    const double* operator[](i64 i) const { return v.data() + i * c; }
};

inline i64 bits(i64 j) {  // 32 pseudo-random bits per number (splitmix64)
    uint64_t z = (uint64_t(j) + 1) * 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return i64((z ^ (z >> 31)) >> 32);
}

inline Ints sample(i64 n, i64 k) {  // k of the numbers 0 .. n - 1 in rising order, one from each of k equal stretches
    Ints o(size_t(std::min(n, k)));
    for (i64 j = 0; j < i64(o.size()); j++) {
        if (n <= k) { o[size_t(j)] = j; continue; }
        const i64 a = j * n / k, b = (j + 1) * n / k;
        o[size_t(j)] = a + ((bits(j) * (b - a)) >> 32);
    }
    return o;
}

inline i64 even(i64 x, int s) {  // x / 2^s, ties to even
    if (s <= 0) return x;
    const i64 h = i64(1) << (s - 1), q = (x + h) >> s;
    return q - ((q & 1) & i64((x & ((i64(1) << s) - 1)) == h));
}

inline double maxv(const Vec& v) { double m = -INF; for (double x : v) m = std::max(m, x); return m; }
inline double minv(const Vec& v) { double m = INF; for (double x : v) m = std::min(m, x); return m; }
inline double sumv(const Vec& v) { double m = 0; for (double x : v) m += x; return m; }
inline double wrap(double a, int b) { const double M = std::ldexp(1., b); return a + M / 2 - std::floor((a + M / 2) / M) * M - M / 2; }

}  // namespace oq

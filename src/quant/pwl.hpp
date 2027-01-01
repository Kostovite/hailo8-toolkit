// pwl.hpp: activation tables; see pwl.py
#pragma once
#include "num.hpp"

namespace oq {

struct Unit { int base, fin; bool sg; int c1, c2, ob; };
Unit unit(const Str& bits);

struct Table { Ints t, m, e, o; };  // borders; mantissa, shift, offset of every piece

inline i64 shifter(i64 x, int s, int keep, bool sg) {
    const int b = std::min(s, keep);
    if (sg) return even(x >> (s - b), b);
    return x < 0 ? -even((-x) >> (s - b), b) : even(x >> (s - b), b);
}
inline i64 piece(i64 a, i64 m, int E, i64 o, const Unit& U) {
    const i64 h = (i64(1) << (U.c1 - 1)) - 1;
    i64 v = std::min(std::max(shifter(a * m, E, 6, U.sg), -h - 1), h);
    v = std::min(std::max<i64>(v + o, 0), (i64(1) << U.c2) - 1);
    return std::min(std::max<i64>(even(v, U.fin), 0), (i64(1) << U.ob) - 1);
}
inline i64 lookup(i64 a, const Table& T, const Unit& U) {
    size_t i = 0;
    while (i < T.t.size() && T.t[i] <= a) i++;
    return piece(a, T.m[i], int(T.e[i]) + U.base, T.o[i], U);
}
std::pair<i64, i64> mant(double r, const Unit& U);
inline i64 reach(const Unit& U) { return U.ob == 8 ? (1 << 12) - 8 : (1 << 18) - 64; }
Table fit(const Ints& a, const Vec& w, Vec y, const Unit& U, double* error = nullptr);

}  // namespace oq

// fnet.hpp: the float net on images (float64 inside, float32 stored); see fnet.py
#pragma once
#include "graph.hpp"
#include "num.hpp"

namespace oq {

using Maps = std::map<Str, FMap>;
void forward(const Net& net, const FMap& img, Maps& F, Maps* Z, bool all = true);  // F: outputs, Z: inputs of the activations; all = false: keep only the outputs of the net
Ints perm(const Layer& x);
struct Heads { i64 n, g, T, f; Vec v; double* at(i64 i, i64 h, i64 t) { return v.data() + ((i * g + h) * T + t) * f; } const double* at(i64 i, i64 h, i64 t) const { return v.data() + ((i * g + h) * T + t) * f; } };
template <class M> Heads heads(const M& a, i64 g) {  // [n, 1, T, g f] -> [n, g, T, f]
    Heads o{a.n, g, a.w, a.c / g, Vec(a.v.size())};
    for (i64 i = 0; i < o.n; i++) for (i64 t = 0; t < o.T; t++) for (i64 h = 0; h < g; h++) for (i64 j = 0; j < o.f; j++) o.at(i, h, t)[j] = double(a.v[size_t(((i * o.T + t) * g + h) * o.f + j)]);
    return o;
}
Heads softmax(const Layer& x, const Heads& q, const Heads& k);  // [n, heads, T, T]
void softrow(double* a, i64 n);

}  // namespace oq

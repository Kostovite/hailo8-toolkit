// plan.hpp: the integer net: layers and constants, the exact engine, the two file forms; see plan.py
#pragma once
#include "engine.hpp"
#include "graph.hpp"
#include "pwl.hpp"

namespace oq {

struct Arr {  // constant; type: b int8, B uint8, h int16, i int32, l int64, f float32 (little endian)
    char type = 'l';
    Ints d;
    Vec v;
};
inline Arr num(double x, char t = 'l') { return {t, {}, {x}}; }
inline Arr arr(char t, Ints d, Vec v) { return {t, std::move(d), std::move(v)}; }
using Params = std::map<Str, Arr>;
const Str PW = "output_stage/piecewise/";

struct Q {  // layer of the integer net
    Str name, op, bits = "a8_w8_a8", act, orig;
    i64 h = 0, w = 0, c = 0, ho = 0, wo = 0, o = 0, k = 1, s = 1, groups = 1, d = 1;
    std::vector<Str> inp;
    Ints cs;  // channels of every input
    Params P;
    bool sign = false, tr = false;
    i64 sw = 0;
    Ints pads;
    Move mv;
    i64 across() const { return sw ? sw : s; }
    double at(const Str& n, double other) const { auto i = P.find(n); return i == P.end() || i->second.v.empty() ? other : i->second.v[0]; }
    double at(const Str& n) const { return P.at(n).v.at(0); }
};

struct IntNet {
    Str name = "net";
    std::vector<Q> L;
    const Q* find(const Str& k) const { for (auto& x : L) if (x.name == k) return &x; return nullptr; }
    const Q& at(const Str& k) const { auto p = find(k); if (!p) throw std::runtime_error("no layer " + k); return *p; }
    std::vector<Str> ends(const Str& op) const { std::vector<Str> r; for (auto& x : L) if (x.op == op) r.push_back(x.name); return r; }
};

void constants(Params& P, const Table& T, bool wide);
Table table(const Params& P);

struct Plan {
    std::vector<Ints> shape;  // tensors: channels, rows, columns
    hve::Plan p;
    int fresh(Ints s);
    int source(const Str& name, Ints s);
    void output(const Str& name, int t);
    int layer(const Q& x, std::vector<int> T, bool sums = false);  // sums: stop in front of bias and activation
    std::vector<IMap> run(const std::vector<const IMap*>& X) const;
    void save(const Str& path) const;
private:
    int add(int kind, std::vector<int> in, Ints s, Ints par = {}, std::vector<Ints> a = {});
    int finish(const Q& x, int t, const Ints& out);
};

Plan build(const IntNet& net);
IMap one(const Q& x, const std::vector<const IMap*>& X, bool sums = false);
void save_har(const IntNet& net, const Str& path);

}  // namespace oq

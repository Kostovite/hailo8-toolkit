// curves.hpp: changes of the float net before the fit: curves as sums of several tables, parts without negative values, full channel groups; see curves.py, quant.py
#pragma once
#include "fnet.hpp"
#include "pwl.hpp"

namespace oq {

using Log = std::function<void(const Str&)>;
using Count = std::map<Str, int>;

struct Bits {  // width per layer: one number, or a list (8 for layers not listed)
    int all = 8;
    std::map<Str, int> of;
    bool list = false;
    int operator()(const Str& k) const { if (!list) return all; auto i = of.find(k); return i == of.end() ? 8 : i->second; }
};

// strides the 8-bit layers have not: the window mover of the 16-bit layers has every stride (RULES 103.174)
inline bool only16(const Layer& x) { const i64 s = x.s; return (x.op == "conv" || x.op == "dw") && (s != x.across() || (s != 1 && s != 2 && s != 4 && s != 8) || (s > 1 && x.k == s)); }
inline bool far(const Layer& x) { return (x.op == "conv" || x.op == "dw") && x.d * (x.k - 1) > 6 && x.s > 1 && !only16(x); }
Net split(const Net& net, const FMap& img, const Count& parts);
Net plus(const Net& net, const FMap& img, const Log& log);
Net widen(const Net& net, const Bits& bits, const Log& log);
Count choose_parts(const Net& net, const Maps& F, const Maps& Z, const Bits& bits, const std::map<Str, Vec>& gains, double gain, double cap, const Log& log);

}  // namespace oq

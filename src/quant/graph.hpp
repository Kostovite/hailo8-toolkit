// graph.hpp: list of chip layers with float weights, made from an ONNX file; see graph.cpp
#pragma once
#include "onnx.hpp"

namespace oq {

struct Fn {  // function of one number
    Str name;
    bool homog = false;  // f(a x) = a f(x) for a > 0
    virtual ~Fn() = default;
    virtual void run(const double* x, double* y, i64 n) const = 0;
    double operator()(double x) const { double y; run(&x, &y, 1); return y; }
    Vec operator()(const Vec& x) const { Vec y(x.size()); run(x.data(), y.data(), i64(x.size())); return y; }
};

struct Act : Fn {  // list of elementwise nodes
    struct Step { int code; int a, b, c; double p, q; };  // operands: slots (-1 = none)
    std::vector<Step> steps;
    std::vector<std::pair<Vec, Vec>> tables;  // of the Curve nodes (dense tables written by the rewriter); Step::p = number
    Vec constant;  // slots 1 .. (slot 0 = input), then one slot per step
    bool flip = false;
    void run(const double* x, double* y, i64 n) const override;
};

struct Move {  // data mover of the compiler (mv.py): cw, hw = two axes exchanged; merge = k rows one behind the other; split = the way back; d2s = channels (row, column, c) -> blocks of sh x sw pixels
    Str kind;
    i64 k = 1, sh = 1, sw = 1;
    // place in the input (channels c, rows h, columns w) of the output value (a, b, e)
    i64 from(i64 a, i64 b, i64 e, i64 c, i64 h, i64 w) const {
        if (kind == "cw") return (e * h + b) * w + a;
        if (kind == "hw") return (a * h + e) * w + b;
        if (kind == "merge") return (a * h + b * k + e / w) * w + e % w;
        if (kind == "split") return (a * h + b / k) * w + b % k * (w / k) + e;
        const i64 o = c / (sh * sw);
        return (((b % sh * sw + e % sw) * o + a) * h + b / sh) * w + e / sw;
    }
    Ints size(i64 c, i64 h, i64 w) const {
        if (kind == "cw") return {w, h, c};
        if (kind == "hw") return {c, w, h};
        if (kind == "merge") return {c, h / k, w * k};
        if (kind == "split") return {c, h * k, w / k};
        return {c / (sh * sw), h * sh, w * sw};
    }
};

struct Layer {
    Str name, op, t;  // t = ONNX tensor it computes
    i64 h = 0, w = 0, c = 0, ho = 0, wo = 0, o = 0, k = 1, s = 1, groups = 1, d = 1;
    std::vector<Str> inp;
    i64 ci = 0;  // inputs per output of the weights [k, k, ci, o]; 0 = no weights
    Vec W, b;
    std::shared_ptr<Fn> act;
    bool sign = false;  // output stored with a sign
    double mul = 1;
    bool plus = false;  // zero point 0 wanted, see curves.cpp
    i64 sw = 0;         // stride of the columns when it is not s
    Ints pads;          // own border: top, bottom, left, right (empty = k / 2 * d on every side)
    Move mv;
    i64 pack = 16;      // gap: width of a mean over one pixel that only packs a map
    i64 across() const { return sw ? sw : s; }
    i64 top() const { return pads.empty() ? k / 2 * d : pads[0]; }
    i64 left() const { return pads.empty() ? k / 2 * d : pads[2]; }
};

struct Net {
    std::vector<Layer> L;  // in order
    std::vector<Str> outputs, t_out, t_ins;  // t_ins: names of all inputs in the ONNX; their layers are input1, input2 ..
    Str input, t_in, name = "net";
    Layer* find(const Str& k) { for (auto& x : L) if (x.name == k) return &x; return nullptr; }
    const Layer* find(const Str& k) const { for (auto& x : L) if (x.name == k) return &x; return nullptr; }
    Layer& at(const Str& k) { auto p = find(k); if (!p) throw std::runtime_error("no layer " + k); return *p; }
    const Layer& at(const Str& k) const { auto p = find(k); if (!p) throw std::runtime_error("no layer " + k); return *p; }
    bool is_output(const Str& k) const { return std::find(outputs.begin(), outputs.end(), k) != outputs.end(); }
    std::vector<const Layer*> readers(const Str& k) const {
        std::vector<const Layer*> r;
        for (auto& x : L) if (std::find(x.inp.begin(), x.inp.end(), k) != x.inp.end()) r.push_back(&x);
        return r;
    }
};

extern bool WIDE;  // every layer at 16 bits is wanted: blocks <-> channels with the movers, not with the 8-bit layers
Net build(const Str& path);
Net build(Model m);

}  // namespace oq

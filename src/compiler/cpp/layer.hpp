// One layer of the net with its quantized numbers, and the buffers between layers.
#pragma once
#include "base.hpp"

namespace owncc {
// array of whole numbers (weights, biases, tables) or reals (scales)
struct Array {
    std::vector<i64> shape;
    std::vector<int> v;        // whole numbers
    std::vector<double> r;     // reals (then v is empty)
    bool real = false;
    i64 size() const { return i64(real ? r.size() : v.size()); }
    i64 first() const { return real ? i64(r.at(0)) : v.at(0); }
};
using ArrayP = std::shared_ptr<const Array>;
using Params = std::unordered_map<std::string, ArrayP>;
ArrayP array(std::vector<int> v, std::vector<i64> shape = {});

// piece of a layer that was split along the image width, or the join of two such pieces
struct Strip {
    bool piece = false, join = false;
    i64 x0 = 0, v0 = 0;        // first strip (8 columns) read / written
    i64 WF = 0;                // strips of a full row of the source
    i64 sp = 0;                // 0 first piece, 1 middle, 2 last
    i64 Wb = 0;                // join: strips of the second input
    explicit operator bool() const { return piece || join; }
};
struct Layer {
    std::string name, full, op, orig, bits = "a8_w8_a8";
    i64 h = 0, w = 0, c = 0, ho = 0, wo = 0, o = 0;      // input and output height, width, channels
    i64 k = 1, kw = 1, s = 1, sw = 1, groups = 1;
    std::vector<std::string> inp;
    std::vector<i64> cs;                                 // channels of every input
    Params P;
    Strip sd;
    bool out16() const { return ends(bits, "a16"); }
    ArrayP get(const std::string& n) const { auto i = P.find(n); return i == P.end() ? nullptr : i->second; }
    const Array& need(const std::string& n) const { auto p = get(n); if (!p) throw Refused("layer " + name + ": no numbers " + n); return *p; }
    i64 num(const std::string& n) const { return need(n).first(); }
    i64 num(const std::string& n, i64 other) const { auto p = get(n); return p && p->size() ? p->first() : other; }
    std::string text() const;                            // "layer NAME (conv 3x3 stride 1, HxWxC -> O)"
};
using LayerP = std::shared_ptr<Layer>;
struct Net {
    std::string name;
    OMap<LayerP> L;
    std::vector<std::string> why, inputs, outputs;       // why = reasons why the net cannot be compiled
};

// unit of one step of a cluster: 8 columns x 8 channels for 8-bit data, 4 x 4 for 16-bit data
struct Unit {
    std::string bits;
    i64 LN, LI, LO;                                      // compute step, words of the input data, words of the output data
    explicit Unit(const std::string& b) : bits(b), LN(starts(b, "a16_w16") ? 4 : 8), LI(starts(b, "a16") ? 4 : 8), LO(ends(b, "a16") ? 4 : 8) {}
    bool plain() const { return bits == "a8_w8_a8"; }
};
// ring buffer between two layers, as one of its ends sees it
struct Buf {
    i64 n = 0;                 // rows (or strips of a row) it holds
    bool p = false;            // partial: the unit is a strip of 8 columns, not a row
    bool row = false;          // one unit per 32 KiB block (else one behind the other)
    i64 b = 0, u = 0, S = 0;   // L3 blocks; words of one unit; distance of two units
    bool host = false;         // written by the host
    i64 need = 0;
};
using Bufs = std::vector<Buf>;
// weight layout: order of the loops and groups of outputs computed at once by one subcluster
struct Variant { std::string od = "r1"; i64 G = 1; bool operator==(const Variant& o) const { return od == o.od && G == o.G; } };
struct Choice { i64 cycles = 0, nsc = 1; Variant v; };

// position-free contents of the units of one layer (LAYER_API.md)
struct Contents {
    std::vector<std::pair<u32, Words>> L;                // tables of the layer controller by offset
    Bytes code;
    std::vector<Words> IA, APU, SC;
    std::vector<Bytes> WT;                               // weights of every subcluster, right aligned
    std::vector<Bytes> W3;                               // weights that do not fit there: L3 blocks
    Bytes WB;                                            // block of scales of an add
    bool hasx0 = false; i64 x0[2] = {0, 0};              // first strip of a width piece in input 0 / 1
    Words* table(u32 a) { for (auto& p : L) if (p.first == a) return &p.second; return nullptr; }
    const Words* table(u32 a) const { for (auto& p : L) if (p.first == a) return &p.second; return nullptr; }
};
}  // namespace owncc

// onnx.hpp: ONNX file -> nodes, constants, inputs, outputs (own reader of the protobuf wire format)
#pragma once
#include "common.hpp"

namespace oq {

struct Attr {
    int kind = 0;  // 1 float, 2 int, 3 text, 4 tensor, 6 floats, 7 ints (numbers of the ONNX format)
    double f = 0;
    i64 i = 0;
    Str s;
    Nd t;
    Vec fs;
    Ints is;
    Str raw;  // as it stood in the file (kept for writing)
};

struct Node {
    Str op, name, domain;
    std::vector<Str> inp, out;
    std::vector<std::pair<Str, Attr>> attr;
    bool done = false;
    const Attr* get(const char* k) const { for (auto& a : attr) if (a.first == k) return &a.second; return nullptr; }
    i64 num(const char* k, i64 d) const { auto a = get(k); return a ? a->i : d; }
    double real(const char* k, double d) const { auto a = get(k); return a ? a->f : d; }
    Ints ints(const char* k, Ints d = {}) const { auto a = get(k); return a ? a->is : d; }
    Str text(const char* k, Str d) const { auto a = get(k); return a ? a->s : d; }
};

struct Value { Str name; Ints dims; int ty = 1; Str raw; };  // -1 = free size

struct Model {
    std::vector<Node> nodes;
    std::map<Str, Nd> init;
    std::vector<Value> inputs, outputs;
    std::vector<std::pair<Str, i64>> opsets;
    i64 ir = 8;
};

Model read_onnx(const Str& path);
struct Tensors { std::vector<std::pair<Str, const Nd*>> v; };  // constants of a file that is written
Str pack_onnx(const std::vector<Node>& nodes, const Tensors& init, const std::vector<Value>& in, const std::vector<Value>& out, const std::vector<std::pair<Str, i64>>& opsets, i64 ir);
size_t type_bytes(int ty);
void store(const Nd& a, int ty, void* to);        // numbers -> memory of an ONNX data type
Vec fetch(const void* from, size_t n, int ty);    // .. and back

}  // namespace oq

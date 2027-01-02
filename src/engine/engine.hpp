// Exact integer model of the Hailo-8 data path.  A plan (.hve) is a list of simple integer operations on int32 tensors; see engine.cpp and FORMAT.md.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace hve {

struct Lossy { int bits = 0; bool sign = false, wrap = false, sym = false; };  // width of a register: wrap around first (or not), then saturate

struct Array { std::vector<int32_t> v; };

struct Op {
    int kind = 0;
    std::vector<int> in;
    int out = 0;
    std::vector<int64_t> p;  // parameters, meaning per kind
    std::vector<Array> a;    // tables
};

struct Port { std::string name; int id; std::vector<int64_t> dims; };

struct Plan {
    std::vector<int64_t> size;  // values of one sample per tensor
    std::vector<Port> inputs, outputs;
    std::vector<Op> ops;
    static Plan load(const std::string& path);
    // one sample; in / out in the order of the ports
    std::vector<std::vector<int32_t>> run(const std::vector<const int32_t*>& in) const;
    std::vector<std::vector<int32_t>> run(std::vector<std::vector<int32_t>>&& in) const;  // takes the inputs over, without a copy
};

}  // namespace hve

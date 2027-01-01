// ort.hpp: float values of an ONNX model by ONNX Runtime (loaded when it is first needed: libonnxruntime.so, or the file named by OQ_ORT)
#pragma once
#include "onnx.hpp"

namespace oq {

struct Tn {  // a tensor in memory, in its own data type
    Ints d;
    int ty = 1;
    std::shared_ptr<const void> p;
    i64 size() const { i64 n = 1; for (i64 v : d) n *= v; return n; }
    Vec vec() const { return fetch(p.get(), size_t(size()), ty); }
    Nd nd() const { Nd a; a.d = d; a.v = vec(); a.ty = ty; a.isint = !(ty == 1 || ty == 10 || ty == 11); return a; }
    const float* f() const { return static_cast<const float*>(p.get()); }
};
Tn tensor(const Nd& a);              // in the data type a.ty
Tn floats(const Ints& d, float*& p);  // empty float tensor; p: its memory

class Session {
  public:
    explicit Session(const Str& model, int threads = 2);
    std::map<Str, Tn> run(const std::vector<std::pair<Str, Tn>>& in);   // every output of the model
    ~Session();
  private:
    struct In;
    std::unique_ptr<In> s;
};

}  // namespace oq

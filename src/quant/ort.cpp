// ort.cpp: see ort.hpp
#include "ort.hpp"
#define ORT_API_MANUAL_INIT
#include "onnxruntime_cxx_api.h"
#include <dlfcn.h>
#include <cstdlib>
#include <mutex>

namespace oq {
namespace {

Ort::Env& env() {
    static Ort::Env* e = nullptr;   // never deleted: the library may be gone before our own objects are
    static std::once_flag once;
    std::call_once(once, [] {
        const char* own = std::getenv("OQ_ORT");
        void* h = nullptr;
        for (const char* f : {own ? own : "", OQ_ORT_LIB, "libonnxruntime.so.1.18.0", "libonnxruntime.so"}) if (*f && (h = dlopen(f, RTLD_NOW | RTLD_LOCAL))) break;
        if (!h) throw std::runtime_error("ONNX Runtime is missing: give its library with OQ_ORT=.../libonnxruntime.so");
        auto base = reinterpret_cast<const OrtApiBase* (*)()>(dlsym(h, "OrtGetApiBase"));
        const OrtApi* api = base ? base()->GetApi(ORT_API_VERSION) : nullptr;
        if (!api) throw std::runtime_error("this ONNX Runtime is older than version 1." + str(ORT_API_VERSION));
        Ort::InitApi(api);
        e = new Ort::Env(ORT_LOGGING_LEVEL_ERROR, "ownquant");
    });
    return *e;
}

}  // namespace

Tn tensor(const Nd& a) {
    Tn t;
    t.d = a.d; t.ty = a.ty;
    std::shared_ptr<char> m(new char[std::max<size_t>(1, a.v.size() * type_bytes(a.ty))], std::default_delete<char[]>());
    store(a, a.ty, m.get());
    t.p = m;
    return t;
}

Tn floats(const Ints& d, float*& p) {
    Tn t;
    t.d = d;
    std::shared_ptr<float> m(new float[size_t(std::max<i64>(1, t.size()))], std::default_delete<float[]>());
    p = m.get();
    t.p = m;
    return t;
}

struct Session::In { Ort::Session s{nullptr}; std::vector<Str> out; };

Session::Session(const Str& model, int threads) : s(std::make_unique<In>()) {
    Ort::Env& e = env();
    Ort::SessionOptions o;
    o.SetLogSeverityLevel(3);
    o.SetIntraOpNumThreads(threads);
    o.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    s->s = Ort::Session(e, model.data(), model.size(), o);
    Ort::AllocatorWithDefaultOptions a;
    for (size_t i = 0; i < s->s.GetOutputCount(); i++) s->out.push_back(s->s.GetOutputNameAllocated(i, a).get());
}

Session::~Session() = default;

std::map<Str, Tn> Session::run(const std::vector<std::pair<Str, Tn>>& in) {
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<const char*> ni, no;
    std::vector<Ort::Value> v;
    for (auto& [k, t] : in) {
        ni.push_back(k.c_str());
        v.push_back(Ort::Value::CreateTensor(mem, const_cast<void*>(t.p.get()), size_t(t.size()) * type_bytes(t.ty), t.d.data(), t.d.size(), ONNXTensorElementDataType(t.ty)));
    }
    for (auto& k : s->out) no.push_back(k.c_str());
    auto r = s->s.Run(Ort::RunOptions{nullptr}, ni.data(), v.data(), v.size(), no.data(), no.size());
    std::map<Str, Tn> o;
    for (size_t i = 0; i < r.size(); i++) {
        if (!r[i].IsTensor()) continue;
        Tn t;
        const auto q = r[i].GetTensorTypeAndShapeInfo();
        t.d = q.GetShape();
        t.ty = int(q.GetElementType());
        if (t.ty == 8) continue;   // text
        auto keep = std::make_shared<Ort::Value>(std::move(r[i]));
        t.p = std::shared_ptr<const void>(keep, keep->GetTensorRawData());
        o[s->out[i]] = t;
    }
    return o;
}

}  // namespace oq

// cohost.hpp: runs a model that is cut into chip parts and PC parts.  All parts work at the same time on different frames; a frame is a slot of
// page-aligned blocks that the Hailo-8 reads and writes directly and that the PC parts use in place, so no part copies and no part waits for another one's frame.
#pragma once
#include <hailo/hailort.hpp>
#include <onnxruntime_cxx_api.h>
#include "ortops.hpp"
#ifdef COHOST_CUDA
#include "kernels/cuda_sm52.hpp"
#include <cuda_runtime.h>
#endif
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace cohost {
using Clock = std::chrono::steady_clock;
struct Tensor { ONNXTensorElementDataType type; std::vector<int64_t> dims; size_t bytes; };
enum class Kind { PC, CHIP, GPU_MM, GPU_SOFT };
struct Part {
    bool chip = false;
    Kind kind = Kind::PC;
    std::string file;
    int workers = 1;
    size_t gpu_k = 0, gpu_m = 0, gpu_n = 0;
    int gpu_dev = 0, gpu_za = 0;
    std::vector<std::pair<std::string, std::string>> in, out;
    double busy = 0;
};   // tensor, name of the stream
struct Plan { std::map<std::string, Tensor> t; std::vector<Part> part; std::vector<std::string> in, out; };
inline Plan load(const std::string& path) {
    static const std::map<std::string, std::pair<ONNXTensorElementDataType, size_t>> K = {{"f32", {ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 4}}, {"i64", {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 8}}, {"i32", {ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, 4}},
        {"u8", {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8, 1}}, {"u16", {ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16, 2}}, {"bool", {ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL, 1}}};
    Plan p; std::ifstream f(path); std::string l; if (!f) throw std::runtime_error("cannot read " + path);
    while (std::getline(f, l)) {
        std::istringstream s(l); std::string w, a, b, c; s >> w >> a >> b >> c;
        if (w == "tensor") { Tensor t; auto& k = K.at(b); t.type = k.first; t.bytes = k.second; std::istringstream d(c); std::string x; while (std::getline(d, x, 'x')) { t.dims.push_back(std::stoll(x)); t.bytes *= size_t(t.dims.back()); } p.t[a] = t; }
        else if (w == "pc") { Part pt; pt.chip = false; pt.kind = Kind::PC; pt.file = a; pt.workers = std::max(1, atoi(b.c_str())); p.part.push_back(std::move(pt)); }
        else if (w == "chip") { Part pt; pt.chip = true; pt.kind = Kind::CHIP; pt.file = a; pt.workers = 1; p.part.push_back(std::move(pt)); }
        else if (w == "gpu_mm") { Part pt; pt.chip = false; pt.kind = Kind::GPU_MM; pt.file = a; pt.gpu_k = size_t(std::stoull(b)); pt.gpu_m = size_t(std::stoull(c)); std::string n_, d_, z_; if (s >> n_) pt.gpu_n = size_t(std::stoull(n_)); if (s >> d_) pt.gpu_dev = atoi(d_.c_str()); if (s >> z_) pt.gpu_za = atoi(z_.c_str()); p.part.push_back(std::move(pt)); }
        else if (w == "gpu_soft") { Part pt; pt.chip = false; pt.kind = Kind::GPU_SOFT; pt.gpu_n = size_t(std::stoull(a)); pt.gpu_k = size_t(std::stoull(b)); if (!c.empty()) pt.gpu_dev = atoi(c.c_str()); p.part.push_back(std::move(pt)); }
        else if (w == "in") p.part.back().in.push_back({a, b}); else if (w == "out") p.part.back().out.push_back({a, b}); else if (w == "input") p.in.push_back(a); else if (w == "output") p.out.push_back(a);
    }
    return p;
}
inline void ok(hailo_status s, const char* w) { if (s != HAILO_SUCCESS) throw std::runtime_error(std::string(w) + ": hailo status " + std::to_string(int(s))); }
template <class T> T must(hailort::Expected<T> e, const char* w) { ok(e.status(), w); return e.release(); }
template <class T> struct Queue {
    std::mutex m; std::condition_variable cv; std::deque<T> q; bool shut = false;
    void push(T v) { { std::lock_guard<std::mutex> l(m); q.push_back(v); } cv.notify_one(); }
    bool pop(T& v) { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return !q.empty() || shut; }); if (q.empty()) return false; v = q.front(); q.pop_front(); return true; }
    void close() { { std::lock_guard<std::mutex> l(m); shut = true; } cv.notify_all(); }
};
struct Slot { std::map<std::string, uint8_t*> at; std::vector<std::vector<Ort::Value>> in, out; std::map<size_t, hailort::ConfiguredInferModel::Bindings> b; int64_t frame = 0; Clock::time_point born; };
class Pipeline {
public:
    using Done = std::function<void(Slot&)>;   // called from a worker thread, frames may arrive out of order (slot.frame)
    Pipeline(Plan p, const std::string& pci, int batch, int slots, Done done) : plan(std::move(p)), done_(std::move(done)), Q(plan.part.size()) {
        hailo_vdevice_params_t v; ok(hailo_init_vdevice_params(&v), "device"); hailo_device_id_t id{}; snprintf(id.id, sizeof id.id, "%s", pci.c_str()); v.device_ids = &id; v.device_count = 1; vd = must(hailort::VDevice::create(v), "device");
        opt.SetIntraOpNumThreads(1); opt.SetInterOpNumThreads(1); opt.SetGraphOptimizationLevel(ORT_ENABLE_ALL); cokern::add(opt);
        ses.resize(plan.part.size()); im.resize(plan.part.size()); cm.resize(plan.part.size());
#ifdef COHOST_CUDA
        gmm.resize(plan.part.size()); gsoft.resize(plan.part.size());
#endif
        for (size_t k = 0; k < plan.part.size(); k++) {
            auto& x = plan.part[k];
            if (x.kind == Kind::PC) { ses[k] = std::make_unique<Ort::Session>(env, x.file.c_str(), opt); continue; }
            if (x.kind == Kind::GPU_MM || x.kind == Kind::GPU_SOFT) {
                has_gpu_ = true;
#ifdef COHOST_CUDA
                if (x.kind == Kind::GPU_MM) {
                    std::vector<int8_t> w(x.gpu_k * x.gpu_m, 1);
                    if (!x.file.empty() && x.file != "-") {
                        std::ifstream wf(x.file, std::ios::binary);
                        if (!wf) throw std::runtime_error("cannot read GPU weights " + x.file);
                        wf.read(reinterpret_cast<char*>(w.data()), std::streamsize(w.size()));
                    }
                    gmm[k] = std::make_unique<cokern::GpuMatmul>(x.gpu_dev, w.data(), x.gpu_k, x.gpu_m, x.gpu_n);
                } else {
                    gsoft[k] = std::make_unique<cokern::GpuSoftmax>(x.gpu_dev, x.gpu_n, x.gpu_k);
                }
                continue;
#else
                throw std::runtime_error("plan requires GPU stage but cohost was built without USE_CUDA=1");
#endif
            }
            im[k] = must(vd->create_infer_model(x.file), "chip file"); im[k]->set_batch_size(uint16_t(batch)); cm[k] = std::make_unique<hailort::ConfiguredInferModel>(must(im[k]->configure(), "configure")); depth = std::max(depth, int(must(cm[k]->get_async_queue_size(), "queue")));
        }
        int w = 0; for (auto& x : plan.part) w += x.chip ? 2 * batch : 0;   // measured: two batches per chip part give the full speed, more only add waiting time
        if (slots < 1) slots = std::max(w, 2) + (w > 2 * batch ? int(plan.part.size()) : 0);
        s.resize(size_t(slots)); for (auto& z : s) make(z); for (auto& z : s) free_.push(&z);
        for (size_t k = 0; k < plan.part.size(); k++) for (int i = 0; i < plan.part[k].workers; i++) th.emplace_back([this, k] {
            auto kd = plan.part[k].kind;
            if (kd == Kind::CHIP) chip(k);
            else if (kd == Kind::PC) pc(k);
            else gpu(k);
        });
    }
    ~Pipeline() { for (auto& q : Q) q.close(); for (auto& t : th) t.join(); for (auto& x : cm) if (x) x->shutdown(); }
    Slot& take() { Slot* z = nullptr; if (!free_.pop(z)) { check(); throw std::runtime_error("the pipeline is closed"); } check(); z->born = Clock::now(); return *z; }   // waits only when every slot is in use
    void submit(Slot& z) { Q[0].push(&z); }
    void give(Slot& z) { free_.push(&z); }
    void check() { std::lock_guard<std::mutex> l(em); if (!bad.empty()) throw std::runtime_error(bad); }
    size_t slots() const { return s.size(); }
    Plan plan;
private:
    void make(Slot& z) {
        for (auto& [n, t] : plan.t) {
            void* a = nullptr; const size_t b = (t.bytes + 4095) / 4096 * 4096;
            if (posix_memalign(&a, 4096, b)) throw std::bad_alloc();
            memset(a, 0, b);
#ifdef COHOST_CUDA
            if (has_gpu_) cudaHostRegister(a, b, cudaHostRegisterDefault);
#endif
            z.at[n] = static_cast<uint8_t*>(a);
        }
        z.in.resize(plan.part.size()); z.out.resize(plan.part.size());
        for (size_t k = 0; k < plan.part.size(); k++) {
            auto& x = plan.part[k];
            if (x.kind == Kind::GPU_MM || x.kind == Kind::GPU_SOFT) continue;
            if (x.kind == Kind::PC) { auto v = [&](auto& L, auto& to) { for (auto& [n, q] : L) { auto& t = plan.t.at(n); to.push_back(Ort::Value::CreateTensor(mem, z.at[n], t.bytes, t.dims.data(), t.dims.size(), t.type)); } }; v(x.in, z.in[k]); v(x.out, z.out[k]); continue; }
            auto b = must(cm[k]->create_bindings(), "bindings");
            auto v = [&](auto& L, bool in) { for (auto& [n, q] : L) {
                const size_t f = in ? must(im[k]->input(q), "input").get_frame_size() : must(im[k]->output(q), "output").get_frame_size(); const size_t have = plan.t.at(n).bytes; if (f != have) throw std::runtime_error(n + ": the chip file has " + std::to_string(f) + " bytes, the plan " + std::to_string(have));
                ok(vd->dma_map(z.at[n], (f + 4095) / 4096 * 4096, in ? HAILO_DMA_BUFFER_DIRECTION_H2D : HAILO_DMA_BUFFER_DIRECTION_D2H), "share memory"); ok(in ? must(b.input(q), "input").set_buffer(hailort::MemoryView(z.at[n], f)) : must(b.output(q), "output").set_buffer(hailort::MemoryView(z.at[n], f)), "buffer"); } };
            v(x.in, true); v(x.out, false); z.b.emplace(k, std::move(b));
        }
    }
    void fail(const std::string& w) { { std::lock_guard<std::mutex> l(em); if (bad.empty()) bad = w; } for (auto& q : Q) q.close(); free_.close(); }
    void next(Slot* z, size_t k) { if (k + 1 < Q.size()) Q[k + 1].push(z); else done_(*z); }
    void pc(size_t k) {
        auto& x = plan.part[k]; std::vector<const char*> a, b; for (auto& t : x.in) a.push_back(t.first.c_str()); for (auto& t : x.out) b.push_back(t.first.c_str());
        for (Slot* z; Q[k].pop(z);) try { auto t = Clock::now(); ses[k]->Run(Ort::RunOptions{nullptr}, a.data(), z->in[k].data(), a.size(), b.data(), z->out[k].data(), b.size()); { std::lock_guard<std::mutex> l(em); x.busy += std::chrono::duration<double>(Clock::now() - t).count(); } next(z, k); }
            catch (const std::exception& e) { fail(e.what()); return; }
    }
    void gpu(size_t k) {
#ifdef COHOST_CUDA
        auto& x = plan.part[k];
        for (Slot* z; Q[k].pop(z);) try {
            auto t = Clock::now();
            if (x.kind == Kind::GPU_MM) {
                gmm[k]->run(z->at.at(x.in.at(0).first), x.gpu_za, reinterpret_cast<int32_t*>(z->at.at(x.out.at(0).first)), x.gpu_n);
            } else {
                gsoft[k]->run(reinterpret_cast<const float*>(z->at.at(x.in.at(0).first)), reinterpret_cast<float*>(z->at.at(x.out.at(0).first)), x.gpu_n);
            }
            { std::lock_guard<std::mutex> l(em); x.busy += std::chrono::duration<double>(Clock::now() - t).count(); }
            next(z, k);
        } catch (const std::exception& e) { fail(e.what()); return; }
#else
        (void)k; fail("GPU stage called without COHOST_CUDA");
#endif
    }
    void chip(size_t k) {
        for (Slot* z; Q[k].pop(z);) try {
            ok(cm[k]->wait_for_async_ready(std::chrono::milliseconds(10000)), "chip not ready");
            auto j = must(cm[k]->run_async(z->b.at(k), [this, z, k](const hailort::AsyncInferCompletionInfo& i) { if (i.status != HAILO_SUCCESS) fail("chip job: hailo status " + std::to_string(int(i.status))); else next(z, k); }), "chip job"); j.detach();
        } catch (const std::exception& e) { fail(e.what()); return; }
    }
    std::unique_ptr<hailort::VDevice> vd; Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "cohost"}; Ort::SessionOptions opt; Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<std::unique_ptr<Ort::Session>> ses; std::vector<std::shared_ptr<hailort::InferModel>> im; std::vector<std::unique_ptr<hailort::ConfiguredInferModel>> cm; int depth = 1; bool has_gpu_ = false;
#ifdef COHOST_CUDA
    std::vector<std::unique_ptr<cokern::GpuMatmul>> gmm; std::vector<std::unique_ptr<cokern::GpuSoftmax>> gsoft;
#endif
    Done done_; std::vector<Slot> s; Queue<Slot*> free_; std::vector<Queue<Slot*>> Q; std::vector<std::thread> th; std::mutex em; std::string bad;
};
}

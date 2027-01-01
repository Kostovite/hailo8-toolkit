// ortops.hpp: cokern operators inside ONNX Runtime (domain "cokern"): Unpack (chip numbers -> float, channels first), Pack (float -> chip numbers, channels last)
#pragma once
#define ORT_API_MANUAL_INIT_OFF
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_lite_custom_op.h>
#include "kernels/api.hpp"
namespace cokern {
struct Border { float s, z; Border(const OrtApi*, const OrtKernelInfo* i) { Ort::ConstKernelInfo k(i); s = k.GetAttribute<float>("scale"); z = k.GetAttribute<float>("zero_point"); } };
template <class T> struct Unpack : Border { using Border::Border; void Compute(const Ort::Custom::Tensor<T>& x, Ort::Custom::Tensor<float>& y) { auto& d = x.Shape(); unpack(x.Data(), y.Allocate({d[0], d[3], d[1], d[2]}), size_t(d[0] * d[1] * d[2]), size_t(d[3]), s, z); } };
template <class T> struct Pack : Border { using Border::Border; void Compute(const Ort::Custom::Tensor<float>& x, Ort::Custom::Tensor<T>& y) { auto& d = x.Shape(); pack(x.Data(), y.Allocate({d[0], d[2], d[3], d[1]}), size_t(d[0] * d[2] * d[3]), size_t(d[1]), s, z); } };   // batch 1: a frame of the pipeline is one picture
inline void add(Ort::SessionOptions& o) {
    static Ort::CustomOpDomain D{"cokern"}; static bool once = [] { auto a = [](auto* p) { D.Add(p); };
        a(Ort::Custom::CreateLiteCustomOp<Unpack<uint8_t>>("Unpack8", "CPUExecutionProvider")); a(Ort::Custom::CreateLiteCustomOp<Unpack<uint16_t>>("Unpack16", "CPUExecutionProvider")); a(Ort::Custom::CreateLiteCustomOp<Pack<uint8_t>>("Pack8", "CPUExecutionProvider")); a(Ort::Custom::CreateLiteCustomOp<Pack<uint16_t>>("Pack16", "CPUExecutionProvider")); return true; }(); (void)once; o.Add(D); }
}

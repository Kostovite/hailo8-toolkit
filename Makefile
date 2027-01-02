# hailo8-toolkit v2.0 — Zero-SDK Open-Source Hailo-8 Compiler, Quantizer, Simulator & 26 TOPS Co-Processor
#
# Quick start:
#   make -j                       # builds hvengine, libowncc.a, h8roofline, test_kernels, h8c
#   make ORT=/path/to/onnxruntime # also builds ownquant (ONNX rewriter + quantizer)
#   make WITH_HAILORT=1 ORT=...   # also builds cohost (Hailo-8 PCIe + CPU SIMD pipeline)
#   make WITH_HAILORT=1 USE_CUDA=1 ORT=...  # also enables CUDA (sm_52+) compute stages in cohost
#   make test                     # runs cross-ISA bit-exactness & roofline verification

CXX ?= g++
NVCC ?= nvcc
AR ?= gcc-ar
BUILD ?= build
PREFIX ?= $(HOME)/.local
BIN_PREFIX ?= hailo-
NATIVE ?= 1
LTO ?= 1
USE_CUDA ?= 0
CUDA_ARCH ?= sm_52
WITH_HAILORT ?= 0
ORT ?=

# Max safe optimization flags: bit-exactness preserved (-fwrapv -ffp-contract=off)
CXXFLAGS := -O3 -std=c++17 -Wall -Wextra -fwrapv -ffp-contract=off -funroll-loops -fno-plt
ifeq ($(NATIVE),1)
  CXXFLAGS += -march=native -mtune=native
endif
ifeq ($(LTO),1)
  CXXFLAGS += -flto=auto
endif
OPENMP := -fopenmp

# Pluggable SIMD kernel sources — add a new ISA by dropping a .cpp in src/runtime/kernels/
KERNEL_SRCS := \
  src/runtime/kernels/scalar.cpp \
  src/runtime/kernels/x86_avx2.cpp \
  src/runtime/kernels/x86_avx512.cpp \
  src/runtime/kernels/arm_neon.cpp \
  src/runtime/kernels/dispatch.cpp
KERNEL_OBJS := $(patsubst src/runtime/kernels/%.cpp,$(BUILD)/obj/kernels/%.o,$(KERNEL_SRCS))

OWNCC_SRCS := $(filter-out src/compiler/cpp/h8roofline.cpp src/compiler/cpp/placer_fast.cpp src/compiler/cpp/parter_fast.cpp,$(wildcard src/compiler/cpp/*.cpp))
OWNCC_OBJS := $(patsubst src/compiler/cpp/%.cpp,$(BUILD)/obj/compiler/%.o,$(OWNCC_SRCS))

QUANT_SRCS := $(wildcard src/quant/*.cpp)
QUANT_OBJS := $(patsubst src/quant/%.cpp,$(BUILD)/obj/quant/%.o,$(QUANT_SRCS))

TARGETS := $(BUILD)/hvengine $(BUILD)/libowncc.a $(BUILD)/h8roofline $(BUILD)/h8placer $(BUILD)/h8parter $(BUILD)/libcfgz.so $(BUILD)/librowsim.so $(BUILD)/test_kernels $(BUILD)/h8c

ifneq ($(ORT),)
  TARGETS += $(BUILD)/ownquant
endif

ifeq ($(WITH_HAILORT),1)
  ifneq ($(ORT),)
    TARGETS += $(BUILD)/cohost
  endif
endif

ifeq ($(USE_CUDA),1)
  CUDA_ROOT := $(shell dirname $$(dirname $$(which $(NVCC))))
  CUDA_OBJ := $(BUILD)/obj/kernels/cuda_sm52.o
  QUANT_CUDA_OBJ := $(BUILD)/obj/quant/quant_gpu.o
  CUDA_LIBS := -L$(CUDA_ROOT)/lib64 -lcublas -lcudart_static -lrt -ldl
  QUANT_CUDA_FLAGS := -DOQ_CUDA=1
  TARGETS += $(BUILD)/test_cuda
endif

.PHONY: all test install clean help

all: $(TARGETS)
	@echo ""
	@echo "=== hailo8-toolkit built in $(BUILD)/ ==="
	@ls -lh $(TARGETS)

# 1. Bit-exact Hailo-8 integer simulator (zero dependencies except OpenMP; optional CUDA)
$(BUILD)/hvengine: src/engine/main.cpp src/engine/engine.cpp src/engine/engine.hpp $(QUANT_CUDA_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(OPENMP) $(QUANT_CUDA_FLAGS) -Isrc/engine src/engine/main.cpp src/engine/engine.cpp $(QUANT_CUDA_OBJ) -o $@ $(CUDA_LIBS)

# 2. Closed-form silicon library & 26 TOPS spatial-dataflow roofline solver
$(BUILD)/obj/compiler/%.o: src/compiler/cpp/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Isrc/compiler/cpp -c $< -o $@

$(BUILD)/libowncc.a: $(OWNCC_OBJS)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

$(BUILD)/h8roofline: src/compiler/cpp/h8roofline.cpp $(BUILD)/libowncc.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Isrc/compiler/cpp src/compiler/cpp/h8roofline.cpp $(BUILD)/libowncc.a -o $@ -lz

$(BUILD)/h8placer: src/compiler/cpp/placer_fast.cpp $(BUILD)/libowncc.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Isrc/compiler/cpp src/compiler/cpp/placer_fast.cpp $(BUILD)/libowncc.a -o $@ -lz -pthread

$(BUILD)/h8parter: src/compiler/cpp/parter_fast.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< -o $@ -pthread

$(BUILD)/librowsim.so: src/compiler/cpp/rowsim.cpp
	@mkdir -p $(BUILD)
	$(CXX) -O2 -std=c++17 -shared -fPIC -o $@ $<

$(BUILD)/libcfgz.so: src/compiler/cpp/cfgz.c
	@mkdir -p $(dir $@)
	$(CC) -O2 -shared -fPIC -o $@ $<

# 3. Pluggable SIMD kernels (scalar / AVX2 / AVX-512 / ARM NEON)
$(BUILD)/obj/kernels/%.o: src/runtime/kernels/%.cpp src/runtime/kernels/api.hpp
	@mkdir -p $(dir $@)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wno-misleading-indentation -funroll-loops -fno-plt $(if $(filter 1,$(LTO)),-flto=auto) -Isrc/runtime -c $< -o $@

$(BUILD)/obj/kernels/cuda_sm52.o: src/runtime/kernels/cuda_sm52.cu src/runtime/kernels/cuda_sm52.hpp
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -Xptxas -O3 -std=c++17 -gencode arch=compute_$(subst sm_,,$(CUDA_ARCH)),code=$(CUDA_ARCH) -w -c $< -o $@

$(BUILD)/obj/quant/quant_gpu.o: src/quant/quant_gpu.cu src/quant/quant_gpu.hpp
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -Xptxas -O3 -std=c++17 -gencode arch=compute_$(subst sm_,,$(CUDA_ARCH)),code=$(CUDA_ARCH) -w -c $< -o $@

# 4. C++17 ONNX rewriter + quantizer (requires ORT=/path/to/onnxruntime)
$(BUILD)/obj/quant/%.o: src/quant/%.cpp $(wildcard src/quant/*.hpp) src/engine/engine.hpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(OPENMP) $(QUANT_CUDA_FLAGS) -Isrc/engine -isystem $(ORT)/include -DOQ_ORT_LIB=\"$(abspath $(ORT))/lib/libonnxruntime.so.1.18.0\" -c $< -o $@

$(BUILD)/obj/quant/num.o: src/quant/num.cpp $(wildcard src/quant/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -ffp-contract=fast $(OPENMP) -Isrc/engine -isystem $(ORT)/include -c $< -o $@

$(BUILD)/obj/quant/engine.o: src/engine/engine.cpp src/engine/engine.hpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(OPENMP) $(QUANT_CUDA_FLAGS) -Isrc/engine -c $< -o $@

$(BUILD)/ownquant: $(QUANT_OBJS) $(BUILD)/obj/quant/engine.o $(QUANT_CUDA_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(OPENMP) $^ -o $@ -ldl $(CUDA_LIBS)

# 5. Heterogeneous zero-copy co-processor (Hailo-8 + CPU SIMD + optional CUDA)
COHOST_CFLAGS := -O3 -std=c++17 -Wall -Wextra -Wno-misleading-indentation -Wno-unused-parameter -funroll-loops -fno-plt $(if $(filter 1,$(LTO)),-flto=auto) -Isrc/runtime
COHOST_LIBS := -isystem $(ORT)/include -L$(ORT)/lib -lonnxruntime -Wl,-rpath,$(abspath $(ORT))/lib -lhailort -lpthread
ifeq ($(USE_CUDA),1)
  COHOST_CFLAGS += -DCOHOST_CUDA=1 -isystem $(CUDA_ROOT)/include
  COHOST_LIBS += $(CUDA_LIBS)
endif

$(BUILD)/cohost: src/runtime/main.cpp src/runtime/cohost.hpp src/runtime/border.cpp $(KERNEL_OBJS) $(CUDA_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) $(COHOST_CFLAGS) src/runtime/main.cpp src/runtime/border.cpp $(KERNEL_OBJS) $(CUDA_OBJ) -o $@ $(COHOST_LIBS)

# 6. Unified native C++17 CLI (replaces Python wrapper; native ONNX protobuf profiler)
$(BUILD)/h8c: tools/h8c.cpp src/quant/onnx.cpp $(BUILD)/libowncc.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Isrc/quant -Isrc/compiler/cpp tools/h8c.cpp src/quant/onnx.cpp $(BUILD)/libowncc.a -o $@ -lz

# 7. Tests
$(BUILD)/test_kernels: tests/test_kernels.cpp $(KERNEL_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) -O3 -std=c++17 -Wall -Wno-misleading-indentation $(if $(filter 1,$(LTO)),-flto=auto) -Isrc/runtime $^ -o $@

$(BUILD)/test_cuda: tests/test_cuda.cpp $(KERNEL_OBJS) $(CUDA_OBJ)
	@mkdir -p $(dir $@)
	$(CXX) -O3 -std=c++17 -Wno-misleading-indentation $(if $(filter 1,$(LTO)),-flto=auto) -Isrc/runtime $^ -o $@ $(CUDA_LIBS)

test: all
	./$(BUILD)/test_kernels
	./$(BUILD)/h8roofline tests/sample_profile.json --cores 16 --batch 4
ifeq ($(USE_CUDA),1)
	./$(BUILD)/test_cuda
endif

install: all
	mkdir -p $(PREFIX)/bin
	@for f in hvengine ownquant h8roofline h8placer h8parter cohost h8c; do \
	  if [ -x "$(BUILD)/$$f" ]; then \
	    ln -sf "$(abspath $(BUILD)/$$f)" "$(PREFIX)/bin/$(BIN_PREFIX)$$f"; \
	    echo "Installed $(PREFIX)/bin/$(BIN_PREFIX)$$f -> $(abspath $(BUILD)/$$f)"; \
	  fi; \
	done

clean:
	rm -rf $(BUILD)

help:
	@echo "hailo8-toolkit Makefile targets:"
	@echo "  make -j                                    Build core engine, compiler lib, roofline, kernel tests, h8c"
	@echo "  make ORT=/path/to/onnxruntime -j           Also build ownquant (C++17 ONNX rewriter + quantizer)"
	@echo "  make WITH_HAILORT=1 ORT=... -j             Also build cohost (Hailo-8 + CPU SIMD co-processor)"
	@echo "  make WITH_HAILORT=1 USE_CUDA=1 ORT=... -j  Also enable CUDA (sm_52+) compute stages in cohost"
	@echo "  make test                                  Run bit-exactness and roofline tests"

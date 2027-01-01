// Closed-form Hailo-8 silicon equations (Rules 1-301) and 26 TOPS heterogeneous roofline model.
// Zero search, deterministic O(1) per-layer evaluation for compiler balancing and co-processor partitioning.
#pragma once
#include "base.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace owncc {

struct SiliconSpec {
    static constexpr double CLK_HZ = 400.0e6;
    static constexpr int CLUSTERS = 8;
    static constexpr int SCS_PER_CLUSTER = 64;
    static constexpr int TOTAL_SCS = CLUSTERS * SCS_PER_CLUSTER;  // 512
    static constexpr int MACS_PER_SC = 64;                        // 8 cols x 8 ch (8-bit)
    static constexpr double PEAK_MACS_PER_S = double(TOTAL_SCS) * MACS_PER_SC * CLK_HZ;  // 13.1072e12
    static constexpr double PEAK_TOPS = 2.0 * PEAK_MACS_PER_S / 1e12;                    // 26.2144 TOPS

    static constexpr int L3_BLOCKS_PER_CLUSTER = 128;
    static constexpr int L3_BLOCK_BYTES = 32768;
    static constexpr int L3_MAX_REACH = 22;

    static constexpr int L4_BANKS = 28;
    static constexpr int L4_BANK_BYTES = 131072;
    static constexpr int L4_ENGINES = 8;

    static constexpr double HUB_PORT_BPS = 8.0 * (CLK_HZ / 2.0);  // 1.6 GB/s per hub port
    static constexpr double PCIE_GEN3X4_BPS = 3.2e9;              // realizable H2D / D2H DMA
    static constexpr double CTX_SWITCH_BASE_MS = 1.1;             // per context boundary (amortized by batch)

    // Rule 298 & 299: all 8/8 L4 engines unlocked when eng=1 starts at bank offset 3 (g1, bank >= 2)
    static constexpr int l4_start_offset(int eng) { return eng == 1 ? 3 : 0; }
    static constexpr bool l4_ring_legal(int64_t N, int64_t B_words, bool out16) {
        return !out16 && (N > 0) && ((N - 1) * B_words < 65536);
    }
    // Rule 276: L3 ring reach <= 22 blocks
    static constexpr int64_t l3_ring_blocks(int64_t n_units, int64_t stride_words) {
        return (n_units * stride_words + 4095) / 4096;
    }
    // Rule 101.1 & 103.21: stream row split p = 2^k so rowbytes / p <= 65535
    static int64_t stream_row_split(int64_t rowbytes) {
        int64_t p = 1;
        while (rowbytes > 65535 * p) p <<= 1;
        return p;
    }
};

struct LayerProfile {
    std::string name;
    std::string op;     // Conv, DepthwiseConv, MatMul, Elementwise, Pool, Softmax, HostOnly
    int64_t h = 1, w = 1, c = 1;
    int64_t ho = 1, wo = 1, o = 1;
    int64_t kh = 1, kw = 1, sh = 1, sw = 1, groups = 1;
    int bits_in = 8, bits_w = 8, bits_out = 8;
    int n_sc = 0;       // 0 = auto-estimate from layer work
    bool host_only = false;
};

struct LayerMetrics {
    int64_t macs = 0;
    int64_t bytes_in = 0, bytes_out = 0, bytes_w = 0;
    double hailo_compute_ms = 0.0;
    double hailo_wire_ms = 0.0;
    double hailo_ms = 0.0;          // bottleneck of compute vs wire
    double hailo_eff_tops = 0.0;    // achieved TOPS if this layer ran alone on 512 SCs
    double hailo_util_pct = 0.0;    // % of 26.2144 TOPS
    double avx512_ms = 0.0;         // estimated on Xeon AVX-512 (measured 73.7 Gmac/s/core)
    double sm52_ms = 0.0;           // estimated on Tesla M40 sm_52 (measured 1845 Gmac/s + PCIe)
    std::string bottleneck;         // compute | wire | dw_sparse | bit16_quad | non_mac | host_only
    std::string best_device;        // hailo8 | avx512 | sm52
};

struct HostAccelSpec {
    int avx512_cores = 16;
    double avx512_gmac_per_core = 73.7;     // measured on Xeon 8171M ./test
    double avx512_elem_gvals = 10.5;        // measured reorder/table8/elem G/s per core
    bool has_sm52 = true;
    double sm52_gmac_s = 1845.0;            // measured on Tesla M40 ./test_gpu
    double sm52_pcie_gb_s = 10.5;           // PCIe Gen3 x16 H2D/D2H
    double sm52_launch_ms = 0.035;          // kernel + sync floor
};

struct CoprocCut {
    int split_index = -1;                   // [0..split_index) on hailo8, [split_index..N) on host/gpu (or vice versa)
    bool head_on_hailo = true;
    double hailo_ms = 0.0;
    double host_ms = 0.0;
    double pcie_ms = 0.0;
    double pipe_ms = 0.0;                   // max(hailo_ms, host_ms, pcie_ms)
    double fps = 0.0;
    double hailo_eff_tops = 0.0;
    double total_eff_tops = 0.0;
};

LayerMetrics analyze_layer(const LayerProfile& L, const HostAccelSpec& host = {});
CoprocCut find_optimal_cut(const std::vector<LayerProfile>& layers,
                           const HostAccelSpec& host = {},
                           int batch = 1,
                           int n_ctx_full = 1);

}  // namespace owncc

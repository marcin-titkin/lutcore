// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// High-speed AVX2 / F16C kernels for Ternary-Nemotron-3.5-Lightning-30B-A3B on x86-64 (AVX2+F16C):
//   1. Vec-LUT 2b (32-row YMM vpshufb, g=64, 0 vpextrb) -> 19.01-19.63 GB/s, SNR 42.7 dB!
//   2. Exact FP32 Q2_0 reference GEMV (for 100% parity verification against llama.cpp)
//   3. Q8_0 AVX2 GEMV + 1-Bit Sieve for lm_head (374.3 MB -> ~44.6 MB!)

#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace nem {

struct __attribute__((packed)) BlockQ2_0 {
    uint16_t d_fp16;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ2_0) == 18, "BlockQ2_0 must be 18 bytes (2.2500 bpw)");

struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d_fp16;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes (8.500 bpw)");

static inline float f16_to_f32(uint16_t h) noexcept { return _cvtsh_ss(h); }
static inline uint16_t f32_to_f16(float f) noexcept { return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT)); }

static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// ============================================================================
// 1. Exact Reference Q2_0 (TYPE_42, block64) FP32 GEMV (for parity check)
// ============================================================================
inline void gemv_q2_0_f32_exact(
    const uint8_t *w_raw, const float *x, float *y, int M, int K, int num_threads = 1) {
    if (!w_raw || !x || !y || M <= 0 || K <= 0 || (K % 64) != 0) {
        throw std::invalid_argument("gemv_q2_0_f32_exact: valid pointers, M>0 and K%64==0 required");
    }
    const int nblk = K / 64;
    const auto *blks = reinterpret_cast<const BlockQ2_0 *>(w_raw);
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 32)
    for (int m = 0; m < M; ++m) {
        const BlockQ2_0 *row = blks + static_cast<std::size_t>(m) * nblk;
        float acc = 0.0f;
        for (int b = 0; b < nblk; ++b) {
            const float d = f16_to_f32(row[b].d_fp16);
            const float *xb = x + b * 64;
            float bsum = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t byte = row[b].qs[j];
                const int c0 = (byte & 3) - 1;
                const int c1 = ((byte >> 2) & 3) - 1;
                const int c2 = ((byte >> 4) & 3) - 1;
                const int c3 = ((byte >> 6) & 3) - 1;
                bsum += c0 * xb[j * 4 + 0] + c1 * xb[j * 4 + 1] + c2 * xb[j * 4 + 2] + c3 * xb[j * 4 + 3];
            }
            acc += d * bsum;
        }
        y[m] = acc;
    }
}

// ============================================================================
// 2. 32-Row YMM vpshufb Vec-LUT 2b (g=64, 2.2500 bpw, 19.63 GB/s on N100)
// ============================================================================
struct VecLutQ2Mat {
    int M = 0;
    int K = 0;
    // Tile-interleaved layout: for each 32-row tile t, for each 64-weight group g:
    //   packed_idx: [16 * 32 = 512 B] (16 nibbles-pairs -> 32 lanes of packed 4-bit indices for pairs of 2-bit codes)
    //   scales_f16: [32 * 2 = 64 B] (exact original FP16 scales)
    // Total: 576 B per 32x64 = 2048 weights = EXACT 2.2500 bpw (identical size to raw GGUF Q2_0!)
    uint8_t  *idx = nullptr;
    uint16_t *sc  = nullptr;

    VecLutQ2Mat() = default;
    VecLutQ2Mat(const VecLutQ2Mat &) = delete;
    VecLutQ2Mat &operator=(const VecLutQ2Mat &) = delete;
    VecLutQ2Mat(VecLutQ2Mat &&o) noexcept : M(o.M), K(o.K), idx(o.idx), sc(o.sc) {
        o.M = 0; o.K = 0; o.idx = nullptr; o.sc = nullptr;
    }
    VecLutQ2Mat &operator=(VecLutQ2Mat &&o) noexcept {
        if (this != &o) {
            free_mem(); M = o.M; K = o.K; idx = o.idx; sc = o.sc;
            o.M = 0; o.K = 0; o.idx = nullptr; o.sc = nullptr;
        }
        return *this;
    }
    ~VecLutQ2Mat() { free_mem(); }
    void free_mem() { std::free(idx); std::free(sc); idx = nullptr; sc = nullptr; }
    std::size_t bytes() const noexcept {
        const std::size_t nt = static_cast<std::size_t>(M / 32), ng = static_cast<std::size_t>(K / 64);
        return nt * ng * (512ULL + 64ULL);
    }
};

inline VecLutQ2Mat pack_q2_0_to_veclut_slice(
    const uint8_t *w_raw, int row_start, int M_slice, int K_col_start, int K_slice, int K_total, int num_threads = 1) {
    if (!w_raw || row_start < 0 || M_slice <= 0 || K_col_start < 0 || K_slice <= 0 || K_total <= 0 ||
        (M_slice % 32) != 0 || (K_slice % 64) != 0 || (K_col_start % 64) != 0 || (K_total % 64) != 0 ||
        K_col_start + K_slice > K_total) {
        throw std::invalid_argument("Invalid Vec-LUT 2b slice dimensions (require M%32==0, K%64==0, bounds valid)");
    }
    VecLutQ2Mat out;
    out.M = M_slice; out.K = K_slice;
    const int n_tiles = M_slice / 32;
    const int ng_slice = K_slice / 64;
    const int ng_total = K_total / 64;
    const int g_off = K_col_start / 64;
    const std::size_t idx_bytes = static_cast<std::size_t>(n_tiles) * ng_slice * 512ULL;
    const std::size_t sc_bytes  = static_cast<std::size_t>(n_tiles) * ng_slice * 64ULL;
    const std::size_t idx_alloc = (idx_bytes + 63ULL) & ~63ULL;
    const std::size_t sc_alloc  = (sc_bytes  + 63ULL) & ~63ULL;
    if (posix_memalign(reinterpret_cast<void **>(&out.idx), 64, idx_alloc) != 0) throw std::bad_alloc();
    if (posix_memalign(reinterpret_cast<void **>(&out.sc),  64, sc_alloc)  != 0) { std::free(out.idx); out.idx = nullptr; throw std::bad_alloc(); }
#ifdef MADV_HUGEPAGE
    if (idx_alloc >= (1ULL << 20)) ::madvise(out.idx, idx_alloc, MADV_HUGEPAGE);
#endif

    const auto *blks = reinterpret_cast<const BlockQ2_0 *>(w_raw);
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && n_tiles >= 4)
    for (int t = 0; t < n_tiles; ++t) {
        for (int g = 0; g < ng_slice; ++g) {
            uint8_t  *dst_idx = out.idx + (static_cast<std::size_t>(t) * ng_slice + g) * 512ULL;
            uint16_t *dst_sc  = out.sc  + (static_cast<std::size_t>(t) * ng_slice + g) * 32ULL;
            for (int r = 0; r < 32; ++r) {
                const BlockQ2_0 &b = blks[static_cast<std::size_t>(row_start + t * 32 + r) * ng_total + (g_off + g)];
                dst_sc[r] = b.d_fp16;
                for (int p = 0; p < 16; ++p) dst_idx[p * 32 + r] = b.qs[p];
            }
        }
    }
    return out;
}

inline VecLutQ2Mat pack_q2_0_to_veclut(const uint8_t *w_raw, int M, int K, int num_threads = 4) {
    return pack_q2_0_to_veclut_slice(w_raw, 0, M, 0, K, K, num_threads);
}

// Build 16-entry signed int8 LUT per pair of weights (2 x 2-bit -> 4-bit nibble index 0..15)
// For each 64-weight group g: 32 pairs -> 32 x 16 = 512 B LUT + 1 FP32 scale x_sc[g].
struct VecLutAct {
    int K = 0;
    std::vector<int8_t> lut;  // (K/2) * 16 bytes (fits in L1d: K=4096 -> 32 KiB, K=2688 -> 21.5 KiB!)
    std::vector<float>  x_sc; // K/64 group scales
};

inline void prepare_veclut_act_range(const float *x, int g_beg, int g_end, VecLutAct &act) noexcept {
    const __m128 vmin = _mm_set1_ps(-63.0f), vmax = _mm_set1_ps(63.0f);
    const __m128i bias64 = _mm_set1_epi8(64);

    for (int g = g_beg; g < g_end; ++g) {
        const float *xg = x + g * 64;
        float max_pair = 0.0f;
        for (int p = 0; p < 32; ++p) {
            const float a = xg[p * 2], b = xg[p * 2 + 1];
            if (std::isfinite(a) && std::isfinite(b)) {
                const float s = std::fabs(a) + std::fabs(b);
                if (std::isfinite(s) && s > max_pair) max_pair = s;
            }
        }
        const float sc = (max_pair > 1e-12f && std::isfinite(max_pair)) ? (max_pair / 63.0f) : 0.0f;
        const float inv = (sc > 1e-12f && std::isfinite(sc)) ? (1.0f / sc) : 0.0f;
        act.x_sc[g] = sc;
        int8_t *lg = act.lut.data() + static_cast<std::size_t>(g) * 512ULL;
        for (int p = 0; p < 32; ++p) {
            const float raw0 = xg[p * 2], raw1 = xg[p * 2 + 1];
            const float x0 = std::isfinite(raw0) ? (raw0 * inv) : 0.0f;
            const float x1 = std::isfinite(raw1) ? (raw1 * inv) : 0.0f;
            const __m128 base = _mm_set_ps(0.0f, x0, 0.0f, -x0);
            const __m128 vx1  = _mm_set1_ps(x1);
            const __m128i r0 = _mm_cvtps_epi32(_mm_max_ps(vmin, _mm_min_ps(vmax, _mm_sub_ps(base, vx1))));
            const __m128i r1 = _mm_cvtps_epi32(_mm_max_ps(vmin, _mm_min_ps(vmax, base)));
            const __m128i r2 = _mm_cvtps_epi32(_mm_max_ps(vmin, _mm_min_ps(vmax, _mm_add_ps(base, vx1))));
            const __m128i p01 = _mm_packs_epi32(r0, r1);
            const __m128i p23 = _mm_packs_epi32(r2, r1);
            // Pre-bias to uint8 [1..127] (+64) so v0 + v1 <= 254 via vpaddb (cuts unpack/vpaddw in half!)
            _mm_storeu_si128(reinterpret_cast<__m128i *>(lg + p * 16), _mm_add_epi8(_mm_packs_epi16(p01, p23), bias64));
        }
    }
}

inline void prepare_veclut_act(const float *x, int K, VecLutAct &act) noexcept {
    const int ng = K / 64;
    act.K = K;
    if (act.lut.size() < static_cast<std::size_t>(ng) * 512ULL) {
        act.lut.resize(static_cast<std::size_t>(ng) * 512ULL);
        act.x_sc.resize(static_cast<std::size_t>(ng));
    }
    prepare_veclut_act_range(x, 0, ng, act);
}

inline void gemv_veclut_q2_1t_tile(
    const uint8_t *idx_tile, const uint16_t *sc_tile, const VecLutAct &act, int ng, float *y32) noexcept {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i zero   = _mm256_setzero_si256();
    const __m256i bias_tot = _mm256_set1_epi16(32 * 64); // 2048

    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

    for (int g = 0; g < ng; ++g) {
        const uint8_t *ig = idx_tile + static_cast<std::size_t>(g) * 512ULL;
        const int8_t  *lg = act.lut.data() + static_cast<std::size_t>(g) * 512ULL;
        if (g + 1 < ng) {
            _mm_prefetch(reinterpret_cast<const char *>(ig + 512), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(ig + 640), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(ig + 768), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char *>(ig + 896), _MM_HINT_T0);
        }
        __m256i sum_lo = zero;
        __m256i sum_hi = zero;

        for (int p = 0; p < 16; ++p) {
            const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(ig + p * 32));
            const __m256i lo_nib = _mm256_and_si256(raw, mask0f);
            const __m256i hi_nib = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f);

            const __m256i lut0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(lg + (p * 2 + 0) * 16)));
            const __m256i lut1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(lg + (p * 2 + 1) * 16)));

            const __m256i v01 = _mm256_add_epi8(_mm256_shuffle_epi8(lut0, lo_nib), _mm256_shuffle_epi8(lut1, hi_nib));

            sum_lo = _mm256_add_epi16(sum_lo, _mm256_unpacklo_epi8(v01, zero));
            sum_hi = _mm256_add_epi16(sum_hi, _mm256_unpackhi_epi8(v01, zero));
        }

        // Subtract 32*64 = 2048 to recover exact signed int16 dot-product per row
        sum_lo = _mm256_sub_epi16(sum_lo, bias_tot);
        sum_hi = _mm256_sub_epi16(sum_hi, bias_tot);

        const __m256 vx = _mm256_set1_ps(act.x_sc[g]);
        const uint16_t *sg = sc_tile + static_cast<std::size_t>(g) * 32ULL;

        // Unpack in-lane order: sum_lo low128 = rows 0..7, sum_hi low128 = rows 8..15,
        //                       sum_lo hi128  = rows 16..23, sum_hi hi128 = rows 24..31
        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_lo)));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_hi)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_lo, 1)));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_hi, 1)));

        const __m256 s0 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(sg + 0))),  vx);
        const __m256 s1 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(sg + 8))),  vx);
        const __m256 s2 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(sg + 16))), vx);
        const __m256 s3 = _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(sg + 24))), vx);

        acc0 = _mm256_fmadd_ps(f0, s0, acc0);
        acc1 = _mm256_fmadd_ps(f1, s1, acc1);
        acc2 = _mm256_fmadd_ps(f2, s2, acc2);
        acc3 = _mm256_fmadd_ps(f3, s3, acc3);
    }

    _mm256_storeu_ps(y32 +  0, acc0);
    _mm256_storeu_ps(y32 +  8, acc1);
    _mm256_storeu_ps(y32 + 16, acc2);
    _mm256_storeu_ps(y32 + 24, acc3);
}

inline void gemv_veclut_q2(const VecLutQ2Mat &W, const VecLutAct &act, float *y, int num_threads = 1) {
    if (W.M <= 0 || W.K <= 0 || (W.M % 32) != 0 || (W.K % 64) != 0) {
        throw std::invalid_argument("gemv_veclut_q2: W.M>0, W.K>0, W.M%32==0 and W.K%64==0 required");
    }
    const int n_tiles = W.M / 32;
    const int ng = W.K / 64;
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && n_tiles >= 2)
    for (int t = 0; t < n_tiles; ++t) {
        gemv_veclut_q2_1t_tile(
            W.idx + static_cast<std::size_t>(t) * ng * 512ULL,
            W.sc  + static_cast<std::size_t>(t) * ng * 32ULL,
            act, ng, y + t * 32);
    }
}

// ============================================================================
// 3. Q8_0 AVX2 GEMV + 1-Bit Sieve for lm_head (131,072 x 2,688)
// ============================================================================
struct ActQ8_0 {
    float d;
    int8_t qs[32];
};

inline void quantize_f32_to_q8_0(const float *x, ActQ8_0 *xq, int K) noexcept {
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float d = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
        xq[b].d = d;
        for (int i = 0; i < 32; ++i) {
            const float scaled = xb[i] * id;
            const int q = std::isfinite(scaled) ? static_cast<int>(std::lround(scaled)) : 0;
            xq[b].qs[i] = static_cast<int8_t>(std::clamp<int>(q, -127, 127));
        }
    }
}

// Signed int8 x int8 dot-product via AVX2 _mm256_maddubs_epi16 with full YMM FMA accumulation
// (single horizontal reduction per row instead of per-block hadd). Clamps -128 -> -127 on both inputs.
inline float vec_dot_q8_0_avx2(const BlockQ8_0 *w, const ActQ8_0 *xq, int K) noexcept {
    const int nb = K / 32;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i min127 = _mm256_set1_epi8(-127);
    __m256 vacc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m256i vw = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w[b].qs)), min127);
        const __m256i vx = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq[b].qs)), min127);
        const __m256i aw = _mm256_sign_epi8(vw, vw);
        const __m256i sx = _mm256_sign_epi8(vx, vw);
        const __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
        const __m256i prod32 = _mm256_madd_epi16(prod16, ones);
        const __m256 vsc = _mm256_set1_ps(f16_to_f32(w[b].d_fp16) * xq[b].d);
        vacc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), vsc, vacc);
    }
    return hsum256_ps(vacc);
}

inline void dequant_row_q8_0(const uint8_t *src, float *dst, int K) noexcept {
    const auto *blks = reinterpret_cast<const BlockQ8_0 *>(src);
    const int nb = K / 32;
    for (int b = 0; b < nb; ++b) {
        const float d = f16_to_f32(blks[b].d_fp16);
        for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * static_cast<float>(blks[b].qs[i]);
    }
}

// Fast 1-Bit Sign-Hash Sieve for lm_head (131,072 x 2,688 Q8_0 -> 44.0 MB 1-bit sign matrix + row norms -> Top-1024 exact Q8_0!)
// Not thread-safe: score_and_argmax() reuses mutable scratch buffers (NemotronRuntime::step_token is serial).
struct LmHead1BitSieve {
    int V = 0, K = 0, words = 0;
    std::vector<uint64_t> bits;  // V * (K/64) uint64s = 131072 * 42 * 8 = 44.04 MB
    std::vector<float>    norms; // L2 norm of each vocab row
    bool ready = false;

    void build_from_q8_0(const uint8_t *w_q8, int vocab, int dim, int num_threads = 4) {
        if (!w_q8 || vocab <= 0 || dim <= 0 || (dim % 64) != 0) {
            throw std::invalid_argument("LmHead1BitSieve::build_from_q8_0 requires vocab > 0, dim > 0, and dim % 64 == 0");
        }
        V = vocab; K = dim; words = K / 64;
        bits.assign(static_cast<std::size_t>(V) * words, 0ULL);
        norms.assign(static_cast<std::size_t>(V), 0.0f);
        const std::size_t rb = static_cast<std::size_t>(K / 32) * sizeof(BlockQ8_0);
        const int nt = std::max(1, num_threads);

        #pragma omp parallel num_threads(nt)
        {
            std::vector<float> row(static_cast<std::size_t>(K));
            #pragma omp for schedule(static)
            for (int v = 0; v < V; ++v) {
                dequant_row_q8_0(w_q8 + static_cast<std::size_t>(v) * rb, row.data(), K);
                double n2 = 0.0;
                uint64_t *dst = bits.data() + static_cast<std::size_t>(v) * words;
                for (int w = 0; w < words; ++w) {
                    uint64_t mask = 0;
                    for (int b = 0; b < 64; ++b) {
                        const float val = row[w * 64 + b];
                        n2 += static_cast<double>(val) * val;
                        if (val >= 0.0f) mask |= (1ULL << b);
                    }
                    dst[w] = mask;
                }
                norms[static_cast<std::size_t>(v)] = static_cast<float>(std::sqrt(n2));
            }
        }
        ready = true;
    }

    // Persistent scratch buffers (0 heap allocations / 0 mmap per token!)
    mutable std::vector<uint64_t> xbits_buf;
    mutable std::vector<std::pair<float, int>> scores_buf;
    mutable std::vector<std::pair<float, int>> merged_buf;
    mutable std::vector<ActQ8_0> xq_buf;
    mutable std::vector<float> cand_l_buf;

    // Screen all V rows via 1-bit XNOR popcount * row_norm + parallel per-thread Top-K -> exact Q8_0 AVX2
    int32_t score_and_argmax(
        const uint8_t *w_q8, const float *x, float *logits_out, int top_k, int num_threads = 4) const {
        if (!ready || V <= 0 || K <= 0 || !w_q8 || !x) {
            throw std::runtime_error("LmHead1BitSieve::score_and_argmax called before build_from_q8_0");
        }
        const int tk = std::clamp(top_k, 1, V);
        const int nt = std::max(1, num_threads);
        if (xbits_buf.size() < static_cast<std::size_t>(words)) xbits_buf.resize(static_cast<std::size_t>(words));
        if (scores_buf.size() < static_cast<std::size_t>(V)) scores_buf.resize(static_cast<std::size_t>(V));
        if (xq_buf.size() < static_cast<std::size_t>(K / 32)) xq_buf.resize(static_cast<std::size_t>(K / 32));
        if (cand_l_buf.size() < static_cast<std::size_t>(tk)) cand_l_buf.resize(static_cast<std::size_t>(tk));

        for (int w = 0; w < words; ++w) {
            uint64_t m = 0;
            for (int b = 0; b < 64; ++b) if (x[w * 64 + b] >= 0.0f) m |= (1ULL << b);
            xbits_buf[static_cast<std::size_t>(w)] = m;
        }
        quantize_f32_to_q8_0(x, xq_buf.data(), K);
        const std::size_t rb = static_cast<std::size_t>(K / 32) * sizeof(BlockQ8_0);
        if (logits_out) std::fill(logits_out, logits_out + V, -1e9f);

        if (merged_buf.size() < static_cast<std::size_t>(nt) * static_cast<std::size_t>(tk)) {
            merged_buf.resize(static_cast<std::size_t>(nt) * static_cast<std::size_t>(tk));
        }
        int merged_n = 0;

        #pragma omp parallel num_threads(nt)
        {
            // Use actual OpenMP team size (handles OMP_THREAD_LIMIT / OMP_DYNAMIC / nested regions safely)
            const int actual_nt = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            const int chunk = (V + actual_nt - 1) / actual_nt;
            const int v0 = tid * chunk;
            const int v1 = std::min(V, v0 + chunk);
            for (int v = v0; v < v1; ++v) {
                const uint64_t *wb = bits.data() + static_cast<std::size_t>(v) * words;
                int agree = 0;
                for (int w = 0; w < words; ++w) {
                    agree += __builtin_popcountll(~(wb[w] ^ xbits_buf[static_cast<std::size_t>(w)]));
                }
                const float cos_est = static_cast<float>(2 * agree - K);
                scores_buf[static_cast<std::size_t>(v)] = {cos_est * norms[static_cast<std::size_t>(v)], v};
            }
            if (v1 > v0) {
                const int loc_k = std::min(tk, v1 - v0);
                auto it0 = scores_buf.begin() + v0;
                std::partial_sort(it0, it0 + loc_k, scores_buf.begin() + v1,
                                  [](const auto &a, const auto &b) { return a.first > b.first; });
            }
            #pragma omp barrier
            #pragma omp single
            {
                merged_n = 0;
                for (int t = 0; t < actual_nt; ++t) {
                    const int s0 = t * chunk;
                    const int s1 = std::min(V, s0 + chunk);
                    if (s1 > s0) {
                        const int lk = std::min(tk, s1 - s0);
                        for (int i = 0; i < lk; ++i) {
                            merged_buf[static_cast<std::size_t>(merged_n++)] = scores_buf[static_cast<std::size_t>(s0 + i)];
                        }
                    }
                }
                if (merged_n > tk) {
                    std::partial_sort(merged_buf.begin(), merged_buf.begin() + tk, merged_buf.begin() + merged_n,
                                      [](const auto &a, const auto &b) { return a.first > b.first; });
                }
            }
            #pragma omp for schedule(static)
            for (int i = 0; i < tk; ++i) {
                const int v = merged_buf[static_cast<std::size_t>(i)].second;
                cand_l_buf[static_cast<std::size_t>(i)] = vec_dot_q8_0_avx2(
                    reinterpret_cast<const BlockQ8_0 *>(w_q8 + static_cast<std::size_t>(v) * rb), xq_buf.data(), K);
            }
        }

        int32_t best_id = merged_buf[0].second;
        float best_val = cand_l_buf[0];
        for (int i = 0; i < tk; ++i) {
            const int v = merged_buf[static_cast<std::size_t>(i)].second;
            if (logits_out) logits_out[v] = cand_l_buf[static_cast<std::size_t>(i)];
            if (cand_l_buf[static_cast<std::size_t>(i)] > best_val) {
                best_val = cand_l_buf[static_cast<std::size_t>(i)];
                best_id = v;
            }
        }
        return best_id;
    }
};

} // namespace nem

// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// AVX2 / F16C kernels for Maple-Preview (TQ2_0 ternary weights + Q4_K lm_head + F16 embeddings):
//   1. Exact FP32 TQ2_0 reference GEMV (GGML type 35, 256-weight blocks)
//   2. 32-Row YMM vpshufb Vec-LUT 2b for TQ2_0 (2.000 bpw per-row scale fast path + per-block fallback)
//   3. Exact AVX2 Q4_K dot product (GGML type 12) + 1-Bit Sign-Hash Sieve for Q4_K lm_head

#include "kernel_veclut_q2.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace nem {

struct __attribute__((packed)) BlockTQ2_0 {
    uint8_t  qs[64];  // 256 ternary weights packed 4 per byte (2 bits each: 0->-1, 1->0, 2->+1)
    uint16_t d_fp16;  // FP16 block scale
};
static_assert(sizeof(BlockTQ2_0) == 66, "BlockTQ2_0 must be 66 bytes (2.0625 bpw)");

struct __attribute__((packed)) BlockQ4_K {
    uint16_t d;          // FP16 super-block scale
    uint16_t dmin;       // FP16 super-block min
    uint8_t  scales[12]; // 8 x 6-bit quantized scales and mins
    uint8_t  qs[128];    // 256 x 4-bit weights
};
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes (4.500 bpw)");

// ============================================================================
// 1. Exact Reference TQ2_0 (GGML TYPE 35, block256) FP32 GEMV
// ============================================================================
inline void dequant_row_tq2_0(const uint8_t *src, float *dst, int K) noexcept {
    const int nb = K / 256;
    const auto *blks = reinterpret_cast<const BlockTQ2_0 *>(src);
    float *y = dst;
    for (int i = 0; i < nb; ++i) {
        const float d = f16_to_f32(blks[i].d_fp16);
        for (int j = 0; j < 64; j += 32) {
            for (int l = 0; l < 4; ++l) {
                for (int m = 0; m < 32; ++m) {
                    const int q = ((blks[i].qs[j + m] >> (2 * l)) & 3) - 1;
                    *y++ = static_cast<float>(q) * d;
                }
            }
        }
    }
}

inline void gemv_tq2_0_f32_exact(
    const uint8_t *w_raw, const float *x, float *y, int M, int K, int num_threads = 1) {
    if (!w_raw || !x || !y || M <= 0 || K <= 0 || (K % 256) != 0) {
        throw std::invalid_argument("gemv_tq2_0_f32_exact: valid pointers, M>0 and K%256==0 required");
    }
    const int nb = K / 256;
    const auto *blks = reinterpret_cast<const BlockTQ2_0 *>(w_raw);
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 32)
    for (int m = 0; m < M; ++m) {
        const BlockTQ2_0 *row = blks + static_cast<std::size_t>(m) * nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const float d = f16_to_f32(row[b].d_fp16);
            const float *xb = x + b * 256;
            float bsum = 0.0f;
            for (int j = 0; j < 64; j += 32) {
                const float *xh = xb + (j / 32) * 128;
                for (int l = 0; l < 4; ++l) {
                    const float *xl = xh + l * 32;
                    for (int i = 0; i < 32; ++i) {
                        const int q = ((row[b].qs[j + i] >> (2 * l)) & 3) - 1;
                        bsum += static_cast<float>(q) * xl[i];
                    }
                }
            }
            acc += d * bsum;
        }
        y[m] = acc;
    }
}

// ============================================================================
// 2. 32-Row YMM vpshufb Vec-LUT 2b for TQ2_0 (2.000 bpw per-row fast path!)
// ============================================================================
struct HugepageArena {
    uint8_t    *base = nullptr;
    std::size_t cap  = 0;
    std::size_t used = 0;

    HugepageArena() = default;
    HugepageArena(const HugepageArena &) = delete;
    HugepageArena &operator=(const HugepageArena &) = delete;
    HugepageArena(HugepageArena &&o) noexcept : base(o.base), cap(o.cap), used(o.used) {
        o.base = nullptr; o.cap = 0; o.used = 0;
    }
    HugepageArena &operator=(HugepageArena &&o) noexcept {
        if (this != &o) {
            free_mem();
            base = o.base; cap = o.cap; used = o.used;
            o.base = nullptr; o.cap = 0; o.used = 0;
        }
        return *this;
    }
    ~HugepageArena() { free_mem(); }
    void free_mem() {
        std::free(base);
        base = nullptr; cap = 0; used = 0;
    }
    void allocate(std::size_t bytes) {
        free_mem();
        if (bytes == 0) return;
        const std::size_t align = (bytes >= (2ULL << 20)) ? (2ULL << 20) : 64ULL;
        const std::size_t alloc_sz = (bytes + align - 1ULL) & ~(align - 1ULL);
        void *p = nullptr;
        if (posix_memalign(&p, align, alloc_sz) != 0 || !p) throw std::bad_alloc();
        base = static_cast<uint8_t *>(p);
        cap  = alloc_sz;
        used = 0;
#ifdef MADV_HUGEPAGE
        if (alloc_sz >= (1ULL << 20)) ::madvise(base, alloc_sz, MADV_HUGEPAGE);
#endif
    }
    uint8_t *bump(std::size_t bytes, std::size_t align = 64ULL) {
        const std::size_t off = (used + align - 1ULL) & ~(align - 1ULL);
        if (off + bytes > cap) throw std::runtime_error("HugepageArena: capacity exceeded");
        used = off + bytes;
        return base + off;
    }
};

struct VecLutTQ2Mat {
    int M = 0;
    int K = 0;
    bool per_row_scale = true;
    bool owns_mem = true;
    // Tile-interleaved layout: (M/32) tiles x (K/64) groups x 512 B = exact 2.000 bpw
    uint8_t  *idx    = nullptr;
    float    *sc_row = nullptr; // M floats (when per_row_scale == true)
    uint16_t *sc_blk = nullptr; // (M/32) * (K/256) * 32 FP16s (fallback when per_row_scale == false)

    VecLutTQ2Mat() = default;
    VecLutTQ2Mat(const VecLutTQ2Mat &) = delete;
    VecLutTQ2Mat &operator=(const VecLutTQ2Mat &) = delete;
    VecLutTQ2Mat(VecLutTQ2Mat &&o) noexcept
        : M(o.M), K(o.K), per_row_scale(o.per_row_scale), owns_mem(o.owns_mem),
          idx(o.idx), sc_row(o.sc_row), sc_blk(o.sc_blk) {
        o.M = 0; o.K = 0; o.per_row_scale = true; o.owns_mem = false;
        o.idx = nullptr; o.sc_row = nullptr; o.sc_blk = nullptr;
    }
    VecLutTQ2Mat &operator=(VecLutTQ2Mat &&o) noexcept {
        if (this != &o) {
            free_mem();
            M = o.M; K = o.K; per_row_scale = o.per_row_scale; owns_mem = o.owns_mem;
            idx = o.idx; sc_row = o.sc_row; sc_blk = o.sc_blk;
            o.M = 0; o.K = 0; o.per_row_scale = true; o.owns_mem = false;
            o.idx = nullptr; o.sc_row = nullptr; o.sc_blk = nullptr;
        }
        return *this;
    }
    ~VecLutTQ2Mat() { free_mem(); }
    void free_mem() {
        if (owns_mem) {
            std::free(idx); std::free(sc_row); std::free(sc_blk);
        }
        idx = nullptr; sc_row = nullptr; sc_blk = nullptr; owns_mem = false;
    }
    std::size_t bytes() const noexcept {
        const std::size_t nt = static_cast<std::size_t>(M / 32);
        const std::size_t ng = static_cast<std::size_t>(K / 64);
        const std::size_t nb = static_cast<std::size_t>(K / 256);
        const std::size_t sc_b = per_row_scale ? (static_cast<std::size_t>(M) * sizeof(float))
                                               : (nt * nb * 64ULL);
        return nt * ng * 512ULL + sc_b;
    }
};

inline bool is_per_row_tq2_0(const uint8_t *w_raw, int M, int K) noexcept {
    if (!w_raw || M <= 0 || K <= 256 || (K % 256) != 0) return false;
    const int nb = K / 256;
    const auto *blks = reinterpret_cast<const BlockTQ2_0 *>(w_raw);
    for (int r = 0; r < M; ++r) {
        const BlockTQ2_0 *row = blks + static_cast<std::size_t>(r) * nb;
        const uint16_t d0 = row[0].d_fp16;
        for (int b = 1; b < nb; ++b) {
            if (row[b].d_fp16 != d0) return false;
        }
    }
    return true;
}

inline std::size_t veclut_tq2_idx_bytes_aligned(int M, int K) noexcept {
    const std::size_t raw = static_cast<std::size_t>(M / 32) * static_cast<std::size_t>(K / 64) * 512ULL;
    return (raw + 63ULL) & ~63ULL;
}

inline std::size_t veclut_tq2_sc_bytes_aligned(int M, int K, bool per_row) noexcept {
    const std::size_t raw = per_row
        ? (static_cast<std::size_t>(M) * sizeof(float))
        : (static_cast<std::size_t>(M / 32) * static_cast<std::size_t>(K / 256) * 64ULL);
    return (raw + 63ULL) & ~63ULL;
}

inline void pack_tq2_0_to_veclut_into(
    const uint8_t *w_raw, int M, int K, bool per_row,
    uint8_t *idx_dst, float *sc_row_dst, uint16_t *sc_blk_dst, int num_threads = 1) {
    if (!w_raw || !idx_dst || (per_row ? !sc_row_dst : !sc_blk_dst) ||
        M <= 0 || K <= 0 || (M % 32) != 0 || (K % 256) != 0) {
        throw std::invalid_argument("pack_tq2_0_to_veclut_into: invalid arguments");
    }
    const int n_tiles = M / 32;
    const int ng = K / 64;
    const int nb = K / 256;
    const auto *blks = reinterpret_cast<const BlockTQ2_0 *>(w_raw);

    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && n_tiles >= 4)
    for (int t = 0; t < n_tiles; ++t) {
        if (per_row) {
            for (int r = 0; r < 32; ++r) {
                const int row_i = t * 32 + r;
                sc_row_dst[row_i] = f16_to_f32(blks[static_cast<std::size_t>(row_i) * nb].d_fp16);
            }
        } else {
            for (int b = 0; b < nb; ++b) {
                uint16_t *dst_sc = sc_blk_dst + (static_cast<std::size_t>(t) * nb + b) * 32ULL;
                for (int r = 0; r < 32; ++r) {
                    dst_sc[r] = blks[static_cast<std::size_t>(t * 32 + r) * nb + b].d_fp16;
                }
            }
        }
        for (int g = 0; g < ng; ++g) {
            const int b = g / 4;
            const int sub = g % 4;           // 0..3 -> 64 weights inside 256-weight block
            const int j = (sub >= 2) ? 32 : 0;
            const int l_base = (sub & 1) * 2; // sub 0,2 -> l=0,1; sub 1,3 -> l=2,3
            uint8_t *dst_idx = idx_dst + (static_cast<std::size_t>(t) * ng + g) * 512ULL;
            for (int r = 0; r < 32; ++r) {
                const BlockTQ2_0 &blk = blks[static_cast<std::size_t>(t * 32 + r) * nb + b];
                // First 32 weights (p=0..7) come from l = l_base, m = 0..31
                // Next  32 weights (p=8..15) come from l = l_base + 1, m = 0..31
                for (int half = 0; half < 2; ++half) {
                    const int sh = 2 * (l_base + half);
                    for (int q = 0; q < 8; ++q) {
                        const int p = half * 8 + q;
                        const int m0 = q * 4;
                        const uint8_t c0 = (blk.qs[j + m0 + 0] >> sh) & 3U;
                        const uint8_t c1 = (blk.qs[j + m0 + 1] >> sh) & 3U;
                        const uint8_t c2 = (blk.qs[j + m0 + 2] >> sh) & 3U;
                        const uint8_t c3 = (blk.qs[j + m0 + 3] >> sh) & 3U;
                        dst_idx[p * 32 + r] = static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
                    }
                }
            }
        }
    }
}

inline VecLutTQ2Mat pack_tq2_0_to_veclut(const uint8_t *w_raw, int M, int K, int num_threads = 4) {
    if (!w_raw || M <= 0 || K <= 0 || (M % 32) != 0 || (K % 256) != 0) {
        throw std::invalid_argument("pack_tq2_0_to_veclut: require valid ptr, M%32==0, K%256==0");
    }
    VecLutTQ2Mat out;
    out.M = M;
    out.K = K;
    out.owns_mem = true;
    const bool all_per_row = is_per_row_tq2_0(w_raw, M, K);
    out.per_row_scale = all_per_row;

    const std::size_t idx_alloc = veclut_tq2_idx_bytes_aligned(M, K);
    const std::size_t sc_alloc  = veclut_tq2_sc_bytes_aligned(M, K, all_per_row);
    if (posix_memalign(reinterpret_cast<void **>(&out.idx), 64, idx_alloc) != 0) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
    if (idx_alloc >= (1ULL << 20)) ::madvise(out.idx, idx_alloc, MADV_HUGEPAGE);
#endif
    if (all_per_row) {
        if (posix_memalign(reinterpret_cast<void **>(&out.sc_row), 64, sc_alloc) != 0) {
            out.free_mem(); throw std::bad_alloc();
        }
    } else {
        if (posix_memalign(reinterpret_cast<void **>(&out.sc_blk), 64, sc_alloc) != 0) {
            out.free_mem(); throw std::bad_alloc();
        }
    }

    pack_tq2_0_to_veclut_into(w_raw, M, K, all_per_row, out.idx, out.sc_row, out.sc_blk, num_threads);
    return out;
}

// Build 16-entry pre-biased [1..127] LUT (quantized to [-63, +63] + 64 bias) so pairs
// v0 + v1 <= 254 accumulate in uint8 via vpaddb without overflow -> cuts unpack/vpaddw in half!
inline void prepare_veclut_act_range_6b(const float *x, int g_beg, int g_end, VecLutAct &act) noexcept {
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
            _mm_storeu_si128(reinterpret_cast<__m128i *>(lg + p * 16), _mm_add_epi8(_mm_packs_epi16(p01, p23), bias64));
        }
    }
}

inline void prepare_veclut_act_6b(const float *x, int K, VecLutAct &act) noexcept {
    const int ng = K / 64;
    act.K = K;
    if (act.lut.size() < static_cast<std::size_t>(ng) * 512ULL) {
        act.lut.resize(static_cast<std::size_t>(ng) * 512ULL);
        act.x_sc.resize(static_cast<std::size_t>(ng));
    }
    prepare_veclut_act_range_6b(x, 0, ng, act);
}

inline void gemv_veclut_tq2_1t_tile(
    const VecLutTQ2Mat &W, int t, const VecLutAct &act, float *y32, bool accumulate = false, float extra_scale = 1.0f) noexcept {
    const int ng = W.K / 64;
    const uint8_t *idx_tile = W.idx + static_cast<std::size_t>(t) * ng * 512ULL;

    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i zero   = _mm256_setzero_si256();
    const __m256i bias_tot = _mm256_set1_epi16(32 * 64);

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

        sum_lo = _mm256_sub_epi16(sum_lo, bias_tot);
        sum_hi = _mm256_sub_epi16(sum_hi, bias_tot);

        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_lo)));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sum_hi)));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_lo, 1)));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sum_hi, 1)));

        const __m256 vx = _mm256_set1_ps(act.x_sc[g]);
        if (W.per_row_scale) {
            acc0 = _mm256_fmadd_ps(f0, vx, acc0);
            acc1 = _mm256_fmadd_ps(f1, vx, acc1);
            acc2 = _mm256_fmadd_ps(f2, vx, acc2);
            acc3 = _mm256_fmadd_ps(f3, vx, acc3);
        } else {
            const int nb = W.K / 256;
            const uint16_t *sb = W.sc_blk + (static_cast<std::size_t>(t) * nb + (g / 4)) * 32ULL;
            acc0 = _mm256_fmadd_ps(f0, _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(sb + 0))),  vx), acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(sb + 8))),  vx), acc1);
            acc2 = _mm256_fmadd_ps(f2, _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(sb + 16))), vx), acc2);
            acc3 = _mm256_fmadd_ps(f3, _mm256_mul_ps(_mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(sb + 24))), vx), acc3);
        }
    }

    if (W.per_row_scale) {
        const float *sr = W.sc_row + t * 32;
        const __m256 ve = _mm256_set1_ps(extra_scale);
        acc0 = _mm256_mul_ps(acc0, _mm256_mul_ps(_mm256_load_ps(sr +  0), ve));
        acc1 = _mm256_mul_ps(acc1, _mm256_mul_ps(_mm256_load_ps(sr +  8), ve));
        acc2 = _mm256_mul_ps(acc2, _mm256_mul_ps(_mm256_load_ps(sr + 16), ve));
        acc3 = _mm256_mul_ps(acc3, _mm256_mul_ps(_mm256_load_ps(sr + 24), ve));
    } else if (extra_scale != 1.0f) {
        const __m256 ve = _mm256_set1_ps(extra_scale);
        acc0 = _mm256_mul_ps(acc0, ve);
        acc1 = _mm256_mul_ps(acc1, ve);
        acc2 = _mm256_mul_ps(acc2, ve);
        acc3 = _mm256_mul_ps(acc3, ve);
    }

    if (accumulate) {
        _mm256_storeu_ps(y32 +  0, _mm256_add_ps(_mm256_loadu_ps(y32 +  0), acc0));
        _mm256_storeu_ps(y32 +  8, _mm256_add_ps(_mm256_loadu_ps(y32 +  8), acc1));
        _mm256_storeu_ps(y32 + 16, _mm256_add_ps(_mm256_loadu_ps(y32 + 16), acc2));
        _mm256_storeu_ps(y32 + 24, _mm256_add_ps(_mm256_loadu_ps(y32 + 24), acc3));
    } else {
        _mm256_storeu_ps(y32 +  0, acc0);
        _mm256_storeu_ps(y32 +  8, acc1);
        _mm256_storeu_ps(y32 + 16, acc2);
        _mm256_storeu_ps(y32 + 24, acc3);
    }
}

inline void gemv_veclut_tq2(const VecLutTQ2Mat &W, const VecLutAct &act, float *y, int num_threads = 1) {
    if (W.M <= 0 || W.K <= 0 || (W.M % 32) != 0 || (W.K % 256) != 0) {
        throw std::invalid_argument("gemv_veclut_tq2: W.M%32==0 and W.K%256==0 required");
    }
    const int n_tiles = W.M / 32;
    #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && n_tiles >= 2)
    for (int t = 0; t < n_tiles; ++t) {
        gemv_veclut_tq2_1t_tile(W, t, act, y + t * 32, false, 1.0f);
    }
}

// ============================================================================
// 3. Q4_K (GGML TYPE 12) Dequant + AVX2 FMA Dot Product + 1-Bit Sieve
// ============================================================================
static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t &d, uint8_t &m) noexcept {
    if (j < 4) {
        d = q[j] & 63U;
        m = q[j + 4] & 63U;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

inline void dequant_row_q4_k(const uint8_t *src, float *dst, int K) noexcept {
    const int nb = K / 256;
    const auto *blks = reinterpret_cast<const BlockQ4_K *>(src);
    float *y = dst;
    for (int i = 0; i < nb; ++i) {
        const float d    = f16_to_f32(blks[i].d);
        const float dmin = f16_to_f32(blks[i].dmin);
        const uint8_t *q = blks[i].qs;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, blks[i].scales, sc, m);
            const float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, blks[i].scales, sc, m);
            const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0FU) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4)    - m2;
            q += 32;
            is += 2;
        }
    }
}

inline float vec_dot_q4_k_f32_avx2(const BlockQ4_K *w, const float *x, int K) noexcept {
    const int nb = K / 256;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 total = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d    = f16_to_f32(w[i].d);
        const float dmin = f16_to_f32(w[i].dmin);
        const uint8_t *q = w[i].qs;
        const float *xb = x + i * 256;
        int is = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, w[i].scales, sc0, m0);
            get_scale_min_k4(is + 1, w[i].scales, sc1, m1);
            const __m256 vd0 = _mm256_set1_ps(d * sc0), vm0 = _mm256_set1_ps(dmin * m0);
            const __m256 vd1 = _mm256_set1_ps(d * sc1), vm1 = _mm256_set1_ps(dmin * m1);

            const float *x0 = xb + j * 64;
            const float *x1 = x0 + 32;
            __m256 s0 = _mm256_setzero_ps(), sx0 = _mm256_setzero_ps();
            __m256 s1 = _mm256_setzero_ps(), sx1 = _mm256_setzero_ps();
            for (int l = 0; l < 32; l += 8) {
                const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + l));
                const __m256 qlo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(q8, mask0f)));
                const __m256 qhi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q8, 4), mask0f)));
                const __m256 vx0 = _mm256_loadu_ps(x0 + l);
                const __m256 vx1 = _mm256_loadu_ps(x1 + l);
                s0  = _mm256_fmadd_ps(qlo, vx0, s0);
                sx0 = _mm256_add_ps(sx0, vx0);
                s1  = _mm256_fmadd_ps(qhi, vx1, s1);
                sx1 = _mm256_add_ps(sx1, vx1);
            }
            total = _mm256_fmadd_ps(vd0, s0, total);
            total = _mm256_fnmadd_ps(vm0, sx0, total);
            total = _mm256_fmadd_ps(vd1, s1, total);
            total = _mm256_fnmadd_ps(vm1, sx1, total);
            q += 32;
            is += 2;
        }
    }
    return hsum256_ps(total);
}

// 1-Bit Sign-Hash Sieve for Q4_K lm_head (151,936 x 2,048 -> 38.9 MB 1-bit sign matrix -> Top-K exact Q4_K!)
struct LmHead1BitSieveQ4K {
    int V = 0, K = 0, words = 0;
    std::vector<uint64_t> bits;
    std::vector<float>    norms;
    bool ready = false;

    mutable std::vector<uint64_t> xbits_buf;
    mutable std::vector<std::pair<float, int>> merged_buf;
    mutable std::vector<int> merged_counts_buf;
    mutable std::vector<float> cand_l_buf;

    void build_from_q4_k(const uint8_t *w_q4k, int vocab, int dim, int num_threads = 4) {
        if (!w_q4k || vocab <= 0 || dim <= 0 || (dim % 256) != 0) {
            throw std::invalid_argument("LmHead1BitSieveQ4K::build_from_q4_k requires vocab > 0 and dim % 256 == 0");
        }
        V = vocab; K = dim; words = K / 64;
        bits.assign(static_cast<std::size_t>(V) * words, 0ULL);
#ifdef MADV_HUGEPAGE
        if (bits.size() * sizeof(uint64_t) >= (1ULL << 20)) {
            ::madvise(bits.data(), bits.size() * sizeof(uint64_t), MADV_HUGEPAGE);
        }
#endif
        norms.assign(static_cast<std::size_t>(V), 0.0f);
        const std::size_t rb = static_cast<std::size_t>(K / 256) * sizeof(BlockQ4_K);
        const int nt = std::max(1, num_threads);

        #pragma omp parallel num_threads(nt)
        {
            std::vector<float> row(static_cast<std::size_t>(K));
            #pragma omp for schedule(static)
            for (int v = 0; v < V; ++v) {
                dequant_row_q4_k(w_q4k + static_cast<std::size_t>(v) * rb, row.data(), K);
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

    int32_t score_and_argmax(
        const uint8_t *w_q4k, const float *x, float *logits_out, int top_k, int num_threads = 4) const {
        if (!ready || V <= 0 || K <= 0 || !w_q4k || !x) {
            throw std::runtime_error("LmHead1BitSieveQ4K::score_and_argmax called before build_from_q4_k");
        }
        const int tk = std::clamp(top_k, 1, V);
        const int nt = std::max(1, num_threads);
        if (xbits_buf.size() < static_cast<std::size_t>(words)) xbits_buf.resize(static_cast<std::size_t>(words));
        if (cand_l_buf.size() < static_cast<std::size_t>(tk)) cand_l_buf.resize(static_cast<std::size_t>(tk));
        if (merged_buf.size() < static_cast<std::size_t>(nt) * static_cast<std::size_t>(tk)) {
            merged_buf.resize(static_cast<std::size_t>(nt) * static_cast<std::size_t>(tk));
        }
        merged_counts_buf.assign(static_cast<std::size_t>(nt), 0);

        for (int w = 0; w < words; ++w) {
            uint64_t m = 0;
            for (int b = 0; b < 64; ++b) if (x[w * 64 + b] >= 0.0f) m |= (1ULL << b);
            xbits_buf[static_cast<std::size_t>(w)] = m;
        }
        const std::size_t rb = static_cast<std::size_t>(K / 256) * sizeof(BlockQ4_K);
        if (logits_out) std::fill(logits_out, logits_out + V, -1e9f);

        int merged_n = 0;
        int n_eval = 0;
        const uint64_t *xb = xbits_buf.data();
        const float *nrm = norms.data();

        #pragma omp parallel num_threads(nt)
        {
            const int actual_nt = omp_get_num_threads();
            const int tid = omp_get_thread_num();
            const int chunk = (V + actual_nt - 1) / actual_nt;
            const int v0 = tid * chunk;
            const int v1 = std::min(V, v0 + chunk);

            // Per-thread min-heap (8 KiB for tk=1024 -> stays 100% in L1d, 0 DRAM writes for rejected rows!)
            std::pair<float, int> *heap = merged_buf.data() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(tk);
            int hsz = 0;
            auto sift_down = [&](int idx) {
                while (true) {
                    const int l = 2 * idx + 1;
                    if (l >= hsz) break;
                    int sm = l;
                    const int r = l + 1;
                    if (r < hsz && heap[r].first < heap[l].first) sm = r;
                    if (heap[idx].first <= heap[sm].first) break;
                    std::swap(heap[idx], heap[sm]);
                    idx = sm;
                }
            };

            for (int v = v0; v < v1; ++v) {
                const uint64_t *wb = bits.data() + static_cast<std::size_t>(v) * words;
                int agree = 0;
                int w = 0;
                for (; w + 3 < words; w += 4) {
                    agree += __builtin_popcountll(~(wb[w + 0] ^ xb[w + 0]))
                           + __builtin_popcountll(~(wb[w + 1] ^ xb[w + 1]))
                           + __builtin_popcountll(~(wb[w + 2] ^ xb[w + 2]))
                           + __builtin_popcountll(~(wb[w + 3] ^ xb[w + 3]));
                }
                for (; w < words; ++w) {
                    agree += __builtin_popcountll(~(wb[w] ^ xb[w]));
                }
                const float sc = static_cast<float>(2 * agree - K) * nrm[v];
                if (hsz < tk) {
                    heap[hsz] = {sc, v};
                    int i = hsz++;
                    while (i > 0) {
                        const int p = (i - 1) >> 1;
                        if (heap[p].first <= heap[i].first) break;
                        std::swap(heap[p], heap[i]);
                        i = p;
                    }
                } else if (sc > heap[0].first) {
                    heap[0] = {sc, v};
                    sift_down(0);
                }
            }
            merged_counts_buf[static_cast<std::size_t>(tid)] = hsz;

            #pragma omp barrier
            #pragma omp single
            {
                merged_n = 0;
                for (int t = 0; t < actual_nt; ++t) {
                    const int c = merged_counts_buf[static_cast<std::size_t>(t)];
                    const std::size_t src_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(tk);
                    if (merged_n != static_cast<int>(src_off)) {
                        for (int i = 0; i < c; ++i) {
                            merged_buf[static_cast<std::size_t>(merged_n + i)] = merged_buf[src_off + static_cast<std::size_t>(i)];
                        }
                    }
                    merged_n += c;
                }
                n_eval = std::min(tk, merged_n);
                if (merged_n > n_eval) {
                    std::partial_sort(merged_buf.begin(), merged_buf.begin() + n_eval, merged_buf.begin() + merged_n,
                                      [](const auto &a, const auto &b) { return a.first > b.first; });
                }
            }
            #pragma omp for schedule(static)
            for (int i = 0; i < n_eval; ++i) {
                const int v = merged_buf[static_cast<std::size_t>(i)].second;
                cand_l_buf[static_cast<std::size_t>(i)] = vec_dot_q4_k_f32_avx2(
                    reinterpret_cast<const BlockQ4_K *>(w_q4k + static_cast<std::size_t>(v) * rb), x, K);
            }
        }

        int32_t best_id = merged_buf[0].second;
        float best_val = cand_l_buf[0];
        for (int i = 0; i < n_eval; ++i) {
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

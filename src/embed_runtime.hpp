// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// Native Qwen3-0.6B embedding runtime for lutcore (C++20 + AVX2/F16C, zero external deps).
// Supports both:
//   1. 1.58-bit W1.58A8 track: microsoft/bitnet-embedding-0.6b (I2_S type 36 + optional SubLN *_norm_in)
//   2. Standard quant track:   microsoft/harrier-oss-v1-0.6b, Qwen3-Embedding-0.6B (Q4_K / Q8_0 / Q6_K / F16 / BF16 / F32)
// Uses 4-token batched prefill GEMM to maximize DDR4 bandwidth reuse on Intel N100.

#include "gguf_nemotron.hpp"
#include "kernel_tq2_q4k.hpp"
#include "kernel_veclut_q2.hpp"
#include "nemotron_runtime.hpp"

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace nem {

namespace embed_detail {

constexpr uint32_t GGML_TYPE_F32  = 0;
constexpr uint32_t GGML_TYPE_F16  = 1;
constexpr uint32_t GGML_TYPE_Q8_0 = 8;
constexpr uint32_t GGML_TYPE_Q4_K = 12;
constexpr uint32_t GGML_TYPE_Q6_K = 14;
constexpr uint32_t GGML_TYPE_BF16 = 30;
constexpr uint32_t GGML_TYPE_I2_S = 36;

struct __attribute__((packed)) BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K must be 210 bytes");

static inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline std::size_t row_bytes_for_type(uint32_t type, int K) {
    switch (type) {
        case GGML_TYPE_F32:  return static_cast<std::size_t>(K) * 4ULL;
        case GGML_TYPE_F16:  return static_cast<std::size_t>(K) * 2ULL;
        case GGML_TYPE_BF16: return static_cast<std::size_t>(K) * 2ULL;
        case GGML_TYPE_Q8_0:
            if (K % 32 != 0) throw std::runtime_error("Q8_0 requires K % 32 == 0");
            return static_cast<std::size_t>(K / 32) * sizeof(BlockQ8_0);
        case GGML_TYPE_Q4_K:
            if (K % 256 != 0) throw std::runtime_error("Q4_K requires K % 256 == 0");
            return static_cast<std::size_t>(K / 256) * sizeof(BlockQ4_K);
        case GGML_TYPE_Q6_K:
            if (K % 256 != 0) throw std::runtime_error("Q6_K requires K % 256 == 0");
            return static_cast<std::size_t>(K / 256) * sizeof(BlockQ6_K);
        case GGML_TYPE_I2_S:
            if (K % 128 != 0) throw std::runtime_error("I2_S requires K % 128 == 0");
            return static_cast<std::size_t>(K / 4);
        default:
            throw std::runtime_error("Unsupported GGML tensor type in Qwen3EmbedRuntime: " + std::to_string(type));
    }
}

static inline const char *ggml_type_name(uint32_t type) noexcept {
    switch (type) {
        case GGML_TYPE_F32:  return "F32";
        case GGML_TYPE_F16:  return "F16";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_BF16: return "BF16";
        case GGML_TYPE_I2_S: return "I2_S";
        default:             return "UNKNOWN";
    }
}

static inline void dequant_row_q6_k(const uint8_t *src, float *dst, int K) noexcept {
    const int nb = K / 256;
    const auto *blks = reinterpret_cast<const BlockQ6_K *>(src);
    for (int i = 0; i < nb; ++i) {
        const float d = f16_to_f32(blks[i].d);
        const uint8_t *ql = blks[i].ql;
        const uint8_t *qh = blks[i].qh;
        const int8_t  *sc = blks[i].scales;
        float *y = dst + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0x0FU) | (((qh[l] >> 0) & 3U) << 4)) - 32);
                const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0x0FU) | (((qh[l] >> 2) & 3U) << 4)) - 32);
                const int8_t q3 = static_cast<int8_t>(((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3U) << 4)) - 32);
                const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3U) << 4)) - 32);
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static inline void dequant_row_generic(const uint8_t *src, uint32_t type, float *dst, int K) noexcept {
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(dst, src, static_cast<std::size_t>(K) * sizeof(float));
            break;
        case GGML_TYPE_F16: {
            const auto *h = reinterpret_cast<const uint16_t *>(src);
            int i = 0;
            for (; i + 7 < K; i += 8) {
                _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h + i))));
            }
            for (; i < K; ++i) dst[i] = f16_to_f32(h[i]);
            break;
        }
        case GGML_TYPE_BF16: {
            const auto *b = reinterpret_cast<const uint16_t *>(src);
            int i = 0;
            for (; i + 7 < K; i += 8) {
                const __m256i v16 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + i)));
                _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(v16, 16)));
            }
            for (; i < K; ++i) dst[i] = bf16_to_f32(b[i]);
            break;
        }
        case GGML_TYPE_Q8_0:
            dequant_row_q8_0(src, dst, K);
            break;
        case GGML_TYPE_Q4_K:
            dequant_row_q4_k(src, dst, K);
            break;
        case GGML_TYPE_Q6_K:
            dequant_row_q6_k(src, dst, K);
            break;
        default:
            std::memset(dst, 0, static_cast<std::size_t>(K) * sizeof(float));
            break;
    }
}

static inline std::vector<float> load_norm_optional(const GgufFile &gguf, const std::string &name, int n) {
    auto it = gguf.tensors.find(name);
    if (it == gguf.tensors.end()) return {};
    const uint32_t tp = it->second.type;
    if (tp != GGML_TYPE_F32 && tp != GGML_TYPE_F16 && tp != GGML_TYPE_BF16) {
        throw std::runtime_error("Unsupported norm tensor type for " + name + ": " + std::to_string(tp));
    }
    const std::size_t bytes = row_bytes_for_type(tp, n);
    const uint8_t *raw = gguf.ptr(name, bytes, static_cast<int32_t>(tp), 0, {static_cast<uint64_t>(n)});
    std::vector<float> out(static_cast<std::size_t>(n));
    dequant_row_generic(raw, tp, out.data(), n);
    return out;
}

static inline std::vector<float> load_norm_required(const GgufFile &gguf, const std::string &name, int n) {
    auto v = load_norm_optional(gguf, name, n);
    if (v.empty()) throw std::runtime_error("Missing required norm tensor: " + name);
    return v;
}

static inline void rms_norm_rows(const float *x, const float *w, float *out, int T, int D, float eps) noexcept {
    for (int t = 0; t < T; ++t) {
        rms_norm_avx2(x + static_cast<std::size_t>(t) * D, w, out + static_cast<std::size_t>(t) * D, D, eps);
    }
}

static inline void quantize_token_i8_absmax(const float *x, int K, int8_t *q_out, float &gamma_out, int32_t &sum_q_out) noexcept {
    __m256 vmax = _mm256_setzero_ps();
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    int i = 0;
    for (; i + 7 < K; i += 8) {
        const __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + i));
        vmax = _mm256_max_ps(vmax, v);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    float gamma = 0.0f;
    for (int j = 0; j < 8; ++j) if (std::isfinite(tmp[j]) && tmp[j] > gamma) gamma = tmp[j];
    for (; i < K; ++i) {
        const float a = std::fabs(x[i]);
        if (std::isfinite(a) && a > gamma) gamma = a;
    }
    gamma_out = gamma;
    if (gamma < 1e-12f) {
        std::memset(q_out, 0, static_cast<std::size_t>(K));
        sum_q_out = 0;
        return;
    }
    const float inv = 127.0f / gamma;
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256 vmin = _mm256_set1_ps(-128.0f);
    const __m256 vmax_c = _mm256_set1_ps(127.0f);
    int32_t sum_q = 0;
    i = 0;
    for (; i + 7 < K; i += 8) {
        const __m256 s = _mm256_max_ps(vmin, _mm256_min_ps(vmax_c, _mm256_mul_ps(_mm256_loadu_ps(x + i), vinv)));
        const __m256i qi = _mm256_cvtps_epi32(s); // round-to-nearest-even
        alignas(32) int32_t lane[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lane), qi);
        for (int j = 0; j < 8; ++j) {
            const int32_t qv = std::clamp<int32_t>(lane[j], -128, 127);
            q_out[i + j] = static_cast<int8_t>(qv);
            sum_q += qv;
        }
    }
    for (; i < K; ++i) {
        const float sc = x[i] * inv;
        const int32_t qv = std::isfinite(sc) ? std::clamp<int32_t>(static_cast<int32_t>(std::lround(sc)), -128, 127) : 0;
        q_out[i] = static_cast<int8_t>(qv);
        sum_q += qv;
    }
    sum_q_out = sum_q;
}

// Unified linear projection supporting both 1.58-bit I2_S (W1.58A8) and standard GGUF quants (mmap).
struct EmbedLinear {
    int M = 0;
    int K = 0;
    uint32_t type = 0;
    const uint8_t *w_data = nullptr; // HugepageArena ptr for I2_S, or direct GGUF mmap ptr for Q4_K/Q8_0/Q6_K/F16/BF16/F32
    float i2s_scale = 1.0f;          // per-tensor scale read at offset numel/4 for GGML_TYPE_I2_S
    std::vector<float> norm_in;      // optional SubLN RMSNorm applied before projection

    void bind_i2s(const uint8_t *packed_arena_ptr, float scale, int out_M, int in_K, std::vector<float> sub_norm) {
        M = out_M; K = in_K; type = GGML_TYPE_I2_S;
        w_data = packed_arena_ptr;
        i2s_scale = scale;
        norm_in = std::move(sub_norm);
    }

    void bind_mmap(const uint8_t *mmap_ptr, uint32_t ggml_type, int out_M, int in_K, std::vector<float> sub_norm) {
        M = out_M; K = in_K; type = ggml_type;
        w_data = mmap_ptr;
        i2s_scale = 1.0f;
        norm_in = std::move(sub_norm);
    }

    // Batched GEMM: X [T, K] -> Y [T, M], processing 4 tokens per weight pass.
    // scratch_norm must hold at least T * K floats if norm_in is non-empty.
    void forward(const float *X, float *Y, int T, float rms_eps, int num_threads,
                 std::vector<float> &scratch_norm,
                 std::vector<int8_t> &scratch_q8,
                 std::vector<ActQ8_0> &scratch_act_q8) const {
        const float *Xin = X;
        if (!norm_in.empty()) {
            const std::size_t need = static_cast<std::size_t>(T) * static_cast<std::size_t>(K);
            if (scratch_norm.size() < need) scratch_norm.resize(need);
            rms_norm_rows(X, norm_in.data(), scratch_norm.data(), T, K, rms_eps);
            Xin = scratch_norm.data();
        }
        if (type == GGML_TYPE_I2_S) {
            forward_i2s(Xin, Y, T, num_threads, scratch_q8);
        } else if (type == GGML_TYPE_Q4_K) {
            forward_q4_k(Xin, Y, T, num_threads);
        } else if (type == GGML_TYPE_Q8_0) {
            forward_q8_0(Xin, Y, T, num_threads, scratch_act_q8);
        } else {
            forward_generic_4t(Xin, Y, T, num_threads);
        }
    }

private:
    // W1.58A8 batched 4-token AVX2 kernel (fits in 16 YMM registers with zero stack spills):
    // I2_S layout: 32 bytes = 128 weights in 4 groups of 32:
    //   g0 = (raw >> 6) & 3 (elems 0..31), g1 = (raw >> 4) & 3 (32..63),
    //   g2 = (raw >> 2) & 3 (64..95),      g3 = (raw >> 0) & 3 (96..127).
    // With u = w + 1 in {0, 1, 2}, dot(w, q) = dot(u, q) - sum(q), computed directly via _mm256_maddubs_epi16(u, q).
    void forward_i2s(const float *X, float *Y, int T, int num_threads, std::vector<int8_t> &q_buf) const noexcept {
        const int nb = K / 128;
        const std::size_t row_b = static_cast<std::size_t>(nb) * 32ULL;
        const std::size_t need_q = static_cast<std::size_t>(T) * static_cast<std::size_t>(K);
        if (q_buf.size() < need_q) q_buf.resize(need_q);

        std::vector<float> comb_sc(static_cast<std::size_t>(T));
        std::vector<int32_t> sum_q(static_cast<std::size_t>(T));
        #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && T >= 8)
        for (int t = 0; t < T; ++t) {
            float gamma = 0.0f;
            int32_t sq = 0;
            quantize_token_i8_absmax(X + static_cast<std::size_t>(t) * K, K,
                                     q_buf.data() + static_cast<std::size_t>(t) * K, gamma, sq);
            comb_sc[static_cast<std::size_t>(t)] = (i2s_scale * gamma) / 127.0f;
            sum_q[static_cast<std::size_t>(t)] = sq;
        }

        const __m256i m3 = _mm256_set1_epi8(0x03);
        const __m256i ones = _mm256_set1_epi16(1);

        for (int t0 = 0; t0 < T; t0 += 4) {
            const int B = std::min(4, T - t0);
            const int8_t *q0 = q_buf.data() + static_cast<std::size_t>(t0 + 0) * K;
            const int8_t *q1 = (B > 1) ? (q_buf.data() + static_cast<std::size_t>(t0 + 1) * K) : q0;
            const int8_t *q2 = (B > 2) ? (q_buf.data() + static_cast<std::size_t>(t0 + 2) * K) : q0;
            const int8_t *q3 = (B > 3) ? (q_buf.data() + static_cast<std::size_t>(t0 + 3) * K) : q0;

            const float sc0 = comb_sc[static_cast<std::size_t>(t0 + 0)];
            const float sc1 = (B > 1) ? comb_sc[static_cast<std::size_t>(t0 + 1)] : 0.0f;
            const float sc2 = (B > 2) ? comb_sc[static_cast<std::size_t>(t0 + 2)] : 0.0f;
            const float sc3 = (B > 3) ? comb_sc[static_cast<std::size_t>(t0 + 3)] : 0.0f;

            const int32_t sq0 = sum_q[static_cast<std::size_t>(t0 + 0)];
            const int32_t sq1 = (B > 1) ? sum_q[static_cast<std::size_t>(t0 + 1)] : 0;
            const int32_t sq2 = (B > 2) ? sum_q[static_cast<std::size_t>(t0 + 2)] : 0;
            const int32_t sq3 = (B > 3) ? sum_q[static_cast<std::size_t>(t0 + 3)] : 0;

            float *y0 = Y + static_cast<std::size_t>(t0 + 0) * M;
            float *y1 = (B > 1) ? (Y + static_cast<std::size_t>(t0 + 1) * M) : nullptr;
            float *y2 = (B > 2) ? (Y + static_cast<std::size_t>(t0 + 2) * M) : nullptr;
            float *y3 = (B > 3) ? (Y + static_cast<std::size_t>(t0 + 3) * M) : nullptr;

            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 64)
            for (int m = 0; m < M; ++m) {
                const uint8_t *wrow = w_data + static_cast<std::size_t>(m) * row_b;
                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();

                if (B == 4) {
                    for (int b = 0; b < nb; ++b) {
                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wrow + b * 32));
                        const __m256i u0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), m3);
                        const __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m3);
                        const __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), m3);
                        const __m256i u3 = _mm256_and_si256(raw, m3);
                        const int off = b * 128;

                        auto accum_tok = [&](const int8_t *qt, __m256i &acc) {
                            const __m256i p0 = _mm256_maddubs_epi16(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qt + off +  0)));
                            const __m256i p1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qt + off + 32)));
                            const __m256i p2 = _mm256_maddubs_epi16(u2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qt + off + 64)));
                            const __m256i p3 = _mm256_maddubs_epi16(u3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qt + off + 96)));
                            const __m256i s16 = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s16, ones));
                        };
                        accum_tok(q0, acc0);
                        accum_tok(q1, acc1);
                        accum_tok(q2, acc2);
                        accum_tok(q3, acc3);
                    }
                    y0[m] = static_cast<float>(hsum256_epi32(acc0) - sq0) * sc0;
                    y1[m] = static_cast<float>(hsum256_epi32(acc1) - sq1) * sc1;
                    y2[m] = static_cast<float>(hsum256_epi32(acc2) - sq2) * sc2;
                    y3[m] = static_cast<float>(hsum256_epi32(acc3) - sq3) * sc3;
                } else {
                    for (int b = 0; b < nb; ++b) {
                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wrow + b * 32));
                        const __m256i u0 = _mm256_and_si256(_mm256_srli_epi16(raw, 6), m3);
                        const __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m3);
                        const __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(raw, 2), m3);
                        const __m256i u3 = _mm256_and_si256(raw, m3);
                        const int off = b * 128;

                        auto accum_tok = [&](const int8_t *qt, __m256i &acc) {
                            const __m256i p0 = _mm256_maddubs_epi16(u0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qt + off +  0)));
                            const __m256i p1 = _mm256_maddubs_epi16(u1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qt + off + 32)));
                            const __m256i p2 = _mm256_maddubs_epi16(u2, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qt + off + 64)));
                            const __m256i p3 = _mm256_maddubs_epi16(u3, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qt + off + 96)));
                            const __m256i s16 = _mm256_add_epi16(_mm256_add_epi16(p0, p1), _mm256_add_epi16(p2, p3));
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s16, ones));
                        };
                        accum_tok(q0, acc0);
                        if (B > 1) accum_tok(q1, acc1);
                        if (B > 2) accum_tok(q2, acc2);
                    }
                    y0[m] = static_cast<float>(hsum256_epi32(acc0) - sq0) * sc0;
                    if (B > 1) y1[m] = static_cast<float>(hsum256_epi32(acc1) - sq1) * sc1;
                    if (B > 2) y2[m] = static_cast<float>(hsum256_epi32(acc2) - sq2) * sc2;
                }
            }
        }
    }

    // Batched 4-token Q4_K AVX2 GEMM (reads Q4_K weights once per 4 tokens).
    void forward_q4_k(const float *X, float *Y, int T, int num_threads) const noexcept {
        const int nb = K / 256;
        const auto *w_blks = reinterpret_cast<const BlockQ4_K *>(w_data);
        const __m128i mask0f = _mm_set1_epi8(0x0F);

        for (int t0 = 0; t0 < T; t0 += 4) {
            const int B = std::min(4, T - t0);
            const float *x0 = X + static_cast<std::size_t>(t0 + 0) * K;
            const float *x1 = (B > 1) ? (X + static_cast<std::size_t>(t0 + 1) * K) : x0;
            const float *x2 = (B > 2) ? (X + static_cast<std::size_t>(t0 + 2) * K) : x0;
            const float *x3 = (B > 3) ? (X + static_cast<std::size_t>(t0 + 3) * K) : x0;

            float *y0 = Y + static_cast<std::size_t>(t0 + 0) * M;
            float *y1 = (B > 1) ? (Y + static_cast<std::size_t>(t0 + 1) * M) : nullptr;
            float *y2 = (B > 2) ? (Y + static_cast<std::size_t>(t0 + 2) * M) : nullptr;
            float *y3 = (B > 3) ? (Y + static_cast<std::size_t>(t0 + 3) * M) : nullptr;

            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 32)
            for (int m = 0; m < M; ++m) {
                const BlockQ4_K *w = w_blks + static_cast<std::size_t>(m) * nb;
                __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
                __m256 tot2 = _mm256_setzero_ps(), tot3 = _mm256_setzero_ps();

                for (int i = 0; i < nb; ++i) {
                    const float d = f16_to_f32(w[i].d);
                    const float dmin = f16_to_f32(w[i].dmin);
                    const uint8_t *q = w[i].qs;
                    const int boff = i * 256;
                    int is = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc0, m0, sc1, m1;
                        get_scale_min_k4(is + 0, w[i].scales, sc0, m0);
                        get_scale_min_k4(is + 1, w[i].scales, sc1, m1);
                        const __m256 vd0 = _mm256_set1_ps(d * sc0), vm0 = _mm256_set1_ps(dmin * m0);
                        const __m256 vd1 = _mm256_set1_ps(d * sc1), vm1 = _mm256_set1_ps(dmin * m1);
                        const int off0 = boff + j * 64;
                        const int off1 = off0 + 32;

                        __m256 s00 = _mm256_setzero_ps(), sx00 = _mm256_setzero_ps(), s10 = _mm256_setzero_ps(), sx10 = _mm256_setzero_ps();
                        __m256 s01 = _mm256_setzero_ps(), sx01 = _mm256_setzero_ps(), s11 = _mm256_setzero_ps(), sx11 = _mm256_setzero_ps();
                        __m256 s02 = _mm256_setzero_ps(), sx02 = _mm256_setzero_ps(), s12 = _mm256_setzero_ps(), sx12 = _mm256_setzero_ps();
                        __m256 s03 = _mm256_setzero_ps(), sx03 = _mm256_setzero_ps(), s13 = _mm256_setzero_ps(), sx13 = _mm256_setzero_ps();

                        for (int l = 0; l < 32; l += 8) {
                            const __m128i q8 = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q + l));
                            const __m256 qlo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(q8, mask0f)));
                            const __m256 qhi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(q8, 4), mask0f)));

                            const __m256 a0 = _mm256_loadu_ps(x0 + off0 + l), b0 = _mm256_loadu_ps(x0 + off1 + l);
                            s00 = _mm256_fmadd_ps(qlo, a0, s00); sx00 = _mm256_add_ps(sx00, a0);
                            s10 = _mm256_fmadd_ps(qhi, b0, s10); sx10 = _mm256_add_ps(sx10, b0);

                            if (B > 1) {
                                const __m256 a1 = _mm256_loadu_ps(x1 + off0 + l), b1 = _mm256_loadu_ps(x1 + off1 + l);
                                s01 = _mm256_fmadd_ps(qlo, a1, s01); sx01 = _mm256_add_ps(sx01, a1);
                                s11 = _mm256_fmadd_ps(qhi, b1, s11); sx11 = _mm256_add_ps(sx11, b1);
                            }
                            if (B > 2) {
                                const __m256 a2 = _mm256_loadu_ps(x2 + off0 + l), b2 = _mm256_loadu_ps(x2 + off1 + l);
                                s02 = _mm256_fmadd_ps(qlo, a2, s02); sx02 = _mm256_add_ps(sx02, a2);
                                s12 = _mm256_fmadd_ps(qhi, b2, s12); sx12 = _mm256_add_ps(sx12, b2);
                            }
                            if (B > 3) {
                                const __m256 a3 = _mm256_loadu_ps(x3 + off0 + l), b3 = _mm256_loadu_ps(x3 + off1 + l);
                                s03 = _mm256_fmadd_ps(qlo, a3, s03); sx03 = _mm256_add_ps(sx03, a3);
                                s13 = _mm256_fmadd_ps(qhi, b3, s13); sx13 = _mm256_add_ps(sx13, b3);
                            }
                        }
                        tot0 = _mm256_fmadd_ps(vd0, s00, _mm256_fnmadd_ps(vm0, sx00, _mm256_fmadd_ps(vd1, s10, _mm256_fnmadd_ps(vm1, sx10, tot0))));
                        if (B > 1) tot1 = _mm256_fmadd_ps(vd0, s01, _mm256_fnmadd_ps(vm0, sx01, _mm256_fmadd_ps(vd1, s11, _mm256_fnmadd_ps(vm1, sx11, tot1))));
                        if (B > 2) tot2 = _mm256_fmadd_ps(vd0, s02, _mm256_fnmadd_ps(vm0, sx02, _mm256_fmadd_ps(vd1, s12, _mm256_fnmadd_ps(vm1, sx12, tot2))));
                        if (B > 3) tot3 = _mm256_fmadd_ps(vd0, s03, _mm256_fnmadd_ps(vm0, sx03, _mm256_fmadd_ps(vd1, s13, _mm256_fnmadd_ps(vm1, sx13, tot3))));
                        q += 32;
                        is += 2;
                    }
                }
                y0[m] = hsum256_ps(tot0);
                if (B > 1) y1[m] = hsum256_ps(tot1);
                if (B > 2) y2[m] = hsum256_ps(tot2);
                if (B > 3) y3[m] = hsum256_ps(tot3);
            }
        }
    }

    // Batched 4-token Q8_0 AVX2 GEMM.
    void forward_q8_0(const float *X, float *Y, int T, int num_threads, std::vector<ActQ8_0> &xq_buf) const noexcept {
        const int nb = K / 32;
        const std::size_t need = static_cast<std::size_t>(T) * static_cast<std::size_t>(nb);
        if (xq_buf.size() < need) xq_buf.resize(need);
        for (int t = 0; t < T; ++t) {
            quantize_f32_to_q8_0(X + static_cast<std::size_t>(t) * K, xq_buf.data() + static_cast<std::size_t>(t) * nb, K);
        }
        const auto *w_blks = reinterpret_cast<const BlockQ8_0 *>(w_data);
        const __m256i ones = _mm256_set1_epi16(1);
        const __m256i min127 = _mm256_set1_epi8(-127);

        for (int t0 = 0; t0 < T; t0 += 4) {
            const int B = std::min(4, T - t0);
            const ActQ8_0 *xq0 = xq_buf.data() + static_cast<std::size_t>(t0 + 0) * nb;
            const ActQ8_0 *xq1 = (B > 1) ? (xq_buf.data() + static_cast<std::size_t>(t0 + 1) * nb) : xq0;
            const ActQ8_0 *xq2 = (B > 2) ? (xq_buf.data() + static_cast<std::size_t>(t0 + 2) * nb) : xq0;
            const ActQ8_0 *xq3 = (B > 3) ? (xq_buf.data() + static_cast<std::size_t>(t0 + 3) * nb) : xq0;

            float *y0 = Y + static_cast<std::size_t>(t0 + 0) * M;
            float *y1 = (B > 1) ? (Y + static_cast<std::size_t>(t0 + 1) * M) : nullptr;
            float *y2 = (B > 2) ? (Y + static_cast<std::size_t>(t0 + 2) * M) : nullptr;
            float *y3 = (B > 3) ? (Y + static_cast<std::size_t>(t0 + 3) * M) : nullptr;

            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && M >= 32)
            for (int m = 0; m < M; ++m) {
                const BlockQ8_0 *w = w_blks + static_cast<std::size_t>(m) * nb;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    const __m256i vw = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(w[b].qs)), min127);
                    const __m256i aw = _mm256_sign_epi8(vw, vw);
                    const float wd = f16_to_f32(w[b].d_fp16);
                    auto dot_blk = [&](const ActQ8_0 &xb, __m256 &acc) {
                        const __m256i vx = _mm256_max_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(xb.qs)), min127);
                        const __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(vx, vw)), ones);
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(wd * xb.d), acc);
                    };
                    dot_blk(xq0[b], a0);
                    if (B > 1) dot_blk(xq1[b], a1);
                    if (B > 2) dot_blk(xq2[b], a2);
                    if (B > 3) dot_blk(xq3[b], a3);
                }
                y0[m] = hsum256_ps(a0);
                if (B > 1) y1[m] = hsum256_ps(a1);
                if (B > 2) y2[m] = hsum256_ps(a2);
                if (B > 3) y3[m] = hsum256_ps(a3);
            }
        }
    }

    // Batched 4-token fallback for F16 / BF16 / F32 / Q6_K (dequants row once per 4 tokens).
    void forward_generic_4t(const float *X, float *Y, int T, int num_threads) const noexcept {
        const std::size_t rb = row_bytes_for_type(type, K);
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int B = std::min(4, T - t0);
            const float *x0 = X + static_cast<std::size_t>(t0 + 0) * K;
            const float *x1 = (B > 1) ? (X + static_cast<std::size_t>(t0 + 1) * K) : x0;
            const float *x2 = (B > 2) ? (X + static_cast<std::size_t>(t0 + 2) * K) : x0;
            const float *x3 = (B > 3) ? (X + static_cast<std::size_t>(t0 + 3) * K) : x0;
            float *y0 = Y + static_cast<std::size_t>(t0 + 0) * M;
            float *y1 = (B > 1) ? (Y + static_cast<std::size_t>(t0 + 1) * M) : nullptr;
            float *y2 = (B > 2) ? (Y + static_cast<std::size_t>(t0 + 2) * M) : nullptr;
            float *y3 = (B > 3) ? (Y + static_cast<std::size_t>(t0 + 3) * M) : nullptr;

            #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && M >= 32)
            {
                std::vector<float> wrow(static_cast<std::size_t>(K));
                #pragma omp for schedule(static)
                for (int m = 0; m < M; ++m) {
                    dequant_row_generic(w_data + static_cast<std::size_t>(m) * rb, type, wrow.data(), K);
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    int k = 0;
                    for (; k + 7 < K; k += 8) {
                        const __m256 vw = _mm256_loadu_ps(wrow.data() + k);
                        a0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x0 + k), a0);
                        if (B > 1) a1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x1 + k), a1);
                        if (B > 2) a2 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x2 + k), a2);
                        if (B > 3) a3 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(x3 + k), a3);
                    }
                    float s0 = hsum256_ps(a0);
                    float s1 = (B > 1) ? hsum256_ps(a1) : 0.0f;
                    float s2 = (B > 2) ? hsum256_ps(a2) : 0.0f;
                    float s3 = (B > 3) ? hsum256_ps(a3) : 0.0f;
                    for (; k < K; ++k) {
                        const float wv = wrow[static_cast<std::size_t>(k)];
                        s0 += wv * x0[k];
                        if (B > 1) s1 += wv * x1[k];
                        if (B > 2) s2 += wv * x2[k];
                        if (B > 3) s3 += wv * x3[k];
                    }
                    y0[m] = s0;
                    if (B > 1) y1[m] = s1;
                    if (B > 2) y2[m] = s2;
                    if (B > 3) y3[m] = s3;
                }
            }
        }
    }
};

struct Qwen3EmbedLayer {
    std::vector<float> attn_norm;
    std::vector<float> attn_q_norm; // optional QK-Norm [head_dim]
    std::vector<float> attn_k_norm; // optional QK-Norm [head_dim]
    EmbedLinear w_q, w_k, w_v, w_o;

    std::vector<float> ffn_norm;
    EmbedLinear w_gate, w_up, w_down;
};

} // namespace embed_detail

class Qwen3EmbedRuntime {
public:
    static constexpr const char *DEFAULT_QUERY_INSTRUCTION =
        "Given a web search query, retrieve relevant passages that answer the query";

    GgufFile gguf;
    int n_layers = 0;
    int d_model = 0;
    int ffn_dim = 0;
    int n_head = 0;
    int n_head_kv = 0;
    int head_dim = 0;
    int rope_dim = 0;
    int max_seq = 2048;
    int num_threads = 3;
    float rms_eps = 1e-6f;
    float rope_freq_base = 1000000.0f;
    int32_t eos_id = 151643;
    bool loaded = false;
    bool has_subln = false;
    bool has_qk_norm = false;
    std::string weight_mode;
    std::string model_label;

    const uint8_t *embd_raw = nullptr;
    uint32_t embd_type = 0;
    std::size_t embd_row_bytes = 0;
    std::vector<float> output_norm;
    std::vector<embed_detail::Qwen3EmbedLayer> layers;
    HugepageArena i2s_arena;
    std::size_t packed_i2s_bytes = 0;

    mutable std::mutex embed_mtx;

    // Reusable scratch buffers (no persistent KV cache between documents)
    mutable std::vector<float> h_buf, xn_buf, q_buf, k_buf, v_buf, attn_out_buf, proj_buf;
    mutable std::vector<float> gate_buf, up_buf, ffn_mid_buf, norm_scratch;
    mutable std::vector<float> rope_cos_buf, rope_sin_buf;
    mutable std::vector<int8_t> i8_scratch;
    mutable std::vector<ActQ8_0> q8_scratch;

    void load(const std::string &path, int threads = 3, int max_seq_len = 2048) {
        using namespace embed_detail;
        loaded = false;
        layers.clear();
        i2s_arena.free_mem();
        packed_i2s_bytes = 0;
        has_subln = false;
        has_qk_norm = false;

        const double t0 = now_ms();
        gguf.open(path);
        if (gguf.arch != "qwen3") {
            throw std::runtime_error("Qwen3EmbedRuntime requires general.architecture == 'qwen3' (got '" + gguf.arch + "')");
        }

        const auto &hp = gguf.hp;
        n_layers = hp.n_layers;
        d_model = hp.d_model;
        ffn_dim = (hp.ffn_dim > 0) ? hp.ffn_dim : 3072;
        n_head = hp.n_head;
        n_head_kv = (hp.n_head_kv > 0) ? hp.n_head_kv : n_head;
        head_dim = (hp.head_dim > 0) ? hp.head_dim : (d_model / std::max(1, n_head));
        rope_dim = (hp.rope_dim > 0) ? hp.rope_dim : head_dim;
        rms_eps = hp.rms_eps;
        rope_freq_base = hp.rope_freq_base;
        eos_id = hp.eos_id;
        num_threads = std::max(1, threads);
        max_seq = std::clamp(max_seq_len, 64, (hp.context_length > 0 ? hp.context_length : 32768));

        if (n_layers <= 0 || d_model <= 0 || n_head <= 0 || n_head_kv <= 0 || (n_head % n_head_kv) != 0 ||
            head_dim <= 0 || (rope_dim % 2) != 0 || rope_dim > head_dim) {
            throw std::runtime_error("Invalid Qwen3 embedding hyperparameters in GGUF");
        }

        model_label = !gguf.model_name.empty() ? gguf.model_name : "qwen3-embed";

        // 1. Keep token_embd.weight in mmap (zero heap copy)
        const auto &emb_td = gguf.get("token_embd.weight");
        embd_type = emb_td.type;
        embd_row_bytes = row_bytes_for_type(embd_type, d_model);
        embd_raw = gguf.ptr("token_embd.weight",
                            static_cast<std::size_t>(hp.vocab_size) * embd_row_bytes,
                            static_cast<int32_t>(embd_type), 0,
                            {static_cast<uint64_t>(d_model), static_cast<uint64_t>(hp.vocab_size)});

        output_norm = load_norm_required(gguf, "output_norm.weight", d_model);

        const int q_dim = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;

        // 2. Pre-calculate total aligned I2_S arena bytes (if any projection is I2_S)
        auto tensor_i2s_aligned = [&](const std::string &name, int K, int M) -> std::size_t {
            const auto &td = gguf.get(name);
            if (td.type != GGML_TYPE_I2_S) return 0;
            const std::size_t raw_b = (static_cast<std::size_t>(M) * static_cast<std::size_t>(K)) / 4ULL;
            return (raw_b + 63ULL) & ~63ULL;
        };
        std::size_t total_i2s = 0;
        for (int l = 0; l < n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            total_i2s += tensor_i2s_aligned(p + "attn_q.weight",      d_model, q_dim);
            total_i2s += tensor_i2s_aligned(p + "attn_k.weight",      d_model, kv_dim);
            total_i2s += tensor_i2s_aligned(p + "attn_v.weight",      d_model, kv_dim);
            total_i2s += tensor_i2s_aligned(p + "attn_output.weight", q_dim,   d_model);
            total_i2s += tensor_i2s_aligned(p + "ffn_gate.weight",    d_model, ffn_dim);
            total_i2s += tensor_i2s_aligned(p + "ffn_up.weight",      d_model, ffn_dim);
            total_i2s += tensor_i2s_aligned(p + "ffn_down.weight",    ffn_dim, d_model);
        }
        if (total_i2s > 0) {
            i2s_arena.allocate(total_i2s);
            packed_i2s_bytes = total_i2s;
        }

        // 3. Load all layers with autodetected linear types + optional SubLN & QK-Norm
        uint32_t first_lin_type = 0xFFFFFFFFu;
        bool mixed_types = false;
        auto load_linear = [&](EmbedLinear &lin, const std::string &w_name, int K, int M,
                               const std::string &norm_in_name, const std::string &alt_norm_name = "") {
            const auto &td = gguf.get(w_name);
            if (first_lin_type == 0xFFFFFFFFu) first_lin_type = td.type;
            else if (first_lin_type != td.type) mixed_types = true;

            std::vector<float> sub_n = load_norm_optional(gguf, norm_in_name, K);
            if (sub_n.empty() && !alt_norm_name.empty()) {
                sub_n = load_norm_optional(gguf, alt_norm_name, K);
            }
            if (!sub_n.empty()) has_subln = true;

            if (td.type == GGML_TYPE_I2_S) {
                if ((K % 128) != 0) throw std::runtime_error("I2_S tensor requires K % 128 == 0: " + w_name);
                const std::size_t q_bytes = (static_cast<std::size_t>(M) * static_cast<std::size_t>(K)) / 4ULL;
                const uint8_t *raw = gguf.ptr(w_name, q_bytes + sizeof(float),
                                              static_cast<int32_t>(GGML_TYPE_I2_S), 0,
                                              {static_cast<uint64_t>(K), static_cast<uint64_t>(M)});
                float sc = 1.0f;
                std::memcpy(&sc, raw + q_bytes, sizeof(float));
                uint8_t *dst = i2s_arena.bump(q_bytes, 64ULL);
                std::memcpy(dst, raw, q_bytes);
                lin.bind_i2s(dst, sc, M, K, std::move(sub_n));
            } else {
                const std::size_t bytes = static_cast<std::size_t>(M) * row_bytes_for_type(td.type, K);
                const uint8_t *raw = gguf.ptr(w_name, bytes, static_cast<int32_t>(td.type), 0,
                                              {static_cast<uint64_t>(K), static_cast<uint64_t>(M)});
                lin.bind_mmap(raw, td.type, M, K, std::move(sub_n));
            }
        };

        layers.resize(static_cast<std::size_t>(n_layers));
        for (int l = 0; l < n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            auto &L = layers[static_cast<std::size_t>(l)];
            L.attn_norm   = load_norm_required(gguf, p + "attn_norm.weight", d_model);
            L.attn_q_norm = load_norm_optional(gguf, p + "attn_q_norm.weight", head_dim);
            L.attn_k_norm = load_norm_optional(gguf, p + "attn_k_norm.weight", head_dim);
            if (!L.attn_q_norm.empty() || !L.attn_k_norm.empty()) has_qk_norm = true;

            load_linear(L.w_q, p + "attn_q.weight",      d_model, q_dim,   p + "attn_q_norm_in.weight");
            load_linear(L.w_k, p + "attn_k.weight",      d_model, kv_dim,  p + "attn_k_norm_in.weight");
            load_linear(L.w_v, p + "attn_v.weight",      d_model, kv_dim,  p + "attn_v_norm_in.weight");
            load_linear(L.w_o, p + "attn_output.weight", q_dim,   d_model, p + "attn_output_norm_in.weight", p + "attn_sub_norm.weight");

            L.ffn_norm = load_norm_required(gguf, p + "ffn_norm.weight", d_model);
            load_linear(L.w_gate, p + "ffn_gate.weight", d_model, ffn_dim, p + "ffn_gate_norm_in.weight");
            load_linear(L.w_up,   p + "ffn_up.weight",   d_model, ffn_dim, p + "ffn_up_norm_in.weight");
            load_linear(L.w_down, p + "ffn_down.weight", ffn_dim, d_model, p + "ffn_down_norm_in.weight", p + "ffn_sub_norm.weight");
        }

        weight_mode = mixed_types ? (std::string(ggml_type_name(first_lin_type)) + "+mixed")
                                  : std::string(ggml_type_name(first_lin_type));
        loaded = true;
        const double load_s = (now_ms() - t0) / 1000.0;
        std::fprintf(stderr,
                     "[EMBED] Loaded %s (Qwen3 %dL, dim=%d, %dH/%dKV, embd=%s, linear=%s%s%s) in %.2f s | arena=%.1f MB\n",
                     model_label.c_str(), n_layers, d_model, n_head, n_head_kv,
                     ggml_type_name(embd_type), weight_mode.c_str(),
                     has_subln ? "+SubLN" : "", has_qk_norm ? "+QKNorm" : "",
                     load_s, static_cast<double>(packed_i2s_bytes) / (1024.0 * 1024.0));
    }

    static std::string format_query(const std::string &query, const std::string &instruction = "") {
        const std::string &inst = instruction.empty() ? std::string(DEFAULT_QUERY_INSTRUCTION) : instruction;
        return "Instruct: " + inst + "\nQuery: " + query;
    }

    // Tokenizes text and appends eos_id (without duplicating if already present at the tail).
    std::vector<int32_t> tokenize_for_embed(const std::string &text) const {
        if (!loaded) throw std::runtime_error("Qwen3EmbedRuntime not loaded");
        std::vector<int32_t> toks = gguf.tokenizer.encode(text, false);
        const std::size_t lim = static_cast<std::size_t>(std::max(1, max_seq - 1));
        if (toks.size() > lim) toks.resize(lim);
        if (toks.empty() || toks.back() != eos_id) toks.push_back(eos_id);
        return toks;
    }

    // Computes L2-normalized float[d_model] embedding from token IDs (thread-safe via embed_mtx).
    std::vector<float> embed_tokens(const std::vector<int32_t> &toks_in, int *out_n_tokens = nullptr) const {
        std::lock_guard<std::mutex> lk(embed_mtx);
        return embed_tokens_unlocked(toks_in, out_n_tokens);
    }

    std::vector<float> embed(const std::string &text, int *out_n_tokens = nullptr) const {
        const auto toks = tokenize_for_embed(text);
        return embed_tokens(toks, out_n_tokens);
    }

    std::vector<float> embed_query(const std::string &query, const std::string &instruction = "", int *out_n_tokens = nullptr) const {
        return embed(format_query(query, instruction), out_n_tokens);
    }

private:
    void apply_rope_neox_cached(float *vec, const float *c_row, const float *s_row) const noexcept {
        const int half = rope_dim / 2;
        int i = 0;
        for (; i + 7 < half; i += 8) {
            const __m256 x0 = _mm256_loadu_ps(vec + i);
            const __m256 x1 = _mm256_loadu_ps(vec + i + half);
            const __m256 c  = _mm256_loadu_ps(c_row + i);
            const __m256 s  = _mm256_loadu_ps(s_row + i);
            _mm256_storeu_ps(vec + i,        _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s)));
            _mm256_storeu_ps(vec + i + half, _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c)));
        }
        for (; i < half; ++i) {
            const float x0 = vec[i], x1 = vec[i + half];
            vec[i]        = x0 * c_row[i] - x1 * s_row[i];
            vec[i + half] = x0 * s_row[i] + x1 * c_row[i];
        }
    }

    std::vector<float> embed_tokens_unlocked(const std::vector<int32_t> &toks_in, int *out_n_tokens) const {
        using namespace embed_detail;
        if (!loaded) throw std::runtime_error("Qwen3EmbedRuntime not loaded");

        std::vector<int32_t> toks = toks_in;
        const std::size_t lim = static_cast<std::size_t>(std::max(1, max_seq - 1));
        if (toks.size() > lim) toks.resize(lim);
        if (toks.empty() || toks.back() != eos_id) toks.push_back(eos_id);

        const int T = static_cast<int>(toks.size());
        if (out_n_tokens) *out_n_tokens = T;

        const int q_dim = n_head * head_dim;
        const int kv_dim = n_head_kv * head_dim;
        const int gqa_ratio = n_head / n_head_kv;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

        auto ensure = [](std::vector<float> &v, std::size_t n) {
            if (v.size() < n) v.resize(n);
        };
        ensure(h_buf,        static_cast<std::size_t>(T) * d_model);
        ensure(xn_buf,       static_cast<std::size_t>(T) * d_model);
        ensure(q_buf,        static_cast<std::size_t>(T) * q_dim);
        ensure(k_buf,        static_cast<std::size_t>(T) * kv_dim);
        ensure(v_buf,        static_cast<std::size_t>(T) * kv_dim);
        ensure(attn_out_buf, static_cast<std::size_t>(T) * q_dim);
        ensure(proj_buf,     static_cast<std::size_t>(T) * d_model);
        ensure(gate_buf,     static_cast<std::size_t>(T) * ffn_dim);
        ensure(up_buf,       static_cast<std::size_t>(T) * ffn_dim);
        ensure(ffn_mid_buf,  static_cast<std::size_t>(T) * ffn_dim);

        // Precompute RoPE cos/sin table once per sequence (avoids 28 * 24x repeated pow/cos/sin!)
        const int half = rope_dim / 2;
        ensure(rope_cos_buf, static_cast<std::size_t>(T) * half);
        ensure(rope_sin_buf, static_cast<std::size_t>(T) * half);
        std::vector<float> inv_freq(static_cast<std::size_t>(half));
        for (int i = 0; i < half; ++i) {
            inv_freq[static_cast<std::size_t>(i)] =
                1.0f / std::pow(rope_freq_base, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        }
        for (int t = 0; t < T; ++t) {
            float *cr = rope_cos_buf.data() + static_cast<std::size_t>(t) * half;
            float *sr = rope_sin_buf.data() + static_cast<std::size_t>(t) * half;
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(t) * inv_freq[static_cast<std::size_t>(i)];
                cr[i] = std::cos(ang);
                sr[i] = std::sin(ang);
            }
        }

        // 1. Token embeddings directly from mmap
        for (int t = 0; t < T; ++t) {
            const int32_t tid = std::clamp<int32_t>(toks[static_cast<std::size_t>(t)], 0, gguf.hp.vocab_size - 1);
            dequant_row_generic(embd_raw + static_cast<std::size_t>(tid) * embd_row_bytes,
                                embd_type,
                                h_buf.data() + static_cast<std::size_t>(t) * d_model,
                                d_model);
        }

        // 2. Transformer layers (causal self-attention + SwiGLU FFN)
        for (int l = 0; l < n_layers; ++l) {
            const auto &L = layers[static_cast<std::size_t>(l)];

            // Attention block
            rms_norm_rows(h_buf.data(), L.attn_norm.data(), xn_buf.data(), T, d_model, rms_eps);
            L.w_q.forward(xn_buf.data(), q_buf.data(), T, rms_eps, num_threads, norm_scratch, i8_scratch, q8_scratch);
            L.w_k.forward(xn_buf.data(), k_buf.data(), T, rms_eps, num_threads, norm_scratch, i8_scratch, q8_scratch);
            L.w_v.forward(xn_buf.data(), v_buf.data(), T, rms_eps, num_threads, norm_scratch, i8_scratch, q8_scratch);

            // Optional QK-Norm + cached AVX2 NeoX RoPE per token/head
            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && T >= 4)
            for (int t = 0; t < T; ++t) {
                float *qt = q_buf.data() + static_cast<std::size_t>(t) * q_dim;
                float *kt = k_buf.data() + static_cast<std::size_t>(t) * kv_dim;
                const float *cr = rope_cos_buf.data() + static_cast<std::size_t>(t) * half;
                const float *sr = rope_sin_buf.data() + static_cast<std::size_t>(t) * half;
                for (int qh = 0; qh < n_head; ++qh) {
                    float *qh_ptr = qt + qh * head_dim;
                    if (!L.attn_q_norm.empty()) rms_norm_avx2(qh_ptr, L.attn_q_norm.data(), qh_ptr, head_dim, rms_eps);
                    apply_rope_neox_cached(qh_ptr, cr, sr);
                }
                for (int kh = 0; kh < n_head_kv; ++kh) {
                    float *kh_ptr = kt + kh * head_dim;
                    if (!L.attn_k_norm.empty()) rms_norm_avx2(kh_ptr, L.attn_k_norm.data(), kh_ptr, head_dim, rms_eps);
                    apply_rope_neox_cached(kh_ptr, cr, sr);
                }
            }

            // Causal GQA attention (j <= i)
            #pragma omp parallel num_threads(num_threads) if (num_threads > 1 && T * n_head >= 16)
            {
                std::vector<float> scores(static_cast<std::size_t>(T));
                #pragma omp for schedule(dynamic, 4)
                for (int idx = 0; idx < T * n_head; ++idx) {
                    const int i = idx / n_head;
                    const int qh = idx % n_head;
                    const int kh = qh / gqa_ratio;
                    const float *qi = q_buf.data() + static_cast<std::size_t>(i) * q_dim + qh * head_dim;
                    float max_s = -1e30f;
                    for (int j = 0; j <= i; ++j) {
                        const float *kj = k_buf.data() + static_cast<std::size_t>(j) * kv_dim + kh * head_dim;
                        __m256 vsum = _mm256_setzero_ps();
                        for (int d = 0; d < head_dim; d += 8) {
                            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(qi + d), _mm256_loadu_ps(kj + d), vsum);
                        }
                        const float sc = hsum256_ps(vsum) * attn_scale;
                        scores[static_cast<std::size_t>(j)] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    float sum_e = 0.0f;
                    for (int j = 0; j <= i; ++j) {
                        const float e = std::exp(scores[static_cast<std::size_t>(j)] - max_s);
                        scores[static_cast<std::size_t>(j)] = e;
                        sum_e += e;
                    }
                    const float inv_e = 1.0f / std::max(sum_e, 1e-12f);
                    float *oi = attn_out_buf.data() + static_cast<std::size_t>(i) * q_dim + qh * head_dim;
                    std::memset(oi, 0, static_cast<std::size_t>(head_dim) * sizeof(float));
                    for (int j = 0; j <= i; ++j) {
                        const float w = scores[static_cast<std::size_t>(j)] * inv_e;
                        const __m256 vw = _mm256_set1_ps(w);
                        const float *vj = v_buf.data() + static_cast<std::size_t>(j) * kv_dim + kh * head_dim;
                        for (int d = 0; d < head_dim; d += 8) {
                            _mm256_storeu_ps(oi + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vj + d), _mm256_loadu_ps(oi + d)));
                        }
                    }
                }
            }

            L.w_o.forward(attn_out_buf.data(), proj_buf.data(), T, rms_eps, num_threads, norm_scratch, i8_scratch, q8_scratch);
            const int total_h = T * d_model;
            int k = 0;
            for (; k + 7 < total_h; k += 8) {
                _mm256_storeu_ps(h_buf.data() + k, _mm256_add_ps(_mm256_loadu_ps(h_buf.data() + k), _mm256_loadu_ps(proj_buf.data() + k)));
            }
            for (; k < total_h; ++k) h_buf[static_cast<std::size_t>(k)] += proj_buf[static_cast<std::size_t>(k)];

            // FFN block (SwiGLU)
            rms_norm_rows(h_buf.data(), L.ffn_norm.data(), xn_buf.data(), T, d_model, rms_eps);
            L.w_gate.forward(xn_buf.data(), gate_buf.data(), T, rms_eps, num_threads, norm_scratch, i8_scratch, q8_scratch);
            L.w_up.forward(xn_buf.data(), up_buf.data(), T, rms_eps, num_threads, norm_scratch, i8_scratch, q8_scratch);

            const int total_f = T * ffn_dim;
            #pragma omp parallel for schedule(static) num_threads(num_threads) if (num_threads > 1 && total_f >= 4096)
            for (int i = 0; i < total_f; ++i) {
                const float g = gate_buf[static_cast<std::size_t>(i)];
                ffn_mid_buf[static_cast<std::size_t>(i)] = (g / (1.0f + std::exp(-g))) * up_buf[static_cast<std::size_t>(i)];
            }

            L.w_down.forward(ffn_mid_buf.data(), proj_buf.data(), T, rms_eps, num_threads, norm_scratch, i8_scratch, q8_scratch);
            k = 0;
            for (; k + 7 < total_h; k += 8) {
                _mm256_storeu_ps(h_buf.data() + k, _mm256_add_ps(_mm256_loadu_ps(h_buf.data() + k), _mm256_loadu_ps(proj_buf.data() + k)));
            }
            for (; k < total_h; ++k) h_buf[static_cast<std::size_t>(k)] += proj_buf[static_cast<std::size_t>(k)];
        }

        // 3. Last-token pooling + output_norm + L2 normalization
        std::vector<float> out(static_cast<std::size_t>(d_model));
        const float *last_h = h_buf.data() + static_cast<std::size_t>(T - 1) * d_model;
        rms_norm_avx2(last_h, output_norm.data(), out.data(), d_model, rms_eps);

        double norm2 = 0.0;
        for (int d = 0; d < d_model; ++d) norm2 += static_cast<double>(out[static_cast<std::size_t>(d)]) * out[static_cast<std::size_t>(d)];
        const float inv_norm = static_cast<float>(1.0 / std::max(std::sqrt(norm2), 1e-12));
        for (int d = 0; d < d_model; ++d) out[static_cast<std::size_t>(d)] *= inv_norm;
        return out;
    }
};

} // namespace nem

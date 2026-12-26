// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// Native 52-Layer Ternary-Nemotron-3.5-Lightning-30B-A3B Runtime for Intel N100
// Layers: 23 Mamba-2 + 6 GQA (NoPE) + 23 MoE (Top-6/128 + 1 shared, ReLU^2, sigmoid routing)

#include "gguf_nemotron.hpp"
#include "kernel_veclut_q2.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <cstring>
#include <sys/mman.h>
#include <vector>

namespace nem {

enum class LayerKind { MAMBA2, GQA, MOE };

struct StepProfile {
    double mamba_ms = 0.0;
    double gqa_ms = 0.0;
    double moe_ms = 0.0;
    double lm_ms = 0.0;
    double total_ms = 0.0;
};

struct NemotronLayer {
    LayerKind kind = LayerKind::MAMBA2;
    std::vector<float> attn_norm; // [d_model]

    // Mamba-2 (23 layers)
    const uint8_t *ssm_in_raw = nullptr;
    const uint8_t *ssm_out_raw = nullptr;
    VecLutQ2Mat ssm_in_lut, ssm_out_lut;
    std::vector<float> ssm_conv_w; // [4 * 6144]
    std::vector<float> ssm_conv_b; // [6144]
    std::vector<float> ssm_dt_b;   // [64]
    std::vector<float> ssm_a;      // [64]
    std::vector<float> ssm_d;      // [64]
    std::vector<float> ssm_norm;   // [4096] (8 groups x 512)
    int mamba_idx = -1;

    // GQA (6 layers, NoPE)
    const uint8_t *wq_raw = nullptr, *wk_raw = nullptr, *wv_raw = nullptr, *wo_raw = nullptr;
    VecLutQ2Mat wq_lut, wk_lut, wv_lut, wo_lut;
    int gqa_idx = -1;

    // MoE (23 layers: Top-6/128 + 1 shared, ReLU^2)
    std::vector<BlockQ8_0> router_q8; // [128 * (2688/32)] Q8_0 (8.4 MB total vs 31.6 MB F32!)
    std::vector<float> exp_probs_b;   // [128] F32
    const uint8_t *sh_up_raw = nullptr, *sh_dn_raw = nullptr;
    const uint8_t *exps_up_raw = nullptr, *exps_dn_raw = nullptr;
    std::size_t exp_up_stride = 0, exp_dn_stride = 0;
    VecLutQ2Mat sh_up_lut[2], sh_dn_lut[2]; // shared 3712 split into 2 x 1856 for 8-way balanced MoE pool!
    std::vector<VecLutQ2Mat> exp_up_lut, exp_dn_lut;
};

static inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static inline float silu_f32(float x) noexcept { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_f32(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
static inline float softplus_f32(float x) noexcept { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

static inline void rms_norm_avx2(const float *x, const float *w, float *y, int n, float eps) noexcept {
    if (n <= 0) return;
    __m256 vss = _mm256_setzero_ps();
    const int n8 = n & ~7;
    for (int i = 0; i < n8; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    float ss = hsum256_ps(vss);
    for (int i = n8; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    for (int i = 0; i < n8; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(w + i)));
    }
    for (int i = n8; i < n; ++i) y[i] = x[i] * inv * w[i];
}

// Grouped-KV Split-K FlashAttention: reads K/V cache 1x per KV head (instead of gqa_ratio x),
// cutting GQA DDR4 bandwidth by 16x on Nemotron-30B-A3B (32 Q heads / 2 KV heads) at long context.
// Must be invoked inside an active `#pragma omp parallel` region.
inline void gqa_grouped_flash_in_parallel(
    const float *q_buf, const float *kc, const float *vc, float *attn_out,
    int n_head, int n_kv, int head_dim, int n_att, float scale,
    std::vector<std::vector<float>> &thr_o,
    std::vector<std::vector<float>> &thr_m,
    std::vector<std::vector<float>> &thr_l) {
    const int kv_dim = n_kv * head_dim;
    const int gqa_ratio = n_head / n_kv;
    const int tid = omp_get_thread_num();
    const int active_t = std::min(omp_get_num_threads(), static_cast<int>(thr_o.size()));
    const int n_splits = std::min(active_t, std::max(1, n_att / 32));

    if (tid < n_splits) {
        const int t0 = (tid * n_att) / n_splits;
        const int t1 = ((tid + 1) * n_att) / n_splits;
        float *o_base = thr_o[static_cast<std::size_t>(tid)].data();
        float *m_base = thr_m[static_cast<std::size_t>(tid)].data();
        float *l_base = thr_l[static_cast<std::size_t>(tid)].data();
        std::memset(o_base, 0, static_cast<std::size_t>(n_head) * head_dim * sizeof(float));
        for (int h = 0; h < n_head; ++h) {
            m_base[h] = -1e30f;
            l_base[h] = 0.0f;
        }

        constexpr int T_TILE = 64;
        constexpr int Q_TILE = 16;
        float sc_tile[Q_TILE][T_TILE];

        for (int hkv = 0; hkv < n_kv; ++hkv) {
            for (int q0 = 0; q0 < gqa_ratio; q0 += Q_TILE) {
                const int q_cnt = std::min(Q_TILE, gqa_ratio - q0);
                const int h_start = hkv * gqa_ratio + q0;
                for (int tb = t0; tb < t1; tb += T_TILE) {
                    const int b_len = std::min(T_TILE, t1 - tb);
                    for (int i = 0; i < b_len; ++i) {
                        const float *kt = kc + static_cast<std::size_t>(tb + i) * kv_dim + hkv * head_dim;
                        for (int q = 0; q < q_cnt; ++q) {
                            const float *qh = q_buf + static_cast<std::size_t>(h_start + q) * head_dim;
                            __m256 vd0 = _mm256_setzero_ps();
                            __m256 vd1 = _mm256_setzero_ps();
                            int d = 0;
                            for (; d + 16 <= head_dim; d += 16) {
                                vd0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d),     _mm256_loadu_ps(kt + d),     vd0);
                                vd1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8), _mm256_loadu_ps(kt + d + 8), vd1);
                            }
                            for (; d < head_dim; d += 8) {
                                vd0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kt + d), vd0);
                            }
                            sc_tile[q][i] = hsum256_ps(_mm256_add_ps(vd0, vd1)) * scale;
                        }
                    }

                    for (int q = 0; q < q_cnt; ++q) {
                        const int hq = h_start + q;
                        float m_blk = sc_tile[q][0];
                        for (int i = 1; i < b_len; ++i) {
                            if (sc_tile[q][i] > m_blk) m_blk = sc_tile[q][i];
                        }
                        const float m_old = m_base[hq];
                        const float m_new = (tb > t0) ? std::max(m_old, m_blk) : m_blk;
                        if (tb > t0) {
                            const float alpha = std::exp(m_old - m_new);
                            l_base[hq] *= alpha;
                            if (alpha != 1.0f) {
                                const __m256 va = _mm256_set1_ps(alpha);
                                float *oq = o_base + static_cast<std::size_t>(hq) * head_dim;
                                for (int d = 0; d < head_dim; d += 8) {
                                    _mm256_storeu_ps(oq + d, _mm256_mul_ps(_mm256_loadu_ps(oq + d), va));
                                }
                            }
                        }
                        float l_add = 0.0f;
                        for (int i = 0; i < b_len; ++i) {
                            const float p = std::exp(sc_tile[q][i] - m_new);
                            sc_tile[q][i] = p;
                            l_add += p;
                        }
                        m_base[hq] = m_new;
                        l_base[hq] += l_add;
                    }

                    for (int i = 0; i < b_len; ++i) {
                        const float *vt = vc + static_cast<std::size_t>(tb + i) * kv_dim + hkv * head_dim;
                        for (int q = 0; q < q_cnt; ++q) {
                            const __m256 vp = _mm256_set1_ps(sc_tile[q][i]);
                            float *oq = o_base + static_cast<std::size_t>(h_start + q) * head_dim;
                            for (int d = 0; d < head_dim; d += 8) {
                                _mm256_storeu_ps(oq + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vt + d), _mm256_loadu_ps(oq + d)));
                            }
                        }
                    }
                }
            }
        }
    }
    #pragma omp barrier

    #pragma omp for schedule(static)
    for (int hq = 0; hq < n_head; ++hq) {
        float *oh = attn_out + static_cast<std::size_t>(hq) * head_dim;
        float m_max = thr_m[0][static_cast<std::size_t>(hq)];
        for (int s = 1; s < n_splits; ++s) {
            const float ms = thr_m[static_cast<std::size_t>(s)][static_cast<std::size_t>(hq)];
            if (ms > m_max) m_max = ms;
        }
        float l_tot = 0.0f;
        std::memset(oh, 0, static_cast<std::size_t>(head_dim) * sizeof(float));
        for (int s = 0; s < n_splits; ++s) {
            const float w = std::exp(thr_m[static_cast<std::size_t>(s)][static_cast<std::size_t>(hq)] - m_max);
            l_tot += w * thr_l[static_cast<std::size_t>(s)][static_cast<std::size_t>(hq)];
            const __m256 vw = _mm256_set1_ps(w);
            const float *os = thr_o[static_cast<std::size_t>(s)].data() + static_cast<std::size_t>(hq) * head_dim;
            for (int d = 0; d < head_dim; d += 8) {
                _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(os + d), _mm256_loadu_ps(oh + d)));
            }
        }
        const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        const __m256 vinv = _mm256_set1_ps(inv);
        for (int d = 0; d < head_dim; d += 8) {
            _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), vinv));
        }
    }
}

class NemotronRuntime {
public:
    GgufFile gguf;
    std::vector<NemotronLayer> layers;
    std::vector<float> output_norm;
    const uint8_t *tok_embd_ptr = nullptr;
    std::vector<uint8_t> tok_embd_ram;
    const uint8_t *output_ptr = nullptr;
    std::vector<uint8_t> output_ram;
    LmHead1BitSieve lm_sieve;

    bool use_veclut = true;
    bool use_sieve = true;
    int sieve_k = 1024;
    int num_threads = 4;
    int max_seq = 2048;

    // Recurrent states (23 Mamba-2 layers, FP16 SSM state -> 2x less DDR4 traffic!) & KV cache (6 GQA layers)
    std::vector<std::vector<float>>    conv_state; // [23][3 * 6144]
    std::vector<std::vector<uint16_t>> ssm_state;  // [23][64 * 64 * 128] FP16 (24.1 MB total!)
    std::vector<std::vector<float>>    k_cache;    // [6][max_seq * 2 * 128]
    std::vector<std::vector<float>>    v_cache;    // [6][max_seq * 2 * 128]

    // Scratch buffers (0 allocations in hot loop)
    std::vector<float> h_cur, x_norm, blk_out, logits;
    std::vector<float> zxBCdt, xBC_cur, ssm_y;
    std::vector<float> q_buf, k_buf, v_buf, attn_out;
    VecLutAct act_dmodel, act_dinner;
    std::vector<VecLutAct> moe_act; // 8 equal 1856-dim jobs (2 shared halves + 6 routed)
    std::vector<std::vector<float>> moe_mid;
    std::vector<float> moe_exp_out;
    std::vector<ActQ8_0> moe_xq_r;
    std::vector<float> moe_probs;
    std::vector<std::pair<float, int>> moe_rank_arr;
    std::vector<int> moe_top_e;
    std::vector<float> moe_top_w;
    std::vector<std::vector<float>> thr_mid;
    std::vector<std::vector<float>> thr_gqa_sc;
    std::vector<std::vector<float>> thr_gqa_o, thr_gqa_m, thr_gqa_l;

    void load(const std::string &model_path, bool veclut, bool sieve, int threads, int seq_len = 2048,
              const std::function<void(int, int)> &progress_cb = nullptr,
              const std::string &cache_path = "", bool auto_save_cache = false) {
        (void)cache_path; (void)auto_save_cache;
        use_veclut = veclut;
        use_sieve = sieve;
        num_threads = std::max(1, threads);
        max_seq = seq_len;
        lm_sieve.ready = false;
        layers.clear();
        conv_state.clear();
        ssm_state.clear();
        k_cache.clear();
        v_cache.clear();

        if (max_seq <= 0 || max_seq > 65536) {
            throw std::invalid_argument("Unsupported max_seq: " + std::to_string(max_seq));
        }

        const double t0 = now_ms();
        gguf.open(model_path);
        const auto &hp = gguf.hp;

        // Validate supported architecture & full geometry upfront
        if (!gguf.arch.empty() && gguf.arch != "nemotron_h_moe") {
            throw std::runtime_error("Unsupported GGUF architecture: " + gguf.arch + " (expected nemotron_h_moe)");
        }
        if (!gguf.tok_model.empty() && gguf.tok_model != "gpt2") {
            throw std::runtime_error("Unsupported GGUF tokenizer model: " + gguf.tok_model + " (expected gpt2)");
        }
        if (hp.n_layers <= 0 ||
            static_cast<int>(hp.n_head_kv_arr.size()) != hp.n_layers ||
            static_cast<int>(hp.ff_len_arr.size()) != hp.n_layers) {
            throw std::runtime_error("Unsupported GGUF: missing or mismatched nemotron_h_moe layer arrays");
        }
        if (hp.d_model <= 0 || hp.d_model > 2688 || (hp.d_model % 64) != 0 ||
            hp.n_experts <= 0 || hp.n_experts > 128 ||
            hp.n_experts_used <= 0 || hp.n_experts_used > 6 || hp.n_experts_used > hp.n_experts ||
            hp.ffn_exp <= 0 || (hp.ffn_exp % 64) != 0 || hp.ffn_shexp != 2 * hp.ffn_exp ||
            hp.n_head <= 0 || (hp.n_head % 2) != 0 || hp.head_dim <= 0 || (hp.head_dim % 8) != 0 ||
            hp.ssm_d_inner <= 0 || (hp.ssm_d_inner % 64) != 0 ||
            hp.ssm_n_group <= 0 || hp.ssm_n_head <= 0 || (hp.ssm_n_head % hp.ssm_n_group) != 0 ||
            (hp.ssm_d_inner % hp.ssm_n_head) != 0 || (hp.ssm_d_inner % hp.ssm_n_group) != 0 ||
            ((hp.ssm_d_inner / hp.ssm_n_group) % 64) != 0 ||
            hp.ssm_d_conv != 4 || hp.ssm_d_state <= 0 || (hp.ssm_d_state % 8) != 0 ||
            hp.vocab_size <= 0 || hp.eos_id < 0 || hp.eos_id >= hp.vocab_size ||
            !std::isfinite(hp.rms_eps) || hp.rms_eps <= 0.0f ||
            !std::isfinite(hp.expert_weights_scale) || hp.expert_weights_scale <= 0.0f) {
            throw std::runtime_error("Unsupported GGUF geometry: lutcore currently targets Ternary-Nemotron-30B-A3B");
        }
        const int64_t d_in_proj_64 = 2LL * hp.ssm_d_inner + 2LL * hp.ssm_n_group * hp.ssm_d_state + hp.ssm_n_head;
        const int64_t xbc_dim_64   = static_cast<int64_t>(hp.ssm_d_inner) + 2LL * hp.ssm_n_group * hp.ssm_d_state;
        const int64_t q_dim_64     = static_cast<int64_t>(hp.n_head) * hp.head_dim;
        const int64_t kv_dim_64    = 2LL * hp.head_dim;
        if (d_in_proj_64 <= 0 || d_in_proj_64 > 1000000 || (d_in_proj_64 % 32) != 0 ||
            xbc_dim_64 <= 0 || xbc_dim_64 > 1000000 ||
            q_dim_64 <= 0 || q_dim_64 > 1000000 || (q_dim_64 % 64) != 0 ||
            kv_dim_64 <= 0 || (kv_dim_64 % 32) != 0) {
            throw std::runtime_error("Unsupported GGUF projection dimensions");
        }
        for (int l = 0; l < hp.n_layers; ++l) {
            if (hp.n_head_kv_arr[l] < 0 || hp.ff_len_arr[l] < 0) {
                throw std::runtime_error("Invalid negative layer config at blk." + std::to_string(l));
            }
            if (hp.n_head_kv_arr[l] > 0 && hp.ff_len_arr[l] > 0) {
                throw std::runtime_error("Ambiguous layer config (both GQA and FFN set) at blk." + std::to_string(l));
            }
            if (hp.n_head_kv_arr[l] > 0 && hp.n_head_kv_arr[l] != 2) {
                throw std::runtime_error("Unsupported GQA n_head_kv=" + std::to_string(hp.n_head_kv_arr[l]) +
                                         " at blk." + std::to_string(l) + " (expected 2)");
            }
        }

        const int pack_t = std::max(1, std::min(num_threads, 4));
        const std::size_t out_rb = static_cast<std::size_t>(hp.d_model / 32) * sizeof(BlockQ8_0);
        const std::size_t out_bytes = static_cast<std::size_t>(hp.vocab_size) * out_rb;

        auto drop_mmap = [&](const uint8_t *p, std::size_t nb) {
            if (!use_veclut || !p) return;
            uintptr_t a0 = (reinterpret_cast<uintptr_t>(p) + 4095ULL) & ~4095ULL;
            uintptr_t a1 = (reinterpret_cast<uintptr_t>(p) + nb) & ~4095ULL;
            if (a1 > a0) ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_DONTNEED);
            if (gguf.fd >= 0 && gguf.mapped && p >= gguf.mapped) {
                ::posix_fadvise(gguf.fd, static_cast<off_t>(p - gguf.mapped),
                                static_cast<off_t>(nb), POSIX_FADV_DONTNEED);
            }
        };

        const uint8_t *p_embd = gguf.ptr("token_embd.weight", out_bytes, 8, 0,
                                         {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.vocab_size)});
        if (use_veclut) {
            tok_embd_ram.resize(out_bytes);
            std::memcpy(tok_embd_ram.data(), p_embd, out_bytes);
            tok_embd_ptr = tok_embd_ram.data();
            drop_mmap(p_embd, out_bytes);
        } else {
            tok_embd_ptr = p_embd;
        }

        output_norm.resize(static_cast<std::size_t>(hp.d_model));
        std::memcpy(output_norm.data(),
                    gguf.ptr("output_norm.weight", output_norm.size() * sizeof(float), 0, 0, {static_cast<uint64_t>(hp.d_model)}),
                    output_norm.size() * sizeof(float));

        const uint8_t *p_out = gguf.ptr("output.weight", out_bytes, 8, 0,
                                        {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.vocab_size)});
        output_ram.resize(out_bytes);
        std::memcpy(output_ram.data(), p_out, out_bytes);
        output_ptr = output_ram.data();
        drop_mmap(p_out, out_bytes);

        if (use_sieve) {
            const double ts0 = now_ms();
            lm_sieve.build_from_q8_0(output_ptr, hp.vocab_size, hp.d_model, pack_t);
            std::fprintf(stderr, "[INIT] Built 1-bit lm_head sieve (%.1f MB) in %.2f s\n",
                         (lm_sieve.bits.size() * 8.0 + lm_sieve.norms.size() * 4.0) / 1e6,
                         (now_ms() - ts0) / 1000.0);
        }

        const int d_in_proj = static_cast<int>(d_in_proj_64); // 10304
        const int xbc_dim   = static_cast<int>(xbc_dim_64);   // 6144
        const int q_dim     = static_cast<int>(q_dim_64);     // 4096
        const int kv_dim    = static_cast<int>(kv_dim_64);    // 256

        layers.resize(static_cast<std::size_t>(hp.n_layers));
        int m_cnt = 0, a_cnt = 0;
        std::size_t packed_lut_bytes = 0;

        auto q2_bytes = [](std::size_t rows, std::size_t cols) -> std::size_t {
            return rows * (cols / 64ULL) * sizeof(BlockQ2_0);
        };

        for (int l = 0; l < hp.n_layers; ++l) {
            auto &L = layers[static_cast<std::size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.attn_norm.resize(static_cast<std::size_t>(hp.d_model));
            std::memcpy(L.attn_norm.data(),
                        gguf.ptr(p + "attn_norm.weight", L.attn_norm.size() * sizeof(float), 0, 0, {static_cast<uint64_t>(hp.d_model)}),
                        L.attn_norm.size() * sizeof(float));

            const bool is_recr = (hp.n_head_kv_arr[l] == 0 && hp.ff_len_arr[l] == 0);
            const bool is_gqa  = (hp.n_head_kv_arr[l] > 0);
            if (is_recr) {
                L.kind = LayerKind::MAMBA2;
                L.mamba_idx = m_cnt++;
                L.ssm_in_raw  = gguf.ptr(p + "ssm_in.weight",  q2_bytes(d_in_proj, hp.d_model), 42, 0,
                                         {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(d_in_proj)});
                L.ssm_out_raw = gguf.ptr(p + "ssm_out.weight", q2_bytes(hp.d_model, hp.ssm_d_inner), 42, 0,
                                         {static_cast<uint64_t>(hp.ssm_d_inner), static_cast<uint64_t>(hp.d_model)});
                L.ssm_conv_w.resize(static_cast<std::size_t>(hp.ssm_d_conv) * xbc_dim);
                L.ssm_conv_b.resize(static_cast<std::size_t>(xbc_dim));
                L.ssm_dt_b.resize(static_cast<std::size_t>(hp.ssm_n_head));
                L.ssm_a.resize(static_cast<std::size_t>(hp.ssm_n_head));
                L.ssm_d.resize(static_cast<std::size_t>(hp.ssm_n_head));
                L.ssm_norm.resize(static_cast<std::size_t>(hp.ssm_d_inner));
                std::memcpy(L.ssm_conv_w.data(), gguf.ptr(p + "ssm_conv1d.weight", L.ssm_conv_w.size() * sizeof(float), 0, 0, {static_cast<uint64_t>(hp.ssm_d_conv), static_cast<uint64_t>(xbc_dim)}), L.ssm_conv_w.size() * sizeof(float));
                std::memcpy(L.ssm_conv_b.data(), gguf.ptr(p + "ssm_conv1d.bias",   L.ssm_conv_b.size() * sizeof(float), 0, 0, {static_cast<uint64_t>(xbc_dim)}), L.ssm_conv_b.size() * sizeof(float));
                std::memcpy(L.ssm_dt_b.data(),   gguf.ptr(p + "ssm_dt.bias",       L.ssm_dt_b.size() * sizeof(float), 0, 0, {static_cast<uint64_t>(hp.ssm_n_head)}), L.ssm_dt_b.size() * sizeof(float));
                std::memcpy(L.ssm_a.data(),      gguf.ptr(p + "ssm_a",             L.ssm_a.size() * sizeof(float), 0, 0, {1ULL, static_cast<uint64_t>(hp.ssm_n_head)}), L.ssm_a.size() * sizeof(float));
                std::memcpy(L.ssm_d.data(),      gguf.ptr(p + "ssm_d",             L.ssm_d.size() * sizeof(float), 0, 0, {1ULL, static_cast<uint64_t>(hp.ssm_n_head)}), L.ssm_d.size() * sizeof(float));
                std::memcpy(L.ssm_norm.data(),   gguf.ptr(p + "ssm_norm.weight",   L.ssm_norm.size() * sizeof(float), 0, 0, {static_cast<uint64_t>(hp.ssm_d_inner / hp.ssm_n_group), static_cast<uint64_t>(hp.ssm_n_group)}), L.ssm_norm.size() * sizeof(float));
                if (use_veclut) {
                    L.ssm_in_lut  = pack_q2_0_to_veclut(L.ssm_in_raw,  d_in_proj, hp.d_model, pack_t);
                    L.ssm_out_lut = pack_q2_0_to_veclut(L.ssm_out_raw, hp.d_model, hp.ssm_d_inner, pack_t);
                    packed_lut_bytes += L.ssm_in_lut.bytes() + L.ssm_out_lut.bytes();
                    drop_mmap(L.ssm_in_raw, L.ssm_in_lut.bytes());
                    drop_mmap(L.ssm_out_raw, L.ssm_out_lut.bytes());
                }
            } else if (is_gqa) {
                L.kind = LayerKind::GQA;
                L.gqa_idx = a_cnt++;
                L.wq_raw = gguf.ptr(p + "attn_q.weight",      q2_bytes(q_dim,      hp.d_model), 42, 0, {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(q_dim)});
                L.wk_raw = gguf.ptr(p + "attn_k.weight",      q2_bytes(kv_dim,     hp.d_model), 42, 0, {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(kv_dim)});
                L.wv_raw = gguf.ptr(p + "attn_v.weight",      q2_bytes(kv_dim,     hp.d_model), 42, 0, {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(kv_dim)});
                L.wo_raw = gguf.ptr(p + "attn_output.weight", q2_bytes(hp.d_model, q_dim),      42, 0, {static_cast<uint64_t>(q_dim),      static_cast<uint64_t>(hp.d_model)});
                if (use_veclut) {
                    L.wq_lut = pack_q2_0_to_veclut(L.wq_raw, q_dim,      hp.d_model, pack_t);
                    L.wk_lut = pack_q2_0_to_veclut(L.wk_raw, kv_dim,     hp.d_model, pack_t);
                    L.wv_lut = pack_q2_0_to_veclut(L.wv_raw, kv_dim,     hp.d_model, pack_t);
                    L.wo_lut = pack_q2_0_to_veclut(L.wo_raw, hp.d_model, q_dim,      pack_t);
                    packed_lut_bytes += L.wq_lut.bytes() + L.wk_lut.bytes() + L.wv_lut.bytes() + L.wo_lut.bytes();
                    drop_mmap(L.wq_raw, L.wq_lut.bytes()); drop_mmap(L.wk_raw, L.wk_lut.bytes());
                    drop_mmap(L.wv_raw, L.wv_lut.bytes()); drop_mmap(L.wo_raw, L.wo_lut.bytes());
                }
            } else {
                L.kind = LayerKind::MOE;
                const std::size_t rw_bytes = static_cast<std::size_t>(hp.n_experts) * hp.d_model * sizeof(float);
                const auto *rw_f32 = reinterpret_cast<const float *>(gguf.ptr(p + "ffn_gate_inp.weight", rw_bytes, 0, 0, {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.n_experts)}));
                const int nb_r = hp.d_model / 32;
                L.router_q8.resize(static_cast<std::size_t>(hp.n_experts) * nb_r);
                for (int e = 0; e < hp.n_experts; ++e) {
                    const float *row = rw_f32 + static_cast<std::size_t>(e) * hp.d_model;
                    for (int b = 0; b < nb_r; ++b) {
                        const float *xb = row + b * 32;
                        float amax = 0.0f;
                        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
                        const float d = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
                        const float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                        auto &dst = L.router_q8[static_cast<std::size_t>(e) * nb_r + b];
                        dst.d_fp16 = f32_to_f16(d);
                        for (int i = 0; i < 32; ++i) {
                            const float sc_val = xb[i] * id;
                            const int q = std::isfinite(sc_val) ? static_cast<int>(std::lround(sc_val)) : 0;
                            dst.qs[i] = static_cast<int8_t>(std::clamp<int>(q, -127, 127));
                        }
                    }
                }
                L.exp_probs_b.resize(static_cast<std::size_t>(hp.n_experts));
                std::memcpy(L.exp_probs_b.data(), gguf.ptr(p + "exp_probs_b.bias", L.exp_probs_b.size() * sizeof(float), 0, 0, {static_cast<uint64_t>(hp.n_experts)}), L.exp_probs_b.size() * sizeof(float));
                L.exp_up_stride = q2_bytes(hp.ffn_exp, hp.d_model);
                L.exp_dn_stride = q2_bytes(hp.d_model, hp.ffn_exp);
                L.sh_up_raw   = gguf.ptr(p + "ffn_up_shexp.weight",   q2_bytes(hp.ffn_shexp, hp.d_model), 42, 0, {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.ffn_shexp)});
                L.sh_dn_raw   = gguf.ptr(p + "ffn_down_shexp.weight", q2_bytes(hp.d_model, hp.ffn_shexp), 42, 0, {static_cast<uint64_t>(hp.ffn_shexp), static_cast<uint64_t>(hp.d_model)});
                L.exps_up_raw = gguf.ptr(p + "ffn_up_exps.weight",    L.exp_up_stride * hp.n_experts, 42, 0, {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.ffn_exp), static_cast<uint64_t>(hp.n_experts)});
                L.exps_dn_raw = gguf.ptr(p + "ffn_down_exps.weight",  L.exp_dn_stride * hp.n_experts, 42, 0, {static_cast<uint64_t>(hp.ffn_exp), static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.n_experts)});
                if (use_veclut) {
                    const int sh_half = hp.ffn_shexp / 2; // 1856 (exact match with routed experts!)
                    L.sh_up_lut[0] = pack_q2_0_to_veclut_slice(L.sh_up_raw, 0,       sh_half, 0,       hp.d_model, hp.d_model, pack_t);
                    L.sh_up_lut[1] = pack_q2_0_to_veclut_slice(L.sh_up_raw, sh_half, sh_half, 0,       hp.d_model, hp.d_model, pack_t);
                    L.sh_dn_lut[0] = pack_q2_0_to_veclut_slice(L.sh_dn_raw, 0,       hp.d_model, 0,       sh_half, hp.ffn_shexp, pack_t);
                    L.sh_dn_lut[1] = pack_q2_0_to_veclut_slice(L.sh_dn_raw, 0,       hp.d_model, sh_half, sh_half, hp.ffn_shexp, pack_t);
                    packed_lut_bytes += L.sh_up_lut[0].bytes() + L.sh_up_lut[1].bytes() + L.sh_dn_lut[0].bytes() + L.sh_dn_lut[1].bytes();
                    drop_mmap(L.sh_up_raw, L.sh_up_lut[0].bytes() * 2); drop_mmap(L.sh_dn_raw, L.sh_dn_lut[0].bytes() * 2);
                    L.exp_up_lut.resize(static_cast<std::size_t>(hp.n_experts));
                    L.exp_dn_lut.resize(static_cast<std::size_t>(hp.n_experts));
                    // Outer parallel loop over 128 experts -> ~3x faster startup packing!
                    #pragma omp parallel for schedule(static) num_threads(pack_t)
                    for (int e = 0; e < hp.n_experts; ++e) {
                        const uint8_t *pu = L.exps_up_raw + static_cast<std::size_t>(e) * L.exp_up_stride;
                        const uint8_t *pd = L.exps_dn_raw + static_cast<std::size_t>(e) * L.exp_dn_stride;
                        L.exp_up_lut[e] = pack_q2_0_to_veclut(pu, hp.ffn_exp, hp.d_model, 1);
                        L.exp_dn_lut[e] = pack_q2_0_to_veclut(pd, hp.d_model, hp.ffn_exp, 1);
                    }
                    for (int e = 0; e < hp.n_experts; ++e) packed_lut_bytes += L.exp_up_lut[e].bytes() + L.exp_dn_lut[e].bytes();
                    drop_mmap(L.exps_up_raw, L.exp_up_stride * hp.n_experts);
                    drop_mmap(L.exps_dn_raw, L.exp_dn_stride * hp.n_experts);
                }
            }
            if (progress_cb) progress_cb(l + 1, hp.n_layers);
        }
        if (use_veclut && gguf.mapped) {
            ::madvise(const_cast<uint8_t *>(gguf.mapped), gguf.file_size, MADV_DONTNEED);
            if (gguf.fd >= 0) ::posix_fadvise(gguf.fd, 0, 0, POSIX_FADV_DONTNEED);
            // All weights (including token_embd & output) are now 100% RAM-resident -> close mmap completely!
            gguf.close_file();
        }

        conv_state.assign(static_cast<std::size_t>(m_cnt), std::vector<float>(static_cast<std::size_t>(hp.ssm_d_conv - 1) * xbc_dim, 0.0f));
        ssm_state.assign(static_cast<std::size_t>(m_cnt),  std::vector<uint16_t>(static_cast<std::size_t>(hp.ssm_d_inner) * hp.ssm_d_state, 0));
        k_cache.assign(static_cast<std::size_t>(a_cnt),    std::vector<float>(static_cast<std::size_t>(max_seq) * kv_dim, 0.0f));
        v_cache.assign(static_cast<std::size_t>(a_cnt),    std::vector<float>(static_cast<std::size_t>(max_seq) * kv_dim, 0.0f));

        h_cur.resize(hp.d_model); x_norm.resize(hp.d_model); blk_out.resize(hp.d_model);
        logits.resize(hp.vocab_size);
        zxBCdt.resize(d_in_proj); xBC_cur.resize(xbc_dim); ssm_y.resize(hp.ssm_d_inner);
        q_buf.resize(q_dim); k_buf.resize(kv_dim); v_buf.resize(kv_dim); attn_out.resize(q_dim);
        const int max_t = std::max(num_threads, 4);
        thr_mid.assign(static_cast<std::size_t>(max_t), std::vector<float>(static_cast<std::size_t>(std::max(hp.ffn_shexp, hp.ffn_exp)), 0.0f));
        thr_gqa_sc.assign(static_cast<std::size_t>(max_t), std::vector<float>(static_cast<std::size_t>(max_seq), 0.0f));
        thr_gqa_o.assign(static_cast<std::size_t>(max_t), std::vector<float>(static_cast<std::size_t>(q_dim), 0.0f));
        thr_gqa_m.assign(static_cast<std::size_t>(max_t), std::vector<float>(static_cast<std::size_t>(hp.n_head), 0.0f));
        thr_gqa_l.assign(static_cast<std::size_t>(max_t), std::vector<float>(static_cast<std::size_t>(hp.n_head), 0.0f));
        act_dmodel.lut.resize((hp.d_model / 64) * 512ULL); act_dmodel.x_sc.resize(hp.d_model / 64);
        const int act_dinner_groups = std::max(hp.ssm_d_inner, q_dim) / 64;
        act_dinner.lut.resize(static_cast<std::size_t>(act_dinner_groups) * 512ULL);
        act_dinner.x_sc.resize(static_cast<std::size_t>(act_dinner_groups));
        const int n_moe_jobs = 2 + hp.n_experts_used; // 8
        moe_act.resize(static_cast<std::size_t>(n_moe_jobs));
        moe_mid.assign(static_cast<std::size_t>(n_moe_jobs), std::vector<float>(static_cast<std::size_t>(hp.ffn_exp), 0.0f));
        for (int j = 0; j < n_moe_jobs; ++j) {
            moe_act[j].K = hp.ffn_exp;
            moe_act[j].lut.resize((hp.ffn_exp / 64) * 512ULL);
            moe_act[j].x_sc.resize(hp.ffn_exp / 64);
        }
        moe_xq_r.resize(static_cast<std::size_t>(hp.d_model / 32));
        moe_probs.resize(static_cast<std::size_t>(hp.n_experts));
        moe_rank_arr.resize(static_cast<std::size_t>(hp.n_experts));
        moe_top_e.resize(8);
        moe_top_w.resize(8);
        moe_exp_out.resize(8ULL * static_cast<std::size_t>(hp.d_model));

        std::fprintf(stderr, "[INIT] Loaded Ternary-Nemotron-30B-A3B (%dM/%dA/%dE) in %.2f s | mode=%s | sieve=%s | packed=%.2f GB\n",
                     m_cnt, a_cnt, hp.n_layers - m_cnt - a_cnt, (now_ms() - t0) / 1000.0,
                     use_veclut ? "Vec-LUT-2b" : "Exact-FP32", use_sieve ? "1bit-Sieve" : "Full-Q8_0",
                     packed_lut_bytes / 1e9);
    }

    void reset_state() {
        for (auto &v : conv_state) std::fill(v.begin(), v.end(), 0.0f);
        for (auto &v : ssm_state)  std::fill(v.begin(), v.end(), static_cast<uint16_t>(0));
        for (auto &v : k_cache)    std::fill(v.begin(), v.end(), 0.0f);
        for (auto &v : v_cache)    std::fill(v.begin(), v.end(), 0.0f);
    }

    int32_t step_token(int32_t tok_id, int pos, StepProfile &prof, bool compute_logits = true) {
        const auto &hp = gguf.hp;
        if (tok_id < 0 || tok_id >= hp.vocab_size) {
            throw std::out_of_range("step_token: token ID out of range (" + std::to_string(tok_id) + ")");
        }
        if (pos < 0 || pos >= max_seq) {
            throw std::out_of_range("step_token: position exceeds context limit (" + std::to_string(pos) + " >= " + std::to_string(max_seq) + ")");
        }
        const double t_all0 = now_ms();
        const int D = hp.d_model;
        const int d_inner = hp.ssm_d_inner;
        const int d_state = hp.ssm_d_state;
        const int n_group = hp.ssm_n_group;
        const int n_shead = hp.ssm_n_head;
        const int s_hdim  = d_inner / n_shead; // 64
        const int xbc_dim = d_inner + 2 * n_group * d_state; // 6144
        const int d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_shead; // 10304

        const std::size_t emb_rb = static_cast<std::size_t>(D / 32) * sizeof(BlockQ8_0);
        dequant_row_q8_0(tok_embd_ptr + static_cast<std::size_t>(tok_id) * emb_rb, h_cur.data(), D);

        for (int l = 0; l < hp.n_layers; ++l) {
            const auto &L = layers[static_cast<std::size_t>(l)];
            rms_norm_avx2(h_cur.data(), L.attn_norm.data(), x_norm.data(), D, hp.rms_eps);

            if (L.kind == LayerKind::MAMBA2) {
                const double tm0 = now_ms();
                const float *z_ptr   = zxBCdt.data();
                const float *xbc_in  = zxBCdt.data() + d_inner;
                const float *dt_in   = zxBCdt.data() + d_inner + xbc_dim;
                float *cs  = conv_state[static_cast<std::size_t>(L.mamba_idx)].data();
                float *cs0 = cs, *cs1 = cs + xbc_dim, *cs2 = cs + 2 * xbc_dim;
                const float *cw = L.ssm_conv_w.data();
                const float *cb = L.ssm_conv_b.data();
                const float *x_ssm = xBC_cur.data();
                const float *B_ssm = xBC_cur.data() + d_inner;
                const float *C_ssm = xBC_cur.data() + d_inner + n_group * d_state;
                uint16_t *S_layer = ssm_state[static_cast<std::size_t>(L.mamba_idx)].data();
                const int heads_per_group = n_shead / n_group; // 8
                const int g_dim = d_inner / n_group; // 512

                if (use_veclut) {
                    act_dmodel.K = D;
                    act_dinner.K = d_inner;
                    const int ng_d   = D / 64;
                    const int nt_in  = (L.ssm_in_lut.M + 31) / 32;
                    const int ng_in  = L.ssm_in_lut.K / 64;
                    const int nt_out = (L.ssm_out_lut.M + 31) / 32;
                    const int ng_out = L.ssm_out_lut.K / 64;

                    // Opt #3: Single OpenMP team for the entire Mamba-2 layer!
                    // Fuses: parallel LUT prep -> ssm_in GEMV -> parallel conv1d ->
                    //        parallel (SSM + grouped RMSNorm + LUT prep in L1) -> ssm_out GEMV + residual!
                    #pragma omp parallel num_threads(num_threads)
                    {
                        // 1. Parallel LUT prep for x_norm
                        #pragma omp for schedule(static)
                        for (int g = 0; g < ng_d; ++g) {
                            prepare_veclut_act_range(x_norm.data(), g, g + 1, act_dmodel);
                        }

                        // 2. ssm_in GEMV (10304 x 2688)
                        #pragma omp for schedule(static)
                        for (int t = 0; t < nt_in; ++t) {
                            float tmp[32];
                            gemv_veclut_q2_1t_tile(
                                L.ssm_in_lut.idx + static_cast<std::size_t>(t) * ng_in * 512ULL,
                                L.ssm_in_lut.sc  + static_cast<std::size_t>(t) * ng_in * 32ULL,
                                act_dmodel, ng_in, tmp);
                            const int r0 = t * 32;
                            const int nr = std::min(32, L.ssm_in_lut.M - r0);
                            std::memcpy(zxBCdt.data() + r0, tmp, static_cast<std::size_t>(nr) * sizeof(float));
                        }

                        // 3. Parallel Conv1d (k=4, 6144 ch) + bias + SiLU
                        #pragma omp for schedule(static)
                        for (int c = 0; c < xbc_dim; ++c) {
                            const float cur = xbc_in[c];
                            const float *w4 = cw + static_cast<std::size_t>(c) * 4ULL;
                            const float acc = w4[0] * cs0[c] + w4[1] * cs1[c] + w4[2] * cs2[c] + w4[3] * cur + cb[c];
                            cs0[c] = cs1[c]; cs1[c] = cs2[c]; cs2[c] = cur;
                            xBC_cur[c] = silu_f32(acc);
                        }

                        // 4a. Parallel SSM over 64 heads (22/21/21 balanced on 3T, 16x4 on 4T)
                        #pragma omp for schedule(static)
                        for (int h = 0; h < n_shead; ++h) {
                            const int g = h / heads_per_group;
                            const float dt = softplus_f32(dt_in[h] + L.ssm_dt_b[h]);
                            const float dA = std::exp(dt * L.ssm_a[h]);
                            const float D_skip = L.ssm_d[h];
                            const __m256 vdA = _mm256_set1_ps(dA);
                            const float *Bg = B_ssm + g * d_state;
                            const float *Cg = C_ssm + g * d_state;
                            const float *xh = x_ssm + h * s_hdim;
                            const float *zh = z_ptr + h * s_hdim;
                            float *yh = ssm_y.data() + h * s_hdim;
                            uint16_t *Sh = S_layer + static_cast<std::size_t>(h) * s_hdim * d_state;

                            for (int p = 0; p < s_hdim; ++p) {
                                const float xp = xh[p];
                                const __m256 vdtx = _mm256_set1_ps(dt * xp);
                                uint16_t *Sp = Sh + static_cast<std::size_t>(p) * d_state;
                                __m256 vdot = _mm256_setzero_ps();
                                for (int n = 0; n < d_state; n += 8) {
                                    const __m256 prev = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Sp + n)));
                                    const __m256 sv = _mm256_fmadd_ps(vdtx, _mm256_loadu_ps(Bg + n), _mm256_mul_ps(vdA, prev));
                                    _mm_storeu_si128(reinterpret_cast<__m128i *>(Sp + n), _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT));
                                    vdot = _mm256_fmadd_ps(sv, _mm256_loadu_ps(Cg + n), vdot);
                                }
                                const float y_val = hsum256_ps(vdot) + D_skip * xp;
                                yh[p] = silu_f32(zh[p]) * y_val;
                            }
                        }

                        // 4b. Parallel grouped RMSNorm(512) + LUT prep(8x64)
                        #pragma omp for schedule(static)
                        for (int g = 0; g < n_group; ++g) {
                            rms_norm_avx2(ssm_y.data() + g * g_dim, L.ssm_norm.data() + g * g_dim,
                                          ssm_y.data() + g * g_dim, g_dim, hp.rms_eps);
                            prepare_veclut_act_range(ssm_y.data(), g * (g_dim / 64), (g + 1) * (g_dim / 64), act_dinner);
                        }

                        // 5. ssm_out GEMV (2688 x 4096) + fused residual add
                        #pragma omp for schedule(static)
                        for (int t = 0; t < nt_out; ++t) {
                            float tmp[32];
                            gemv_veclut_q2_1t_tile(
                                L.ssm_out_lut.idx + static_cast<std::size_t>(t) * ng_out * 512ULL,
                                L.ssm_out_lut.sc  + static_cast<std::size_t>(t) * ng_out * 32ULL,
                                act_dinner, ng_out, tmp);
                            const int r0 = t * 32;
                            const int nr = std::min(32, L.ssm_out_lut.M - r0);
                            for (int r = 0; r < nr; ++r) h_cur[r0 + r] += tmp[r];
                        }
                    }
                } else {
                    gemv_q2_0_f32_exact(L.ssm_in_raw, x_norm.data(), zxBCdt.data(), d_in_proj, D, num_threads);
                    for (int c = 0; c < xbc_dim; ++c) {
                        const float cur = xbc_in[c];
                        const float *w4 = cw + static_cast<std::size_t>(c) * 4ULL;
                        const float acc = w4[0] * cs0[c] + w4[1] * cs1[c] + w4[2] * cs2[c] + w4[3] * cur + cb[c];
                        cs0[c] = cs1[c]; cs1[c] = cs2[c]; cs2[c] = cur;
                        xBC_cur[c] = silu_f32(acc);
                    }
                    #pragma omp parallel for schedule(static) num_threads(num_threads)
                    for (int h = 0; h < n_shead; ++h) {
                        const int g = h / heads_per_group;
                        const float dt = softplus_f32(dt_in[h] + L.ssm_dt_b[h]);
                        const float dA = std::exp(dt * L.ssm_a[h]);
                        const float D_skip = L.ssm_d[h];
                        const __m256 vdA = _mm256_set1_ps(dA);
                        const float *Bg = B_ssm + g * d_state;
                        const float *Cg = C_ssm + g * d_state;
                        const float *xh = x_ssm + h * s_hdim;
                        const float *zh = z_ptr + h * s_hdim;
                        float *yh = ssm_y.data() + h * s_hdim;
                        uint16_t *Sh = S_layer + static_cast<std::size_t>(h) * s_hdim * d_state;
                        for (int p = 0; p < s_hdim; ++p) {
                            const float xp = xh[p];
                            const __m256 vdtx = _mm256_set1_ps(dt * xp);
                            uint16_t *Sp = Sh + static_cast<std::size_t>(p) * d_state;
                            __m256 vdot = _mm256_setzero_ps();
                            for (int n = 0; n < d_state; n += 8) {
                                const __m256 prev = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(Sp + n)));
                                const __m256 sv = _mm256_fmadd_ps(vdtx, _mm256_loadu_ps(Bg + n), _mm256_mul_ps(vdA, prev));
                                _mm_storeu_si128(reinterpret_cast<__m128i *>(Sp + n), _mm256_cvtps_ph(sv, _MM_FROUND_TO_NEAREST_INT));
                                vdot = _mm256_fmadd_ps(sv, _mm256_loadu_ps(Cg + n), vdot);
                            }
                            const float y_val = hsum256_ps(vdot) + D_skip * xp;
                            yh[p] = silu_f32(zh[p]) * y_val;
                        }
                    }
                    for (int g = 0; g < n_group; ++g) {
                        rms_norm_avx2(ssm_y.data() + g * g_dim, L.ssm_norm.data() + g * g_dim, ssm_y.data() + g * g_dim, g_dim, hp.rms_eps);
                    }
                    gemv_q2_0_f32_exact(L.ssm_out_raw, ssm_y.data(), blk_out.data(), D, d_inner, num_threads);
                    for (int i = 0; i < D; ++i) h_cur[i] += blk_out[i];
                }
                prof.mamba_ms += (now_ms() - tm0);

            } else if (L.kind == LayerKind::GQA) {
                const double ta0 = now_ms();
                const int q_dim = hp.n_head * hp.head_dim;
                const int kv_dim = 2 * hp.head_dim;
                float *kc = k_cache[static_cast<std::size_t>(L.gqa_idx)].data();
                float *vc = v_cache[static_cast<std::size_t>(L.gqa_idx)].data();
                const float scale = 1.0f / std::sqrt(static_cast<float>(hp.head_dim));
                const int n_att = pos + 1;

                if (use_veclut) {
                    act_dmodel.K = D;
                    act_dinner.K = q_dim;
                    const int ng_d = D / 64, nt_q = q_dim / 32, nt_kv = kv_dim / 32;
                    const int ng_q = q_dim / 64, nt_d = D / 32;
                    // Single OpenMP team for the entire GQA layer (parallel LUT + wq/wk/wv + attention + wo + residual)
                    #pragma omp parallel num_threads(num_threads)
                    {
                        #pragma omp for schedule(static)
                        for (int g = 0; g < ng_d; ++g) prepare_veclut_act_range(x_norm.data(), g, g + 1, act_dmodel);

                        #pragma omp for schedule(static) nowait
                        for (int t = 0; t < nt_q; ++t) {
                            gemv_veclut_q2_1t_tile(L.wq_lut.idx + static_cast<std::size_t>(t) * ng_d * 512ULL,
                                                   L.wq_lut.sc  + static_cast<std::size_t>(t) * ng_d * 32ULL,
                                                   act_dmodel, ng_d, q_buf.data() + t * 32);
                        }
                        #pragma omp for schedule(static) nowait
                        for (int t = 0; t < nt_kv; ++t) {
                            gemv_veclut_q2_1t_tile(L.wk_lut.idx + static_cast<std::size_t>(t) * ng_d * 512ULL,
                                                   L.wk_lut.sc  + static_cast<std::size_t>(t) * ng_d * 32ULL,
                                                   act_dmodel, ng_d, kc + static_cast<std::size_t>(pos) * kv_dim + t * 32);
                        }
                        #pragma omp for schedule(static)
                        for (int t = 0; t < nt_kv; ++t) {
                            gemv_veclut_q2_1t_tile(L.wv_lut.idx + static_cast<std::size_t>(t) * ng_d * 512ULL,
                                                   L.wv_lut.sc  + static_cast<std::size_t>(t) * ng_d * 32ULL,
                                                   act_dmodel, ng_d, vc + static_cast<std::size_t>(pos) * kv_dim + t * 32);
                        }
                        // Implicit barrier above guarantees q_buf, kc[pos], and vc[pos] are ready before attention
                        gqa_grouped_flash_in_parallel(q_buf.data(), kc, vc, attn_out.data(),
                                                      hp.n_head, 2, hp.head_dim, n_att, scale,
                                                      thr_gqa_o, thr_gqa_m, thr_gqa_l);
                        #pragma omp for schedule(static)
                        for (int g = 0; g < ng_q; ++g) prepare_veclut_act_range(attn_out.data(), g, g + 1, act_dinner);
                        #pragma omp for schedule(static)
                        for (int t = 0; t < nt_d; ++t) {
                            float tmp[32];
                            gemv_veclut_q2_1t_tile(L.wo_lut.idx + static_cast<std::size_t>(t) * ng_q * 512ULL,
                                                   L.wo_lut.sc  + static_cast<std::size_t>(t) * ng_q * 32ULL,
                                                   act_dinner, ng_q, tmp);
                            const int r0 = t * 32;
                            for (int r = 0; r < 32; ++r) h_cur[r0 + r] += tmp[r];
                        }
                    }
                } else {
                    gemv_q2_0_f32_exact(L.wq_raw, x_norm.data(), q_buf.data(), q_dim,  D, num_threads);
                    gemv_q2_0_f32_exact(L.wk_raw, x_norm.data(), k_buf.data(), kv_dim, D, 1);
                    gemv_q2_0_f32_exact(L.wv_raw, x_norm.data(), v_buf.data(), kv_dim, D, 1);
                    std::memcpy(kc + static_cast<std::size_t>(pos) * kv_dim, k_buf.data(), kv_dim * sizeof(float));
                    std::memcpy(vc + static_cast<std::size_t>(pos) * kv_dim, v_buf.data(), kv_dim * sizeof(float));
                    #pragma omp parallel for schedule(static) num_threads(num_threads)
                    for (int hq = 0; hq < hp.n_head; ++hq) {
                        const int tid = omp_get_thread_num();
                        const int hkv = hq / (hp.n_head / 2);
                        const float *qh = q_buf.data() + hq * hp.head_dim;
                        float *oh = attn_out.data() + hq * hp.head_dim;
                        float *sc = thr_gqa_sc[static_cast<std::size_t>(tid)].data();
                        float mx = -1e30f;
                        for (int t = 0; t < n_att; ++t) {
                            const float *kt = kc + static_cast<std::size_t>(t) * kv_dim + hkv * hp.head_dim;
                            __m256 vd = _mm256_setzero_ps();
                            for (int d = 0; d < hp.head_dim; d += 8) vd = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kt + d), vd);
                            sc[t] = hsum256_ps(vd) * scale;
                            if (sc[t] > mx) mx = sc[t];
                        }
                        float se = 0.0f;
                        for (int t = 0; t < n_att; ++t) { sc[t] = std::exp(sc[t] - mx); se += sc[t]; }
                        const float inv = 1.0f / se;
                        std::memset(oh, 0, hp.head_dim * sizeof(float));
                        for (int t = 0; t < n_att; ++t) {
                            const __m256 vp = _mm256_set1_ps(sc[t] * inv);
                            const float *vt = vc + static_cast<std::size_t>(t) * kv_dim + hkv * hp.head_dim;
                            for (int d = 0; d < hp.head_dim; d += 8) {
                                _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(vt + d), _mm256_loadu_ps(oh + d)));
                            }
                        }
                    }
                    gemv_q2_0_f32_exact(L.wo_raw, attn_out.data(), blk_out.data(), D, q_dim, num_threads);
                    for (int i = 0; i < D; ++i) h_cur[i] += blk_out[i];
                }
                prof.gqa_ms += (now_ms() - ta0);

            } else { // MOE (Opt #4: Tile-Balanced 1-Team MoE -> 0.0% imbalance on 3T and 4T!)
                const double te0 = now_ms();
                ActQ8_0 *xq_r = moe_xq_r.data();
                quantize_f32_to_q8_0(x_norm.data(), xq_r, D);
                const int nb_r = D / 32;
                float *probs = moe_probs.data();
                std::pair<float, int> *rank_arr = moe_rank_arr.data();
                const int K_USED = hp.n_experts_used; // 6
                int *top_e = moe_top_e.data();
                float *top_w = moe_top_w.data();
                const int n_jobs = 2 + K_USED;        // 8 equal 1856-dim jobs

                if (use_veclut) {
                    const VecLutQ2Mat *up_mats[8];
                    const VecLutQ2Mat *dn_mats[8];
                    float job_w[8];
                    act_dmodel.K = D;
                    const int ng_d  = D / 64;          // 42
                    const int nt_up = hp.ffn_exp / 32; // 58 (1856/32)
                    const int ng_dn = hp.ffn_exp / 64; // 29 (1856/64)
                    const int nt_dn = D / 32;          // 84 (2688/32 -> 28x3 on 3T, 21x4 on 4T!)
                    const int tot_up_tiles = n_jobs * nt_up; // 464
                    const int tot_mid_grps = n_jobs * ng_dn; // 232

                    #pragma omp parallel num_threads(num_threads) if (num_threads > 1)
                    {
                        // 1a) Parallel Q8_0 router (128 rows)
                        #pragma omp for schedule(static)
                        for (int e = 0; e < hp.n_experts; ++e) {
                            const float p = sigmoid_f32(vec_dot_q8_0_avx2(L.router_q8.data() + static_cast<std::size_t>(e) * nb_r, xq_r, D));
                            probs[e] = p;
                            rank_arr[e] = {p + L.exp_probs_b[e], e};
                        }
                        // 1b) Parallel LUT prep for x_norm (42 groups)
                        #pragma omp for schedule(static)
                        for (int g = 0; g < ng_d; ++g) {
                            prepare_veclut_act_range(x_norm.data(), g, g + 1, act_dmodel);
                        }
                        #pragma omp single
                        {
                            std::partial_sort(rank_arr, rank_arr + K_USED, rank_arr + hp.n_experts,
                                              [](const auto &a, const auto &b) { return a.first > b.first; });
                            float wsum = 0.0f;
                            for (int k = 0; k < K_USED; ++k) { top_e[k] = rank_arr[k].second; top_w[k] = probs[top_e[k]]; wsum += top_w[k]; }
                            const float wscale = (hp.expert_weights_norm && wsum > 1e-12f) ? (hp.expert_weights_scale / wsum) : hp.expert_weights_scale;
                            for (int k = 0; k < K_USED; ++k) top_w[k] *= wscale;
                            up_mats[0] = &L.sh_up_lut[0]; dn_mats[0] = &L.sh_dn_lut[0]; job_w[0] = 1.0f;
                            up_mats[1] = &L.sh_up_lut[1]; dn_mats[1] = &L.sh_dn_lut[1]; job_w[1] = 1.0f;
                            for (int k = 0; k < K_USED; ++k) {
                                up_mats[2 + k] = &L.exp_up_lut[top_e[k]];
                                dn_mats[2 + k] = &L.exp_dn_lut[top_e[k]];
                                job_w[2 + k]   = top_w[k];
                            }
                        }

                        // 2) Tile-balanced UP + ReLU^2 across all 8 jobs (464 tiles -> 155/155/154 on 3T!)
                        #pragma omp for schedule(static)
                        for (int idx = 0; idx < tot_up_tiles; ++idx) {
                            const int ji = idx / nt_up;
                            const int t  = idx % nt_up;
                            const auto &Mup = *up_mats[ji];
                            float tmp[32];
                            gemv_veclut_q2_1t_tile(
                                Mup.idx + static_cast<std::size_t>(t) * ng_d * 512ULL,
                                Mup.sc  + static_cast<std::size_t>(t) * ng_d * 32ULL,
                                act_dmodel, ng_d, tmp);
                            float *dst = moe_mid[ji].data() + t * 32;
                            for (int r = 0; r < 32; ++r) {
                                const float v = std::max(0.0f, tmp[r]);
                                dst[r] = v * v;
                            }
                        }

                        // 3) Parallel LUT prep for all 8 mid vectors (232 groups -> 78/77/77 on 3T!)
                        #pragma omp for schedule(static)
                        for (int idx = 0; idx < tot_mid_grps; ++idx) {
                            const int ji = idx / ng_dn;
                            const int g  = idx % ng_dn;
                            prepare_veclut_act_range(moe_mid[ji].data(), g, g + 1, moe_act[ji]);
                        }

                        // 4) Tile-balanced DOWN + deterministic weighted residual (84 tiles -> 28/28/28 on 3T, 21x4 on 4T!)
                        #pragma omp for schedule(static)
                        for (int t = 0; t < nt_dn; ++t) {
                            float acc[32]{};
                            for (int ji = 0; ji < n_jobs; ++ji) {
                                const auto &Mdn = *dn_mats[ji];
                                float tmp[32];
                                gemv_veclut_q2_1t_tile(
                                    Mdn.idx + static_cast<std::size_t>(t) * ng_dn * 512ULL,
                                    Mdn.sc  + static_cast<std::size_t>(t) * ng_dn * 32ULL,
                                    moe_act[ji], ng_dn, tmp);
                                const float w = job_w[ji];
                                for (int r = 0; r < 32; ++r) acc[r] += w * tmp[r];
                            }
                            const int r0 = t * 32;
                            for (int r = 0; r < 32; ++r) h_cur[r0 + r] += acc[r];
                        }
                    }
                } else {
                    float *exp_out = moe_exp_out.data();
                    const std::size_t d_sz = static_cast<std::size_t>(D);
                    #pragma omp parallel num_threads(num_threads) if (num_threads > 1)
                    {
                        const int tid = omp_get_thread_num();
                        #pragma omp for schedule(static)
                        for (int e = 0; e < hp.n_experts; ++e) {
                            const float p = sigmoid_f32(vec_dot_q8_0_avx2(L.router_q8.data() + static_cast<std::size_t>(e) * nb_r, xq_r, D));
                            probs[e] = p;
                            rank_arr[e] = {p + L.exp_probs_b[e], e};
                        }
                        #pragma omp single
                        {
                            std::partial_sort(rank_arr, rank_arr + K_USED, rank_arr + hp.n_experts,
                                              [](const auto &a, const auto &b) { return a.first > b.first; });
                            float wsum = 0.0f;
                            for (int k = 0; k < K_USED; ++k) { top_e[k] = rank_arr[k].second; top_w[k] = probs[top_e[k]]; wsum += top_w[k]; }
                            const float wscale = (hp.expert_weights_norm && wsum > 1e-12f) ? (hp.expert_weights_scale / wsum) : hp.expert_weights_scale;
                            for (int k = 0; k < K_USED; ++k) top_w[k] *= wscale;
                        }
                        float *mid = thr_mid[static_cast<std::size_t>(tid)].data();
                        #pragma omp for schedule(dynamic, 1)
                        for (int ji = 0; ji < n_jobs; ++ji) {
                            if (ji == 0) {
                                gemv_q2_0_f32_exact(L.sh_up_raw, x_norm.data(), mid, hp.ffn_shexp, D, 1);
                                for (int i = 0; i < hp.ffn_shexp; ++i) { const float v = std::max(0.0f, mid[i]); mid[i] = v * v; }
                                gemv_q2_0_f32_exact(L.sh_dn_raw, mid, exp_out, D, hp.ffn_shexp, 1);
                                std::memset(exp_out + d_sz, 0, d_sz * sizeof(float));
                            } else if (ji >= 2) {
                                const int eid = top_e[ji - 2];
                                gemv_q2_0_f32_exact(L.exps_up_raw + static_cast<std::size_t>(eid) * L.exp_up_stride, x_norm.data(), mid, hp.ffn_exp, D, 1);
                                for (int i = 0; i < hp.ffn_exp; ++i) { const float v = std::max(0.0f, mid[i]); mid[i] = v * v; }
                                gemv_q2_0_f32_exact(L.exps_dn_raw + static_cast<std::size_t>(eid) * L.exp_dn_stride, mid, exp_out + static_cast<std::size_t>(ji) * d_sz, D, hp.ffn_exp, 1);
                            }
                        }
                    }
                    for (int i = 0; i < D; ++i) {
                        float acc = exp_out[i] + exp_out[d_sz + static_cast<std::size_t>(i)];
                        for (int k = 0; k < K_USED; ++k) acc += top_w[k] * exp_out[static_cast<std::size_t>(k + 2) * d_sz + static_cast<std::size_t>(i)];
                        h_cur[i] += acc;
                    }
                }
                prof.moe_ms += (now_ms() - te0);
            }
        }

        int32_t next_id = 0;
        if (compute_logits) {
            const double tl0 = now_ms();
            rms_norm_avx2(h_cur.data(), output_norm.data(), x_norm.data(), D, hp.rms_eps);
            if (use_sieve && lm_sieve.ready) {
                next_id = lm_sieve.score_and_argmax(output_ptr, x_norm.data(), logits.data(), sieve_k, num_threads);
            } else {
                std::vector<ActQ8_0> xq(static_cast<std::size_t>(D / 32));
                quantize_f32_to_q8_0(x_norm.data(), xq.data(), D);
                const std::size_t rb = static_cast<std::size_t>(D / 32) * sizeof(BlockQ8_0);
                #pragma omp parallel for schedule(static) num_threads(num_threads)
                for (int v = 0; v < hp.vocab_size; ++v) {
                    logits[v] = vec_dot_q8_0_avx2(reinterpret_cast<const BlockQ8_0 *>(output_ptr + static_cast<std::size_t>(v) * rb), xq.data(), D);
                }
                float bv = logits[0]; next_id = 0;
                for (int v = 1; v < hp.vocab_size; ++v) if (logits[v] > bv) { bv = logits[v]; next_id = v; }
            }
            prof.lm_ms += (now_ms() - tl0);
        }
        prof.total_ms += (now_ms() - t_all0);
        return next_id;
    }

    void step_prefill_batch(const int32_t *toks, int n_toks, int pos0, StepProfile &prof) {
        for (int i = 0; i < n_toks; ++i) {
            step_token(toks[i], pos0 + i, prof, false);
        }
    }
};

} // namespace nem

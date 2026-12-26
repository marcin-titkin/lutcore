// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// Native 24-Layer Maple-Preview (20B-A1B Ternary MoE) Runtime for Intel N100
// Architecture: 3:1 SWA-512 (partial NeoX RoPE 64/128) : Global Attention (NoPE),
//               per-head QK-Norm, 256-expert Top-8 MoE with Clamp-7 SwiGLU,
//               TQ2_0 ternary weights (2.000 bpw per-row Vec-LUT), F16 embd, Q4_K lm_head + 1-Bit Sieve.

#include "kernel_tq2_q4k.hpp"
#include "lutp_cache.hpp"
#include "nemotron_runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <sys/mman.h>
#include <vector>

namespace nem {

// Fast F16C store: converts n (multiple of 8) FP32 values to FP16.
inline void f32_to_f16_vec(const float *src, uint16_t *dst, int n) noexcept {
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = f32_to_f16(src[i]);
}

// Fast inline exp(x) for x <= 0 (range-reduced degree-4 polynomial, max rel err < 1e-6).
inline float fast_exp_neg(float x) noexcept {
    if (std::isnan(x) || x < -87.3f) return 0.0f;
    if (x >= 0.0f) return (x == 0.0f) ? 1.0f : std::exp(x);
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;
    const float fx = x * LOG2E;
    const float z = std::floor(fx + 0.5f);
    const float r = x - z * LN2;
    const float p = (((0.041666668f * r + 0.16666667f) * r + 0.5f) * r + 1.0f) * r + 1.0f;
    const int32_t e = (static_cast<int32_t>(z) + 127) << 23;
    float pow2 = 0.0f;
    std::memcpy(&pow2, &e, sizeof(pow2));
    return p * pow2;
}

struct MapleLayer {
    bool is_swa = false;
    float swiglu_clamp = 7.0f;

    std::vector<float> attn_norm;   // [d_model]
    std::vector<float> attn_q_norm; // [head_dim]
    std::vector<float> attn_k_norm; // [head_dim]
    std::vector<float> ffn_norm;    // [d_model]

    // Single 2 MiB-aligned MADV_HUGEPAGE arena holding all Vec-LUT attention + MoE weights & scales
    HugepageArena weight_arena;

    // Attention TQ2_0 weights (raw pointers for --exact-f32, non-owning Vec-LUT views into weight_arena)
    const uint8_t *wq_raw = nullptr, *wk_raw = nullptr, *wv_raw = nullptr, *wo_raw = nullptr;
    VecLutTQ2Mat wq_lut, wk_lut, wv_lut, wo_lut;

    // Router: Q8_0 for fast path (13.4 MB total vs 50.3 MB F32), F32 for --exact-f32
    std::vector<BlockQ8_0> router_q8;
    std::vector<float>     router_f32;

    // MoE Top-8 / 256 experts (gate, up, down)
    const uint8_t *exps_gate_raw = nullptr, *exps_up_raw = nullptr, *exps_down_raw = nullptr;
    std::size_t exp_gate_stride = 0, exp_up_stride = 0, exp_down_stride = 0;
    std::vector<VecLutTQ2Mat> exp_gate_lut, exp_up_lut, exp_down_lut;

    // Head-major FP16 KV cache: [n_head_kv][kv_cap][head_dim] -> 100% contiguous per KV head!
    int kv_cap = 0;
    int kv_head_dim = 0;
    std::vector<uint16_t> k_cache; // [n_head_kv * kv_cap * head_dim] FP16
    std::vector<uint16_t> v_cache; // [n_head_kv * kv_cap * head_dim] FP16

    inline uint16_t *k_ptr(int hkv, int slot) noexcept {
        return k_cache.data() + (static_cast<std::size_t>(hkv) * kv_cap + slot) * kv_head_dim;
    }
    inline const uint16_t *k_ptr(int hkv, int slot) const noexcept {
        return k_cache.data() + (static_cast<std::size_t>(hkv) * kv_cap + slot) * kv_head_dim;
    }
    inline uint16_t *v_ptr(int hkv, int slot) noexcept {
        return v_cache.data() + (static_cast<std::size_t>(hkv) * kv_cap + slot) * kv_head_dim;
    }
    inline const uint16_t *v_ptr(int hkv, int slot) const noexcept {
        return v_cache.data() + (static_cast<std::size_t>(hkv) * kv_cap + slot) * kv_head_dim;
    }
};

class MapleRuntime {
public:
    GgufFile gguf;
    LutpFile lutp;
    uint64_t gguf_src_size = 0;
    uint64_t gguf_src_fp = 0;
    bool loaded_from_lutp = false;
    std::vector<MapleLayer> layers;
    std::vector<uint16_t> token_embd_ram; // [vocab_size * d_model] F16 in RAM
    std::vector<uint8_t>  output_q4k_ram; // [vocab_size * (d_model/256) * 144] Q4_K in RAM
    std::vector<float>    output_norm;    // [d_model] F32
    LmHead1BitSieveQ4K    lm_sieve;

    std::vector<float> rope_inv_freq; // [rope_dim / 2]
    std::vector<float> rope_cos_buf;  // [rope_dim / 2] (persistent scratch, no 64-elem stack limit)
    std::vector<float> rope_sin_buf;  // [rope_dim / 2]

    bool use_veclut = true;
    bool use_sieve = true;
    int  sieve_k = 1024;
    int  n_threads = 3;
    int  max_seq = 2048;

    // Persistent scratch buffers (0 heap allocations during step_token)
    std::vector<float> x, xn, q_buf, k_buf, v_buf, attn_out;
    std::vector<float> router_logits, router_probs;
    std::vector<float> exp_gate, exp_up, exp_h, exp_out_exact;
    std::vector<float> logits;
    VecLutAct act_d;
    std::vector<VecLutAct> act_exp; // [n_experts_used] for K=ffn_exp
    std::vector<ActQ8_0> xq_r;
    // Persistent FlashDecoding scratch buffers (avoids ~131 KB stack frames in step_token)
    std::vector<float> fd_m_buf, fd_l_buf, fd_o_buf, sc_blk_buf;

    void save_lutp(const std::string &cache_path) const {
        if (!use_veclut || layers.empty() || gguf_src_size == 0) {
            throw std::runtime_error("MapleRuntime::save_lutp: runtime must be loaded in Vec-LUT mode");
        }
        const auto &hp = gguf.hp;
        const int n_exp = hp.n_experts;
        const std::size_t n_flags = 4ULL + 3ULL * static_cast<std::size_t>(n_exp);

        LutpHeader hdr{};
        hdr.arch_id = LUTP_ARCH_MAPLE;
        hdr.gguf_size = gguf_src_size;
        hdr.gguf_fingerprint = gguf_src_fp;
        hdr.n_layers = static_cast<uint32_t>(hp.n_layers);
        hdr.d_model = static_cast<uint32_t>(hp.d_model);
        hdr.vocab_size = static_cast<uint32_t>(hp.vocab_size);
        hdr.n_head = static_cast<uint32_t>(hp.n_head);
        hdr.n_head_kv = static_cast<uint32_t>(hp.n_head_kv);
        hdr.head_dim = static_cast<uint32_t>(hp.head_dim);
        hdr.ffn_exp = static_cast<uint32_t>(hp.ffn_exp);
        hdr.n_experts = static_cast<uint32_t>(hp.n_experts);
        hdr.n_experts_used = static_cast<uint32_t>(hp.n_experts_used);
        hdr.rope_dim = static_cast<uint32_t>(hp.rope_dim);
        hdr.flags = lm_sieve.ready ? LUTP_FLAG_HAS_SIEVE : 0u;

        std::vector<LutpWriteBlob> items;
        items.reserve(5ULL + 2ULL * layers.size());
        items.push_back({LutpBlobKind::TOKEN_EMBD_F16, 0, token_embd_ram.data(),
                         token_embd_ram.size() * sizeof(uint16_t), 64ULL});
        items.push_back({LutpBlobKind::OUTPUT_NORM_F32, 0, output_norm.data(),
                         output_norm.size() * sizeof(float), 64ULL});
        items.push_back({LutpBlobKind::OUTPUT_Q4K, 0, output_q4k_ram.data(),
                         output_q4k_ram.size(), 64ULL});
        if (lm_sieve.ready) {
            items.push_back({LutpBlobKind::SIEVE_BITS, 0, lm_sieve.bits.data(),
                             lm_sieve.bits.size() * sizeof(uint64_t), 64ULL});
            items.push_back({LutpBlobKind::SIEVE_NORMS, 0, lm_sieve.norms.data(),
                             lm_sieve.norms.size() * sizeof(float), 64ULL});
        }

        std::vector<std::vector<uint8_t>> layer_metas(layers.size());
        for (std::size_t l = 0; l < layers.size(); ++l) {
            const auto &L = layers[l];
            const std::size_t an_b = L.attn_norm.size() * sizeof(float);
            const std::size_t qn_b = L.attn_q_norm.size() * sizeof(float);
            const std::size_t kn_b = L.attn_k_norm.size() * sizeof(float);
            const std::size_t fn_b = L.ffn_norm.size() * sizeof(float);
            const std::size_t rt_b = L.router_q8.size() * sizeof(BlockQ8_0);
            auto &meta = layer_metas[l];
            meta.resize(an_b + qn_b + kn_b + fn_b + rt_b + n_flags);
            std::size_t off = 0;
            auto put = [&](const void *src, std::size_t n) {
                if (n > 0) std::memcpy(meta.data() + off, src, n);
                off += n;
            };
            put(L.attn_norm.data(), an_b);
            put(L.attn_q_norm.data(), qn_b);
            put(L.attn_k_norm.data(), kn_b);
            put(L.ffn_norm.data(), fn_b);
            put(L.router_q8.data(), rt_b);
            meta[off++] = L.wq_lut.per_row_scale ? 1 : 0;
            meta[off++] = L.wk_lut.per_row_scale ? 1 : 0;
            meta[off++] = L.wv_lut.per_row_scale ? 1 : 0;
            meta[off++] = L.wo_lut.per_row_scale ? 1 : 0;
            for (int e = 0; e < n_exp; ++e) meta[off++] = L.exp_gate_lut[static_cast<std::size_t>(e)].per_row_scale ? 1 : 0;
            for (int e = 0; e < n_exp; ++e) meta[off++] = L.exp_up_lut[static_cast<std::size_t>(e)].per_row_scale ? 1 : 0;
            for (int e = 0; e < n_exp; ++e) meta[off++] = L.exp_down_lut[static_cast<std::size_t>(e)].per_row_scale ? 1 : 0;

            items.push_back({LutpBlobKind::LAYER_META, static_cast<uint32_t>(l),
                             meta.data(), meta.size(), 64ULL});

            const uint8_t *arena_ptr = L.weight_arena.base;
            std::size_t arena_sz = L.weight_arena.used;
            if (!arena_ptr && loaded_from_lutp) {
                const LutpBlobDesc *ab = lutp.find_blob(LutpBlobKind::LAYER_ARENA, static_cast<uint32_t>(l));
                if (!ab) throw std::runtime_error("MapleRuntime::save_lutp: missing mapped arena blob");
                arena_ptr = lutp.mapped + ab->offset;
                arena_sz = static_cast<std::size_t>(ab->size);
            }
            const std::size_t arena_align = (arena_sz >= (2ULL << 20)) ? (2ULL << 20) : 64ULL;
            items.push_back({LutpBlobKind::LAYER_ARENA, static_cast<uint32_t>(l),
                             arena_ptr, arena_sz, arena_align});
        }
        write_lutp_atomic(cache_path, hdr, items);
    }

    void init_rope_and_scratch() {
        const auto &hp = gguf.hp;
        const int q_dim  = hp.n_head * hp.head_dim;
        const int kv_dim = hp.n_head_kv * hp.head_dim;

        rope_inv_freq.resize(static_cast<std::size_t>(hp.rope_dim / 2));
        rope_cos_buf.assign(static_cast<std::size_t>(hp.rope_dim / 2), 1.0f);
        rope_sin_buf.assign(static_cast<std::size_t>(hp.rope_dim / 2), 0.0f);
        for (int d = 0; d < hp.rope_dim / 2; ++d) {
            rope_inv_freq[static_cast<std::size_t>(d)] =
                1.0f / std::pow(hp.rope_freq_base, (2.0f * d) / static_cast<float>(hp.rope_dim));
        }

        x.assign(static_cast<std::size_t>(hp.d_model), 0.0f);
        xn.assign(static_cast<std::size_t>(hp.d_model), 0.0f);
        q_buf.assign(static_cast<std::size_t>(q_dim), 0.0f);
        k_buf.assign(static_cast<std::size_t>(kv_dim), 0.0f);
        v_buf.assign(static_cast<std::size_t>(kv_dim), 0.0f);
        attn_out.assign(static_cast<std::size_t>(q_dim), 0.0f);
        router_logits.assign(static_cast<std::size_t>(hp.n_experts), 0.0f);
        router_probs.assign(static_cast<std::size_t>(hp.n_experts), 0.0f);
        exp_gate.assign(static_cast<std::size_t>(hp.n_experts_used) * hp.ffn_exp, 0.0f);
        exp_up.assign(static_cast<std::size_t>(hp.n_experts_used) * hp.ffn_exp, 0.0f);
        exp_h.assign(static_cast<std::size_t>(hp.n_experts_used) * hp.ffn_exp, 0.0f);
        exp_out_exact.assign(static_cast<std::size_t>(hp.d_model), 0.0f);
        fd_m_buf.assign(16ULL * 16ULL, 0.0f);
        fd_l_buf.assign(16ULL * 16ULL, 0.0f);
        fd_o_buf.assign(16ULL * 16ULL * 128ULL, 0.0f);
        sc_blk_buf.assign(16ULL * 8ULL * 256ULL, 0.0f);
        logits.assign(static_cast<std::size_t>(hp.vocab_size), 0.0f);
        const int max_d_k = std::max(hp.d_model, q_dim);
        act_d.K = max_d_k;
        act_d.lut.assign(static_cast<std::size_t>(max_d_k / 64) * 512ULL, 0);
        act_d.x_sc.assign(static_cast<std::size_t>(max_d_k / 64), 0.0f);
        act_exp.resize(static_cast<std::size_t>(hp.n_experts_used));
        for (int k = 0; k < hp.n_experts_used; ++k) {
            act_exp[static_cast<std::size_t>(k)].K = hp.ffn_exp;
            act_exp[static_cast<std::size_t>(k)].lut.assign(static_cast<std::size_t>(hp.ffn_exp / 64) * 512ULL, 0);
            act_exp[static_cast<std::size_t>(k)].x_sc.assign(static_cast<std::size_t>(hp.ffn_exp / 64), 0.0f);
        }
        xq_r.resize(static_cast<std::size_t>(hp.d_model / 32));
    }

    bool try_load_from_lutp(const std::string &cache_path, double t0) {
        const auto &hp = gguf.hp;
        const int q_dim  = hp.n_head * hp.head_dim;
        const int kv_dim = hp.n_head_kv * hp.head_dim;
        try {
            lutp.open_and_validate(cache_path, gguf_src_size, gguf_src_fp);
            const auto &h = lutp.hdr;
            if (h.arch_id != LUTP_ARCH_MAPLE ||
                h.n_layers != static_cast<uint32_t>(hp.n_layers) ||
                h.d_model != static_cast<uint32_t>(hp.d_model) ||
                h.vocab_size != static_cast<uint32_t>(hp.vocab_size) ||
                h.n_head != static_cast<uint32_t>(hp.n_head) ||
                h.n_head_kv != static_cast<uint32_t>(hp.n_head_kv) ||
                h.head_dim != static_cast<uint32_t>(hp.head_dim) ||
                h.ffn_exp != static_cast<uint32_t>(hp.ffn_exp) ||
                h.n_experts != static_cast<uint32_t>(hp.n_experts) ||
                h.n_experts_used != static_cast<uint32_t>(hp.n_experts_used) ||
                h.rope_dim != static_cast<uint32_t>(hp.rope_dim)) {
                throw std::runtime_error("geometry mismatch");
            }
            if (use_sieve && ((h.flags & LUTP_FLAG_HAS_SIEVE) == 0u)) {
                throw std::runtime_error("cache built without 1-bit sieve");
            }

            const std::size_t emb_elems = static_cast<std::size_t>(hp.vocab_size) * hp.d_model;
            const std::size_t emb_bytes = emb_elems * sizeof(uint16_t);
            token_embd_ram.resize(emb_elems);
            std::memcpy(token_embd_ram.data(), lutp.blob_ptr(LutpBlobKind::TOKEN_EMBD_F16, 0, emb_bytes), emb_bytes);

            const std::size_t on_bytes = static_cast<std::size_t>(hp.d_model) * sizeof(float);
            output_norm.resize(static_cast<std::size_t>(hp.d_model));
            std::memcpy(output_norm.data(), lutp.blob_ptr(LutpBlobKind::OUTPUT_NORM_F32, 0, on_bytes), on_bytes);

            const std::size_t out_bytes = static_cast<std::size_t>(hp.vocab_size) *
                                          static_cast<std::size_t>(hp.d_model / 256) * sizeof(BlockQ4_K);
            output_q4k_ram.resize(out_bytes);
            std::memcpy(output_q4k_ram.data(), lutp.blob_ptr(LutpBlobKind::OUTPUT_Q4K, 0, out_bytes), out_bytes);

            if (use_sieve) {
                lm_sieve.V = hp.vocab_size;
                lm_sieve.K = hp.d_model;
                lm_sieve.words = hp.d_model / 64;
                const std::size_t sb_bytes = static_cast<std::size_t>(lm_sieve.V) * lm_sieve.words * sizeof(uint64_t);
                const std::size_t sn_bytes = static_cast<std::size_t>(lm_sieve.V) * sizeof(float);
                lm_sieve.bits.resize(static_cast<std::size_t>(lm_sieve.V) * lm_sieve.words);
                lm_sieve.norms.resize(static_cast<std::size_t>(lm_sieve.V));
                std::memcpy(lm_sieve.bits.data(), lutp.blob_ptr(LutpBlobKind::SIEVE_BITS, 0, sb_bytes), sb_bytes);
                std::memcpy(lm_sieve.norms.data(), lutp.blob_ptr(LutpBlobKind::SIEVE_NORMS, 0, sn_bytes), sn_bytes);
                lm_sieve.ready = true;
            }

            layers.clear();
            layers.resize(static_cast<std::size_t>(hp.n_layers));
            const int swa_win = (hp.sliding_window > 0) ? hp.sliding_window : max_seq;
            const int n_swa_cnt = static_cast<int>(std::count(hp.sliding_window_pattern.begin(),
                                                              hp.sliding_window_pattern.end(), uint8_t(1)));
            const std::size_t an_b = static_cast<std::size_t>(hp.d_model) * sizeof(float);
            const std::size_t qn_b = static_cast<std::size_t>(hp.head_dim) * sizeof(float);
            const std::size_t kn_b = static_cast<std::size_t>(hp.head_dim) * sizeof(float);
            const std::size_t fn_b = static_cast<std::size_t>(hp.d_model) * sizeof(float);
            const std::size_t rt_cnt = static_cast<std::size_t>(hp.n_experts) * (hp.d_model / 32);
            const std::size_t rt_b = rt_cnt * sizeof(BlockQ8_0);
            const std::size_t n_flags = 4ULL + 3ULL * static_cast<std::size_t>(hp.n_experts);
            const std::size_t meta_sz = an_b + qn_b + kn_b + fn_b + rt_b + n_flags;

            std::size_t total_mmap_arena = 0;
            for (int l = 0; l < hp.n_layers; ++l) {
                auto &L = layers[static_cast<std::size_t>(l)];
                L.is_swa = (static_cast<std::size_t>(l) < hp.sliding_window_pattern.size())
                               ? (hp.sliding_window_pattern[static_cast<std::size_t>(l)] != 0) : false;
                L.swiglu_clamp = (static_cast<std::size_t>(l) < hp.swiglu_clamp_exp.size())
                                     ? hp.swiglu_clamp_exp[static_cast<std::size_t>(l)] : 7.0f;

                const uint8_t *mp = lutp.blob_ptr(LutpBlobKind::LAYER_META, static_cast<uint32_t>(l), meta_sz);
                std::size_t off = 0;
                L.attn_norm.resize(static_cast<std::size_t>(hp.d_model));
                std::memcpy(L.attn_norm.data(), mp + off, an_b); off += an_b;
                L.attn_q_norm.resize(static_cast<std::size_t>(hp.head_dim));
                std::memcpy(L.attn_q_norm.data(), mp + off, qn_b); off += qn_b;
                L.attn_k_norm.resize(static_cast<std::size_t>(hp.head_dim));
                std::memcpy(L.attn_k_norm.data(), mp + off, kn_b); off += kn_b;
                L.ffn_norm.resize(static_cast<std::size_t>(hp.d_model));
                std::memcpy(L.ffn_norm.data(), mp + off, fn_b); off += fn_b;
                L.router_q8.resize(rt_cnt);
                std::memcpy(L.router_q8.data(), mp + off, rt_b); off += rt_b;

                const uint8_t *fl = mp + off;
                const bool pr_wq = fl[0] != 0, pr_wk = fl[1] != 0, pr_wv = fl[2] != 0, pr_wo = fl[3] != 0;
                const uint8_t *pr_gate = fl + 4;
                const uint8_t *pr_up   = pr_gate + hp.n_experts;
                const uint8_t *pr_down = pr_up   + hp.n_experts;

                auto mat_arena_bytes = [](int M, int K, bool pr) -> std::size_t {
                    return veclut_tq2_idx_bytes_aligned(M, K) + veclut_tq2_sc_bytes_aligned(M, K, pr);
                };
                std::size_t expected_arena = mat_arena_bytes(q_dim, hp.d_model, pr_wq) +
                                             mat_arena_bytes(kv_dim, hp.d_model, pr_wk) +
                                             mat_arena_bytes(kv_dim, hp.d_model, pr_wv) +
                                             mat_arena_bytes(hp.d_model, q_dim, pr_wo);
                for (int e = 0; e < hp.n_experts; ++e) {
                    expected_arena += mat_arena_bytes(hp.ffn_exp, hp.d_model, pr_gate[e] != 0);
                    expected_arena += mat_arena_bytes(hp.ffn_exp, hp.d_model, pr_up[e] != 0);
                    expected_arena += mat_arena_bytes(hp.d_model, hp.ffn_exp, pr_down[e] != 0);
                }

                // Allocate anonymous 2 MiB-aligned MADV_HUGEPAGE arena (avoids ext4 4 KiB file-mmap TLB thrashing!)
                L.weight_arena.allocate(expected_arena);
                lutp.read_blob_into(LutpBlobKind::LAYER_ARENA, static_cast<uint32_t>(l),
                                    L.weight_arena.base, expected_arena);
                L.weight_arena.used = expected_arena;
                uint8_t *arena_base = L.weight_arena.base;
                std::size_t aoff = 0;
                auto map_view = [&](int M, int K, bool pr) -> VecLutTQ2Mat {
                    VecLutTQ2Mat v;
                    v.M = M; v.K = K; v.per_row_scale = pr; v.owns_mem = false;
                    aoff = align_up_sz(aoff, 64ULL);
                    v.idx = arena_base + aoff;
                    aoff += veclut_tq2_idx_bytes_aligned(M, K);
                    aoff = align_up_sz(aoff, 64ULL);
                    uint8_t *sc_ptr = arena_base + aoff;
                    aoff += veclut_tq2_sc_bytes_aligned(M, K, pr);
                    if (pr) v.sc_row = reinterpret_cast<float *>(sc_ptr);
                    else    v.sc_blk = reinterpret_cast<uint16_t *>(sc_ptr);
                    return v;
                };
                L.wq_lut = map_view(q_dim, hp.d_model, pr_wq);
                L.wk_lut = map_view(kv_dim, hp.d_model, pr_wk);
                L.wv_lut = map_view(kv_dim, hp.d_model, pr_wv);
                L.wo_lut = map_view(hp.d_model, q_dim, pr_wo);
                L.exp_gate_lut.resize(static_cast<std::size_t>(hp.n_experts));
                L.exp_up_lut.resize(static_cast<std::size_t>(hp.n_experts));
                L.exp_down_lut.resize(static_cast<std::size_t>(hp.n_experts));
                for (int e = 0; e < hp.n_experts; ++e) {
                    L.exp_gate_lut[static_cast<std::size_t>(e)] = map_view(hp.ffn_exp, hp.d_model, pr_gate[e] != 0);
                    L.exp_up_lut[static_cast<std::size_t>(e)]   = map_view(hp.ffn_exp, hp.d_model, pr_up[e] != 0);
                    L.exp_down_lut[static_cast<std::size_t>(e)] = map_view(hp.d_model, hp.ffn_exp, pr_down[e] != 0);
                }
                total_mmap_arena += expected_arena;

                L.kv_cap = L.is_swa ? std::min(max_seq, swa_win) : max_seq;
                L.kv_head_dim = hp.head_dim;
                L.k_cache.assign(static_cast<std::size_t>(L.kv_cap) * kv_dim, uint16_t(0));
                L.v_cache.assign(static_cast<std::size_t>(L.kv_cap) * kv_dim, uint16_t(0));
            }

            if (gguf.mapped && gguf.file_size > 0) {
                ::madvise(const_cast<uint8_t *>(gguf.mapped), gguf.file_size, MADV_DONTNEED);
            }
            if (gguf.fd >= 0 && gguf.file_size > 0) {
                ::posix_fadvise(gguf.fd, 0, static_cast<off_t>(gguf.file_size), POSIX_FADV_DONTNEED);
            }
            gguf.close_file();
            if (lutp.mapped && lutp.file_size > 0) {
                ::madvise(const_cast<uint8_t *>(lutp.mapped), lutp.file_size, MADV_DONTNEED);
            }
            if (lutp.fd >= 0 && lutp.file_size > 0) {
                ::posix_fadvise(lutp.fd, 0, static_cast<off_t>(lutp.file_size), POSIX_FADV_DONTNEED);
            }
            lutp.close_file();

            init_rope_and_scratch();
            loaded_from_lutp = true;
            std::fprintf(stderr,
                         "[INIT] Loaded Maple-Preview from .lutp cache (%dL: %d SWA-%d + %d Global | %dE top-%d) in %.2f s | hugepage-arena=%.2f GB | sieve=%s\n",
                         hp.n_layers, n_swa_cnt, swa_win, hp.n_layers - n_swa_cnt, hp.n_experts, hp.n_experts_used,
                         (now_ms() - t0) / 1000.0, total_mmap_arena / 1e9,
                         use_sieve ? "1bit-Sieve" : "Full-Q4_K");
            return true;
        } catch (...) {
            lutp.close_file();
            layers.clear();
            lm_sieve.ready = false;
            loaded_from_lutp = false;
            return false;
        }
    }

    void load(const std::string &path, bool veclut_mode, bool sieve_mode, int threads, int max_seq_len = 2048,
              const std::function<void(int, int)> &progress_cb = nullptr,
              const std::string &cache_path = "", bool auto_save_cache = false) {
        const double t0 = now_ms();
        use_veclut = veclut_mode;
        use_sieve = sieve_mode;
        n_threads = std::max(1, threads);
        max_seq = max_seq_len;
        if (max_seq <= 0 || max_seq > 65536) {
            throw std::invalid_argument("MapleRuntime::load: max_seq must be in [1, 65536]");
        }
        lm_sieve.ready = false;
        loaded_from_lutp = false;
        lutp.close_file();

        gguf.open(path);
        gguf_src_size = static_cast<uint64_t>(gguf.file_size);
        gguf_src_fp = compute_gguf_fingerprint(gguf.mapped, gguf.file_size);
        const auto &hp = gguf.hp;

        if (gguf.arch != "maple") {
            throw std::runtime_error("Unsupported GGUF architecture '" + gguf.arch + "' (expected 'maple')");
        }
        if (hp.n_layers <= 0 || hp.d_model <= 0 || (hp.d_model % 256) != 0) {
            throw std::runtime_error("Invalid Maple model geometry (require d_model > 0 and d_model % 256 == 0)");
        }
        if (hp.vocab_size <= 0 || hp.eos_id < 0 || hp.eos_id >= hp.vocab_size) {
            throw std::runtime_error("Invalid Maple vocab_size / eos_id");
        }
        if (hp.n_head <= 0 || hp.n_head_kv <= 0 || (hp.n_head % hp.n_head_kv) != 0 ||
            hp.head_dim <= 0 || (hp.head_dim % 8) != 0) {
            throw std::runtime_error("Invalid Maple attention head geometry");
        }
        const int q_dim  = hp.n_head * hp.head_dim;
        const int kv_dim = hp.n_head_kv * hp.head_dim;
        if ((q_dim % 256) != 0 || (kv_dim % 32) != 0) {
            throw std::runtime_error("Invalid Maple q_dim / kv_dim alignment");
        }
        if (hp.n_experts <= 0 || hp.n_experts > 512 ||
            hp.n_experts_used <= 0 || hp.n_experts_used > hp.n_experts || hp.n_experts_used > 16) {
            throw std::runtime_error("Invalid Maple MoE expert counts");
        }
        if (hp.ffn_exp <= 0 || (hp.ffn_exp % 256) != 0) {
            throw std::runtime_error("Invalid Maple ffn_exp (must be > 0 and multiple of 256)");
        }
        if (hp.rope_dim < 0 || hp.rope_dim > hp.head_dim || (hp.rope_dim % 2) != 0) {
            throw std::runtime_error("Invalid Maple rope_dim");
        }
        if (!std::isfinite(hp.rope_freq_base) || hp.rope_freq_base <= 0.0f) {
            throw std::runtime_error("Invalid Maple rope_freq_base (must be finite and > 0)");
        }
        if (hp.expert_gating_func != 1) {
            throw std::runtime_error("Unsupported Maple expert_gating_func (only softmax=1 is supported)");
        }
        if (!hp.sliding_window_pattern.empty() && static_cast<int>(hp.sliding_window_pattern.size()) != hp.n_layers) {
            throw std::runtime_error("Invalid Maple sliding_window_pattern length (must match n_layers)");
        }
        if (!hp.swiglu_clamp_exp.empty()) {
            if (static_cast<int>(hp.swiglu_clamp_exp.size()) != hp.n_layers) {
                throw std::runtime_error("Invalid Maple swiglu_clamp_exp length (must match n_layers)");
            }
            for (float c : hp.swiglu_clamp_exp) {
                if (!std::isfinite(c) || c <= 0.0f) {
                    throw std::runtime_error("Invalid Maple swiglu_clamp_exp value (must be finite and > 0)");
                }
            }
        }
        if (!std::isfinite(hp.rms_eps) || hp.rms_eps <= 0.0f || !std::isfinite(hp.expert_weights_scale)) {
            throw std::runtime_error("Invalid Maple rms_eps or expert_weights_scale");
        }

        // Fast zero-copy .lutp shader-cache path (skips 10-12s GGUF repacking)
        if (use_veclut && !cache_path.empty()) {
            if (try_load_from_lutp(cache_path, t0)) {
                if (progress_cb) progress_cb(hp.n_layers, hp.n_layers);
                return;
            }
        }

        const auto drop_mmap = [&](const uint8_t *p, std::size_t sz) {
            if (!use_veclut || !p || sz == 0) return;
            const std::size_t pg = 4096ULL;
            const std::uintptr_t a0 = (reinterpret_cast<std::uintptr_t>(p) + pg - 1ULL) & ~(pg - 1ULL);
            const std::uintptr_t a1 = (reinterpret_cast<std::uintptr_t>(p) + sz) & ~(pg - 1ULL);
            if (a1 > a0) ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_DONTNEED);
        };
        const auto drop_mmap_force = [&](const uint8_t *p, std::size_t sz) {
            if (!p || sz == 0) return;
            const std::size_t pg = 4096ULL;
            const std::uintptr_t a0 = (reinterpret_cast<std::uintptr_t>(p) + pg - 1ULL) & ~(pg - 1ULL);
            const std::uintptr_t a1 = (reinterpret_cast<std::uintptr_t>(p) + sz) & ~(pg - 1ULL);
            if (a1 > a0) ::madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_DONTNEED);
        };
        const auto tq2_bytes = [](std::size_t rows, std::size_t cols) -> std::size_t {
            return rows * (cols / 256ULL) * sizeof(BlockTQ2_0);
        };

        // 1. Global tensors: token_embd (F16), output_norm (F32), output.weight (Q4_K)
        const std::size_t emb_elems = static_cast<std::size_t>(hp.vocab_size) * static_cast<std::size_t>(hp.d_model);
        const std::size_t emb_bytes = emb_elems * sizeof(uint16_t);
        const uint8_t *emb_mmap = gguf.ptr("token_embd.weight", emb_bytes, 1, 2,
                                           {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.vocab_size)});
        token_embd_ram.resize(emb_elems);
        std::memcpy(token_embd_ram.data(), emb_mmap, emb_bytes);
        drop_mmap_force(emb_mmap, emb_bytes);

        output_norm.resize(static_cast<std::size_t>(hp.d_model));
        std::memcpy(output_norm.data(),
                    gguf.ptr("output_norm.weight", static_cast<std::size_t>(hp.d_model) * sizeof(float), 0, 0,
                             {static_cast<uint64_t>(hp.d_model)}),
                    static_cast<std::size_t>(hp.d_model) * sizeof(float));

        const std::size_t out_bytes = static_cast<std::size_t>(hp.vocab_size) *
                                      static_cast<std::size_t>(hp.d_model / 256) * sizeof(BlockQ4_K);
        const uint8_t *out_mmap = gguf.ptr("output.weight", out_bytes, 12, 0,
                                           {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.vocab_size)});
        output_q4k_ram.resize(out_bytes);
#ifdef MADV_HUGEPAGE
        if (out_bytes >= (1ULL << 20)) ::madvise(output_q4k_ram.data(), out_bytes, MADV_HUGEPAGE);
#endif
        std::memcpy(output_q4k_ram.data(), out_mmap, out_bytes);
        drop_mmap_force(out_mmap, out_bytes);

        if (use_sieve) {
            const double ts0 = now_ms();
            lm_sieve.build_from_q4_k(output_q4k_ram.data(), hp.vocab_size, hp.d_model, n_threads);
            std::fprintf(stderr, "[INIT] Built 1-bit Q4_K lm_head sieve (%.1f MB) in %.2f s\n",
                         (lm_sieve.bits.size() * 8.0 + lm_sieve.norms.size() * 4.0) / 1e6,
                         (now_ms() - ts0) / 1000.0);
        }

        // Precompute RoPE inverse frequencies for partial NeoX RoPE (rope_dim / 2)
        rope_inv_freq.resize(static_cast<std::size_t>(hp.rope_dim / 2));
        rope_cos_buf.assign(static_cast<std::size_t>(hp.rope_dim / 2), 1.0f);
        rope_sin_buf.assign(static_cast<std::size_t>(hp.rope_dim / 2), 0.0f);
        for (int d = 0; d < hp.rope_dim / 2; ++d) {
            rope_inv_freq[static_cast<std::size_t>(d)] =
                1.0f / std::pow(hp.rope_freq_base, (2.0f * d) / static_cast<float>(hp.rope_dim));
        }

        // 2. Layers (24 uniform Transformer + MoE blocks)
        layers.clear();
        layers.resize(static_cast<std::size_t>(hp.n_layers));
        std::size_t total_packed = 0;
        const int pack_t = std::max(1, n_threads);
        const int swa_win = (hp.sliding_window > 0) ? hp.sliding_window : max_seq;
        const int n_swa_cnt = static_cast<int>(std::count(hp.sliding_window_pattern.begin(),
                                                          hp.sliding_window_pattern.end(), uint8_t(1)));

        for (int l = 0; l < hp.n_layers; ++l) {
            auto &L = layers[static_cast<std::size_t>(l)];
            const std::string p = "blk." + std::to_string(l) + ".";
            L.is_swa = (static_cast<std::size_t>(l) < hp.sliding_window_pattern.size())
                           ? (hp.sliding_window_pattern[static_cast<std::size_t>(l)] != 0)
                           : false;
            L.swiglu_clamp = (static_cast<std::size_t>(l) < hp.swiglu_clamp_exp.size())
                                 ? hp.swiglu_clamp_exp[static_cast<std::size_t>(l)]
                                 : 7.0f;

            L.attn_norm.resize(static_cast<std::size_t>(hp.d_model));
            std::memcpy(L.attn_norm.data(),
                        gguf.ptr(p + "attn_norm.weight", static_cast<std::size_t>(hp.d_model) * 4ULL, 0, 0,
                                 {static_cast<uint64_t>(hp.d_model)}),
                        static_cast<std::size_t>(hp.d_model) * 4ULL);

            L.attn_q_norm.resize(static_cast<std::size_t>(hp.head_dim));
            std::memcpy(L.attn_q_norm.data(),
                        gguf.ptr(p + "attn_q_norm.weight", static_cast<std::size_t>(hp.head_dim) * 4ULL, 0, 0,
                                 {static_cast<uint64_t>(hp.head_dim)}),
                        static_cast<std::size_t>(hp.head_dim) * 4ULL);

            L.attn_k_norm.resize(static_cast<std::size_t>(hp.head_dim));
            std::memcpy(L.attn_k_norm.data(),
                        gguf.ptr(p + "attn_k_norm.weight", static_cast<std::size_t>(hp.head_dim) * 4ULL, 0, 0,
                                 {static_cast<uint64_t>(hp.head_dim)}),
                        static_cast<std::size_t>(hp.head_dim) * 4ULL);

            L.ffn_norm.resize(static_cast<std::size_t>(hp.d_model));
            std::memcpy(L.ffn_norm.data(),
                        gguf.ptr(p + "ffn_norm.weight", static_cast<std::size_t>(hp.d_model) * 4ULL, 0, 0,
                                 {static_cast<uint64_t>(hp.d_model)}),
                        static_cast<std::size_t>(hp.d_model) * 4ULL);

            const std::size_t q_b  = tq2_bytes(q_dim, hp.d_model);
            const std::size_t kv_b = tq2_bytes(kv_dim, hp.d_model);
            const std::size_t o_b  = tq2_bytes(hp.d_model, q_dim);

            L.wq_raw = gguf.ptr(p + "attn_q.weight", q_b, 35, 0,
                                {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(q_dim)});
            L.wk_raw = gguf.ptr(p + "attn_k.weight", kv_b, 35, 0,
                                {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(kv_dim)});
            L.wv_raw = gguf.ptr(p + "attn_v.weight", kv_b, 35, 0,
                                {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(kv_dim)});
            L.wo_raw = gguf.ptr(p + "attn_output.weight", o_b, 35, 0,
                                {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(hp.d_model)});

            // Router weights: F32 [d_model, n_experts] -> Q8_0 (fast) + F32 (exact)
            const std::size_t rtr_bytes = static_cast<std::size_t>(hp.n_experts) * static_cast<std::size_t>(hp.d_model) * 4ULL;
            const auto *rw_f32 = reinterpret_cast<const float *>(
                gguf.ptr(p + "ffn_gate_inp.weight", rtr_bytes, 0, 0,
                         {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.n_experts)}));
            if (use_veclut) {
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
                        BlockQ8_0 &dst = L.router_q8[static_cast<std::size_t>(e) * nb_r + b];
                        dst.d_fp16 = f32_to_f16(d);
                        for (int i = 0; i < 32; ++i) {
                            const float sc = xb[i] * id;
                            const int q = std::isfinite(sc) ? static_cast<int>(std::lround(sc)) : 0;
                            dst.qs[i] = static_cast<int8_t>(std::clamp<int>(q, -127, 127));
                        }
                    }
                }
                total_packed += L.router_q8.size() * sizeof(BlockQ8_0);
                drop_mmap(reinterpret_cast<const uint8_t *>(rw_f32), rtr_bytes);
            } else {
                L.router_f32.assign(rw_f32, rw_f32 + static_cast<std::size_t>(hp.n_experts) * hp.d_model);
            }

            // MoE experts: gate, up [d_model, ffn_exp, n_experts], down [ffn_exp, d_model, n_experts]
            L.exp_gate_stride = tq2_bytes(hp.ffn_exp, hp.d_model);
            L.exp_up_stride   = tq2_bytes(hp.ffn_exp, hp.d_model);
            L.exp_down_stride = tq2_bytes(hp.d_model, hp.ffn_exp);
            const std::size_t gate_tot = static_cast<std::size_t>(hp.n_experts) * L.exp_gate_stride;
            const std::size_t up_tot   = static_cast<std::size_t>(hp.n_experts) * L.exp_up_stride;
            const std::size_t down_tot = static_cast<std::size_t>(hp.n_experts) * L.exp_down_stride;

            L.exps_gate_raw = gguf.ptr(p + "ffn_gate_exps.weight", gate_tot, 35, 0,
                                       {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.ffn_exp), static_cast<uint64_t>(hp.n_experts)});
            L.exps_up_raw   = gguf.ptr(p + "ffn_up_exps.weight", up_tot, 35, 0,
                                       {static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.ffn_exp), static_cast<uint64_t>(hp.n_experts)});
            L.exps_down_raw = gguf.ptr(p + "ffn_down_exps.weight", down_tot, 35, 0,
                                       {static_cast<uint64_t>(hp.ffn_exp), static_cast<uint64_t>(hp.d_model), static_cast<uint64_t>(hp.n_experts)});

            if (use_veclut) {
                // Probe per-row scale uniformity across attention + all MoE experts, then allocate ONE
                // 2 MiB-aligned MADV_HUGEPAGE arena for the entire layer (~202 MiB, zero 4 KiB TLB fragmentation).
                const bool pr_wq = is_per_row_tq2_0(L.wq_raw, q_dim, hp.d_model);
                const bool pr_wk = is_per_row_tq2_0(L.wk_raw, kv_dim, hp.d_model);
                const bool pr_wv = is_per_row_tq2_0(L.wv_raw, kv_dim, hp.d_model);
                const bool pr_wo = is_per_row_tq2_0(L.wo_raw, hp.d_model, q_dim);

                std::vector<uint8_t> pr_gate(static_cast<std::size_t>(hp.n_experts), 1);
                std::vector<uint8_t> pr_up(static_cast<std::size_t>(hp.n_experts), 1);
                std::vector<uint8_t> pr_down(static_cast<std::size_t>(hp.n_experts), 1);
                #pragma omp parallel for schedule(static) num_threads(pack_t)
                for (int e = 0; e < hp.n_experts; ++e) {
                    pr_gate[static_cast<std::size_t>(e)] = is_per_row_tq2_0(L.exps_gate_raw + static_cast<std::size_t>(e) * L.exp_gate_stride, hp.ffn_exp, hp.d_model) ? 1 : 0;
                    pr_up[static_cast<std::size_t>(e)]   = is_per_row_tq2_0(L.exps_up_raw   + static_cast<std::size_t>(e) * L.exp_up_stride,   hp.ffn_exp, hp.d_model) ? 1 : 0;
                    pr_down[static_cast<std::size_t>(e)] = is_per_row_tq2_0(L.exps_down_raw + static_cast<std::size_t>(e) * L.exp_down_stride, hp.d_model, hp.ffn_exp) ? 1 : 0;
                }

                auto mat_arena_bytes = [](int M, int K, bool pr) -> std::size_t {
                    return veclut_tq2_idx_bytes_aligned(M, K) + veclut_tq2_sc_bytes_aligned(M, K, pr);
                };
                std::size_t arena_bytes = mat_arena_bytes(q_dim, hp.d_model, pr_wq) +
                                          mat_arena_bytes(kv_dim, hp.d_model, pr_wk) +
                                          mat_arena_bytes(kv_dim, hp.d_model, pr_wv) +
                                          mat_arena_bytes(hp.d_model, q_dim, pr_wo);
                for (int e = 0; e < hp.n_experts; ++e) {
                    arena_bytes += mat_arena_bytes(hp.ffn_exp, hp.d_model, pr_gate[static_cast<std::size_t>(e)] != 0);
                    arena_bytes += mat_arena_bytes(hp.ffn_exp, hp.d_model, pr_up[static_cast<std::size_t>(e)] != 0);
                    arena_bytes += mat_arena_bytes(hp.d_model, hp.ffn_exp, pr_down[static_cast<std::size_t>(e)] != 0);
                }
                L.weight_arena.allocate(arena_bytes);

                auto alloc_view = [&](int M, int K, bool pr) -> VecLutTQ2Mat {
                    VecLutTQ2Mat v;
                    v.M = M; v.K = K; v.per_row_scale = pr; v.owns_mem = false;
                    v.idx = L.weight_arena.bump(veclut_tq2_idx_bytes_aligned(M, K), 64ULL);
                    uint8_t *sc_ptr = L.weight_arena.bump(veclut_tq2_sc_bytes_aligned(M, K, pr), 64ULL);
                    if (pr) v.sc_row = reinterpret_cast<float *>(sc_ptr);
                    else    v.sc_blk = reinterpret_cast<uint16_t *>(sc_ptr);
                    return v;
                };

                L.wq_lut = alloc_view(q_dim, hp.d_model, pr_wq);
                L.wk_lut = alloc_view(kv_dim, hp.d_model, pr_wk);
                L.wv_lut = alloc_view(kv_dim, hp.d_model, pr_wv);
                L.wo_lut = alloc_view(hp.d_model, q_dim, pr_wo);
                pack_tq2_0_to_veclut_into(L.wq_raw, q_dim, hp.d_model, pr_wq, L.wq_lut.idx, L.wq_lut.sc_row, L.wq_lut.sc_blk, pack_t);
                pack_tq2_0_to_veclut_into(L.wk_raw, kv_dim, hp.d_model, pr_wk, L.wk_lut.idx, L.wk_lut.sc_row, L.wk_lut.sc_blk, pack_t);
                pack_tq2_0_to_veclut_into(L.wv_raw, kv_dim, hp.d_model, pr_wv, L.wv_lut.idx, L.wv_lut.sc_row, L.wv_lut.sc_blk, pack_t);
                pack_tq2_0_to_veclut_into(L.wo_raw, hp.d_model, q_dim, pr_wo, L.wo_lut.idx, L.wo_lut.sc_row, L.wo_lut.sc_blk, pack_t);
                drop_mmap(L.wq_raw, q_b);
                drop_mmap(L.wk_raw, kv_b);
                drop_mmap(L.wv_raw, kv_b);
                drop_mmap(L.wo_raw, o_b);

                L.exp_gate_lut.resize(static_cast<std::size_t>(hp.n_experts));
                L.exp_up_lut.resize(static_cast<std::size_t>(hp.n_experts));
                L.exp_down_lut.resize(static_cast<std::size_t>(hp.n_experts));
                for (int e = 0; e < hp.n_experts; ++e) {
                    L.exp_gate_lut[static_cast<std::size_t>(e)] = alloc_view(hp.ffn_exp, hp.d_model, pr_gate[static_cast<std::size_t>(e)] != 0);
                    L.exp_up_lut[static_cast<std::size_t>(e)]   = alloc_view(hp.ffn_exp, hp.d_model, pr_up[static_cast<std::size_t>(e)] != 0);
                    L.exp_down_lut[static_cast<std::size_t>(e)] = alloc_view(hp.d_model, hp.ffn_exp, pr_down[static_cast<std::size_t>(e)] != 0);
                }
                #pragma omp parallel for schedule(static) num_threads(pack_t)
                for (int e = 0; e < hp.n_experts; ++e) {
                    auto &mg = L.exp_gate_lut[static_cast<std::size_t>(e)];
                    auto &mu = L.exp_up_lut[static_cast<std::size_t>(e)];
                    auto &md = L.exp_down_lut[static_cast<std::size_t>(e)];
                    pack_tq2_0_to_veclut_into(L.exps_gate_raw + static_cast<std::size_t>(e) * L.exp_gate_stride,
                                              hp.ffn_exp, hp.d_model, mg.per_row_scale, mg.idx, mg.sc_row, mg.sc_blk, 1);
                    pack_tq2_0_to_veclut_into(L.exps_up_raw   + static_cast<std::size_t>(e) * L.exp_up_stride,
                                              hp.ffn_exp, hp.d_model, mu.per_row_scale, mu.idx, mu.sc_row, mu.sc_blk, 1);
                    pack_tq2_0_to_veclut_into(L.exps_down_raw + static_cast<std::size_t>(e) * L.exp_down_stride,
                                              hp.d_model, hp.ffn_exp, md.per_row_scale, md.idx, md.sc_row, md.sc_blk, 1);
                }
                total_packed += L.weight_arena.used;
                drop_mmap(L.exps_gate_raw, gate_tot);
                drop_mmap(L.exps_up_raw, up_tot);
                drop_mmap(L.exps_down_raw, down_tot);
            }

            // Allocate head-major KV cache in FP16 ([n_head_kv][kv_cap][head_dim])
            L.kv_cap = L.is_swa ? std::min(max_seq, swa_win) : max_seq;
            L.kv_head_dim = hp.head_dim;
            L.k_cache.assign(static_cast<std::size_t>(L.kv_cap) * kv_dim, uint16_t(0));
            L.v_cache.assign(static_cast<std::size_t>(L.kv_cap) * kv_dim, uint16_t(0));

            if (progress_cb) progress_cb(l + 1, hp.n_layers);
        }

        if (use_veclut) {
            if (gguf.mapped && gguf.file_size > 0) {
                ::madvise(const_cast<uint8_t *>(gguf.mapped), gguf.file_size, MADV_DONTNEED);
            }
            if (gguf.fd >= 0 && gguf.file_size > 0) {
                ::posix_fadvise(gguf.fd, 0, static_cast<off_t>(gguf.file_size), POSIX_FADV_DONTNEED);
            }
            gguf.close_file();
        }

        // Allocate persistent scratch buffers & RoPE frequencies
        init_rope_and_scratch();

        std::fprintf(stderr,
                     "[INIT] Loaded Maple-Preview (%dL: %d SWA-%d + %d Global | %dE top-%d) in %.2f s | mode=%s | sieve=%s | packed=%.2f GB\n",
                     hp.n_layers, n_swa_cnt, swa_win, hp.n_layers - n_swa_cnt, hp.n_experts, hp.n_experts_used,
                     (now_ms() - t0) / 1000.0,
                     use_veclut ? "Vec-LUT-2b" : "Exact-FP32",
                     use_sieve ? "1bit-Sieve" : "Full-Q4_K",
                     total_packed / 1e9);

        if (use_veclut && auto_save_cache && !cache_path.empty()) {
            const double tc0 = now_ms();
            try {
                save_lutp(cache_path);
                std::fprintf(stderr, "[CACHE] Saved .lutp shader-cache to %s in %.2f s\n",
                             cache_path.c_str(), (now_ms() - tc0) / 1000.0);
            } catch (const std::exception &e) {
                std::fprintf(stderr, "[CACHE] Warning: could not save .lutp cache (%s)\n", e.what());
            }
        }
    }

    void reset_state() {
        for (auto &L : layers) {
            std::fill(L.k_cache.begin(), L.k_cache.end(), uint16_t(0));
            std::fill(L.v_cache.begin(), L.v_cache.end(), uint16_t(0));
        }
    }

    int32_t step_token(int32_t tok_id, int pos, StepProfile &prof, bool compute_logits = true) {
        const auto &hp = gguf.hp;
        if (tok_id < 0 || tok_id >= hp.vocab_size) {
            throw std::out_of_range("MapleRuntime::step_token: tok_id out of range");
        }
        if (pos < 0 || pos >= max_seq) {
            throw std::out_of_range("MapleRuntime::step_token: pos exceeds max_seq");
        }
        const double t_all0 = now_ms();
        const int D = hp.d_model;
        const int q_dim = hp.n_head * hp.head_dim;
        const int kv_dim = hp.n_head_kv * hp.head_dim;
        const int gqa_ratio = hp.n_head / hp.n_head_kv;
        const int K_USED = hp.n_experts_used;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hp.head_dim));

        // 1. Token embedding lookup (F16 -> F32 via F16C)
        const uint16_t *emb_row = token_embd_ram.data() + static_cast<std::size_t>(tok_id) * D;
        for (int i = 0; i < D; i += 8) {
            _mm256_storeu_ps(x.data() + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(emb_row + i))));
        }

        // Precompute RoPE cos/sin for current pos once (shared across all SWA layers)
        const int half_rot = hp.rope_dim / 2;
        float *rope_cos = rope_cos_buf.data();
        float *rope_sin = rope_sin_buf.data();
        for (int d = 0; d < half_rot; ++d) {
            const float ang = static_cast<float>(pos) * rope_inv_freq[static_cast<std::size_t>(d)];
            rope_cos[d] = std::cos(ang);
            rope_sin[d] = std::sin(ang);
        }

        auto apply_partial_neox_rope_head = [&](float *vh) {
            for (int d = 0; d < half_rot; ++d) {
                const float x0 = vh[d];
                const float x1 = vh[d + half_rot];
                const float c = rope_cos[d], s = rope_sin[d];
                vh[d]            = x0 * c - x1 * s;
                vh[d + half_rot] = x0 * s + x1 * c;
            }
        };
        auto apply_partial_neox_rope = [&](float *vec, int n_heads) {
            if (half_rot <= 0) return;
            for (int h = 0; h < n_heads; ++h) apply_partial_neox_rope_head(vec + h * hp.head_dim);
        };

        if (use_veclut) {
            // Single OpenMP team across ALL 24 layers (1 team entry/exit per token instead of 48!)
            const int nq_t = q_dim / 32;
            const int nk_t = kv_dim / 32;
            const int tot_qkv = nq_t + 2 * nk_t;
            const int no_t = D / 32;
            const int ng_d = D / 64;
            const int ng_q = q_dim / 64;
            const int nb_r = D / 32;
            const int n_gu_tiles = hp.ffn_exp / 32;
            const int tot_gu = K_USED * 2 * n_gu_tiles;
            const int n_dn_tiles = D / 32;
            const int tot_qk_heads = hp.n_head + hp.n_head_kv;
            const bool fused_qkv_heads = ((hp.head_dim % 32) == 0);
            const int tiles_per_head = hp.head_dim / 32;
            const int tot_qkv_heads = hp.n_head + 2 * hp.n_head_kv;
            const bool fused_gqa_lut = ((hp.head_dim % 64) == 0);
            const int groups_per_head = hp.head_dim / 64;

            int top_e[16];
            float top_w[16];
            // FlashDecoding partial buffers for long-context GQA (member scratch buffers, low stack usage)
            // Support up to 16 threads x 16 Q heads x max(head_dim<=128); fallback to per-hq if larger.
            const bool can_flash_gqa = (hp.head_dim <= 128 && hp.n_head <= 16 && hp.n_head_kv <= 8 && gqa_ratio <= 8 && n_threads <= 16);
            float (*fd_m)[16] = reinterpret_cast<float (*)[16]>(fd_m_buf.data());
            float (*fd_l)[16] = reinterpret_cast<float (*)[16]>(fd_l_buf.data());
            float (*fd_o)[16][128] = reinterpret_cast<float (*)[16][128]>(fd_o_buf.data());

            #pragma omp parallel num_threads(n_threads)
            {
                const int tid = omp_get_thread_num();
                const int actual_nt = omp_get_num_threads();
                const bool is_t0 = (tid == 0);
                const int dn_t0 = (tid * n_dn_tiles) / actual_nt;
                const int dn_t1 = ((tid + 1) * n_dn_tiles) / actual_nt;

                for (int l = 0; l < hp.n_layers; ++l) {
                    auto &L = layers[static_cast<std::size_t>(l)];
                    const int t_start = L.is_swa ? std::max(0, pos - L.kv_cap + 1) : 0;
                    const int kv_slot = pos % L.kv_cap;
                    const float clamp_v = L.swiglu_clamp;

                    // ===================== ATTENTION BLOCK =====================
                    double ta0 = 0.0;
                    if (is_t0) ta0 = now_ms();

                    // Merged attn_norm + Vec-LUT prep in 1 single (saves 24 barriers/token)
                    #pragma omp single
                    {
                        rms_norm_avx2(x.data(), L.attn_norm.data(), xn.data(), D, hp.rms_eps);
                        prepare_veclut_act_range_6b(xn.data(), 0, ng_d, act_d);
                    }

                    if (fused_qkv_heads) {
                        // Fused Q/K/V GEMV + L1d-hot QK-Norm + partial NeoX RoPE + direct KV-cache store!
                        // 24 head-jobs (16 Q + 4 K + 4 V) = 8/8/8 on 3T = 0% imbalance, saves 24 barriers/token.
                        #pragma omp for schedule(static)
                        for (int h = 0; h < tot_qkv_heads; ++h) {
                            if (h < hp.n_head) {
                                float *qh = q_buf.data() + h * hp.head_dim;
                                const int t_base = h * tiles_per_head;
                                for (int dt = 0; dt < tiles_per_head; ++dt) {
                                    gemv_veclut_tq2_1t_tile(L.wq_lut, t_base + dt, act_d, qh + dt * 32);
                                }
                                rms_norm_avx2(qh, L.attn_q_norm.data(), qh, hp.head_dim, hp.rms_eps);
                                if (L.is_swa && half_rot > 0) apply_partial_neox_rope_head(qh);
                            } else if (h < hp.n_head + hp.n_head_kv) {
                                const int hkv = h - hp.n_head;
                                float *kh = k_buf.data() + hkv * hp.head_dim;
                                const int t_base = hkv * tiles_per_head;
                                for (int dt = 0; dt < tiles_per_head; ++dt) {
                                    gemv_veclut_tq2_1t_tile(L.wk_lut, t_base + dt, act_d, kh + dt * 32);
                                }
                                rms_norm_avx2(kh, L.attn_k_norm.data(), kh, hp.head_dim, hp.rms_eps);
                                if (L.is_swa && half_rot > 0) apply_partial_neox_rope_head(kh);
                                f32_to_f16_vec(kh, L.k_ptr(hkv, kv_slot), hp.head_dim);
                            } else {
                                const int hkv = h - hp.n_head - hp.n_head_kv;
                                float *vh = v_buf.data() + hkv * hp.head_dim;
                                const int t_base = hkv * tiles_per_head;
                                for (int dt = 0; dt < tiles_per_head; ++dt) {
                                    gemv_veclut_tq2_1t_tile(L.wv_lut, t_base + dt, act_d, vh + dt * 32);
                                }
                                f32_to_f16_vec(vh, L.v_ptr(hkv, kv_slot), hp.head_dim);
                            }
                        }
                    } else {
                        #pragma omp for schedule(static)
                        for (int job = 0; job < tot_qkv; ++job) {
                            if (job < nq_t) {
                                gemv_veclut_tq2_1t_tile(L.wq_lut, job, act_d, q_buf.data() + job * 32);
                            } else if (job < nq_t + nk_t) {
                                const int t = job - nq_t;
                                gemv_veclut_tq2_1t_tile(L.wk_lut, t, act_d, k_buf.data() + t * 32);
                            } else {
                                const int t = job - nq_t - nk_t;
                                gemv_veclut_tq2_1t_tile(L.wv_lut, t, act_d, v_buf.data() + t * 32);
                            }
                        }
                        #pragma omp for schedule(static)
                        for (int h = 0; h < tot_qk_heads; ++h) {
                            if (h < hp.n_head) {
                                float *qh = q_buf.data() + h * hp.head_dim;
                                rms_norm_avx2(qh, L.attn_q_norm.data(), qh, hp.head_dim, hp.rms_eps);
                                if (L.is_swa && half_rot > 0) apply_partial_neox_rope_head(qh);
                            } else {
                                const int hkv = h - hp.n_head;
                                float *kh = k_buf.data() + hkv * hp.head_dim;
                                const float *vh = v_buf.data() + hkv * hp.head_dim;
                                rms_norm_avx2(kh, L.attn_k_norm.data(), kh, hp.head_dim, hp.rms_eps);
                                if (L.is_swa && half_rot > 0) apply_partial_neox_rope_head(kh);
                                f32_to_f16_vec(kh, L.k_ptr(hkv, kv_slot), hp.head_dim);
                                f32_to_f16_vec(vh, L.v_ptr(hkv, kv_slot), hp.head_dim);
                            }
                        }
                    }

                    // Parallel GQA:
                    // - Long context (seq_len >= 64): 2-pass tiled (BLK=256) FlashDecoding on head-major FP16 KV.
                    //   Pass 1 streams contiguous K directly into YMM accumulators (0 stack bounce);
                    //   Pass 2 skips V loads/FMAs whenever score - m_loc < -14.0f (w < 8.3e-7).
                    // - Short context: per-hq loop (0 merge overhead).
                    const int seq_len = pos - t_start + 1;
                    if (can_flash_gqa && seq_len >= 64 && actual_nt > 1) {
                        const int chunk_t = (seq_len + actual_nt - 1) / actual_nt;
                        const int tb = t_start + tid * chunk_t;
                        const int te = std::min(pos + 1, tb + chunk_t);

                        constexpr int BLK = 256;
                        constexpr float V_SKIP_THRESH = -14.0f;
                        float (*sc_blk)[BLK] = reinterpret_cast<float (*)[BLK]>(sc_blk_buf.data() + static_cast<std::size_t>(tid) * 8ULL * BLK);

                        for (int hkv = 0; hkv < hp.n_head_kv; ++hkv) {
                            const int hq0 = hkv * gqa_ratio;
                            float m_loc[8], l_loc[8];
                            for (int r = 0; r < gqa_ratio; ++r) {
                                m_loc[r] = -1e30f;
                                l_loc[r] = 0.0f;
                                std::memset(fd_o[tid][hq0 + r], 0, static_cast<std::size_t>(hp.head_dim) * sizeof(float));
                            }

                            for (int t_blk = tb; t_blk < te; t_blk += BLK) {
                                const int t_end = std::min(te, t_blk + BLK);
                                const int bn = t_end - t_blk;
                                float m_blk[8];
                                for (int r = 0; r < gqa_ratio; ++r) m_blk[r] = -1e30f;

                                // Pass 1: contiguous K-only dot products directly in YMM registers
                                if (gqa_ratio == 4) {
                                    const float *q0 = q_buf.data() + (hq0 + 0) * hp.head_dim;
                                    const float *q1 = q_buf.data() + (hq0 + 1) * hp.head_dim;
                                    const float *q2 = q_buf.data() + (hq0 + 2) * hp.head_dim;
                                    const float *q3 = q_buf.data() + (hq0 + 3) * hp.head_dim;
                                    for (int i = 0; i < bn; ++i) {
                                        const int t = t_blk + i;
                                        const uint16_t *kt = L.k_ptr(hkv, t % L.kv_cap);
                                        if (i + 2 < bn) {
                                            _mm_prefetch(reinterpret_cast<const char *>(L.k_ptr(hkv, (t + 2) % L.kv_cap)), _MM_HINT_T0);
                                        }
                                        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
                                        __m256 d2 = _mm256_setzero_ps(), d3 = _mm256_setzero_ps();
                                        for (int d = 0; d < hp.head_dim; d += 8) {
                                            const __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kt + d)));
                                            d0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, d0);
                                            d1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, d1);
                                            d2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, d2);
                                            d3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, d3);
                                        }
                                        const float s0 = hsum256_ps(d0) * attn_scale;
                                        const float s1 = hsum256_ps(d1) * attn_scale;
                                        const float s2 = hsum256_ps(d2) * attn_scale;
                                        const float s3 = hsum256_ps(d3) * attn_scale;
                                        sc_blk[0][i] = s0; if (s0 > m_blk[0]) m_blk[0] = s0;
                                        sc_blk[1][i] = s1; if (s1 > m_blk[1]) m_blk[1] = s1;
                                        sc_blk[2][i] = s2; if (s2 > m_blk[2]) m_blk[2] = s2;
                                        sc_blk[3][i] = s3; if (s3 > m_blk[3]) m_blk[3] = s3;
                                    }
                                } else {
                                    for (int i = 0; i < bn; ++i) {
                                        const int t = t_blk + i;
                                        const uint16_t *kt = L.k_ptr(hkv, t % L.kv_cap);
                                        for (int r = 0; r < gqa_ratio; ++r) {
                                            const float *qr = q_buf.data() + (hq0 + r) * hp.head_dim;
                                            __m256 vd = _mm256_setzero_ps();
                                            for (int d = 0; d < hp.head_dim; d += 8) {
                                                const __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kt + d)));
                                                vd = _mm256_fmadd_ps(_mm256_loadu_ps(qr + d), vk, vd);
                                            }
                                            const float s = hsum256_ps(vd) * attn_scale;
                                            sc_blk[r][i] = s;
                                            if (s > m_blk[r]) m_blk[r] = s;
                                        }
                                    }
                                }

                                // Rescale fd_o at most ONCE per 256-token block
                                bool block_active = false;
                                for (int r = 0; r < gqa_ratio; ++r) {
                                    if (m_blk[r] > m_loc[r]) {
                                        if (l_loc[r] > 0.0f) {
                                            const float corr = fast_exp_neg(m_loc[r] - m_blk[r]);
                                            l_loc[r] *= corr;
                                            const __m256 vc = _mm256_set1_ps(corr);
                                            float *oh = fd_o[tid][hq0 + r];
                                            for (int d = 0; d < hp.head_dim; d += 8) {
                                                _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), vc));
                                            }
                                        }
                                        m_loc[r] = m_blk[r];
                                    }
                                    if (m_blk[r] >= m_loc[r] + V_SKIP_THRESH) block_active = true;
                                }
                                if (!block_active) continue;

                                // Pass 2: sparse V load & accumulate directly from YMM vv (0 stack bounce!)
                                for (int i = 0; i < bn; ++i) {
                                    float w[8];
                                    bool tok_active = false;
                                    for (int r = 0; r < gqa_ratio; ++r) {
                                        const float diff = sc_blk[r][i] - m_loc[r];
                                        if (diff >= V_SKIP_THRESH) {
                                            const float wr = fast_exp_neg(diff);
                                            w[r] = wr;
                                            l_loc[r] += wr;
                                            tok_active = true;
                                        } else {
                                            w[r] = 0.0f;
                                        }
                                    }
                                    if (!tok_active) continue;
                                    const uint16_t *vt = L.v_ptr(hkv, (t_blk + i) % L.kv_cap);
                                    if (gqa_ratio == 4) {
                                        const __m256 w0 = _mm256_set1_ps(w[0]);
                                        const __m256 w1 = _mm256_set1_ps(w[1]);
                                        const __m256 w2 = _mm256_set1_ps(w[2]);
                                        const __m256 w3 = _mm256_set1_ps(w[3]);
                                        float *o0 = fd_o[tid][hq0 + 0];
                                        float *o1 = fd_o[tid][hq0 + 1];
                                        float *o2 = fd_o[tid][hq0 + 2];
                                        float *o3 = fd_o[tid][hq0 + 3];
                                        for (int d = 0; d < hp.head_dim; d += 8) {
                                            const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vt + d)));
                                            _mm256_storeu_ps(o0 + d, _mm256_fmadd_ps(w0, vv, _mm256_loadu_ps(o0 + d)));
                                            _mm256_storeu_ps(o1 + d, _mm256_fmadd_ps(w1, vv, _mm256_loadu_ps(o1 + d)));
                                            _mm256_storeu_ps(o2 + d, _mm256_fmadd_ps(w2, vv, _mm256_loadu_ps(o2 + d)));
                                            _mm256_storeu_ps(o3 + d, _mm256_fmadd_ps(w3, vv, _mm256_loadu_ps(o3 + d)));
                                        }
                                    } else {
                                        for (int d = 0; d < hp.head_dim; d += 8) {
                                            const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vt + d)));
                                            for (int r = 0; r < gqa_ratio; ++r) {
                                                if (w[r] > 0.0f) {
                                                    float *oh = fd_o[tid][hq0 + r];
                                                    _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(_mm256_set1_ps(w[r]), vv, _mm256_loadu_ps(oh + d)));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for (int r = 0; r < gqa_ratio; ++r) {
                                fd_m[tid][hq0 + r] = m_loc[r];
                                fd_l[tid][hq0 + r] = l_loc[r];
                            }
                        }
                        #pragma omp barrier

                        #pragma omp for schedule(static)
                        for (int hq = 0; hq < hp.n_head; ++hq) {
                            float m_all = -1e30f;
                            for (int p = 0; p < actual_nt; ++p) {
                                if (fd_l[p][hq] > 0.0f && fd_m[p][hq] > m_all) m_all = fd_m[p][hq];
                            }
                            float *oh = attn_out.data() + hq * hp.head_dim;
                            std::memset(oh, 0, static_cast<std::size_t>(hp.head_dim) * sizeof(float));
                            float l_all = 0.0f;
                            for (int p = 0; p < actual_nt; ++p) {
                                if (fd_l[p][hq] <= 0.0f) continue;
                                const float w = fast_exp_neg(fd_m[p][hq] - m_all);
                                l_all += fd_l[p][hq] * w;
                                const __m256 vw = _mm256_set1_ps(w);
                                for (int d = 0; d < hp.head_dim; d += 8) {
                                    _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(fd_o[p][hq] + d), _mm256_loadu_ps(oh + d)));
                                }
                            }
                            const float inv_l_val = (l_all > 0.0f && std::isfinite(l_all)) ? (1.0f / l_all) : 0.0f;
                            const __m256 inv_l = _mm256_set1_ps(inv_l_val);
                            for (int d = 0; d < hp.head_dim; d += 8) {
                                _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), inv_l));
                            }
                            if (fused_gqa_lut) {
                                prepare_veclut_act_range_6b(attn_out.data(), hq * groups_per_head, (hq + 1) * groups_per_head, act_d);
                            }
                        }
                    } else {
                        #pragma omp for schedule(static)
                        for (int hq = 0; hq < hp.n_head; ++hq) {
                            const int hkv = hq / gqa_ratio;
                            const float *qh = q_buf.data() + hq * hp.head_dim;
                            float *oh = attn_out.data() + hq * hp.head_dim;
                            std::memset(oh, 0, static_cast<std::size_t>(hp.head_dim) * sizeof(float));

                            float m_max = -1e30f;
                            float l_sum = 0.0f;
                            for (int t = t_start; t <= pos; ++t) {
                                const int slot = t % L.kv_cap;
                                const uint16_t *kt = L.k_ptr(hkv, slot);
                                const uint16_t *vt = L.v_ptr(hkv, slot);
                                __m256 vdot = _mm256_setzero_ps();
                                for (int d = 0; d < hp.head_dim; d += 8) {
                                    const __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kt + d)));
                                    vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), vk, vdot);
                                }
                                const float sc = hsum256_ps(vdot) * attn_scale;
                                if (sc > m_max) {
                                    const float corr = (l_sum > 0.0f) ? fast_exp_neg(m_max - sc) : 0.0f;
                                    m_max = sc;
                                    l_sum = l_sum * corr + 1.0f;
                                    const __m256 vc = _mm256_set1_ps(corr);
                                    for (int d = 0; d < hp.head_dim; d += 8) {
                                        const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vt + d)));
                                        _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(_mm256_loadu_ps(oh + d), vc, vv));
                                    }
                                } else {
                                    const float w = fast_exp_neg(sc - m_max);
                                    l_sum += w;
                                    const __m256 vw = _mm256_set1_ps(w);
                                    for (int d = 0; d < hp.head_dim; d += 8) {
                                        const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vt + d)));
                                        _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, vv, _mm256_loadu_ps(oh + d)));
                                    }
                                }
                            }
                            const float inv_l_val = (l_sum > 0.0f && std::isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
                            const __m256 inv_l = _mm256_set1_ps(inv_l_val);
                            for (int d = 0; d < hp.head_dim; d += 8) {
                                _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), inv_l));
                            }
                            if (fused_gqa_lut) {
                                prepare_veclut_act_range_6b(attn_out.data(), hq * groups_per_head, (hq + 1) * groups_per_head, act_d);
                            }
                        }
                    }

                    if (!fused_gqa_lut) {
                        #pragma omp for schedule(static)
                        for (int g = 0; g < ng_q; ++g) {
                            prepare_veclut_act_range_6b(attn_out.data(), g, g + 1, act_d);
                        }
                    }

                    // Output projection accumulated directly into residual x
                    #pragma omp for schedule(static)
                    for (int t = 0; t < no_t; ++t) {
                        gemv_veclut_tq2_1t_tile(L.wo_lut, t, act_d, x.data() + t * 32, true, 1.0f);
                    }

                    double tm0 = 0.0;
                    if (is_t0) {
                        tm0 = now_ms();
                        prof.gqa_ms += tm0 - ta0;
                    }

                    // ===================== MOE FFN BLOCK =====================
                    #pragma omp single
                    {
                        rms_norm_avx2(x.data(), L.ffn_norm.data(), xn.data(), D, hp.rms_eps);
                        quantize_f32_to_q8_0(xn.data(), xq_r.data(), D);
                    }

                    // Parallel Vec-LUT prep (nowait!) + Router Q8_0 GEMV share one barrier
                    #pragma omp for schedule(static) nowait
                    for (int g = 0; g < ng_d; ++g) {
                        prepare_veclut_act_range_6b(xn.data(), g, g + 1, act_d);
                    }
                    #pragma omp for schedule(static)
                    for (int e = 0; e < hp.n_experts; ++e) {
                        router_logits[static_cast<std::size_t>(e)] = vec_dot_q8_0_avx2(
                            L.router_q8.data() + static_cast<std::size_t>(e) * nb_r, xq_r.data(), D);
                    }

                    // Softmax + Top-K selection + FP32 renorm
                    #pragma omp single
                    {
                        float rmax = router_logits[0];
                        for (int e = 1; e < hp.n_experts; ++e) {
                            if (router_logits[static_cast<std::size_t>(e)] > rmax) rmax = router_logits[static_cast<std::size_t>(e)];
                        }
                        double rsum = 0.0;
                        for (int e = 0; e < hp.n_experts; ++e) {
                            const float p = std::exp(router_logits[static_cast<std::size_t>(e)] - rmax);
                            router_probs[static_cast<std::size_t>(e)] = p;
                            rsum += p;
                        }
                        const float inv_rsum = static_cast<float>(1.0 / rsum);
                        for (int e = 0; e < hp.n_experts; ++e) router_probs[static_cast<std::size_t>(e)] *= inv_rsum;

                        for (int k = 0; k < K_USED; ++k) {
                            int best = -1; float bv = -1.0f;
                            for (int e = 0; e < hp.n_experts; ++e) {
                                bool used = false;
                                for (int j = 0; j < k; ++j) if (top_e[j] == e) { used = true; break; }
                                const float p = router_probs[static_cast<std::size_t>(e)];
                                if (!used && std::isfinite(p) && p > bv) {
                                    bv = p;
                                    best = e;
                                }
                            }
                            if (best < 0) {
                                // Fallback on NaN / all -inf router logits: pick first unused expert with weight 0
                                for (int e = 0; e < hp.n_experts; ++e) {
                                    bool used = false;
                                    for (int j = 0; j < k; ++j) if (top_e[j] == e) { used = true; break; }
                                    if (!used) { best = e; break; }
                                }
                                bv = 0.0f;
                            }
                            top_e[k] = best;
                            top_w[k] = bv;
                        }
                        if (hp.expert_weights_norm) {
                            float sw = 0.0f;
                            for (int k = 0; k < K_USED; ++k) sw += top_w[k];
                            const float inv_sw = (sw > 1e-12f) ? (hp.expert_weights_scale / sw) : 0.0f;
                            for (int k = 0; k < K_USED; ++k) top_w[k] *= inv_sw;
                        } else {
                            for (int k = 0; k < K_USED; ++k) top_w[k] *= hp.expert_weights_scale;
                        }
                    }

                    // Fused Gate + Up across all Top-8 experts (256 tiles, shared 16 KiB act_d in L1d)
                    #pragma omp for schedule(static)
                    for (int job = 0; job < tot_gu; ++job) {
                        const int k = job / (2 * n_gu_tiles);
                        const int rem = job % (2 * n_gu_tiles);
                        const bool is_up = (rem >= n_gu_tiles);
                        const int t = is_up ? (rem - n_gu_tiles) : rem;
                        const int e = top_e[k];
                        if (!is_up) {
                            gemv_veclut_tq2_1t_tile(L.exp_gate_lut[static_cast<std::size_t>(e)], t, act_d,
                                                    exp_gate.data() + static_cast<std::size_t>(k) * hp.ffn_exp + t * 32);
                        } else {
                            gemv_veclut_tq2_1t_tile(L.exp_up_lut[static_cast<std::size_t>(e)], t, act_d,
                                                    exp_up.data() + static_cast<std::size_t>(k) * hp.ffn_exp + t * 32);
                        }
                    }

                    // Clamp-7 SwiGLU + prepare 8 VecLutAct (4 KiB each = 32 KiB total) in parallel
                    #pragma omp for schedule(static)
                    for (int k = 0; k < K_USED; ++k) {
                        const float *g = exp_gate.data() + static_cast<std::size_t>(k) * hp.ffn_exp;
                        const float *u = exp_up.data() + static_cast<std::size_t>(k) * hp.ffn_exp;
                        float *h = exp_h.data() + static_cast<std::size_t>(k) * hp.ffn_exp;
                        for (int i = 0; i < hp.ffn_exp; ++i) {
                            const float gc = std::min(g[i], clamp_v);
                            const float uc = std::clamp(u[i], -clamp_v, clamp_v);
                            h[i] = silu_f32(gc) * uc;
                        }
                        prepare_veclut_act_range_6b(h, 0, hp.ffn_exp / 64, act_exp[static_cast<std::size_t>(k)]);
                    }

                    // Contiguous k-outer / t-inner Down: streams 88 KiB sequentially per expert (pins 4 KiB act_exp[k] in L1d!)
                    for (int k = 0; k < K_USED; ++k) {
                        const auto &mat = L.exp_down_lut[static_cast<std::size_t>(top_e[k])];
                        const auto &act_k = act_exp[static_cast<std::size_t>(k)];
                        const float wk = top_w[k];
                        for (int t = dn_t0; t < dn_t1; ++t) {
                            gemv_veclut_tq2_1t_tile(mat, t, act_k, x.data() + t * 32, true, wk);
                        }
                    }
                    #pragma omp barrier

                    if (is_t0) prof.moe_ms += now_ms() - tm0;
                }
            }
        } else {
            // Exact FP32 TQ2_0 reference path
            for (int l = 0; l < hp.n_layers; ++l) {
                auto &L = layers[static_cast<std::size_t>(l)];

                const double ta0 = now_ms();
                rms_norm_avx2(x.data(), L.attn_norm.data(), xn.data(), D, hp.rms_eps);
                const int t_start = L.is_swa ? std::max(0, pos - L.kv_cap + 1) : 0;
                const int kv_slot = pos % L.kv_cap;

                gemv_tq2_0_f32_exact(L.wq_raw, xn.data(), q_buf.data(), q_dim, D, n_threads);
                gemv_tq2_0_f32_exact(L.wk_raw, xn.data(), k_buf.data(), kv_dim, D, n_threads);
                gemv_tq2_0_f32_exact(L.wv_raw, xn.data(), v_buf.data(), kv_dim, D, n_threads);
                for (int h = 0; h < hp.n_head; ++h) {
                    float *qh = q_buf.data() + h * hp.head_dim;
                    rms_norm_avx2(qh, L.attn_q_norm.data(), qh, hp.head_dim, hp.rms_eps);
                }
                for (int h = 0; h < hp.n_head_kv; ++h) {
                    float *kh = k_buf.data() + h * hp.head_dim;
                    rms_norm_avx2(kh, L.attn_k_norm.data(), kh, hp.head_dim, hp.rms_eps);
                }
                if (L.is_swa) {
                    apply_partial_neox_rope(q_buf.data(), hp.n_head);
                    apply_partial_neox_rope(k_buf.data(), hp.n_head_kv);
                }
                for (int hkv = 0; hkv < hp.n_head_kv; ++hkv) {
                    f32_to_f16_vec(k_buf.data() + hkv * hp.head_dim, L.k_ptr(hkv, kv_slot), hp.head_dim);
                    f32_to_f16_vec(v_buf.data() + hkv * hp.head_dim, L.v_ptr(hkv, kv_slot), hp.head_dim);
                }

                #pragma omp parallel for schedule(static) num_threads(n_threads)
                for (int hq = 0; hq < hp.n_head; ++hq) {
                    const int hkv = hq / gqa_ratio;
                    const float *qh = q_buf.data() + hq * hp.head_dim;
                    float *oh = attn_out.data() + hq * hp.head_dim;
                    std::memset(oh, 0, static_cast<std::size_t>(hp.head_dim) * sizeof(float));
                    float m_max = -1e30f, l_sum = 0.0f;
                    for (int t = t_start; t <= pos; ++t) {
                        const int slot = t % L.kv_cap;
                        const uint16_t *kt = L.k_ptr(hkv, slot);
                        const uint16_t *vt = L.v_ptr(hkv, slot);
                        float dot = 0.0f;
                        for (int d = 0; d < hp.head_dim; ++d) dot += qh[d] * f16_to_f32(kt[d]);
                        const float sc = dot * attn_scale;
                        if (sc > m_max) {
                            const float corr = (l_sum > 0.0f) ? std::exp(m_max - sc) : 0.0f;
                            m_max = sc; l_sum = l_sum * corr + 1.0f;
                            for (int d = 0; d < hp.head_dim; ++d) oh[d] = oh[d] * corr + f16_to_f32(vt[d]);
                        } else {
                            const float w = std::exp(sc - m_max);
                            l_sum += w;
                            for (int d = 0; d < hp.head_dim; ++d) oh[d] += w * f16_to_f32(vt[d]);
                        }
                    }
                    const float inv_l = (l_sum > 0.0f && std::isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
                    for (int d = 0; d < hp.head_dim; ++d) oh[d] *= inv_l;
                }
                gemv_tq2_0_f32_exact(L.wo_raw, attn_out.data(), exp_out_exact.data(), D, q_dim, n_threads);
                for (int i = 0; i < D; ++i) x[static_cast<std::size_t>(i)] += exp_out_exact[static_cast<std::size_t>(i)];
                prof.gqa_ms += now_ms() - ta0;

                const double tm0 = now_ms();
                rms_norm_avx2(x.data(), L.ffn_norm.data(), xn.data(), D, hp.rms_eps);
                int top_e[16];
                float top_w[16];
                const float clamp_v = L.swiglu_clamp;

                #pragma omp parallel for schedule(static) num_threads(n_threads)
                for (int e = 0; e < hp.n_experts; ++e) {
                    const float *rw = L.router_f32.data() + static_cast<std::size_t>(e) * D;
                    float s = 0.0f;
                    for (int i = 0; i < D; ++i) s += rw[i] * xn[static_cast<std::size_t>(i)];
                    router_logits[static_cast<std::size_t>(e)] = s;
                }
                float rmax = router_logits[0];
                for (int e = 1; e < hp.n_experts; ++e) rmax = std::max(rmax, router_logits[static_cast<std::size_t>(e)]);
                double rsum = 0.0;
                for (int e = 0; e < hp.n_experts; ++e) {
                    router_probs[static_cast<std::size_t>(e)] = std::exp(router_logits[static_cast<std::size_t>(e)] - rmax);
                    rsum += router_probs[static_cast<std::size_t>(e)];
                }
                for (int e = 0; e < hp.n_experts; ++e) router_probs[static_cast<std::size_t>(e)] /= static_cast<float>(rsum);
                for (int k = 0; k < K_USED; ++k) {
                    int best = -1; float bv = -1.0f;
                    for (int e = 0; e < hp.n_experts; ++e) {
                        bool used = false;
                        for (int j = 0; j < k; ++j) if (top_e[j] == e) { used = true; break; }
                        const float p = router_probs[static_cast<std::size_t>(e)];
                        if (!used && std::isfinite(p) && p > bv) {
                            bv = p;
                            best = e;
                        }
                    }
                    if (best < 0) {
                        for (int e = 0; e < hp.n_experts; ++e) {
                            bool used = false;
                            for (int j = 0; j < k; ++j) if (top_e[j] == e) { used = true; break; }
                            if (!used) { best = e; break; }
                        }
                        bv = 0.0f;
                    }
                    top_e[k] = best; top_w[k] = bv;
                }
                if (hp.expert_weights_norm) {
                    float sw = 0.0f;
                    for (int k = 0; k < K_USED; ++k) sw += top_w[k];
                    const float inv_sw = (sw > 1e-12f) ? (hp.expert_weights_scale / sw) : 0.0f;
                    for (int k = 0; k < K_USED; ++k) top_w[k] *= inv_sw;
                } else {
                    for (int k = 0; k < K_USED; ++k) top_w[k] *= hp.expert_weights_scale;
                }
                for (int k = 0; k < K_USED; ++k) {
                    const int e = top_e[k];
                    float *g = exp_gate.data() + static_cast<std::size_t>(k) * hp.ffn_exp;
                    float *u = exp_up.data()   + static_cast<std::size_t>(k) * hp.ffn_exp;
                    float *h = exp_h.data()    + static_cast<std::size_t>(k) * hp.ffn_exp;
                    gemv_tq2_0_f32_exact(L.exps_gate_raw + static_cast<std::size_t>(e) * L.exp_gate_stride, xn.data(), g, hp.ffn_exp, D, n_threads);
                    gemv_tq2_0_f32_exact(L.exps_up_raw   + static_cast<std::size_t>(e) * L.exp_up_stride,   xn.data(), u, hp.ffn_exp, D, n_threads);
                    for (int i = 0; i < hp.ffn_exp; ++i) {
                        const float gc = std::min(g[i], clamp_v);
                        const float uc = std::clamp(u[i], -clamp_v, clamp_v);
                        h[i] = silu_f32(gc) * uc;
                    }
                    gemv_tq2_0_f32_exact(L.exps_down_raw + static_cast<std::size_t>(e) * L.exp_down_stride, h, exp_out_exact.data(), D, hp.ffn_exp, n_threads);
                    for (int i = 0; i < D; ++i) x[static_cast<std::size_t>(i)] += top_w[k] * exp_out_exact[static_cast<std::size_t>(i)];
                }
                prof.moe_ms += now_ms() - tm0;
            }
        }

        // ===================== FINAL NORM & LM HEAD =====================
        int32_t next_tok = 0;
        if (compute_logits) {
            const double tl0 = now_ms();
            rms_norm_avx2(x.data(), output_norm.data(), xn.data(), D, hp.rms_eps);
            if (use_sieve && lm_sieve.ready) {
                next_tok = lm_sieve.score_and_argmax(output_q4k_ram.data(), xn.data(), logits.data(), sieve_k, n_threads);
            } else {
                const std::size_t rb = static_cast<std::size_t>(D / 256) * sizeof(BlockQ4_K);
                #pragma omp parallel for schedule(static) num_threads(n_threads)
                for (int v = 0; v < hp.vocab_size; ++v) {
                    logits[static_cast<std::size_t>(v)] = vec_dot_q4_k_f32_avx2(
                        reinterpret_cast<const BlockQ4_K *>(output_q4k_ram.data() + static_cast<std::size_t>(v) * rb),
                        xn.data(), D);
                }
                float best_v = logits[0];
                next_tok = 0;
                for (int v = 1; v < hp.vocab_size; ++v) {
                    if (logits[static_cast<std::size_t>(v)] > best_v) {
                        best_v = logits[static_cast<std::size_t>(v)];
                        next_tok = v;
                    }
                }
            }
            prof.lm_ms += now_ms() - tl0;
        }
        prof.total_ms += now_ms() - t_all0;
        return next_tok;
    }

    // Batched prefill for prompt tokens [pos0 .. pos0 + n_toks - 1] (no lm_head logits).
    // Loads attention & router weights ONCE per chunk (up to 64 tokens) and groups MoE
    // tokens by active expert so each expert weight is loaded once per chunk.
    void step_prefill_batch(const int32_t *toks, int n_toks, int pos0, StepProfile &prof) {
        if (n_toks <= 0) return;
        const auto &hp = gguf.hp;
        if (pos0 < 0 || pos0 + n_toks > max_seq) {
            throw std::out_of_range("MapleRuntime::step_prefill_batch: pos range exceeds max_seq");
        }
        for (int i = 0; i < n_toks; ++i) {
            if (toks[i] < 0 || toks[i] >= hp.vocab_size) {
                throw std::out_of_range("MapleRuntime::step_prefill_batch: tok_id out of range");
            }
        }
        if (!use_veclut || n_toks < 2) {
            for (int i = 0; i < n_toks; ++i) {
                step_token(toks[i], pos0 + i, prof, false);
            }
            return;
        }

        const double t_all0 = now_ms();
        const int D = hp.d_model;
        const int q_dim = hp.n_head * hp.head_dim;
        const int kv_dim = hp.n_head_kv * hp.head_dim;
        const int gqa_ratio = hp.n_head / hp.n_head_kv;
        const int K_USED = hp.n_experts_used;
        const int half_rot = hp.rope_dim / 2;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hp.head_dim));
        const int nq_t = q_dim / 32;
        const int nk_t = kv_dim / 32;
        const int tot_qkv = nq_t + 2 * nk_t;
        const int no_t = D / 32;
        const int ng_d = D / 64;
        const int ng_q = q_dim / 64;
        const int nb_r = D / 32;
        const int n_gu_tiles = hp.ffn_exp / 32;
        const int n_dn_tiles = D / 32;

        constexpr int max_chunk = 64;

        const int alloc_B = std::min(max_chunk, n_toks);
        std::vector<float> X(static_cast<std::size_t>(alloc_B) * D);
        std::vector<float> XN(static_cast<std::size_t>(alloc_B) * D);
        std::vector<float> Q(static_cast<std::size_t>(alloc_B) * q_dim);
        std::vector<float> K_buf(static_cast<std::size_t>(alloc_B) * kv_dim);
        std::vector<float> V_buf(static_cast<std::size_t>(alloc_B) * kv_dim);
        std::vector<float> A_out(static_cast<std::size_t>(alloc_B) * q_dim);
        const int max_d_k = std::max(D, q_dim);
        std::vector<VecLutAct> act_b(static_cast<std::size_t>(alloc_B));
        for (int b = 0; b < alloc_B; ++b) {
            act_b[static_cast<std::size_t>(b)].K = max_d_k;
            act_b[static_cast<std::size_t>(b)].lut.resize(static_cast<std::size_t>(max_d_k / 64) * 512ULL);
            act_b[static_cast<std::size_t>(b)].x_sc.resize(static_cast<std::size_t>(max_d_k / 64));
        }
        std::vector<ActQ8_0> xq_b(static_cast<std::size_t>(alloc_B) * nb_r);
        std::vector<float> rtr_logits(static_cast<std::size_t>(alloc_B) * hp.n_experts);
        std::vector<int>   top_e_b(static_cast<std::size_t>(alloc_B) * K_USED);
        std::vector<float> top_w_b(static_cast<std::size_t>(alloc_B) * K_USED);
        struct ExpAssign { int b; int k; float w; };
        std::vector<std::vector<ExpAssign>> buckets(static_cast<std::size_t>(hp.n_experts));
        std::vector<int> active_exps;
        active_exps.reserve(static_cast<std::size_t>(hp.n_experts));
        std::vector<float> exp_g_b(static_cast<std::size_t>(alloc_B) * K_USED * hp.ffn_exp);
        std::vector<float> exp_u_b(static_cast<std::size_t>(alloc_B) * K_USED * hp.ffn_exp);
        std::vector<float> exp_h_b(static_cast<std::size_t>(alloc_B) * K_USED * hp.ffn_exp);
        std::vector<VecLutAct> act_exp_b(static_cast<std::size_t>(alloc_B) * K_USED);
        for (int i = 0; i < alloc_B * K_USED; ++i) {
            act_exp_b[static_cast<std::size_t>(i)].K = hp.ffn_exp;
            act_exp_b[static_cast<std::size_t>(i)].lut.resize(static_cast<std::size_t>(hp.ffn_exp / 64) * 512ULL);
            act_exp_b[static_cast<std::size_t>(i)].x_sc.resize(static_cast<std::size_t>(hp.ffn_exp / 64));
        }
        std::vector<float> rope_cos_b(static_cast<std::size_t>(alloc_B) * std::max(1, half_rot));
        std::vector<float> rope_sin_b(static_cast<std::size_t>(alloc_B) * std::max(1, half_rot));

        for (int off = 0; off < n_toks; off += max_chunk) {
            const int B = std::min(max_chunk, n_toks - off);
            const int c_pos0 = pos0 + off;

            #pragma omp parallel num_threads(n_threads)
            {
                const bool is_t0 = (omp_get_thread_num() == 0);

                // 1. Embeddings + per-position RoPE tables
                #pragma omp for schedule(static)
                for (int b = 0; b < B; ++b) {
                    const uint16_t *emb_row = token_embd_ram.data() + static_cast<std::size_t>(toks[off + b]) * D;
                    float *xb = X.data() + static_cast<std::size_t>(b) * D;
                    for (int i = 0; i < D; i += 8) {
                        _mm256_storeu_ps(xb + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(emb_row + i))));
                    }
                    const int p = c_pos0 + b;
                    for (int d = 0; d < half_rot; ++d) {
                        const float ang = static_cast<float>(p) * rope_inv_freq[static_cast<std::size_t>(d)];
                        rope_cos_b[static_cast<std::size_t>(b) * half_rot + d] = std::cos(ang);
                        rope_sin_b[static_cast<std::size_t>(b) * half_rot + d] = std::sin(ang);
                    }
                }

                for (int l = 0; l < hp.n_layers; ++l) {
                    auto &L = layers[static_cast<std::size_t>(l)];
                    const float clamp_v = L.swiglu_clamp;

                    // ===================== ATTENTION BLOCK =====================
                    double ta0 = 0.0;
                    if (is_t0) ta0 = now_ms();

                    #pragma omp for schedule(static)
                    for (int b = 0; b < B; ++b) {
                        const float *xb = X.data() + static_cast<std::size_t>(b) * D;
                        float *xnb = XN.data() + static_cast<std::size_t>(b) * D;
                        rms_norm_avx2(xb, L.attn_norm.data(), xnb, D, hp.rms_eps);
                        prepare_veclut_act_range_6b(xnb, 0, ng_d, act_b[static_cast<std::size_t>(b)]);
                    }

                    // Batched Q + K + V: each 16 KiB W tile stays in L1d across all B tokens!
                    #pragma omp for schedule(static)
                    for (int job = 0; job < tot_qkv; ++job) {
                        if (job < nq_t) {
                            for (int b = 0; b < B; ++b) {
                                gemv_veclut_tq2_1t_tile(L.wq_lut, job, act_b[static_cast<std::size_t>(b)],
                                                        Q.data() + static_cast<std::size_t>(b) * q_dim + job * 32);
                            }
                        } else if (job < nq_t + nk_t) {
                            const int t = job - nq_t;
                            for (int b = 0; b < B; ++b) {
                                gemv_veclut_tq2_1t_tile(L.wk_lut, t, act_b[static_cast<std::size_t>(b)],
                                                        K_buf.data() + static_cast<std::size_t>(b) * kv_dim + t * 32);
                            }
                        } else {
                            const int t = job - nq_t - nk_t;
                            for (int b = 0; b < B; ++b) {
                                gemv_veclut_tq2_1t_tile(L.wv_lut, t, act_b[static_cast<std::size_t>(b)],
                                                        V_buf.data() + static_cast<std::size_t>(b) * kv_dim + t * 32);
                            }
                        }
                    }

                    // Per-head QK-Norm + partial NeoX RoPE (SWA) + KV cache store
                    // Per-head QK-Norm + partial NeoX RoPE (SWA) in-place on Q and K_buf.
                    // Do NOT write into L.k_cache/L.v_cache until AFTER causal GQA finishes, so
                    // SWA ring-buffer wrap can never overwrite slots still needed by earlier tokens in the chunk!
                    #pragma omp for schedule(static)
                    for (int b = 0; b < B; ++b) {
                        const float *rc = rope_cos_b.data() + static_cast<std::size_t>(b) * half_rot;
                        const float *rs = rope_sin_b.data() + static_cast<std::size_t>(b) * half_rot;
                        float *qb = Q.data() + static_cast<std::size_t>(b) * q_dim;
                        float *kb = K_buf.data() + static_cast<std::size_t>(b) * kv_dim;

                        for (int h = 0; h < hp.n_head; ++h) {
                            float *qh = qb + h * hp.head_dim;
                            rms_norm_avx2(qh, L.attn_q_norm.data(), qh, hp.head_dim, hp.rms_eps);
                            if (L.is_swa && half_rot > 0) {
                                for (int d = 0; d < half_rot; ++d) {
                                    const float x0 = qh[d], x1 = qh[d + half_rot];
                                    qh[d] = x0 * rc[d] - x1 * rs[d];
                                    qh[d + half_rot] = x0 * rs[d] + x1 * rc[d];
                                }
                            }
                        }
                        for (int h = 0; h < hp.n_head_kv; ++h) {
                            float *kh = kb + h * hp.head_dim;
                            rms_norm_avx2(kh, L.attn_k_norm.data(), kh, hp.head_dim, hp.rms_eps);
                            if (L.is_swa && half_rot > 0) {
                                for (int d = 0; d < half_rot; ++d) {
                                    const float x0 = kh[d], x1 = kh[d + half_rot];
                                    kh[d] = x0 * rc[d] - x1 * rs[d];
                                    kh[d + half_rot] = x0 * rs[d] + x1 * rc[d];
                                }
                            }
                        }
                        // Round-trip current chunk K/V through FP16 so batched prefill matches step_token() bit-for-bit
                        float *vb = V_buf.data() + static_cast<std::size_t>(b) * kv_dim;
                        for (int d = 0; d < kv_dim; d += 8) {
                            const __m128i kh16 = _mm256_cvtps_ph(_mm256_loadu_ps(kb + d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            _mm256_storeu_ps(kb + d, _mm256_cvtph_ps(kh16));
                            const __m128i vh16 = _mm256_cvtps_ph(_mm256_loadu_ps(vb + d), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                            _mm256_storeu_ps(vb + d, _mm256_cvtph_ps(vh16));
                        }
                    }

                    // Parallel Causal GQA over B * n_head:
                    //   t < c_pos0 -> read from L.k_cache/L.v_cache
                    //   t >= c_pos0 -> read directly from K_buf/V_buf (immune to SWA ring wrap!)
                    #pragma omp for schedule(dynamic, 4)
                    for (int job = 0; job < B * hp.n_head; ++job) {
                        const int b = job / hp.n_head;
                        const int hq = job % hp.n_head;
                        const int hkv = hq / gqa_ratio;
                        const int pos = c_pos0 + b;
                        const int t_start = L.is_swa ? std::max(0, pos - L.kv_cap + 1) : 0;
                        const float *qh = Q.data() + static_cast<std::size_t>(b) * q_dim + hq * hp.head_dim;
                        float *oh = A_out.data() + static_cast<std::size_t>(b) * q_dim + hq * hp.head_dim;
                        std::memset(oh, 0, static_cast<std::size_t>(hp.head_dim) * sizeof(float));

                        float m_max = -1e30f;
                        float l_sum = 0.0f;
                        for (int t = t_start; t <= pos; ++t) {
                            __m256 vdot = _mm256_setzero_ps();
                            if (t < c_pos0) {
                                const int slot = t % L.kv_cap;
                                const uint16_t *kt16 = L.k_ptr(hkv, slot);
                                const uint16_t *vt16 = L.v_ptr(hkv, slot);
                                for (int d = 0; d < hp.head_dim; d += 8) {
                                    const __m256 vk = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(kt16 + d)));
                                    vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), vk, vdot);
                                }
                                const float sc = hsum256_ps(vdot) * attn_scale;
                                if (sc > m_max) {
                                    const float corr = (l_sum > 0.0f) ? fast_exp_neg(m_max - sc) : 0.0f;
                                    m_max = sc;
                                    l_sum = l_sum * corr + 1.0f;
                                    const __m256 vc = _mm256_set1_ps(corr);
                                    for (int d = 0; d < hp.head_dim; d += 8) {
                                        const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vt16 + d)));
                                        _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(_mm256_loadu_ps(oh + d), vc, vv));
                                    }
                                } else {
                                    const float w = fast_exp_neg(sc - m_max);
                                    l_sum += w;
                                    const __m256 vw = _mm256_set1_ps(w);
                                    for (int d = 0; d < hp.head_dim; d += 8) {
                                        const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(vt16 + d)));
                                        _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, vv, _mm256_loadu_ps(oh + d)));
                                    }
                                }
                            } else {
                                const int cb = t - c_pos0;
                                const float *kt = K_buf.data() + static_cast<std::size_t>(cb) * kv_dim + hkv * hp.head_dim;
                                const float *vt = V_buf.data() + static_cast<std::size_t>(cb) * kv_dim + hkv * hp.head_dim;
                                for (int d = 0; d < hp.head_dim; d += 8) {
                                    vdot = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kt + d), vdot);
                                }
                                const float sc = hsum256_ps(vdot) * attn_scale;
                                if (sc > m_max) {
                                    const float corr = (l_sum > 0.0f) ? fast_exp_neg(m_max - sc) : 0.0f;
                                    m_max = sc;
                                    l_sum = l_sum * corr + 1.0f;
                                    const __m256 vc = _mm256_set1_ps(corr);
                                    for (int d = 0; d < hp.head_dim; d += 8) {
                                        _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(_mm256_loadu_ps(oh + d), vc, _mm256_loadu_ps(vt + d)));
                                    }
                                } else {
                                    const float w = fast_exp_neg(sc - m_max);
                                    l_sum += w;
                                    const __m256 vw = _mm256_set1_ps(w);
                                    for (int d = 0; d < hp.head_dim; d += 8) {
                                        _mm256_storeu_ps(oh + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vt + d), _mm256_loadu_ps(oh + d)));
                                    }
                                }
                            }
                        }
                        const float inv_l_val = (l_sum > 0.0f && std::isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
                        const __m256 inv_l = _mm256_set1_ps(inv_l_val);
                        for (int d = 0; d < hp.head_dim; d += 8) {
                            _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), inv_l));
                        }
                    }

                    // Commit only the last min(B, L.kv_cap) tokens into the head-major FP16 ring buffer (all distinct slots -> race-free!)
                    const int b_kv_start = std::max(0, B - L.kv_cap);
                    #pragma omp for schedule(static) nowait
                    for (int b = b_kv_start; b < B; ++b) {
                        const int kv_slot = (c_pos0 + b) % L.kv_cap;
                        const float *kb = K_buf.data() + static_cast<std::size_t>(b) * kv_dim;
                        const float *vb = V_buf.data() + static_cast<std::size_t>(b) * kv_dim;
                        for (int hkv = 0; hkv < hp.n_head_kv; ++hkv) {
                            f32_to_f16_vec(kb + hkv * hp.head_dim, L.k_ptr(hkv, kv_slot), hp.head_dim);
                            f32_to_f16_vec(vb + hkv * hp.head_dim, L.v_ptr(hkv, kv_slot), hp.head_dim);
                        }
                    }

                    #pragma omp for schedule(static)
                    for (int b = 0; b < B; ++b) {
                        prepare_veclut_act_range_6b(A_out.data() + static_cast<std::size_t>(b) * q_dim,
                                                 0, ng_q, act_b[static_cast<std::size_t>(b)]);
                    }

                    // Batched Output projection wo_lut into residual X
                    #pragma omp for schedule(static)
                    for (int t = 0; t < no_t; ++t) {
                        for (int b = 0; b < B; ++b) {
                            gemv_veclut_tq2_1t_tile(L.wo_lut, t, act_b[static_cast<std::size_t>(b)],
                                                    X.data() + static_cast<std::size_t>(b) * D + t * 32, true, 1.0f);
                        }
                    }

                    double tm0 = 0.0;
                    if (is_t0) {
                        tm0 = now_ms();
                        prof.gqa_ms += tm0 - ta0;
                    }

                    // ===================== MOE FFN BLOCK =====================
                    #pragma omp for schedule(static)
                    for (int b = 0; b < B; ++b) {
                        const float *xb = X.data() + static_cast<std::size_t>(b) * D;
                        float *xnb = XN.data() + static_cast<std::size_t>(b) * D;
                        rms_norm_avx2(xb, L.ffn_norm.data(), xnb, D, hp.rms_eps);
                        quantize_f32_to_q8_0(xnb, xq_b.data() + static_cast<std::size_t>(b) * nb_r, D);
                        prepare_veclut_act_range_6b(xnb, 0, ng_d, act_b[static_cast<std::size_t>(b)]);
                    }

                    // Batched Router Q8_0 GEMV: each router row loaded ONCE for all B tokens
                    #pragma omp for schedule(static)
                    for (int e = 0; e < hp.n_experts; ++e) {
                        const BlockQ8_0 *rw = L.router_q8.data() + static_cast<std::size_t>(e) * nb_r;
                        for (int b = 0; b < B; ++b) {
                            rtr_logits[static_cast<std::size_t>(b) * hp.n_experts + e] =
                                vec_dot_q8_0_avx2(rw, xq_b.data() + static_cast<std::size_t>(b) * nb_r, D);
                        }
                    }

                    // Parallel Softmax + Top-K per token
                    #pragma omp for schedule(static)
                    for (int b = 0; b < B; ++b) {
                        const float *rl = rtr_logits.data() + static_cast<std::size_t>(b) * hp.n_experts;
                        float probs_loc[512];
                        float rmax = rl[0];
                        for (int e = 1; e < hp.n_experts; ++e) if (rl[e] > rmax) rmax = rl[e];
                        double rsum = 0.0;
                        for (int e = 0; e < hp.n_experts; ++e) {
                            const float p = std::exp(rl[e] - rmax);
                            probs_loc[e] = p;
                            rsum += p;
                        }
                        const float inv_rsum = static_cast<float>(1.0 / rsum);
                        for (int e = 0; e < hp.n_experts; ++e) probs_loc[e] *= inv_rsum;

                        int *te = top_e_b.data() + static_cast<std::size_t>(b) * K_USED;
                        float *tw = top_w_b.data() + static_cast<std::size_t>(b) * K_USED;
                        for (int k = 0; k < K_USED; ++k) {
                            int best = -1; float bv = -1.0f;
                            for (int e = 0; e < hp.n_experts; ++e) {
                                bool used = false;
                                for (int j = 0; j < k; ++j) if (te[j] == e) { used = true; break; }
                                if (!used && std::isfinite(probs_loc[e]) && probs_loc[e] > bv) { bv = probs_loc[e]; best = e; }
                            }
                            if (best < 0) {
                                for (int e = 0; e < hp.n_experts; ++e) {
                                    bool used = false;
                                    for (int j = 0; j < k; ++j) if (te[j] == e) { used = true; break; }
                                    if (!used) { best = e; break; }
                                }
                                bv = 0.0f;
                            }
                            te[k] = best; tw[k] = bv;
                        }
                        if (hp.expert_weights_norm) {
                            float sw = 0.0f;
                            for (int k = 0; k < K_USED; ++k) sw += tw[k];
                            const float inv_sw = (sw > 1e-12f) ? (hp.expert_weights_scale / sw) : 0.0f;
                            for (int k = 0; k < K_USED; ++k) tw[k] *= inv_sw;
                        } else {
                            for (int k = 0; k < K_USED; ++k) tw[k] *= hp.expert_weights_scale;
                        }
                    }

                    // Group (b, k, w) by expert ID so each active expert loads weights ONCE per chunk
                    #pragma omp single
                    {
                        for (int e = 0; e < hp.n_experts; ++e) buckets[static_cast<std::size_t>(e)].clear();
                        active_exps.clear();
                        for (int b = 0; b < B; ++b) {
                            for (int k = 0; k < K_USED; ++k) {
                                const int e = top_e_b[static_cast<std::size_t>(b) * K_USED + k];
                                const float w = top_w_b[static_cast<std::size_t>(b) * K_USED + k];
                                auto &bk = buckets[static_cast<std::size_t>(e)];
                                if (bk.empty()) active_exps.push_back(e);
                                bk.push_back({b, k, w});
                            }
                        }
                    }

                    const int n_act_e = static_cast<int>(active_exps.size());
                    const int tot_gu_jobs = n_act_e * 2 * n_gu_tiles;

                    // Expert-grouped Gate + Up
                    #pragma omp for schedule(dynamic, 4)
                    for (int job = 0; job < tot_gu_jobs; ++job) {
                        const int ae = job / (2 * n_gu_tiles);
                        const int rem = job % (2 * n_gu_tiles);
                        const bool is_up = (rem >= n_gu_tiles);
                        const int t = is_up ? (rem - n_gu_tiles) : rem;
                        const int e = active_exps[static_cast<std::size_t>(ae)];
                        const auto &mat = is_up ? L.exp_up_lut[static_cast<std::size_t>(e)]
                                                : L.exp_gate_lut[static_cast<std::size_t>(e)];
                        float *dst_base = is_up ? exp_u_b.data() : exp_g_b.data();
                        for (const auto &asgn : buckets[static_cast<std::size_t>(e)]) {
                            const std::size_t slot = static_cast<std::size_t>(asgn.b) * K_USED + asgn.k;
                            gemv_veclut_tq2_1t_tile(mat, t, act_b[static_cast<std::size_t>(asgn.b)],
                                                    dst_base + slot * hp.ffn_exp + t * 32);
                        }
                    }

                    // Parallel Clamp-7 SwiGLU + VecLutAct prep for all B * K_USED expert activations
                    #pragma omp for schedule(static)
                    for (int idx = 0; idx < B * K_USED; ++idx) {
                        const float *g = exp_g_b.data() + static_cast<std::size_t>(idx) * hp.ffn_exp;
                        const float *u = exp_u_b.data() + static_cast<std::size_t>(idx) * hp.ffn_exp;
                        float *h = exp_h_b.data() + static_cast<std::size_t>(idx) * hp.ffn_exp;
                        for (int i = 0; i < hp.ffn_exp; ++i) {
                            const float gc = std::min(g[i], clamp_v);
                            const float uc = std::clamp(u[i], -clamp_v, clamp_v);
                            h[i] = silu_f32(gc) * uc;
                        }
                        prepare_veclut_act_range_6b(h, 0, hp.ffn_exp / 64, act_exp_b[static_cast<std::size_t>(idx)]);
                    }

                    // Expert-grouped Down across 64 disjoint output tiles (0 atomics, 4 KiB tile in L1d!)
                    #pragma omp for schedule(static)
                    for (int t = 0; t < n_dn_tiles; ++t) {
                        for (int ae = 0; ae < n_act_e; ++ae) {
                            const int e = active_exps[static_cast<std::size_t>(ae)];
                            const auto &mat = L.exp_down_lut[static_cast<std::size_t>(e)];
                            for (const auto &asgn : buckets[static_cast<std::size_t>(e)]) {
                                const std::size_t slot = static_cast<std::size_t>(asgn.b) * K_USED + asgn.k;
                                gemv_veclut_tq2_1t_tile(mat, t, act_exp_b[slot],
                                                        X.data() + static_cast<std::size_t>(asgn.b) * D + t * 32,
                                                        true, asgn.w);
                            }
                        }
                    }

                    if (is_t0) prof.moe_ms += now_ms() - tm0;
                }
            }
        }
        prof.total_ms += now_ms() - t_all0;
    }
};

} // namespace nem

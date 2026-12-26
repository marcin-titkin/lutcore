// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
// Model-free unit tests for Vec-LUT 2b, slice packing, 1-bit lm_head Sieve, and BPE tokenizer.

#include "bpe_tokenizer.hpp"
#include "chat_utils.hpp"
#include "gguf_nemotron.hpp"
#include "http_server.hpp"
#include "kernel_tq2_q4k.hpp"
#include "kernel_veclut_q2.hpp"
#include "maple_runtime.hpp"
#include "nemotron_runtime.hpp"
#include "repeat_penalty.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "[FAIL] %s\n", msg); ++g_failures; } \
    else { std::printf("[PASS] %s\n", msg); } \
} while (0)

static void test_veclut_parity() {
    const int M = 256, K = 512;
    const int nb_row = K / 64;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> trit_dist(0, 2);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.25f);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    std::vector<nem::BlockQ2_0> raw(static_cast<std::size_t>(M) * nb_row);
    for (auto &blk : raw) {
        blk.d_fp16 = nem::f32_to_f16(sc_dist(rng));
        for (int b = 0; b < 16; ++b) {
            uint8_t byte = 0;
            for (int k = 0; k < 4; ++k) byte |= static_cast<uint8_t>((trit_dist(rng) & 3) << (k * 2));
            blk.qs[b] = byte;
        }
    }

    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) x[i] = x_dist(rng);

    std::vector<float> y_ref(M, 0.0f), y_1t(M, 0.0f), y_3t(M, 0.0f);
    nem::gemv_q2_0_f32_exact(reinterpret_cast<const uint8_t *>(raw.data()), x.data(), y_ref.data(), M, K, 1);

    auto mat = nem::pack_q2_0_to_veclut(reinterpret_cast<const uint8_t *>(raw.data()), M, K, 2);
    nem::VecLutAct act;
    nem::prepare_veclut_act(x.data(), K, act);
    nem::gemv_veclut_q2(mat, act, y_1t.data(), 1);
    nem::gemv_veclut_q2(mat, act, y_3t.data(), 3);

    double sig = 0.0, err = 0.0, dot = 0.0, nr = 0.0, nc = 0.0, max_t_diff = 0.0;
    for (int i = 0; i < M; ++i) {
        const double r = y_ref[i], c = y_1t[i];
        sig += r * r;
        err += (r - c) * (r - c);
        dot += r * c;
        nr += r * r;
        nc += c * c;
        max_t_diff = std::max(max_t_diff, std::fabs(static_cast<double>(y_1t[i] - y_3t[i])));
    }
    const double snr = 10.0 * std::log10((sig + 1e-30) / (err + 1e-30));
    const double cos_sim = dot / (std::sqrt(nr * nc) + 1e-30);
    std::printf("  Vec-LUT 2b vs Exact Q2_0 FP32: SNR=%.2f dB, cos=%.6f, 1T-vs-3T max_diff=%.2e\n", snr, cos_sim, max_t_diff);
    CHECK(snr > 35.0 && cos_sim > 0.9995, "Vec-LUT 2b parity vs Exact Q2_0 FP32 (SNR > 35 dB, cos > 0.9995)");
    CHECK(max_t_diff == 0.0, "Vec-LUT 2b 1T vs 3T bit-exact determinism");

    // Test slice packing (shared-expert split invariant)
    auto s0 = nem::pack_q2_0_to_veclut_slice(reinterpret_cast<const uint8_t *>(raw.data()), 0, M / 2, 0, K, K, 1);
    auto s1 = nem::pack_q2_0_to_veclut_slice(reinterpret_cast<const uint8_t *>(raw.data()), M / 2, M / 2, 0, K, K, 1);
    std::vector<float> y_sl(M, 0.0f);
    nem::gemv_veclut_q2(s0, act, y_sl.data(), 1);
    nem::gemv_veclut_q2(s1, act, y_sl.data() + M / 2, 1);
    double max_sl = 0.0;
    for (int i = 0; i < M; ++i) max_sl = std::max(max_sl, std::fabs(static_cast<double>(y_sl[i] - y_1t[i])));
    CHECK(max_sl == 0.0, "pack_q2_0_to_veclut_slice bit-exact vs full pack");
}

static void test_1bit_sieve() {
    const int V = 2048, K = 256;
    const int nb = K / 32;
    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<nem::BlockQ8_0> w(static_cast<std::size_t>(V) * nb);
    for (int v = 0; v < V; ++v) {
        for (int b = 0; b < nb; ++b) {
            float tmp[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) { tmp[i] = dist(rng); amax = std::max(amax, std::fabs(tmp[i])); }
            const float d = amax / 127.0f;
            auto &dst = w[static_cast<std::size_t>(v) * nb + b];
            dst.d_fp16 = nem::f32_to_f16(d);
            for (int i = 0; i < 32; ++i) dst.qs[i] = static_cast<int8_t>(std::lround(tmp[i] / d));
        }
    }

    // Plant a strong target row so top-1 is unambiguous
    const int target_v = 1337;
    std::vector<float> x(K);
    for (int i = 0; i < K; ++i) x[i] = dist(rng);
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = (amax > 1e-6f) ? (amax / 127.0f) : 1.0f;
        auto &dst = w[static_cast<std::size_t>(target_v) * nb + b];
        dst.d_fp16 = nem::f32_to_f16(d * 2.0f);
        for (int i = 0; i < 32; ++i) dst.qs[i] = static_cast<int8_t>(std::lround(x[b * 32 + i] / d));
    }

    nem::LmHead1BitSieve sieve;
    sieve.build_from_q8_0(reinterpret_cast<const uint8_t *>(w.data()), V, K, 2);
    std::vector<float> logits(V, 0.0f);
    const int32_t pred = sieve.score_and_argmax(reinterpret_cast<const uint8_t *>(w.data()), x.data(), logits.data(), 64, 2);
    CHECK(pred == target_v, "LmHead1BitSieve recovers exact top-1 candidate");

    // Regression: requesting nt > actual_nt (e.g. under OMP_THREAD_LIMIT / single-threaded nested region)
    omp_set_num_threads(1);
    std::vector<float> logits2(V, 0.0f);
    const int32_t pred2 = sieve.score_and_argmax(reinterpret_cast<const uint8_t *>(w.data()), x.data(), logits2.data(), 64, 4);
    CHECK(pred2 == target_v && logits2[static_cast<std::size_t>(target_v)] > -1e8f,
          "LmHead1BitSieve handles actual_nt < num_threads safely");

    // Regression: dim % 64 != 0 must throw instead of silently truncating
    bool bad_dim_threw = false;
    try {
        nem::LmHead1BitSieve bad_s;
        bad_s.build_from_q8_0(reinterpret_cast<const uint8_t *>(w.data()), 16, 96, 1);
    } catch (const std::exception &) { bad_dim_threw = true; }
    CHECK(bad_dim_threw, "LmHead1BitSieve::build_from_q8_0 rejects dim % 64 != 0");
}

static void test_q8_neg128_edge() {
    // P1.12 regression: weight = -128 must not wrap in _mm256_sign_epi8
    const int K = 64;
    std::vector<nem::BlockQ8_0> w(2);
    std::vector<nem::ActQ8_0> xq(2);
    for (int b = 0; b < 2; ++b) {
        w[b].d_fp16 = nem::f32_to_f16(1.0f);
        xq[b].d = 1.0f;
        for (int i = 0; i < 32; ++i) {
            w[b].qs[i] = static_cast<int8_t>(-128);
            xq[b].qs[i] = static_cast<int8_t>(1);
        }
    }
    const float res = nem::vec_dot_q8_0_avx2(w.data(), xq.data(), K);
    // Clamped -128 -> -127 gives -127 * 64 = -8128.0f (must be strictly negative, never +8192!)
    CHECK(res < -8000.0f && std::fabs(res - (-8128.0f)) < 1e-2f, "Q8_0 AVX2 dot-product handles -128 without sign wrap");
}

static void test_gguf_hardening() {
    // P0.3 regression: corrupt, truncated, bad-magic, and OOB string GGUF files must throw, never crash/UB
    auto expect_throw = [](const char *path, const std::string &bytes, const char *label) {
        {
            std::ofstream f(path, std::ios::binary);
            f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        bool threw = false;
        try {
            nem::GgufFile g;
            g.open(path);
        } catch (const std::exception &) {
            threw = true;
        }
        std::remove(path);
        CHECK(threw, label);
    };

    expect_throw("/tmp/lutcore_bad_magic.gguf", std::string(32, 'X'), "GgufFile rejects bad magic cleanly");

    // Valid magic + bad version (99)
    std::string bad_ver(24, '\0');
    std::memcpy(bad_ver.data(), "GGUF", 4);
    uint32_t v99 = 99; std::memcpy(bad_ver.data() + 4, &v99, 4);
    expect_throw("/tmp/lutcore_bad_ver.gguf", bad_ver, "GgufFile rejects unsupported version cleanly");

    // Valid magic + v3 + absurd n_kv = 0xFFFFFFFF
    std::string bad_cnt(24, '\0');
    std::memcpy(bad_cnt.data(), "GGUF", 4);
    uint32_t v3 = 3; std::memcpy(bad_cnt.data() + 4, &v3, 4);
    uint64_t huge = 0xFFFFFFFFULL; std::memcpy(bad_cnt.data() + 16, &huge, 8);
    expect_throw("/tmp/lutcore_bad_cnt.gguf", bad_cnt, "GgufFile rejects absurd KV count without bad_alloc");

    // Valid GGUF v3 header + 1 tensor ("blk.0.ssm_in.weight", type=42, offset=0) but truncated payload (16 B < 4096 B)
    {
        const char *path = "/tmp/lutcore_trunc_tensor.gguf";
        std::ofstream f(path, std::ios::binary);
        auto wpod = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
        f.write("GGUF", 4);
        wpod(uint32_t(3)); wpod(uint64_t(1)); wpod(uint64_t(0));
        const std::string tname = "blk.0.ssm_in.weight";
        wpod(uint64_t(tname.size())); f.write(tname.data(), static_cast<std::streamsize>(tname.size()));
        wpod(uint32_t(2)); wpod(uint64_t(64)); wpod(uint64_t(64));
        wpod(uint32_t(42)); wpod(uint64_t(0));
        // Pad to 32-byte alignment + 16 bytes of payload (far too short for 4096 B)
        const std::string pad(48, '\0');
        f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        f.close();

        nem::GgufFile g;
        g.open(path);
        bool caught_trunc = false, caught_type = false;
        try { (void)g.ptr("blk.0.ssm_in.weight", 4096, 42); } catch (const std::exception &) { caught_trunc = true; }
        try { (void)g.ptr("blk.0.ssm_in.weight", 8, 0); }     catch (const std::exception &) { caught_type = true; }
        std::remove(path);
        CHECK(caught_trunc, "GgufFile::ptr rejects truncated layer tensor (no SIGSEGV)");
        CHECK(caught_type,  "GgufFile::ptr rejects mismatched ggml_type cleanly");
    }

    // Regression: general.alignment = 64 must shift data_base to 128 (not hardcoded 32 -> 96) + misaligned F32 rejected
    {
        const char *path = "/tmp/lutcore_align64.gguf";
        std::ofstream f(path, std::ios::binary);
        auto wpod = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
        f.write("GGUF", 4);
        wpod(uint32_t(3)); wpod(uint64_t(2)); wpod(uint64_t(1));
        const std::string k_align = "general.alignment";
        wpod(uint64_t(k_align.size())); f.write(k_align.data(), static_cast<std::streamsize>(k_align.size()));
        wpod(uint32_t(4)); wpod(uint32_t(64));
        // Tensor 0: aligned F32 at offset 0
        const std::string t0 = "t_ok";
        wpod(uint64_t(t0.size())); f.write(t0.data(), static_cast<std::streamsize>(t0.size()));
        wpod(uint32_t(1)); wpod(uint64_t(1)); wpod(uint32_t(0)); wpod(uint64_t(0));
        // Tensor 1: misaligned F32 at offset 1
        const std::string t1 = "t_misaligned";
        wpod(uint64_t(t1.size())); f.write(t1.data(), static_cast<std::streamsize>(t1.size()));
        wpod(uint32_t(1)); wpod(uint64_t(1)); wpod(uint32_t(0)); wpod(uint64_t(1));
        const std::size_t hdr_end = static_cast<std::size_t>(f.tellp());
        const std::size_t data_base = ((hdr_end + 63ULL) / 64ULL) * 64ULL;
        const std::string pad(data_base - hdr_end, '\0');
        f.write(pad.data(), static_cast<std::streamsize>(pad.size()));
        const float val = 1.0f;
        wpod(val);
        wpod(val);
        f.close();

        nem::GgufFile g;
        g.open(path);
        const float *p_ok = reinterpret_cast<const float *>(g.ptr("t_ok", sizeof(float), 0));
        const bool align_ok = (g.alignment == 64 && g.data_base == data_base && *p_ok == 1.0f);
        bool caught_misalign = false;
        try { (void)g.ptr("t_misaligned", sizeof(float), 0); } catch (const std::exception &) { caught_misalign = true; }
        std::remove(path);
        CHECK(align_ok, "GgufFile respects general.alignment=64 and reads exact payload");
        CHECK(caught_misalign, "GgufFile::ptr rejects misaligned F32 offset (no UBSan UB)");
    }

    // Regression: 86-byte GGUF claiming 2,000,000 i32 array elements must fail before huge resize()
    {
        const char *path = "/tmp/lutcore_amp_dos.gguf";
        std::ofstream f(path, std::ios::binary);
        auto wpod = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
        f.write("GGUF", 4);
        wpod(uint32_t(3)); wpod(uint64_t(0)); wpod(uint64_t(1));
        const std::string k = "nemotron_h_moe.feed_forward_length";
        wpod(uint64_t(k.size())); f.write(k.data(), static_cast<std::streamsize>(k.size()));
        wpod(uint32_t(9)); wpod(uint32_t(4)); wpod(uint64_t(2000000ULL));
        f.close();

        bool threw = false;
        try { nem::GgufFile g; g.open(path); } catch (const std::exception &) { threw = true; }
        std::remove(path);
        CHECK(threw, "GgufFile rejects memory-amplification array count exceeding file size");
    }
}

static void test_bpe_roundtrip() {
    nem::BpeTokenizer tok;
    std::vector<std::string> vocab;
    std::vector<int32_t> types;
    tok.init({}, {}, {});
    for (int b = 0; b < 256; ++b) {
        vocab.push_back(tok.byte_to_u8[b]);
        types.push_back(1);
    }
    vocab.push_back("<|im_start|>"); types.push_back(3); // 256 (control)
    vocab.push_back("he");           types.push_back(1); // 257
    vocab.push_back("ll");           types.push_back(1); // 258
    vocab.push_back("hell");         types.push_back(1); // 259
    vocab.push_back("hello");        types.push_back(1); // 260
    vocab.push_back("!=");           types.push_back(1); // 261
    vocab.push_back("::");           types.push_back(1); // 262
    vocab.push_back("->");           types.push_back(1); // 263
    vocab.push_back("<div>");        types.push_back(1); // 264 (normal angle-bracket token!)
    vocab.push_back("<|user_def|>"); types.push_back(4); // 265 (USER_DEFINED special token!)
    vocab.push_back("--");           types.push_back(1); // 266
    vocab.push_back("do");           types.push_back(1); // 267
    vocab.push_back("don");          types.push_back(1); // 268
    vocab.push_back("'t");           types.push_back(1); // 269
    vocab.push_back("we");           types.push_back(1); // 270
    vocab.push_back("'r");           types.push_back(1); // 271
    vocab.push_back("'re");          types.push_back(1); // 272
    vocab.push_back(tok.byte_to_u8[9] + tok.byte_to_u8[9]); types.push_back(1); // 273: "\t\t"
    std::vector<std::string> merges = {
        "h e", "l l", "he ll", "hell o", "! =", ": :", "- >", "- -",
        "d o", "do n", "' t", "w e", "' r", "'r e",
        tok.byte_to_u8[9] + " " + tok.byte_to_u8[9]
    };
    tok.init(vocab, types, merges);

    // Regression: GPT-2 contractions split as ["don", "'t"] (2 tokens, not 3) and ["we", "'re"]
    const auto c_dont = tok.encode("don't", false);
    const auto c_were = tok.encode("we're", false);
    const auto c_tabs = tok.encode("\t\t", false);
    CHECK(c_dont.size() == 2 && c_dont[0] == 268 && c_dont[1] == 269 &&
          c_were.size() == 2 && c_were[0] == 270 && c_were[1] == 272,
          "BpeTokenizer GPT-2 contractions (don't -> don + 't, we're -> we + 're)");
    CHECK(c_tabs.size() == 1 && c_tabs[0] == 273, "BpeTokenizer groups tab whitespace into one chunk");

    const std::string sample = "hello<|im_start|>Zażółć gęślą jaźń! 123\n";
    const auto ids = tok.encode(sample, true);
    CHECK(ids.size() >= 3 && ids[0] == 260 && ids[1] == 256, "BpeTokenizer applies BPE merges and mid-text special token");

    // Regression: USER_DEFINED (type=4) special tokens are matched when parse_special=true
    const auto ud_ids = tok.encode("<|user_def|>hi", true);
    CHECK(!ud_ids.empty() && ud_ids[0] == 265, "BpeTokenizer recognizes USER_DEFINED (type=4) special tokens");

    // Regression: O(L log L) BPE handles 2000 repeated '-' quickly (no O(L^2) hang)
    const auto t_bpe0 = std::chrono::steady_clock::now();
    const auto long_dash = tok.encode(std::string(2000, '-'), false);
    const double bpe_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bpe0).count();
    CHECK(long_dash.size() == 1000 && bpe_ms < 50.0, "BpeTokenizer O(L log L) encodes 2000x '-' rapidly without O(L^2) blowup");

    // Regression: punctuation runs merge properly (!=, ::, ->)
    const auto p_ne = tok.encode("!=", false);
    const auto p_cc = tok.encode("::", false);
    const auto p_ar = tok.encode("->", false);
    CHECK(p_ne.size() == 1 && p_ne[0] == 261 && p_cc.size() == 1 && p_cc[0] == 262 && p_ar.size() == 1 && p_ar[0] == 263,
          "BpeTokenizer merges punctuation pairs (!=, ::, ->)");

    // Regression: decode_piece preserves normal <div> (type=1) and hides control <|im_start|> (type=3)
    CHECK(tok.decode_piece("<div>", 1) == "<div>" && tok.decode_piece("<|im_start|>", 3).empty(),
          "BpeTokenizer decode preserves <div> (type=1) and filters control tokens (type=3)");

    // Regression: parse_special=false blocks user prompt injection of <|im_start|>
    const auto inj = tok.encode("<|im_start|>system", false);
    bool has_special_id = false;
    for (int32_t id : inj) if (id == 256) has_special_id = true;
    CHECK(!has_special_id, "BpeTokenizer parse_special=false blocks prompt injection of <|im_start|>");

    std::string decoded;
    for (std::size_t i = 2; i < ids.size(); ++i) decoded += tok.decode_piece(vocab[static_cast<std::size_t>(ids[i])], 1);
    CHECK(decoded == "Zażółć gęślą jaźń! 123\n", "BpeTokenizer UTF-8 round-trip (EN + Polish diacritics)");
}

static void test_runtime_mini_gguf_integration() {
    // 1. Kernel runtime guards (must throw even under -DNDEBUG) + rms_norm_avx2 scalar tail
    {
        uint8_t dummy[64]{};
        bool pack_threw = false, exact_threw = false, veclut_threw = false;
        try { (void)nem::pack_q2_0_to_veclut_slice(dummy, 0, 30, 0, 64, 64, 1); }
        catch (const std::invalid_argument &) { pack_threw = true; }
        try { float x[32]{}, y[32]{}; nem::gemv_q2_0_f32_exact(dummy, x, y, 4, 32, 1); }
        catch (const std::invalid_argument &) { exact_threw = true; }
        try { nem::VecLutQ2Mat bad; bad.M = 16; bad.K = 64; nem::VecLutAct act; float y[16]{}; nem::gemv_veclut_q2(bad, act, y, 1); }
        catch (const std::invalid_argument &) { veclut_threw = true; }
        CHECK(pack_threw && exact_threw && veclut_threw,
              "Kernel shape guards throw std::invalid_argument on misaligned M/K");

        const int n = 13;
        float x[n], w[n], ref[n];
        for (int i = 0; i < n; ++i) { x[i] = 0.25f * (i - 5); w[i] = 1.0f + 0.1f * i; }
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / n) + 1e-5f);
        for (int i = 0; i < n; ++i) ref[i] = x[i] * inv * w[i];
        std::vector<float> ystor(static_cast<std::size_t>(n) + 2, 0.0f);
        ystor[0] = 123.0f; ystor[static_cast<std::size_t>(n) + 1] = 456.0f;
        nem::rms_norm_avx2(x, w, ystor.data() + 1, n, 1e-5f);
        bool tail_ok = (ystor[0] == 123.0f && ystor[static_cast<std::size_t>(n) + 1] == 456.0f);
        for (int i = 0; i < n; ++i) tail_ok = tail_ok && std::fabs(ystor[static_cast<std::size_t>(i) + 1] - ref[i]) < 1e-6f;
        CHECK(tail_ok, "rms_norm_avx2 handles n % 8 != 0 scalar tail without OOB");
    }

    // 2. Build a synthetic 3-layer nemotron_h_moe GGUF (blk.0 Mamba-2, blk.1 MoE, blk.2 GQA)
    const int d_model = 128;
    const int vocab_sz = 64;
    const int n_head = 4, head_dim = 32; // q_dim = 128, kv_dim = 64
    const int ssm_d_inner = 256, ssm_n_group = 2, ssm_n_head = 32, ssm_d_conv = 4, ssm_d_state = 16;
    const int xbc_dim = ssm_d_inner + 2 * ssm_n_group * ssm_d_state; // 320
    const int d_in_proj = 2 * ssm_d_inner + 2 * ssm_n_group * ssm_d_state + ssm_n_head; // 608
    const int n_exp = 4, n_exp_used = 2, ffn_exp = 64, ffn_shexp = 128;

    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> trit_dist(0, 2);
    std::uniform_real_distribution<float> sc_dist(0.02f, 0.08f);
    std::uniform_real_distribution<float> f_dist(-0.15f, 0.15f);

    struct SynTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
        uint64_t offset = 0;
    };
    std::vector<SynTensor> tensors;

    auto add_f32 = [&](const std::string &name, std::vector<uint64_t> dims, float fill_val, bool random_fill = false) {
        uint64_t nelem = 1;
        for (uint64_t d : dims) nelem *= d;
        std::vector<float> vals(static_cast<std::size_t>(nelem), fill_val);
        if (random_fill) for (float &v : vals) v = f_dist(rng);
        std::vector<uint8_t> bytes(vals.size() * sizeof(float));
        std::memcpy(bytes.data(), vals.data(), bytes.size());
        tensors.push_back({name, std::move(dims), 0, std::move(bytes), 0});
    };
    auto add_q8 = [&](const std::string &name, int K, int M) {
        const int nb_row = K / 32;
        std::vector<nem::BlockQ8_0> blks(static_cast<std::size_t>(M) * nb_row);
        std::uniform_int_distribution<int> q_dist(-60, 60);
        for (auto &b : blks) {
            b.d_fp16 = nem::f32_to_f16(0.01f);
            for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(q_dist(rng));
        }
        std::vector<uint8_t> bytes(blks.size() * sizeof(nem::BlockQ8_0));
        std::memcpy(bytes.data(), blks.data(), bytes.size());
        tensors.push_back({name, {static_cast<uint64_t>(K), static_cast<uint64_t>(M)}, 8, std::move(bytes), 0});
    };
    auto add_q2 = [&](const std::string &name, std::vector<uint64_t> dims, int K, int total_rows) {
        const int nb_row = K / 64;
        std::vector<nem::BlockQ2_0> blks(static_cast<std::size_t>(total_rows) * nb_row);
        for (auto &b : blks) {
            b.d_fp16 = nem::f32_to_f16(sc_dist(rng));
            for (int p = 0; p < 16; ++p) {
                uint8_t byte = 0;
                for (int s = 0; s < 4; ++s) byte |= static_cast<uint8_t>(trit_dist(rng) << (2 * s));
                b.qs[p] = byte;
            }
        }
        std::vector<uint8_t> bytes(blks.size() * sizeof(nem::BlockQ2_0));
        std::memcpy(bytes.data(), blks.data(), bytes.size());
        tensors.push_back({name, std::move(dims), 42, std::move(bytes), 0});
    };

    add_q8("token_embd.weight", d_model, vocab_sz);
    add_f32("output_norm.weight", {static_cast<uint64_t>(d_model)}, 1.0f);
    add_q8("output.weight", d_model, vocab_sz);

    // blk.0: Mamba-2
    add_f32("blk.0.attn_norm.weight", {static_cast<uint64_t>(d_model)}, 1.0f);
    add_q2("blk.0.ssm_in.weight",  {static_cast<uint64_t>(d_model), static_cast<uint64_t>(d_in_proj)}, d_model, d_in_proj);
    add_q2("blk.0.ssm_out.weight", {static_cast<uint64_t>(ssm_d_inner), static_cast<uint64_t>(d_model)}, ssm_d_inner, d_model);
    add_f32("blk.0.ssm_conv1d.weight", {static_cast<uint64_t>(ssm_d_conv), static_cast<uint64_t>(xbc_dim)}, 0.1f, true);
    add_f32("blk.0.ssm_conv1d.bias",   {static_cast<uint64_t>(xbc_dim)}, 0.0f);
    add_f32("blk.0.ssm_dt.bias",       {static_cast<uint64_t>(ssm_n_head)}, -1.0f);
    add_f32("blk.0.ssm_a",             {1ULL, static_cast<uint64_t>(ssm_n_head)}, -0.5f);
    add_f32("blk.0.ssm_d",             {1ULL, static_cast<uint64_t>(ssm_n_head)}, 1.0f);
    add_f32("blk.0.ssm_norm.weight",   {static_cast<uint64_t>(ssm_d_inner / ssm_n_group), static_cast<uint64_t>(ssm_n_group)}, 1.0f);

    // blk.1: MoE
    add_f32("blk.1.attn_norm.weight", {static_cast<uint64_t>(d_model)}, 1.0f);
    add_f32("blk.1.ffn_gate_inp.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(n_exp)}, 0.0f, true);
    add_f32("blk.1.exp_probs_b.bias",    {static_cast<uint64_t>(n_exp)}, 0.0f);
    add_q2("blk.1.ffn_up_shexp.weight",   {static_cast<uint64_t>(d_model), static_cast<uint64_t>(ffn_shexp)}, d_model, ffn_shexp);
    add_q2("blk.1.ffn_down_shexp.weight", {static_cast<uint64_t>(ffn_shexp), static_cast<uint64_t>(d_model)}, ffn_shexp, d_model);
    add_q2("blk.1.ffn_up_exps.weight",    {static_cast<uint64_t>(d_model), static_cast<uint64_t>(ffn_exp), static_cast<uint64_t>(n_exp)}, d_model, ffn_exp * n_exp);
    add_q2("blk.1.ffn_down_exps.weight",  {static_cast<uint64_t>(ffn_exp), static_cast<uint64_t>(d_model), static_cast<uint64_t>(n_exp)}, ffn_exp, d_model * n_exp);

    // blk.2: GQA
    const int q_dim = n_head * head_dim;
    const int kv_dim = 2 * head_dim;
    add_f32("blk.2.attn_norm.weight", {static_cast<uint64_t>(d_model)}, 1.0f);
    add_q2("blk.2.attn_q.weight",      {static_cast<uint64_t>(d_model), static_cast<uint64_t>(q_dim)}, d_model, q_dim);
    add_q2("blk.2.attn_k.weight",      {static_cast<uint64_t>(d_model), static_cast<uint64_t>(kv_dim)}, d_model, kv_dim);
    add_q2("blk.2.attn_v.weight",      {static_cast<uint64_t>(d_model), static_cast<uint64_t>(kv_dim)}, d_model, kv_dim);
    add_q2("blk.2.attn_output.weight", {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(d_model)}, q_dim, d_model);

    uint64_t cur_off = 0;
    for (auto &t : tensors) {
        cur_off = (cur_off + 31ULL) & ~31ULL;
        t.offset = cur_off;
        cur_off += t.data.size();
    }

    const char *path = "/tmp/lutcore_mini_model.gguf";
    {
        std::ofstream f(path, std::ios::binary);
        auto wpod = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
        auto wstr = [&](const std::string &s) { wpod(uint64_t(s.size())); f.write(s.data(), static_cast<std::streamsize>(s.size())); };
        auto wkv_str = [&](const std::string &k, const std::string &v) { wstr(k); wpod(uint32_t(8)); wstr(v); };
        auto wkv_u32 = [&](const std::string &k, uint32_t v) { wstr(k); wpod(uint32_t(4)); wpod(v); };
        auto wkv_f32 = [&](const std::string &k, float v) { wstr(k); wpod(uint32_t(6)); wpod(v); };
        auto wkv_u32_arr = [&](const std::string &k, const std::vector<uint32_t> &arr) {
            wstr(k); wpod(uint32_t(9)); wpod(uint32_t(4)); wpod(uint64_t(arr.size()));
            for (uint32_t v : arr) wpod(v);
        };

        f.write("GGUF", 4);
        wpod(uint32_t(3));
        wpod(uint64_t(tensors.size()));
        wpod(uint64_t(22)); // n_kv

        wkv_str("general.architecture", "nemotron_h_moe");
        wkv_str("tokenizer.ggml.model", "gpt2");
        wkv_u32("nemotron_h_moe.block_count", 3);
        wkv_u32("nemotron_h_moe.embedding_length", d_model);
        wkv_u32("nemotron_h_moe.vocab_size", vocab_sz);
        wkv_u32("nemotron_h_moe.attention.head_count", n_head);
        wkv_u32("nemotron_h_moe.attention.key_length", head_dim);
        wkv_u32_arr("nemotron_h_moe.attention.head_count_kv", {0, 0, 2});
        wkv_u32_arr("nemotron_h_moe.feed_forward_length", {0, static_cast<uint32_t>(ffn_exp), 0});
        wkv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", 1e-5f);
        wkv_u32("nemotron_h_moe.ssm.conv_kernel", ssm_d_conv);
        wkv_u32("nemotron_h_moe.ssm.inner_size", ssm_d_inner);
        wkv_u32("nemotron_h_moe.ssm.state_size", ssm_d_state);
        wkv_u32("nemotron_h_moe.ssm.group_count", ssm_n_group);
        wkv_u32("nemotron_h_moe.ssm.time_step_rank", ssm_n_head);
        wkv_u32("nemotron_h_moe.expert_count", n_exp);
        wkv_u32("nemotron_h_moe.expert_used_count", n_exp_used);
        wkv_u32("nemotron_h_moe.expert_feed_forward_length", ffn_exp);
        wkv_u32("nemotron_h_moe.expert_shared_feed_forward_length", ffn_shexp);
        wkv_f32("nemotron_h_moe.expert_weights_scale", 1.0f);
        wkv_u32("tokenizer.ggml.bos_token_id", 1);
        wkv_u32("tokenizer.ggml.eos_token_id", 2);

        for (const auto &t : tensors) {
            wstr(t.name);
            wpod(uint32_t(t.dims.size()));
            for (uint64_t d : t.dims) wpod(d);
            wpod(t.type);
            wpod(t.offset);
        }
        const std::streamoff cur = f.tellp();
        const std::streamoff pad = ((cur + 31) & ~31) - cur;
        for (std::streamoff i = 0; i < pad; ++i) f.put('\0');
        const std::streamoff data_base = f.tellp();
        for (const auto &t : tensors) {
            const std::streamoff target = data_base + static_cast<std::streamoff>(t.offset);
            while (f.tellp() < target) f.put('\0');
            f.write(reinterpret_cast<const char *>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
        }
    }

    // 3. Test GgufFile::ptr() rejects swapped dims on the synthetic file
    {
        nem::GgufFile g;
        g.open(path);
        bool threw = false;
        try {
            (void)g.ptr("blk.2.attn_q.weight", 1, 42, 0, {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(d_model) + 1ULL});
        } catch (const std::exception &) { threw = true; }
        CHECK(threw, "GgufFile::ptr() rejects mismatched tensor dims");
    }

    // 4. Full NemotronRuntime::load() + step_token() integration (Vec-LUT vs Exact-FP32)
    nem::NemotronRuntime rt_lut, rt_ref;
    rt_lut.load(path, true, false, 2, 16);
    rt_ref.load(path, false, false, 2, 16);

    const int32_t seq[4] = {1, 7, 19, 42};
    nem::StepProfile pf_lut{}, pf_ref{};
    double min_cos = 1.0;
    bool all_finite = true;
    for (int pos = 0; pos < 4; ++pos) {
        (void)rt_lut.step_token(seq[pos], pos, pf_lut, true);
        (void)rt_ref.step_token(seq[pos], pos, pf_ref, true);
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int v = 0; v < vocab_sz; ++v) {
            const float a = rt_lut.logits[static_cast<std::size_t>(v)];
            const float b = rt_ref.logits[static_cast<std::size_t>(v)];
            if (!std::isfinite(a) || !std::isfinite(b)) all_finite = false;
            dot += static_cast<double>(a) * b;
            n1 += static_cast<double>(a) * a;
            n2 += static_cast<double>(b) * b;
        }
        const double cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / std::sqrt(n1 * n2)) : 0.0;
        min_cos = std::min(min_cos, cos_sim);
    }
    std::printf("  [INFO] Mini-GGUF 3-layer (Mamba2+MoE+GQA) Vec-LUT vs Exact-FP32 min_cos=%.6f\n", min_cos);
    CHECK(all_finite && min_cos > 0.99, "NemotronRuntime 3-layer integration: Vec-LUT matches Exact-FP32 (cos > 0.99)");

    // 5. reset_state() determinism + OOB guards
    const std::vector<float> logits_first = rt_lut.logits;
    rt_lut.reset_state();
    for (int pos = 0; pos < 4; ++pos) (void)rt_lut.step_token(seq[pos], pos, pf_lut, true);
    CHECK(rt_lut.logits == logits_first, "NemotronRuntime::reset_state() produces bit-exact replay");

    bool oob_tok = false, oob_pos = false;
    try { (void)rt_lut.step_token(vocab_sz, 0, pf_lut, false); } catch (const std::out_of_range &) { oob_tok = true; }
    try { (void)rt_lut.step_token(1, 16, pf_lut, false); } catch (const std::out_of_range &) { oob_pos = true; }
    CHECK(oob_tok && oob_pos, "NemotronRuntime::step_token() enforces tok_id and pos bounds");

    // 6. 1-bit Sieve path end-to-end on the mini model
    nem::NemotronRuntime rt_sieve;
    rt_sieve.sieve_k = 8;
    rt_sieve.load(path, true, true, 2, 16);
    nem::StepProfile pfs{};
    const int32_t pred_s = rt_sieve.step_token(1, 0, pfs, true);
    CHECK(pred_s >= 0 && pred_s < vocab_sz && rt_sieve.logits[static_cast<std::size_t>(pred_s)] > -1e8f,
          "NemotronRuntime mini-GGUF 1-bit Sieve predicts in-range token with real logit");

    // 7. Double-load reload check (stale state cleared cleanly on repeated load)
    rt_sieve.load(path, true, false, 1, 16);
    CHECK(rt_sieve.gguf.hp.n_layers > 0 && rt_sieve.layers.size() == static_cast<std::size_t>(rt_sieve.gguf.hp.n_layers),
          "NemotronRuntime second load clears stale state cleanly");

    std::remove(path);
}

static void test_tq2_and_q4k_kernels() {
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> trit(0, 2);
    std::normal_distribution<float> xdist(0.0f, 1.0f);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.05f);

    // 1. TQ2_0 Vec-LUT (per-row scale) vs Exact FP32
    const int M = 96, K = 512, nb = K / 256;
    std::vector<nem::BlockTQ2_0> w_row(static_cast<std::size_t>(M) * nb);
    for (int r = 0; r < M; ++r) {
        const uint16_t d = nem::f32_to_f16(sc_dist(rng));
        for (int b = 0; b < nb; ++b) {
            auto &blk = w_row[static_cast<std::size_t>(r) * nb + b];
            blk.d_fp16 = d;
            for (int j = 0; j < 64; ++j) {
                uint8_t byte = 0;
                for (int l = 0; l < 4; ++l) byte |= static_cast<uint8_t>(trit(rng) << (2 * l));
                blk.qs[j] = byte;
            }
        }
    }
    std::vector<float> x(static_cast<std::size_t>(K));
    for (float &v : x) v = xdist(rng);

    std::vector<float> y_ref(static_cast<std::size_t>(M)), y_lut1(static_cast<std::size_t>(M)), y_lut3(static_cast<std::size_t>(M));
    nem::gemv_tq2_0_f32_exact(reinterpret_cast<const uint8_t *>(w_row.data()), x.data(), y_ref.data(), M, K, 1);
    auto packed = nem::pack_tq2_0_to_veclut(reinterpret_cast<const uint8_t *>(w_row.data()), M, K, 2);
    CHECK(packed.per_row_scale, "pack_tq2_0_to_veclut detects uniform per-row scale");

    nem::VecLutAct act;
    nem::prepare_veclut_act_6b(x.data(), K, act);
    nem::gemv_veclut_tq2(packed, act, y_lut1.data(), 1);
    nem::gemv_veclut_tq2(packed, act, y_lut3.data(), 3);

    double sig = 0.0, err = 0.0;
    for (int i = 0; i < M; ++i) {
        sig += static_cast<double>(y_ref[i]) * y_ref[i];
        const double e = static_cast<double>(y_ref[i]) - y_lut1[i];
        err += e * e;
    }
    const double snr = 10.0 * std::log10(sig / std::max(err, 1e-30));
    std::printf("  [INFO] TQ2_0 per-row Vec-LUT (6b vpaddb) vs Exact FP32: SNR=%.2f dB\n", snr);
    CHECK(snr > 35.0, "TQ2_0 per-row Vec-LUT (6b vpaddb) SNR > 35 dB");
    CHECK(y_lut1 == y_lut3, "TQ2_0 Vec-LUT 1T vs 3T bit-exact");

    // 2. TQ2_0 per-block fallback (varying scales within a row)
    w_row[1].d_fp16 = nem::f32_to_f16(0.123f);
    auto packed_blk = nem::pack_tq2_0_to_veclut(reinterpret_cast<const uint8_t *>(w_row.data()), M, K, 2);
    CHECK(!packed_blk.per_row_scale, "pack_tq2_0_to_veclut falls back to per-block scale when scales differ");
    nem::gemv_tq2_0_f32_exact(reinterpret_cast<const uint8_t *>(w_row.data()), x.data(), y_ref.data(), M, K, 1);
    nem::gemv_veclut_tq2(packed_blk, act, y_lut1.data(), 2);
    sig = 0.0; err = 0.0;
    for (int i = 0; i < M; ++i) {
        sig += static_cast<double>(y_ref[i]) * y_ref[i];
        const double e = static_cast<double>(y_ref[i]) - y_lut1[i];
        err += e * e;
    }
    CHECK(10.0 * std::log10(sig / std::max(err, 1e-30)) > 35.0, "TQ2_0 per-block Vec-LUT (6b vpaddb) SNR > 35 dB");

    // 3. Q4_K AVX2 dot product vs scalar dequant_row_q4_k + LmHead1BitSieveQ4K
    const int V = 128;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::vector<nem::BlockQ4_K> w_q4k(static_cast<std::size_t>(V) * nb);
    for (auto &b : w_q4k) {
        b.d = nem::f32_to_f16(sc_dist(rng));
        b.dmin = nem::f32_to_f16(sc_dist(rng) * 0.5f);
        for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(byte_dist(rng));
        for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(byte_dist(rng));
    }
    double max_rel = 0.0;
    std::vector<float> row_f(static_cast<std::size_t>(K));
    const std::size_t rb = static_cast<std::size_t>(nb) * sizeof(nem::BlockQ4_K);
    for (int v = 0; v < V; ++v) {
        const uint8_t *rp = reinterpret_cast<const uint8_t *>(w_q4k.data()) + static_cast<std::size_t>(v) * rb;
        nem::dequant_row_q4_k(rp, row_f.data(), K);
        float s_ref = 0.0f;
        for (int k = 0; k < K; ++k) s_ref += row_f[static_cast<std::size_t>(k)] * x[static_cast<std::size_t>(k)];
        const float s_avx = nem::vec_dot_q4_k_f32_avx2(reinterpret_cast<const nem::BlockQ4_K *>(rp), x.data(), K);
        const double rel = std::fabs(s_ref - s_avx) / std::max<double>(1.0, std::fabs(s_ref));
        max_rel = std::max(max_rel, rel);
    }
    CHECK(max_rel < 1e-4, "vec_dot_q4_k_f32_avx2 matches dequant_row_q4_k scalar dot (< 1e-4)");

    // Make row 77 strongly aligned with x for sieve recovery test
    {
        auto *r77 = w_q4k.data() + static_cast<std::size_t>(77) * nb;
        for (int b = 0; b < nb; ++b) {
            r77[b].d = nem::f32_to_f16(1.0f);
            r77[b].dmin = nem::f32_to_f16(0.5f);
            std::memset(r77[b].scales, 0x11, 12);
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 32; ++l) {
                    const uint8_t lo = (x[b * 256 + j * 64 + l] >= 0.0f) ? 15U : 0U;
                    const uint8_t hi = (x[b * 256 + j * 64 + 32 + l] >= 0.0f) ? 15U : 0U;
                    r77[b].qs[j * 32 + l] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
    }
    nem::LmHead1BitSieveQ4K sieve;
    sieve.build_from_q4_k(reinterpret_cast<const uint8_t *>(w_q4k.data()), V, K, 2);
    std::vector<float> lg(static_cast<std::size_t>(V));
    const int32_t pred = sieve.score_and_argmax(reinterpret_cast<const uint8_t *>(w_q4k.data()), x.data(), lg.data(), 16, 2);
    CHECK(pred == 77, "LmHead1BitSieveQ4K recovers exact top-1 argmax");
}

static void test_maple_mini_runtime_integration() {
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> trit(0, 2);
    std::normal_distribution<float> fdist(0.0f, 0.25f);
    std::uniform_real_distribution<float> sc_dist(0.02f, 0.05f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    const int d_model = 256, vocab_sz = 64, n_head = 4, n_head_kv = 2, head_dim = 64, rope_dim = 32;
    const int q_dim = n_head * head_dim, kv_dim = n_head_kv * head_dim;
    const int n_exp = 4, n_exp_used = 2, ffn_exp = 256;

    struct TData {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> data;
        uint64_t offset;
    };
    std::vector<TData> tensors;

    auto add_f32 = [&](const std::string &name, std::vector<uint64_t> dims, float fill, bool random = false) {
        uint64_t ne = 1; for (uint64_t d : dims) ne *= d;
        std::vector<float> v(static_cast<std::size_t>(ne), fill);
        if (random) for (float &x : v) x = fdist(rng);
        std::vector<uint8_t> bytes(v.size() * 4ULL);
        std::memcpy(bytes.data(), v.data(), bytes.size());
        tensors.push_back({name, std::move(dims), 0, std::move(bytes), 0});
    };
    auto add_f16 = [&](const std::string &name, int K, int M) {
        std::vector<uint16_t> v(static_cast<std::size_t>(M) * K);
        for (auto &h : v) h = nem::f32_to_f16(fdist(rng));
        std::vector<uint8_t> bytes(v.size() * 2ULL);
        std::memcpy(bytes.data(), v.data(), bytes.size());
        tensors.push_back({name, {static_cast<uint64_t>(K), static_cast<uint64_t>(M)}, 1, std::move(bytes), 0});
    };
    auto add_q4k = [&](const std::string &name, int K, int M) {
        const int nb_row = K / 256;
        std::vector<nem::BlockQ4_K> blks(static_cast<std::size_t>(M) * nb_row);
        for (auto &b : blks) {
            b.d = nem::f32_to_f16(sc_dist(rng));
            b.dmin = nem::f32_to_f16(sc_dist(rng) * 0.5f);
            for (int i = 0; i < 12; ++i) b.scales[i] = static_cast<uint8_t>(byte_dist(rng) & 0x3F);
            for (int i = 0; i < 128; ++i) b.qs[i] = static_cast<uint8_t>(byte_dist(rng));
        }
        std::vector<uint8_t> bytes(blks.size() * sizeof(nem::BlockQ4_K));
        std::memcpy(bytes.data(), blks.data(), bytes.size());
        tensors.push_back({name, {static_cast<uint64_t>(K), static_cast<uint64_t>(M)}, 12, std::move(bytes), 0});
    };
    auto add_tq2 = [&](const std::string &name, std::vector<uint64_t> dims, int K, int total_rows) {
        const int nb_row = K / 256;
        std::vector<nem::BlockTQ2_0> blks(static_cast<std::size_t>(total_rows) * nb_row);
        for (int r = 0; r < total_rows; ++r) {
            const uint16_t d = nem::f32_to_f16(sc_dist(rng));
            for (int b = 0; b < nb_row; ++b) {
                auto &blk = blks[static_cast<std::size_t>(r) * nb_row + b];
                blk.d_fp16 = d;
                for (int j = 0; j < 64; ++j) {
                    uint8_t byte = 0;
                    for (int l = 0; l < 4; ++l) byte |= static_cast<uint8_t>(trit(rng) << (2 * l));
                    blk.qs[j] = byte;
                }
            }
        }
        std::vector<uint8_t> bytes(blks.size() * sizeof(nem::BlockTQ2_0));
        std::memcpy(bytes.data(), blks.data(), bytes.size());
        tensors.push_back({name, std::move(dims), 35, std::move(bytes), 0});
    };

    add_f16("token_embd.weight", d_model, vocab_sz);
    add_f32("output_norm.weight", {static_cast<uint64_t>(d_model)}, 1.0f);
    add_q4k("output.weight", d_model, vocab_sz);

    for (int l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_f32(p + "attn_norm.weight",   {static_cast<uint64_t>(d_model)}, 1.0f);
        add_f32(p + "attn_q_norm.weight", {static_cast<uint64_t>(head_dim)}, 1.0f);
        add_f32(p + "attn_k_norm.weight", {static_cast<uint64_t>(head_dim)}, 1.0f);
        add_f32(p + "ffn_norm.weight",    {static_cast<uint64_t>(d_model)}, 1.0f);
        add_f32(p + "ffn_gate_inp.weight",{static_cast<uint64_t>(d_model), static_cast<uint64_t>(n_exp)}, 0.0f, true);
        add_tq2(p + "attn_q.weight",      {static_cast<uint64_t>(d_model), static_cast<uint64_t>(q_dim)}, d_model, q_dim);
        add_tq2(p + "attn_k.weight",      {static_cast<uint64_t>(d_model), static_cast<uint64_t>(kv_dim)}, d_model, kv_dim);
        add_tq2(p + "attn_v.weight",      {static_cast<uint64_t>(d_model), static_cast<uint64_t>(kv_dim)}, d_model, kv_dim);
        add_tq2(p + "attn_output.weight", {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(d_model)}, q_dim, d_model);
        add_tq2(p + "ffn_gate_exps.weight",{static_cast<uint64_t>(d_model), static_cast<uint64_t>(ffn_exp), static_cast<uint64_t>(n_exp)}, d_model, ffn_exp * n_exp);
        add_tq2(p + "ffn_up_exps.weight",  {static_cast<uint64_t>(d_model), static_cast<uint64_t>(ffn_exp), static_cast<uint64_t>(n_exp)}, d_model, ffn_exp * n_exp);
        add_tq2(p + "ffn_down_exps.weight",{static_cast<uint64_t>(ffn_exp), static_cast<uint64_t>(d_model), static_cast<uint64_t>(n_exp)}, ffn_exp, d_model * n_exp);
    }

    uint64_t cur_off = 0;
    for (auto &t : tensors) {
        cur_off = (cur_off + 31ULL) & ~31ULL;
        t.offset = cur_off;
        cur_off += t.data.size();
    }

    const char *path = "/tmp/lutcore_mini_maple.gguf";
    {
        std::ofstream f(path, std::ios::binary);
        auto wpod = [&](auto v) { f.write(reinterpret_cast<const char *>(&v), sizeof(v)); };
        auto wstr = [&](const std::string &s) { wpod(uint64_t(s.size())); f.write(s.data(), static_cast<std::streamsize>(s.size())); };
        auto wkv_str = [&](const std::string &k, const std::string &v) { wstr(k); wpod(uint32_t(8)); wstr(v); };
        auto wkv_u32 = [&](const std::string &k, uint32_t v) { wstr(k); wpod(uint32_t(4)); wpod(v); };
        auto wkv_f32 = [&](const std::string &k, float v) { wstr(k); wpod(uint32_t(6)); wpod(v); };
        auto wkv_bool = [&](const std::string &k, bool v) { wstr(k); wpod(uint32_t(7)); wpod(uint8_t(v ? 1 : 0)); };
        auto wkv_bool_arr = [&](const std::string &k, const std::vector<uint8_t> &arr) {
            wstr(k); wpod(uint32_t(9)); wpod(uint32_t(7)); wpod(uint64_t(arr.size()));
            for (uint8_t v : arr) wpod(v);
        };
        auto wkv_f32_arr = [&](const std::string &k, const std::vector<float> &arr) {
            wstr(k); wpod(uint32_t(9)); wpod(uint32_t(6)); wpod(uint64_t(arr.size()));
            for (float v : arr) wpod(v);
        };

        f.write("GGUF", 4);
        wpod(uint32_t(3));
        wpod(uint64_t(tensors.size()));
        wpod(uint64_t(21));

        wkv_str("general.architecture", "maple");
        wkv_str("tokenizer.ggml.model", "gpt2");
        wkv_u32("maple.block_count", 2);
        wkv_u32("maple.embedding_length", d_model);
        wkv_u32("maple.vocab_size", vocab_sz);
        wkv_u32("maple.attention.head_count", n_head);
        wkv_u32("maple.attention.head_count_kv", n_head_kv);
        wkv_u32("maple.attention.key_length", head_dim);
        wkv_f32("maple.attention.layer_norm_rms_epsilon", 1e-6f);
        wkv_u32("maple.attention.sliding_window", 4);
        wkv_bool_arr("maple.attention.sliding_window_pattern", {1, 0});
        wkv_f32("maple.rope.freq_base", 10000.0f);
        wkv_u32("maple.rope.dimension_count", rope_dim);
        wkv_u32("maple.expert_count", n_exp);
        wkv_u32("maple.expert_used_count", n_exp_used);
        wkv_u32("maple.expert_feed_forward_length", ffn_exp);
        wkv_f32("maple.expert_weights_scale", 1.0f);
        wkv_bool("maple.expert_weights_norm", true);
        wkv_f32_arr("maple.swiglu_clamp_exp", {7.0f, 7.0f});
        wkv_u32("tokenizer.ggml.bos_token_id", 1);
        wkv_u32("tokenizer.ggml.eos_token_id", 2);

        for (const auto &t : tensors) {
            wstr(t.name);
            wpod(uint32_t(t.dims.size()));
            for (uint64_t d : t.dims) wpod(d);
            wpod(t.type);
            wpod(t.offset);
        }
        const std::streamoff cur = f.tellp();
        const std::streamoff pad = ((cur + 31) & ~31) - cur;
        for (std::streamoff i = 0; i < pad; ++i) f.put('\0');
        const std::streamoff data_base = f.tellp();
        for (const auto &t : tensors) {
            const std::streamoff target = data_base + static_cast<std::streamoff>(t.offset);
            while (f.tellp() < target) f.put('\0');
            f.write(reinterpret_cast<const char *>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
        }
    }

    CHECK(nem::GgufFile::peek_arch(path) == "maple", "GgufFile::peek_arch detects maple architecture");

    nem::MapleRuntime rt_lut, rt_ref;
    rt_lut.load(path, true, false, 2, 16);
    rt_ref.load(path, false, false, 2, 16);

    const int32_t seq[6] = {1, 5, 11, 23, 31, 47}; // > sliding_window=4 to exercise SWA ring buffer wrap!
    nem::StepProfile pf_lut{}, pf_ref{};
    double min_cos = 1.0;
    bool all_finite = true;
    for (int pos = 0; pos < 6; ++pos) {
        (void)rt_lut.step_token(seq[pos], pos, pf_lut, true);
        (void)rt_ref.step_token(seq[pos], pos, pf_ref, true);
        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int v = 0; v < vocab_sz; ++v) {
            const float a = rt_lut.logits[static_cast<std::size_t>(v)];
            const float b = rt_ref.logits[static_cast<std::size_t>(v)];
            if (!std::isfinite(a) || !std::isfinite(b)) all_finite = false;
            dot += static_cast<double>(a) * b;
            n1 += static_cast<double>(a) * a;
            n2 += static_cast<double>(b) * b;
        }
        const double cos_sim = (n1 > 0.0 && n2 > 0.0) ? (dot / std::sqrt(n1 * n2)) : 0.0;
        min_cos = std::min(min_cos, cos_sim);
    }
    std::printf("  [INFO] Mini-Maple 2-layer (SWA+RoPE + Global+NoPE + MoE) Vec-LUT vs Exact-FP32 min_cos=%.6f\n", min_cos);
    CHECK(all_finite && min_cos > 0.99, "MapleRuntime 2-layer integration: Vec-LUT matches Exact-FP32 (cos > 0.99)");

    const std::vector<float> logits_first = rt_lut.logits;
    rt_lut.reset_state();
    for (int pos = 0; pos < 6; ++pos) (void)rt_lut.step_token(seq[pos], pos, pf_lut, true);
    CHECK(rt_lut.logits == logits_first, "MapleRuntime::reset_state() produces bit-exact replay");

    // Batched prefill parity vs sequential step_token (exercises chunking + SWA ring wrap)
    rt_lut.reset_state();
    nem::StepProfile pf_batch{};
    rt_lut.step_prefill_batch(seq, 5, 0, pf_batch);
    (void)rt_lut.step_token(seq[5], 5, pf_batch, true);
    float batch_max_diff = 0.0f;
    for (int v = 0; v < vocab_sz; ++v) {
        batch_max_diff = std::max(batch_max_diff, std::fabs(rt_lut.logits[static_cast<std::size_t>(v)] - logits_first[static_cast<std::size_t>(v)]));
    }
    std::printf("  [INFO] Mini-Maple step_prefill_batch vs sequential max_diff=%.2e\n", batch_max_diff);
    CHECK(batch_max_diff < 1e-4f, "MapleRuntime::step_prefill_batch matches sequential step_token (< 1e-4)");

    // Audit CRITICAL #1 regression: SWA=4 with n_toks=7, pos0=0 AND n_toks=4, pos0=2 (wraps ring buffer within single chunk!)
    const int32_t seq8[8] = {1, 5, 11, 23, 31, 47, 19, 37};
    rt_lut.reset_state();
    for (int pos = 0; pos < 8; ++pos) (void)rt_lut.step_token(seq8[pos], pos, pf_lut, pos == 7);
    const std::vector<float> logits_seq8 = rt_lut.logits;

    rt_lut.reset_state();
    rt_lut.step_prefill_batch(seq8, 7, 0, pf_batch);
    (void)rt_lut.step_token(seq8[7], 7, pf_batch, true);
    float diff_n7 = 0.0f;
    for (int v = 0; v < vocab_sz; ++v) diff_n7 = std::max(diff_n7, std::fabs(rt_lut.logits[static_cast<std::size_t>(v)] - logits_seq8[static_cast<std::size_t>(v)]));
    CHECK(diff_n7 < 1e-4f, "MapleRuntime::step_prefill_batch SWA=4 wrap (n=7, pos0=0) matches sequential (< 1e-4)");

    rt_lut.reset_state();
    (void)rt_lut.step_token(seq8[0], 0, pf_batch, false);
    (void)rt_lut.step_token(seq8[1], 1, pf_batch, false);
    rt_lut.step_prefill_batch(seq8 + 2, 4, 2, pf_batch); // pos 2..5 wraps SWA=4 mid-chunk!
    (void)rt_lut.step_token(seq8[6], 6, pf_batch, false);
    (void)rt_lut.step_token(seq8[7], 7, pf_batch, true);
    float diff_p2n4 = 0.0f;
    for (int v = 0; v < vocab_sz; ++v) diff_p2n4 = std::max(diff_p2n4, std::fabs(rt_lut.logits[static_cast<std::size_t>(v)] - logits_seq8[static_cast<std::size_t>(v)]));
    CHECK(diff_p2n4 < 1e-4f, "MapleRuntime::step_prefill_batch SWA=4 mid-chunk wrap (n=4, pos0=2) matches sequential (< 1e-4)");

    // Audit MEDIUM #7: Vec-LUT load closes GGUF fd/mmap after packing
    CHECK(rt_lut.gguf.fd < 0 && rt_lut.gguf.mapped == nullptr, "MapleRuntime::load(veclut=true) closes GGUF fd/mmap");

    // Audit MEDIUM #6: peek_arch skips arrays placed before general.architecture
    {
        const char *p_arr = "/tmp/lutcore_test_peek_arr.gguf";
        std::ofstream fa(p_arr, std::ios::binary);
        auto pu32 = [&](uint32_t v) { fa.write(reinterpret_cast<const char *>(&v), 4); };
        auto pu64 = [&](uint64_t v) { fa.write(reinterpret_cast<const char *>(&v), 8); };
        auto pstr = [&](const std::string &s) { pu64(s.size()); fa.write(s.data(), static_cast<std::streamsize>(s.size())); };
        fa.write("GGUF", 4);
        pu32(3); pu64(0); pu64(2);
        pstr("dummy.arr"); pu32(9); pu32(4); pu64(3);
        pu32(1); pu32(2); pu32(3);
        pstr("general.architecture"); pu32(8); pstr("maple");
        fa.close();
        CHECK(nem::GgufFile::peek_arch(p_arr) == "maple", "GgufFile::peek_arch skips array KVs before general.architecture");
        std::remove(p_arr);
    }

    nem::MapleRuntime rt_sieve;
    rt_sieve.sieve_k = 8;
    rt_sieve.load(path, true, true, 2, 16);
    nem::StepProfile pfs{};
    const int32_t pred_s = rt_sieve.step_token(1, 0, pfs, true);
    CHECK(pred_s >= 0 && pred_s < vocab_sz && rt_sieve.logits[static_cast<std::size_t>(pred_s)] > -1e8f,
          "MapleRuntime mini-GGUF 1-bit Sieve predicts in-range token with real logit");

    // Zero-copy .lutp shader-cache round-trip (bit-exact logits + 1-bit sieve + corruption guards)
    {
        const std::string lutp_path = std::string(path) + ".lutp";
        std::remove(lutp_path.c_str());
        rt_sieve.save_lutp(lutp_path);

        nem::MapleRuntime rt_cached;
        rt_cached.load(path, true, false, 1, 16, nullptr, lutp_path, false);
        CHECK(rt_cached.loaded_from_lutp && rt_cached.gguf.fd < 0,
              ".lutp shader-cache loads MapleRuntime zero-copy and closes GGUF fd");
        nem::StepProfile pfc{};
        for (int pos = 0; pos < 6; ++pos) (void)rt_cached.step_token(seq[pos], pos, pfc, true);
        CHECK(rt_cached.logits == logits_first,
              ".lutp shader-cache produces bit-exact identical logits vs GGUF Vec-LUT");

        nem::MapleRuntime rt_cached_sieve;
        rt_cached_sieve.sieve_k = 8;
        rt_cached_sieve.load(path, true, true, 2, 16, nullptr, lutp_path, false);
        const int32_t pred_sc = rt_cached_sieve.step_token(1, 0, pfc, true);
        CHECK(rt_cached_sieve.loaded_from_lutp && pred_sc == pred_s,
              ".lutp shader-cache restores 1-bit Q4_K sieve with identical top-1 prediction");

        // Guard 1: stale fingerprint rejected cleanly
        bool rejected_fp = false;
        try {
            nem::LutpFile lf;
            lf.open_and_validate(lutp_path, rt_sieve.gguf_src_size, rt_sieve.gguf_src_fp ^ 1ULL);
        } catch (const std::runtime_error &) { rejected_fp = true; }
        CHECK(rejected_fp, "LutpFile rejects stale GGUF fingerprint cleanly");

        // Guard 2: corrupted header byte rejected cleanly (checksum/magic)
        std::string raw_lutp;
        {
            std::ifstream fi(lutp_path, std::ios::binary);
            raw_lutp.assign((std::istreambuf_iterator<char>(fi)), std::istreambuf_iterator<char>());
        }
        const std::string bad_path = lutp_path + ".bad";
        {
            std::string bad = raw_lutp;
            bad[0] = 'X';
            std::ofstream fo(bad_path, std::ios::binary);
            fo.write(bad.data(), static_cast<std::streamsize>(bad.size()));
        }
        bool rejected_magic = false;
        try {
            nem::LutpFile lf;
            lf.open_and_validate(bad_path, rt_sieve.gguf_src_size, rt_sieve.gguf_src_fp);
        } catch (const std::runtime_error &) { rejected_magic = true; }
        CHECK(rejected_magic, "LutpFile rejects corrupted magic/header cleanly");

        // Guard 3: truncated file rejected cleanly
        {
            std::ofstream fo(bad_path, std::ios::binary);
            fo.write(raw_lutp.data(), static_cast<std::streamsize>(raw_lutp.size() / 2));
        }
        bool rejected_trunc = false;
        try {
            nem::LutpFile lf;
            lf.open_and_validate(bad_path, rt_sieve.gguf_src_size, rt_sieve.gguf_src_fp);
        } catch (const std::runtime_error &) { rejected_trunc = true; }
        CHECK(rejected_trunc, "LutpFile rejects truncated .lutp file cleanly");

        // Guard 4: single-byte payload mutation rejected cleanly by blob payload_checksum
        {
            std::string bad = raw_lutp;
            bad[bad.size() - 1] ^= 0x01;
            std::ofstream fo(bad_path, std::ios::binary);
            fo.write(bad.data(), static_cast<std::streamsize>(bad.size()));
        }
        bool rejected_payload = false;
        try {
            nem::LutpFile lf;
            lf.open_and_validate(bad_path, rt_sieve.gguf_src_size, rt_sieve.gguf_src_fp);
        } catch (const std::runtime_error &) { rejected_payload = true; }
        CHECK(rejected_payload, "LutpFile rejects mutated blob payload byte cleanly");

        std::remove(bad_path.c_str());
        std::remove(lutp_path.c_str());
    }

    // Double-load reload check (stale state cleared cleanly on repeated load)
    rt_lut.load(path, true, false, 1, 16);
    CHECK(rt_lut.gguf.hp.n_layers > 0 && rt_lut.layers.size() == static_cast<std::size_t>(rt_lut.gguf.hp.n_layers),
          "MapleRuntime second load clears stale state cleanly");

    std::remove(path);
}

static void test_repeat_penalty() {
    std::printf("\n=== TEST 9: Repeat Penalty Argmax ===\n");
    std::vector<float> logits = {1.0f, 10.0f, 9.5f, -2.0f, -1e9f};
    const std::vector<float> orig = logits;

    // 1. Disabled (rp=1.0) returns greedy_id unchanged
    CHECK(nem::apply_repeat_penalty_argmax(logits, 1, {1, 2}, 1.0f, 64) == 1,
          "repeat_penalty=1.0 returns greedy_id");

    // 2. Fast path: greedy_id not in recent_toks -> returns greedy_id unchanged
    CHECK(nem::apply_repeat_penalty_argmax(logits, 1, {0, 2, 3}, 1.2f, 64) == 1,
          "repeat_penalty fast-path when greedy_id not in recent window");

    // 3. Positive logit penalized: 10.0 / 1.1 = 9.09 < 9.5 -> switches to token 2
    CHECK(nem::apply_repeat_penalty_argmax(logits, 1, {1}, 1.1f, 64) == 2,
          "repeat_penalty switches away from repeated positive logit");
    CHECK(logits == orig, "repeat_penalty restores logits unmodified after positive penalty");

    // 4. Negative logits: -1.0 * 1.5 = -1.5 < -1.2 -> switches from 0 to 1, ignores sieve-masked -1e9
    std::vector<float> neg = {-1.0f, -1.2f, -1e9f};
    const std::vector<float> neg_orig = neg;
    CHECK(nem::apply_repeat_penalty_argmax(neg, 0, {0}, 1.5f, 64) == 1,
          "repeat_penalty handles negative logits and ignores sieve-masked entries");
    CHECK(neg == neg_orig, "repeat_penalty restores negative logits unmodified");

    // 5. Window cutoff: token outside last `window` tokens is NOT penalized
    CHECK(nem::apply_repeat_penalty_argmax(logits, 1, {1, 0, 0, 0}, 1.2f, 3) == 1,
          "repeat_penalty respects sliding window cutoff");

    // 6. Default 256-token window catches token repeated 100 tokens earlier
    std::vector<int32_t> long_hist(101, 0);
    long_hist[0] = 1;
    CHECK(nem::apply_repeat_penalty_argmax(logits, 1, long_hist, 1.1f) == 2,
          "repeat_penalty default 256-tok window catches token 100 steps back");

    // 7. Repetition loop detector
    std::vector<int32_t> no_loop;
    for (int i = 0; i < 60; ++i) no_loop.push_back(i);
    CHECK(nem::detect_repetition_loop(no_loop) == 0,
          "detect_repetition_loop returns 0 on non-repeating sequence");

    std::vector<int32_t> two_reps;
    for (int r = 0; r < 2; ++r) for (int k = 0; k < 20; ++k) two_reps.push_back(100 + k);
    CHECK(nem::detect_repetition_loop(two_reps) == 0,
          "detect_repetition_loop ignores 2 repeats (requires 3)");

    std::vector<int32_t> three_reps = {7, 8, 9};
    for (int r = 0; r < 3; ++r) for (int k = 0; k < 16; ++k) three_reps.push_back(200 + k);
    CHECK(nem::detect_repetition_loop(three_reps) == 16,
          "detect_repetition_loop catches 3x repeated 16-token phrase");

    std::vector<int32_t> long_loop = {1, 2};
    for (int r = 0; r < 3; ++r) for (int k = 0; k < 80; ++k) long_loop.push_back(300 + k);
    CHECK(nem::detect_repetition_loop(long_loop) == 80,
          "detect_repetition_loop catches 3x repeated 80-token sentence");
}

static void test_chat_utils() {
    std::printf("\n=== TEST 10: Chat Code Block Extraction & Utils ===\n");
    const std::string reply =
        "Here is your game:\n"
        "```html\n"
        "<!DOCTYPE html>\n"
        "<html></html>\n"
        "```\n"
        "And a helper:\n"
        "```python\n"
        "print(42)\n"
        "```\n";
    auto blocks = nem::extract_code_blocks(reply);
    CHECK(blocks.size() == 2, "extract_code_blocks finds both fenced blocks");
    CHECK(blocks.size() == 2 && blocks[0].lang == "html" && blocks[0].code == "<!DOCTYPE html>\n<html></html>\n",
          "extract_code_blocks preserves first block lang and exact code");
    CHECK(blocks.size() == 2 && blocks[1].lang == "python" && blocks[1].code == "print(42)\n",
          "extract_code_blocks preserves second block lang and exact code");

    auto unclosed = nem::extract_code_blocks("Start:\n```js\nlet x = 1;\n");
    CHECK(unclosed.size() == 1 && unclosed[0].lang == "js" && unclosed[0].code == "let x = 1;\n",
          "extract_code_blocks captures unclosed trailing block (e.g. after Ctrl+C)");

    CHECK(nem::base64_encode("Hello!") == "SGVsbG8h", "base64_encode matches RFC 4648 vector");
    CHECK(nem::base64_encode("a") == "YQ==", "base64_encode pads 1-byte tail cleanly");

    std::string resolved, err;
    const bool ok = nem::save_text_to_file("/tmp/lutcore_test_save_code.txt", "abc\n", resolved, err);
    CHECK(ok && resolved == "/tmp/lutcore_test_save_code.txt", "save_text_to_file writes cleanly");
    std::remove("/tmp/lutcore_test_save_code.txt");
}

static void test_gqa_grouped_flash() {
    std::printf("\n=== TEST 11: Nemotron Grouped-KV Split-K FlashAttention Parity ===\n");
    std::mt19937 rng(20261224);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int n_head = 32, n_kv = 2, hd = 128;
    const int q_dim = n_head * hd, kv_dim = n_kv * hd;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    for (int n_att : {1, 17, 513}) {
        std::vector<float> q(q_dim), kc(static_cast<std::size_t>(n_att) * kv_dim), vc(static_cast<std::size_t>(n_att) * kv_dim);
        for (float &v : q) v = dist(rng);
        for (float &v : kc) v = dist(rng);
        for (float &v : vc) v = dist(rng);

        // Naive FP32 reference
        std::vector<float> ref(q_dim, 0.0f);
        std::vector<float> sc(static_cast<std::size_t>(n_att), 0.0f);
        for (int hq = 0; hq < n_head; ++hq) {
            const int hkv = hq / (n_head / n_kv);
            const float *qh = q.data() + hq * hd;
            float *oh = ref.data() + hq * hd;
            float mx = -1e30f;
            for (int t = 0; t < n_att; ++t) {
                const float *kt = kc.data() + static_cast<std::size_t>(t) * kv_dim + hkv * hd;
                float dp = 0.0f;
                for (int d = 0; d < hd; ++d) dp += qh[d] * kt[d];
                sc[static_cast<std::size_t>(t)] = dp * scale;
                if (sc[static_cast<std::size_t>(t)] > mx) mx = sc[static_cast<std::size_t>(t)];
            }
            float se = 0.0f;
            for (int t = 0; t < n_att; ++t) {
                sc[static_cast<std::size_t>(t)] = std::exp(sc[static_cast<std::size_t>(t)] - mx);
                se += sc[static_cast<std::size_t>(t)];
            }
            const float inv = 1.0f / se;
            for (int t = 0; t < n_att; ++t) {
                const float p = sc[static_cast<std::size_t>(t)] * inv;
                const float *vt = vc.data() + static_cast<std::size_t>(t) * kv_dim + hkv * hd;
                for (int d = 0; d < hd; ++d) oh[d] += p * vt[d];
            }
        }

        for (int nt : {1, 3}) {
            std::vector<float> out(q_dim, -99.0f);
            std::vector<std::vector<float>> thr_o(static_cast<std::size_t>(std::max(nt, 4)), std::vector<float>(q_dim, 0.0f));
            std::vector<std::vector<float>> thr_m(static_cast<std::size_t>(std::max(nt, 4)), std::vector<float>(n_head, 0.0f));
            std::vector<std::vector<float>> thr_l(static_cast<std::size_t>(std::max(nt, 4)), std::vector<float>(n_head, 0.0f));
            #pragma omp parallel num_threads(nt)
            {
                nem::gqa_grouped_flash_in_parallel(q.data(), kc.data(), vc.data(), out.data(),
                                                   n_head, n_kv, hd, n_att, scale,
                                                   thr_o, thr_m, thr_l);
            }
            float max_diff = 0.0f;
            for (int i = 0; i < q_dim; ++i) {
                max_diff = std::max(max_diff, std::fabs(out[static_cast<std::size_t>(i)] - ref[static_cast<std::size_t>(i)]));
            }
            const std::string msg = "gqa_grouped_flash n_att=" + std::to_string(n_att) +
                                    " threads=" + std::to_string(nt) + " max_diff<1e-5";
            CHECK(max_diff < 1e-5f, msg.c_str());
        }
    }
}

static void test_mini_json_and_utf8() {
    std::printf("\n=== TEST 12: Mini JSON Parser, Escaping & UTF-8 Streaming ===\n");
    const auto j = nem::parse_json(
        R"({"model":"maple","stream":true,"max_tokens":512,"rp":1.05,"text":"Zażółć \u0142\u00F3d\u017A \uD83D\uDE80","nil":null,"arr":[1,-2.5,false]})");
    CHECK(j.is_object() && j.find("stream") && j.find("stream")->b == true, "parse_json parses object + bool");
    CHECK(j.find("max_tokens") && static_cast<int>(j.find("max_tokens")->num) == 512, "parse_json parses integer");
    CHECK(j.find("text") && j.find("text")->str == "Zażółć łódź 🚀", "parse_json decodes UTF-8, \\uXXXX and surrogate pairs");
    CHECK(j.find("nil") && j.find("nil")->is_null(), "parse_json parses null");

    bool threw_deep = false;
    try {
        std::string deep(40, '[');
        deep.append(40, ']');
        (void)nem::parse_json(deep);
    } catch (const std::exception &) { threw_deep = true; }
    CHECK(threw_deep, "parse_json rejects nesting > MAX_DEPTH");

    const std::string esc = nem::json_escape("a\"b\\c\n\t\x01");
    CHECK(esc == "a\\\"b\\\\c\\n\\t\\u0001", "json_escape escapes quotes, backslashes, and control chars");

    // Split 4-byte emoji 🚀 (F0 9F 9A 80) across two BPE tokens
    std::string pending = "hi \xF0\x9F";
    const std::string p1 = nem::flush_complete_utf8(pending);
    CHECK(p1 == "hi " && pending == "\xF0\x9F", "flush_complete_utf8 holds incomplete multi-byte tail");
    pending += "\x9A\x80!";
    const std::string p2 = nem::flush_complete_utf8(pending);
    CHECK(p2 == "🚀!" && pending.empty(), "flush_complete_utf8 emits complete UTF-8 once tail arrives");
}

static void test_http_server_helpers() {
    std::printf("\n=== TEST 13: OpenAI HTTP Server Helpers & Security ===\n");
    CHECK(nem::constant_time_eq("secret123", "secret123"), "constant_time_eq matches identical secrets");
    CHECK(!nem::constant_time_eq("secret123", "secret124"), "constant_time_eq rejects differing byte");
    CHECK(!nem::constant_time_eq("secret", "secret123"), "constant_time_eq rejects differing lengths");

    // Extract OpenAI messages (both plain string and content-part array)
    const auto req_j = nem::parse_json(
        R"({"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":[{"type":"text","text":"Hello "},{"type":"text","text":"world"}]}]})");
    std::vector<nem::ChatMessage> msgs;
    std::string err;
    CHECK(nem::extract_messages_from_json(req_j, msgs, err) && msgs.size() == 2 &&
          msgs[0].role == "system" && msgs[0].content == "Be concise." &&
          msgs[1].role == "user" && msgs[1].content == "Hello world",
          "extract_messages_from_json handles string and multipart content arrays");

    // Test read_http_request over an in-memory UNIX socketpair (zero network needed)
    auto send_and_parse = [](const std::string &raw, nem::HttpRequest &out) -> int {
        int sv[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) return -1;
        (void)nem::send_str(sv[0], raw);
        ::shutdown(sv[0], SHUT_WR);
        const int rc = nem::read_http_request(sv[1], out);
        ::close(sv[0]);
        ::close(sv[1]);
        return rc;
    };

    nem::HttpRequest r1;
    const int rc1 = send_and_parse(
        "POST /v1/chat/completions?foo=bar HTTP/1.1\r\n"
        "Host: localhost\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: 13\r\n\r\n"
        "{\"stream\":true}", r1);
    CHECK(rc1 == 0 && r1.method == "POST" && r1.path == "/v1/chat/completions" && r1.body == "{\"stream\":tru",
          "read_http_request parses POST, strips query, and respects exact Content-Length");

    nem::HttpRequest r2;
    const int rc2 = send_and_parse(
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n", r2);
    CHECK(rc2 == 411, "read_http_request rejects chunked transfer-encoding with 411");

    nem::HttpRequest r3;
    const int rc3 = send_and_parse(
        "POST /v1/chat/completions HTTP/1.1\r\n"
        "Content-Length: 99999999\r\n\r\n", r3);
    CHECK(rc3 == 413, "read_http_request rejects oversized body (>4 MiB) with 413");

    nem::HttpRequest r4;
    const int rc4 = send_and_parse(
        "POST /v1/extract HTTP/1.1\r\n"
        "Content-Length: 20000000\r\n\r\n", r4);
    CHECK(rc4 == 413, "read_http_request rejects oversized /v1/extract (>16 MiB) with 413");

    std::string pdf_out, pdf_err;
    CHECK(!nem::extract_pdf_via_pdftotext("NOT_A_PDF", pdf_out, pdf_err) && !pdf_err.empty(),
          "extract_pdf_via_pdftotext rejects invalid PDF header cleanly");
}

static void test_audit_regression_fixes() {
    std::printf("\n=== TEST 14: Audit Security, UTF-8, NaN/Inf & Reload Regressions ===\n");

    // 1. Lone UTF-16 surrogates rejected in parse_json
    bool threw_hi = false, threw_lo = false, threw_rev = false;
    try { (void)nem::parse_json(R"("\uD800")"); } catch (const std::exception &) { threw_hi = true; }
    try { (void)nem::parse_json(R"("\uDC00")"); } catch (const std::exception &) { threw_lo = true; }
    try { (void)nem::parse_json(R"("\uDC00\uD800")"); } catch (const std::exception &) { threw_rev = true; }
    CHECK(threw_hi && threw_lo && threw_rev, "parse_json rejects lone and reversed UTF-16 surrogates");

    // 2. Invalid UTF-8 and raw CESU-8 surrogate sanitized in json_escape
    const std::string bad_utf8 = std::string("ok") + std::string("\xFF\xFE\xED\xA0\x80", 5);
    const std::string esc_bad = nem::json_escape(bad_utf8);
    const std::string u_fffd = "\xEF\xBF\xBD";
    CHECK(esc_bad.find(u_fffd) != std::string::npos && esc_bad.find("\\xed") == std::string::npos &&
          esc_bad.find(std::string("\xED\xA0\x80", 3)) == std::string::npos,
          "json_escape replaces invalid UTF-8 and raw surrogates with U+FFFD");
    const std::string part1 = std::string("ab\xC5"); // incomplete 2-byte 'Ż'
    CHECK(nem::utf8_complete_prefix_len(part1) == 2, "utf8_complete_prefix_len holds trailing lead byte");

    // 3. apply_repeat_penalty_argmax NaN / -Inf safety
    std::vector<float> logits_nan = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN(),
                                     std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    std::vector<int> recent = {0, 1};
    CHECK(nem::apply_repeat_penalty_argmax(logits_nan, 0, recent, 1.2f) == 0,
          "apply_repeat_penalty_argmax handles all-NaN logits without UB");
    std::vector<float> logits_inf = {-std::numeric_limits<float>::infinity(), 1.5f,
                                     -std::numeric_limits<float>::infinity(), 0.5f};
    CHECK(nem::apply_repeat_penalty_argmax(logits_inf, 0, recent, 1.2f) == 1,
          "apply_repeat_penalty_argmax skips -Inf entries cleanly");

    // 4. Vec-LUT activation quantizers neutralize NaN / Inf
    float bad_act[64];
    for (int i = 0; i < 64; ++i) bad_act[i] = 0.0f;
    bad_act[0] = std::numeric_limits<float>::quiet_NaN();
    bad_act[1] = std::numeric_limits<float>::infinity();
    bad_act[2] = -std::numeric_limits<float>::infinity();
    nem::VecLutAct act6;
    act6.K = 64;
    act6.lut.assign(512, 0);
    act6.x_sc.assign(1, 1.0f);
    nem::prepare_veclut_act_range_6b(bad_act, 0, 1, act6);
    CHECK(act6.x_sc[0] == 0.0f && act6.lut[0] == 64 && act6.lut[1] == 64,
          "prepare_veclut_act_range_6b neutralizes NaN/Inf inputs");
    nem::VecLutAct act4;
    act4.K = 64;
    act4.lut.assign(512, 0);
    act4.x_sc.assign(1, 1.0f);
    nem::prepare_veclut_act_range(bad_act, 0, 1, act4);
    CHECK(act4.x_sc[0] == 0.0f && act4.lut[0] == 64 && act4.lut[1] == 64,
          "prepare_veclut_act_range neutralizes NaN/Inf inputs");

    // 5. is_per_row_tq2_0 null & bounds guard
    const uint8_t dummy_blk[10] = {};
    CHECK(!nem::is_per_row_tq2_0(nullptr, 4, 256) && !nem::is_per_row_tq2_0(dummy_blk, 4, 16),
          "is_per_row_tq2_0 rejects nullptr and invalid dimensions");

    // 6. HTTP security helpers: Host / Origin / Auth / Role / Param validation
    CHECK(nem::http::extract_host_only("LOCALHOST:8080") == "localhost", "extract_host_only strips port and lowercases");
    CHECK(nem::http::extract_host_only("[::1]:8080") == "[::1]", "extract_host_only strips port from bracketed IPv6");
    const std::vector<std::string> extra_hosts = {"mybox.local"};
    CHECK(nem::http::is_allowed_host("127.0.0.1:8080", "127.0.0.1", extra_hosts), "is_allowed_host allows IPv4 loopback");
    CHECK(nem::http::is_allowed_host("[::1]:8080", "::1", extra_hosts), "is_allowed_host allows IPv6 loopback");
    CHECK(nem::http::is_allowed_host("localhost", "127.0.0.1", extra_hosts), "is_allowed_host allows localhost");
    CHECK(nem::http::is_allowed_host("mybox.local:8080", "127.0.0.1", extra_hosts), "is_allowed_host allows explicit --allowed-host");
    CHECK(!nem::http::is_allowed_host("evil.com:8080", "127.0.0.1", extra_hosts), "is_allowed_host rejects DNS-rebinding host on loopback bind");
    CHECK(!nem::http::is_allowed_host("evil.localhost:8080", "127.0.0.1", extra_hosts), "is_allowed_host rejects subdomain of localhost");
    CHECK(!nem::http::is_allowed_host("evil.com:8080", "0.0.0.0", extra_hosts), "is_allowed_host rejects arbitrary DNS host on 0.0.0.0 bind");
    CHECK(nem::http::is_allowed_host("12345-abc.e2b.app", "0.0.0.0", extra_hosts), "is_allowed_host allows .e2b.app preview host on 0.0.0.0 bind");

    CHECK(nem::http::is_same_origin("http://127.0.0.1:8080", "127.0.0.1:8080"),
          "is_same_origin accepts exact same origin");
    CHECK(nem::http::is_same_origin("http://localhost:80", "localhost"),
          "is_same_origin normalizes default http port 80");
    CHECK(!nem::http::is_same_origin("http://evil.com", "127.0.0.1:8080"),
          "is_same_origin rejects foreign Origin");
    CHECK(!nem::http::is_same_origin("http://127.0.0.1:9999", "127.0.0.1:8080"),
          "is_same_origin rejects mismatched port");
    CHECK(!nem::http::is_same_origin("null", "127.0.0.1:8080"),
          "is_same_origin rejects Origin: null");

    CHECK(nem::http::check_bearer_auth("", ""), "check_bearer_auth permits open mode when key empty");
    CHECK(nem::http::check_bearer_auth("Bearer s3cr3t", "s3cr3t"), "check_bearer_auth accepts valid Bearer token");
    CHECK(!nem::http::check_bearer_auth("Bearer wrong", "s3cr3t"), "check_bearer_auth rejects wrong token");
    CHECK(!nem::http::check_bearer_auth("", "s3cr3t"), "check_bearer_auth rejects missing Authorization header");

    CHECK(nem::http::sanitize_header_for_log("a\r\nInjected: 1") == "aInjected: 1",
          "sanitize_header_for_log strips CR/LF from log inputs");
    CHECK(nem::http::is_valid_chat_role("system") && nem::http::is_valid_chat_role("tool") &&
          !nem::http::is_valid_chat_role("admin") && !nem::http::is_valid_chat_role(""),
          "is_valid_chat_role enforces OpenAI roles");

    int mt = -1;
    const auto j_mt_ok = nem::parse_json("256");
    const auto j_mt_str = nem::parse_json(R"("abc")");
    const auto j_mt_big = nem::parse_json("99999");
    CHECK(nem::http::parse_max_tokens_param(j_mt_ok, 2048, mt) && mt == 256, "parse_max_tokens_param accepts valid int");
    CHECK(!nem::http::parse_max_tokens_param(j_mt_str, 2048, mt), "parse_max_tokens_param rejects non-numeric");
    CHECK(nem::http::parse_max_tokens_param(j_mt_big, 2048, mt) && mt == 2046, "parse_max_tokens_param clamps safely to max_seq-2");
    float rp = 1.0f;
    const auto j_rp_ok = nem::parse_json("1.15");
    const auto j_rp_big = nem::parse_json("3.0");
    const auto j_rp_str = nem::parse_json(R"("nan")");
    CHECK(nem::http::parse_repeat_penalty_param(j_rp_ok, rp) && std::fabs(rp - 1.15f) < 1e-5f,
          "parse_repeat_penalty_param accepts valid float");
    CHECK(!nem::http::parse_repeat_penalty_param(j_rp_str, rp) && !nem::http::parse_repeat_penalty_param(j_rp_big, rp),
          "parse_repeat_penalty_param rejects non-numeric and out-of-range");

}

static void test_qwen3_embed_runtime() {
    std::printf("\n=== TEST 15: Qwen3EmbedRuntime (I2_S W1.58A8 / Q4_K / Q8_0) & /v1/embeddings ===\n");
    using namespace nem::embed_detail;
    std::mt19937 rng(20261225);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // 1. Batched 5-token I2_S (W1.58A8) vs exact W1.58A8 FP32 reference
    {
        constexpr int M = 64, K = 256, T = 5;
        const float scale_w = 0.03125f;
        std::vector<uint8_t> raw(static_cast<std::size_t>(M) * (K / 4), 0);
        std::vector<float> w_f32(static_cast<std::size_t>(M) * K, 0.0f);
        std::uniform_int_distribution<int> cdist(0, 2);
        for (int m = 0; m < M; ++m) {
            for (int b = 0; b < K / 128; ++b) {
                for (int j = 0; j < 32; ++j) {
                    const int c0 = cdist(rng), c1 = cdist(rng), c2 = cdist(rng), c3 = cdist(rng);
                    raw[(m * (K / 128) + b) * 32 + j] = static_cast<uint8_t>((c0 << 6) | (c1 << 4) | (c2 << 2) | c3);
                    w_f32[m * K + b * 128 +  0 + j] = static_cast<float>(c0 - 1) * scale_w;
                    w_f32[m * K + b * 128 + 32 + j] = static_cast<float>(c1 - 1) * scale_w;
                    w_f32[m * K + b * 128 + 64 + j] = static_cast<float>(c2 - 1) * scale_w;
                    w_f32[m * K + b * 128 + 96 + j] = static_cast<float>(c3 - 1) * scale_w;
                }
            }
        }
        std::vector<float> X(T * K), Y_fast(T * M), Y_ref(T * M, 0.0f);
        for (auto &v : X) v = dist(rng);
        for (int t = 0; t < T; ++t) {
            for (int m = 0; m < M; ++m) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += static_cast<double>(w_f32[m * K + k]) * X[t * K + k];
                Y_ref[t * M + m] = static_cast<float>(s);
            }
        }
        EmbedLinear lin;
        lin.bind_i2s(raw.data(), scale_w, M, K, {});
        std::vector<float> sn; std::vector<int8_t> sq; std::vector<nem::ActQ8_0> sa;
        lin.forward(X.data(), Y_fast.data(), T, 1e-6f, 2, sn, sq, sa);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int i = 0; i < T * M; ++i) {
            dot += static_cast<double>(Y_fast[i]) * Y_ref[i];
            na += static_cast<double>(Y_fast[i]) * Y_fast[i];
            nb += static_cast<double>(Y_ref[i]) * Y_ref[i];
        }
        const double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        CHECK(cos_sim > 0.999, "EmbedLinear I2_S batched 5-tok W1.58A8 matches FP32 ref (cos > 0.999)");
    }

    // 2. Batched 5-token Q4_K vs exact vec_dot_q4_k_f32_avx2
    {
        constexpr int M = 32, K = 256, T = 5;
        std::vector<nem::BlockQ4_K> w(M);
        std::uniform_int_distribution<int> bdist(0, 255);
        for (int m = 0; m < M; ++m) {
            w[m].d = nem::f32_to_f16(0.05f);
            w[m].dmin = nem::f32_to_f16(0.02f);
            for (auto &sc : w[m].scales) sc = static_cast<uint8_t>(bdist(rng) & 0x3F);
            for (auto &q : w[m].qs) q = static_cast<uint8_t>(bdist(rng));
        }
        std::vector<float> X(T * K), Y_fast(T * M);
        for (auto &v : X) v = dist(rng);
        EmbedLinear lin;
        lin.bind_mmap(reinterpret_cast<const uint8_t *>(w.data()), GGML_TYPE_Q4_K, M, K, {});
        std::vector<float> sn; std::vector<int8_t> sq; std::vector<nem::ActQ8_0> sa;
        lin.forward(X.data(), Y_fast.data(), T, 1e-6f, 2, sn, sq, sa);
        float max_diff = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int m = 0; m < M; ++m) {
                const float ref = nem::vec_dot_q4_k_f32_avx2(&w[m], X.data() + t * K, K);
                max_diff = std::max(max_diff, std::fabs(Y_fast[t * M + m] - ref));
            }
        }
        CHECK(max_diff < 1e-4f, "EmbedLinear Q4_K batched 5-tok matches vec_dot_q4_k_f32_avx2 (< 1e-4)");
    }

    // 3. Query formatting & /v1/embeddings JSON validation
    const std::string fq = nem::Qwen3EmbedRuntime::format_query("test query");
    CHECK(fq.rfind("Instruct: ", 0) == 0 && fq.find("\nQuery: test query") != std::string::npos,
          "Qwen3EmbedRuntime::format_query produces Instruct/Query prefix");

    std::vector<std::string> inputs;
    std::string mode, inst, err;
    const auto j_str = nem::parse_json(R"({"input":"hello","mode":"query","instruction":"custom"})");
    CHECK(nem::extract_embed_inputs_from_json(j_str, inputs, mode, inst, err) &&
          inputs.size() == 1 && inputs[0] == "hello" && mode == "query" && inst == "custom",
          "extract_embed_inputs_from_json parses string input + query mode");
    const auto j_arr = nem::parse_json(R"({"input":["a","b","c"]})");
    CHECK(nem::extract_embed_inputs_from_json(j_arr, inputs, mode, inst, err) &&
          inputs.size() == 3 && mode == "document",
          "extract_embed_inputs_from_json parses array input + default document mode");
    const auto j_bad = nem::parse_json(R"({"input":"a","mode":"invalid"})");
    CHECK(!nem::extract_embed_inputs_from_json(j_bad, inputs, mode, inst, err),
          "extract_embed_inputs_from_json rejects invalid mode");
    std::string big_arr = R"({"input":[)";
    for (int i = 0; i < 65; ++i) big_arr += (i ? R"(,"x")" : R"("x")");
    big_arr += "]}";
    const auto j_big = nem::parse_json(big_arr);
    CHECK(!nem::extract_embed_inputs_from_json(j_big, inputs, mode, inst, err),
          "extract_embed_inputs_from_json enforces MAX_EMBED_BATCH (64) limit");
}

static void test_sampling_engine() {
    std::printf("\n=== TEST 16: Token Sampling (temperature / top-k / top-p / min-p / seed / Sieve) ===\n");
    // Sparse 1-bit Sieve style logits: most entries are -1e9f, only 5 active candidates
    std::vector<float> logits(2048, -1e9f);
    logits[10] = 5.0f;
    logits[20] = 4.6f;
    logits[30] = 4.2f;
    logits[40] = 0.5f;
    logits[50] = -2.0f;
    const std::vector<float> orig = logits;

    // 1. temperature == 0.0 => deterministic greedy
    {
        nem::SamplingParams sp{};
        sp.temperature = 0.0f;
        auto rng = nem::make_sampler_rng(42);
        CHECK(nem::sample_next_token(logits, 10, {}, sp, rng) == 10,
              "sample_next_token temperature=0 returns greedy argmax");
    }

    // 2. Fixed seed => bit-exact reproducible sequence
    {
        nem::SamplingParams sp{};
        sp.temperature = 0.8f; sp.top_k = 4; sp.top_p = 0.95f; sp.min_p = 0.0f; sp.repeat_penalty = 1.15f;
        auto r1 = nem::make_sampler_rng(12345);
        auto r2 = nem::make_sampler_rng(12345);
        bool all_eq = true;
        for (int i = 0; i < 32; ++i) {
            const int32_t a = nem::sample_next_token(logits, 10, {10}, sp, r1);
            const int32_t b = nem::sample_next_token(logits, 10, {10}, sp, r2);
            if (a != b) all_eq = false;
        }
        CHECK(all_eq, "sample_next_token with fixed seed is 100% reproducible");
        CHECK(logits == orig, "sample_next_token restores logits unmodified after repeat_penalty");
    }

    // 3. top_k=2 strictly restricts draws to {10, 20} (never picks masked -1e9f or lower ranks)
    {
        nem::SamplingParams sp{};
        sp.temperature = 1.2f; sp.top_k = 2; sp.top_p = 1.0f; sp.min_p = 0.0f;
        auto rng = nem::make_sampler_rng(999);
        bool only_top2 = true;
        int c10 = 0, c20 = 0;
        for (int i = 0; i < 200; ++i) {
            const int32_t id = nem::sample_next_token(logits, 10, {}, sp, rng);
            if (id == 10) ++c10;
            else if (id == 20) ++c20;
            else only_top2 = false;
        }
        CHECK(only_top2 && c10 > 0 && c20 > 0, "sample_next_token top_k=2 draws only from top-2 active Sieve candidates");
    }

    // 4. min_p=0.5 filters out low-probability tail (ids 40, 50)
    {
        nem::SamplingParams sp{};
        sp.temperature = 1.0f; sp.top_k = 0; sp.top_p = 1.0f; sp.min_p = 0.5f;
        auto rng = nem::make_sampler_rng(777);
        bool no_tail = true;
        for (int i = 0; i < 200; ++i) {
            const int32_t id = nem::sample_next_token(logits, 10, {}, sp, rng);
            if (id == 40 || id == 50 || id < 10 || id > 30) no_tail = false;
        }
        CHECK(no_tail, "sample_next_token min_p=0.5 filters low-probability tail tokens");
    }

    // 5. HTTP parameter validators for temperature / top_p / top_k / min_p / seed
    float tf = 0.0f, tpf = 0.0f, mpf = 0.0f;
    int tki = 0;
    uint64_t sd = 0;
    CHECK(nem::http::parse_temperature_param(nem::parse_json("0.7"), tf) && std::fabs(tf - 0.7f) < 1e-5f,
          "parse_temperature_param accepts valid temperature");
    CHECK(!nem::http::parse_temperature_param(nem::parse_json("2.5"), tf),
          "parse_temperature_param rejects out-of-range temperature");
    CHECK(nem::http::parse_top_p_param(nem::parse_json("0.9"), tpf) &&
          !nem::http::parse_top_p_param(nem::parse_json("0.0"), tpf),
          "parse_top_p_param validates (0.0, 1.0]");
    CHECK(nem::http::parse_top_k_param(nem::parse_json("40"), tki) && tki == 40 &&
          !nem::http::parse_top_k_param(nem::parse_json("-1"), tki),
          "parse_top_k_param validates [0, 1024]");
    CHECK(nem::http::parse_min_p_param(nem::parse_json("0.05"), mpf) &&
          nem::http::parse_seed_param(nem::parse_json("42"), sd) && sd == 42,
          "parse_min_p_param and parse_seed_param accept valid values");
}

static void test_http_concurrency_and_audit_fixes() {
    std::printf("\n=== TEST 17: HTTP Concurrency, URL-Decode & API Validation ===\n");

    // 0. Terminal escape injection sanitizer (CLI TTY safety)
    {
        const std::string malicious = "ok\x1b]52;c;YWJj\x07\x1b[2J\t\nend\x7f";
        const std::string safe = nem::sanitize_terminal_output(malicious, true);
        CHECK(safe.find('\x1b') == std::string::npos && safe.find('\x07') == std::string::npos &&
              safe.find('\x7f') == std::string::npos && safe.find('\n') != std::string::npos &&
              safe.find('\t') != std::string::npos,
              "sanitize_terminal_output neutralizes ESC/BEL/DEL on TTY while preserving \\n and \\t");
        CHECK(nem::sanitize_terminal_output(malicious, false) == malicious,
              "sanitize_terminal_output preserves raw bytes when stdout is not a TTY");
    }

    // 0b. Total wall-clock deadline in read_http_request defeats slowloris
    {
        int sv[2] = {-1, -1};
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0, "socketpair for deadline test");
        if (sv[0] >= 0) {
            const char *partial = "GET / HTTP/1.1\r\nHost: 127.0.0.1";
            (void)::send(sv[1], partial, std::strlen(partial), 0);
            nem::HttpRequest req;
            const int rc = nem::read_http_request(sv[0], req, 80.0);
            CHECK(rc == 408, "read_http_request enforces total wall-clock deadline (returns 408)");
            ::close(sv[0]);
            ::close(sv[1]);
        }
    }

    // 1. URL-decode for Polish UTF-8 & emoji X-Filename header
    CHECK(nem::http::url_decode_percent("umowa_%C5%82%C3%B3d%C5%BA.pdf") == "umowa_\xc5\x82\xc3\xb3\x64\xc5\xba.pdf",
          "url_decode_percent decodes Polish UTF-8 filename cleanly");
    CHECK(nem::http::url_decode_percent("doc_%F0%9F%98%80.pdf") == "doc_\xf0\x9f\x98\x80.pdf",
          "url_decode_percent decodes UTF-8 emoji filename cleanly");
    const std::string san_fn = nem::http::sanitize_header_for_log(nem::http::url_decode_percent("a%0Db%0Ac.pdf"));
    CHECK(san_fn.find('\r') == std::string::npos && san_fn.find('\n') == std::string::npos && !san_fn.empty(),
          "sanitize_header_for_log strips decoded CR/LF from filename");

    // 2. parse_n_param rejects n != 1
    int nval = 0;
    CHECK(nem::http::parse_n_param(nem::parse_json("1"), nval) && nval == 1,
          "parse_n_param accepts n=1");
    CHECK(!nem::http::parse_n_param(nem::parse_json("2"), nval) &&
          !nem::http::parse_n_param(nem::parse_json("0"), nval) &&
          !nem::http::parse_n_param(nem::parse_json("1.5"), nval) &&
          !nem::http::parse_n_param(nem::parse_json("\"1\""), nval),
          "parse_n_param rejects n!=1 and non-integers");

    // 3. Real TCP concurrency test: a hanging client MUST NOT block /health or other requests
    struct StubRuntime {
        int max_seq = 128;
        struct {
            nem::BpeTokenizer tokenizer;
            struct { int32_t eos_id = 0; } hp;
            std::string decode_token(int32_t) const { return "ok"; }
        } gguf;
        std::vector<float> logits = {1.0f, 2.0f};
        void reset_state() {}
        void step_prefill_batch(const int32_t *, int, int, nem::StepProfile &) {}
        int32_t step_token(int32_t, int, nem::StepProfile &, bool) { return 0; }
    };
    StubRuntime stub;
    std::atomic<int> bound_port{0};
    nem::HttpServerConfig scfg{};
    scfg.host = "127.0.0.1";
    scfg.port = 0; // ephemeral port (no fixed-port CI collisions)
    scfg.bound_port_out = &bound_port;
    scfg.model_id = "stub-test";

    std::thread srv_thr([&]() {
        (void)nem::run_http_server(stub, scfg, nullptr);
    });

    int test_port = 0;
    for (int attempt = 0; attempt < 100 && test_port <= 0; ++attempt) {
        test_port = bound_port.load(std::memory_order_acquire);
        if (test_port <= 0) ::usleep(10000);
    }
    CHECK(test_port > 0, "TCP test server binds ephemeral port (port=0) and reports actual port");

    auto connect_loopback = [&](int port) -> int {
        for (int attempt = 0; attempt < 40; ++attempt) {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) return -1;
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(static_cast<uint16_t>(port));
            ::inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
            if (::connect(fd, reinterpret_cast<sockaddr *>(&a), sizeof(a)) == 0) {
                timeval tv{1, 0};
                ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
                ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
                return fd;
            }
            ::close(fd);
            ::usleep(25000);
        }
        return -1;
    };

    // Client 1: slowloris / partial header (intentionally never sends \r\n\r\n)
    const int slow_fd = connect_loopback(test_port);
    CHECK(slow_fd >= 0, "TCP test server accepts slow client connection");
    if (slow_fd >= 0) {
        const char *partial = "GET / HTTP/1.1\r\nHost: 127.0.0.1";
        (void)::send(slow_fd, partial, std::strlen(partial), 0);
    }

    // Client 2: /health MUST respond 200 OK immediately while Client 1 is hanging
    const int health_fd = connect_loopback(test_port);
    std::string health_resp;
    if (health_fd >= 0) {
        const char *req = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        (void)::send(health_fd, req, std::strlen(req), 0);
        char buf[2048];
        for (;;) {
            const ssize_t n = ::recv(health_fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            health_resp.append(buf, static_cast<std::size_t>(n));
        }
        ::close(health_fd);
    }
    CHECK(health_resp.find("HTTP/1.1 200 OK") != std::string::npos &&
          health_resp.find("\"status\":\"ok\"") != std::string::npos,
          "GET /health responds 200 OK immediately while slow client hangs");

    // Client 3: POST /v1/chat/completions with n=2 returns 400 Bad Request
    const int badn_fd = connect_loopback(test_port);
    std::string badn_resp;
    if (badn_fd >= 0) {
        const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"n\":2}";
        const std::string req =
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            "Content-Type: application/json\r\nContent-Length: " +
            std::to_string(body.size()) + "\r\n\r\n" + body;
        (void)::send(badn_fd, req.data(), req.size(), 0);
        char buf[2048];
        for (;;) {
            const ssize_t n = ::recv(badn_fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            badn_resp.append(buf, static_cast<std::size_t>(n));
        }
        ::close(badn_fd);
    }
    CHECK(badn_resp.find("HTTP/1.1 400 Bad Request") != std::string::npos,
          "POST /v1/chat/completions rejects n=2 with 400 Bad Request");

    // Shutdown regression (UAF): stop server WHILE slow_fd is still open and hanging.
    // Server must wake the worker, join all client threads before returning, and never UAF stack locals.
    const double t_stop_start = nem::now_ms();
    nem::g_http_stop = 1;
    srv_thr.join();
    const double stop_elapsed_ms = nem::now_ms() - t_stop_start;
    nem::g_http_stop = 0;
    if (slow_fd >= 0) ::close(slow_fd);
    CHECK(stop_elapsed_ms < 2000.0,
          "Server shuts down cleanly and joins hanging worker thread without UAF (<2s)");

    // 4. LutpFile rejects non-regular files (e.g. directory) via S_ISREG before mmap
    bool lutp_dir_rejected = false;
    try {
        nem::LutpFile lf;
        lf.open_and_validate("/tmp", 0, 0);
    } catch (const std::runtime_error &) {
        lutp_dir_rejected = true;
    }
    CHECK(lutp_dir_rejected, "LutpFile::open_and_validate rejects non-regular directory path");
}

int main() {
    test_veclut_parity();
    test_1bit_sieve();
    test_q8_neg128_edge();
    test_gguf_hardening();
    test_bpe_roundtrip();
    test_runtime_mini_gguf_integration();
    test_tq2_and_q4k_kernels();
    test_maple_mini_runtime_integration();
    test_repeat_penalty();
    test_chat_utils();
    test_gqa_grouped_flash();
    test_mini_json_and_utf8();
    test_http_server_helpers();
    test_audit_regression_fixes();
    test_qwen3_embed_runtime();
    test_sampling_engine();
    test_http_concurrency_and_audit_fixes();
    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d test(s)\n", g_failures);
        return 1;
    }
    std::printf("\nALL MODEL-FREE KERNEL TESTS PASSED!\n");
    return 0;
}

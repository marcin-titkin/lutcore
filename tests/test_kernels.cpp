// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
// Model-free unit tests for Vec-LUT 2b, slice packing, 1-bit lm_head Sieve, and BPE tokenizer.

#include "bpe_tokenizer.hpp"
#include "gguf_nemotron.hpp"
#include "kernel_veclut_q2.hpp"
#include "nemotron_runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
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
    CHECK(snr > 38.0 && cos_sim > 0.9999, "Vec-LUT 2b parity vs Exact Q2_0 FP32 (SNR > 38 dB, cos > 0.9999)");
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

    std::remove(path);
}

int main() {
    test_veclut_parity();
    test_1bit_sieve();
    test_q8_neg128_edge();
    test_gguf_hardening();
    test_bpe_roundtrip();
    test_runtime_mini_gguf_integration();
    if (g_failures > 0) {
        std::fprintf(stderr, "\nFAILED: %d test(s)\n", g_failures);
        return 1;
    }
    std::printf("\nALL MODEL-FREE KERNEL TESTS PASSED!\n");
    return 0;
}

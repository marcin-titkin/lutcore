// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// Fast, zero-dependency token sampler (temperature, top-k, top-p, min-p, repeat penalty, seed).
// Works seamlessly on both full logits and 1-bit Sieve Top-K sparse logits (masked entries <= -1e8f).

#include "repeat_penalty.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace nem {

struct SamplingParams {
    float temperature = 0.0f;    // <= 0.0 => deterministic greedy argmax
    int top_k = 40;              // <= 0 => disabled
    float top_p = 0.95f;         // >= 1.0 => disabled
    float min_p = 0.05f;         // <= 0.0 => disabled
    float repeat_penalty = 1.0f; // <= 1.0 => disabled
    int repeat_window = 256;
    uint64_t seed = 0;           // 0 => non-deterministic seed per request/session
};

inline std::mt19937_64 make_sampler_rng(uint64_t seed) {
    if (seed != 0) return std::mt19937_64(seed);
    std::random_device rd;
    const uint64_t s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    return std::mt19937_64(s);
}

// Samples the next token ID from `logits` without permanently mutating `logits`.
// Fast path: when temperature <= 0.0f, delegates directly to apply_repeat_penalty_argmax.
inline int32_t sample_next_token(
    std::vector<float> &logits,
    int32_t greedy_id,
    const std::vector<int32_t> &recent_toks,
    const SamplingParams &params,
    std::mt19937_64 &rng) {
    const int V = static_cast<int>(logits.size());
    if (V <= 0) return greedy_id;

    if (!std::isfinite(params.temperature) || params.temperature <= 0.0f) {
        return apply_repeat_penalty_argmax(
            logits, greedy_id, recent_toks, params.repeat_penalty, params.repeat_window);
    }

    // 1. Temporarily apply repetition penalty in-place (with save/restore)
    int32_t uniq_ids[256];
    float orig_vals[256];
    int n_uniq = 0;
    if (std::isfinite(params.repeat_penalty) && params.repeat_penalty > 1.0f &&
        !recent_toks.empty() && params.repeat_window > 0) {
        const int eff_win = std::min(params.repeat_window, 256);
        const int n_rec = static_cast<int>(recent_toks.size());
        const int start = std::max(0, n_rec - eff_win);
        for (int i = start; i < n_rec; ++i) {
            const int32_t tid = recent_toks[static_cast<std::size_t>(i)];
            if (tid < 0 || tid >= V) continue;
            bool seen = false;
            for (int j = 0; j < n_uniq; ++j) {
                if (uniq_ids[j] == tid) { seen = true; break; }
            }
            if (!seen) {
                uniq_ids[n_uniq] = tid;
                orig_vals[n_uniq] = logits[static_cast<std::size_t>(tid)];
                ++n_uniq;
            }
        }
        for (int j = 0; j < n_uniq; ++j) {
            const float val = orig_vals[j];
            if (!std::isfinite(val) || val <= -1e8f) continue;
            logits[static_cast<std::size_t>(uniq_ids[j])] =
                (val > 0.0f) ? (val / params.repeat_penalty) : (val * params.repeat_penalty);
        }
    }

    auto restore_logits = [&]() {
        for (int j = 0; j < n_uniq; ++j) {
            logits[static_cast<std::size_t>(uniq_ids[j])] = orig_vals[j];
        }
    };

    // 2. Collect active (unmasked) candidates (with 1-bit Sieve, at most ~1024 entries)
    std::vector<std::pair<float, int32_t>> cands;
    cands.reserve(1024);
    for (int v = 0; v < V; ++v) {
        const float val = logits[static_cast<std::size_t>(v)];
        if (!std::isfinite(val) || val <= -1e8f) continue;
        cands.emplace_back(val, static_cast<int32_t>(v));
    }
    restore_logits();

    if (cands.empty()) return greedy_id;
    if (cands.size() == 1) return cands[0].second;

    // 3. Top-K truncation (partial_sort descending by logit)
    const std::size_t k_lim = (params.top_k > 0 && static_cast<std::size_t>(params.top_k) < cands.size())
                                  ? static_cast<std::size_t>(params.top_k)
                                  : cands.size();
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(k_lim), cands.end(),
                      [](const auto &a, const auto &b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });
    cands.resize(k_lim);

    // 4. Temperature scaling + numerically stable softmax
    const double inv_temp = 1.0 / static_cast<double>(std::max(params.temperature, 1e-5f));
    const double max_l = static_cast<double>(cands[0].first);
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (std::size_t i = 0; i < cands.size(); ++i) {
        const double p = std::exp((static_cast<double>(cands[i].first) - max_l) * inv_temp);
        probs[i] = p;
        sum_p += p;
    }
    if (!std::isfinite(sum_p) || sum_p <= 0.0) return cands[0].second;
    for (double &p : probs) p /= sum_p;

    // 5. Min-P filter (relative to top-1 probability; always keeps at least 1 token)
    std::size_t keep = cands.size();
    if (std::isfinite(params.min_p) && params.min_p > 0.0f && params.min_p < 1.0f) {
        const double thresh = static_cast<double>(params.min_p) * probs[0];
        keep = 1;
        while (keep < cands.size() && probs[keep] >= thresh) ++keep;
    }

    // 6. Top-P (nucleus) filter (always keeps at least 1 token)
    if (std::isfinite(params.top_p) && params.top_p > 0.0f && params.top_p < 1.0f) {
        double cum = 0.0;
        std::size_t p_keep = 0;
        for (std::size_t i = 0; i < keep; ++i) {
            cum += probs[i];
            p_keep = i + 1;
            if (cum >= static_cast<double>(params.top_p)) break;
        }
        keep = std::max<std::size_t>(1, p_keep);
    }

    // 7. Categorical draw over the remaining `keep` candidates
    double rem_sum = 0.0;
    for (std::size_t i = 0; i < keep; ++i) rem_sum += probs[i];
    if (!std::isfinite(rem_sum) || rem_sum <= 0.0) return cands[0].second;

    std::uniform_real_distribution<double> udist(0.0, rem_sum);
    double r = udist(rng);
    for (std::size_t i = 0; i < keep; ++i) {
        r -= probs[i];
        if (r <= 0.0) return cands[i].second;
    }
    return cands[keep - 1].second;
}

} // namespace nem

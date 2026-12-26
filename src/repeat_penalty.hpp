// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace nem {

// Applies standard repetition penalty to greedy argmax over `logits` (in-place save/restore).
// Fast path: when repeat_penalty <= 1.0f or `greedy_id` is not in the last `window` tokens,
// returns `greedy_id` immediately without scanning `logits`, because penalizing any token
// strictly never increases its logit.
inline int32_t apply_repeat_penalty_argmax(
    std::vector<float> &logits,
    int32_t greedy_id,
    const std::vector<int32_t> &recent_toks,
    float repeat_penalty,
    int window = 256) {
    const int V = static_cast<int>(logits.size());
    if (V <= 0) return greedy_id;
    if (!std::isfinite(repeat_penalty) || repeat_penalty <= 1.0f || recent_toks.empty() || window <= 0) {
        return greedy_id;
    }

    const int eff_win = std::min(window, 256);
    const int n_rec = static_cast<int>(recent_toks.size());
    const int start = std::max(0, n_rec - eff_win);

    int32_t uniq_ids[256];
    float orig_vals[256];
    int n_uniq = 0;
    bool greedy_penalized = false;

    for (int i = start; i < n_rec; ++i) {
        const int32_t tid = recent_toks[static_cast<std::size_t>(i)];
        if (tid < 0 || tid >= V) continue;
        if (tid == greedy_id) greedy_penalized = true;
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
    if (!greedy_penalized || n_uniq == 0) return greedy_id;

    // Temporarily penalize recent unique tokens
    for (int j = 0; j < n_uniq; ++j) {
        const float val = orig_vals[j];
        if (val <= -1e8f) continue; // 1-bit Sieve masked non-candidate
        logits[static_cast<std::size_t>(uniq_ids[j])] =
            (val > 0.0f) ? (val / repeat_penalty) : (val * repeat_penalty);
    }

    int32_t best_id = greedy_id;
    float best_val = -1e30f;
    bool found = false;
    for (int v = 0; v < V; ++v) {
        const float val = logits[static_cast<std::size_t>(v)];
        if (!std::isfinite(val) || val <= -1e8f) continue;
        if (!found || val > best_val) {
            best_val = val;
            best_id = v;
            found = true;
        }
    }

    // Restore original logits so callers inspecting `logits` see unmodified values
    for (int j = 0; j < n_uniq; ++j) {
        logits[static_cast<std::size_t>(uniq_ids[j])] = orig_vals[j];
    }
    return best_id;
}

// Detects an exact repeating token-phrase cycle at the tail of `toks`:
// returns the period length `p` in [min_period, max_period] if the last `repeats`
// consecutive blocks of length `p` are identical, or 0 otherwise.
// Fast O(max_period) check on non-repeating tails (zero overhead on tok/s).
inline int detect_repetition_loop(
    const std::vector<int32_t> &toks,
    int min_period = 12,
    int max_period = 160,
    int repeats = 3) {
    if (min_period < 1 || repeats < 2) return 0;
    const int n = static_cast<int>(toks.size());
    const int max_p = std::min(max_period, n / repeats);
    if (max_p < min_period) return 0;

    const int32_t last = toks[static_cast<std::size_t>(n - 1)];
    for (int p = min_period; p <= max_p; ++p) {
        bool tail_match = true;
        for (int r = 1; r < repeats; ++r) {
            if (toks[static_cast<std::size_t>(n - 1 - r * p)] != last) {
                tail_match = false;
                break;
            }
        }
        if (!tail_match) continue;

        bool full_match = true;
        for (int k = 1; k < p && full_match; ++k) {
            const int32_t ref = toks[static_cast<std::size_t>(n - 1 - k)];
            for (int r = 1; r < repeats; ++r) {
                if (toks[static_cast<std::size_t>(n - 1 - k - r * p)] != ref) {
                    full_match = false;
                    break;
                }
            }
        }
        if (full_match) return p;
    }
    return 0;
}

} // namespace nem

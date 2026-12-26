// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// Self-contained GPT-2 byte-level BPE encoder/decoder backed by GGUF vocab + merges.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace nem {

class BpeTokenizer {
public:
    std::unordered_map<std::string, int32_t> tok_to_id;
    std::unordered_map<std::string, int32_t> merge_rank;
    std::vector<std::string> special_tokens;
    std::string byte_to_u8[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte;
    bool single_digit_split = false; // Qwen2/Qwen3 pre-tokenizer splits each ASCII digit separately (\p{N})

    void init(const std::vector<std::string> &vocab,
              const std::vector<int32_t> &token_types,
              const std::vector<std::string> &merges) {
        build_byte_tables();
        tok_to_id.clear();
        tok_to_id.reserve(vocab.size() * 2ULL);
        special_tokens.clear();
        for (std::size_t i = 0; i < vocab.size(); ++i) {
            tok_to_id[vocab[i]] = static_cast<int32_t>(i);
            // Match both CONTROL (3) and USER_DEFINED (4) special tokens
            const bool is_special = (i < token_types.size() && (token_types[i] == 3 || token_types[i] == 4));
            if (is_special && vocab[i].size() >= 3) special_tokens.push_back(vocab[i]);
        }
        // Longest special token first for greedy matching
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const std::string &a, const std::string &b) { return a.size() > b.size(); });

        merge_rank.clear();
        merge_rank.reserve(merges.size() * 2ULL);
        for (std::size_t i = 0; i < merges.size(); ++i) {
            merge_rank[merges[i]] = static_cast<int32_t>(i);
        }
    }

    std::vector<int32_t> encode(const std::string &text, bool parse_special = true) const {
        std::vector<int32_t> ids;
        std::size_t pos = 0;
        const std::size_t n = text.size();
        while (pos < n) {
            if (parse_special) {
                std::size_t best_pos = n;
                std::size_t best_len = 0;
                int32_t best_id = -1;
                for (const auto &sp : special_tokens) {
                    const std::size_t found = text.find(sp, pos);
                    if (found != std::string::npos &&
                        (found < best_pos || (found == best_pos && sp.size() > best_len))) {
                        best_pos = found;
                        best_len = sp.size();
                        auto it = tok_to_id.find(sp);
                        if (it != tok_to_id.end()) best_id = it->second;
                    }
                }
                if (best_pos > pos) encode_plain(text.substr(pos, best_pos - pos), ids);
                if (best_pos < n && best_id >= 0) {
                    ids.push_back(best_id);
                    pos = best_pos + best_len;
                } else {
                    pos = n;
                }
            } else {
                encode_plain(text.substr(pos), ids);
                pos = n;
            }
        }
        return ids;
    }

    std::string decode_piece(const std::string &piece, int32_t token_type = 1) const {
        // Filter ONLY genuine control/special tokens (token_type == 3), preserving normal text like <div>, <iostream>
        if (token_type == 3) return "";
        std::string out;
        out.reserve(piece.size());
        for (std::size_t i = 0; i < piece.size(); ) {
            const uint8_t c = static_cast<uint8_t>(piece[i]);
            std::size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > piece.size()) len = 1;
            const std::string ch = piece.substr(i, len);
            auto it = u8_to_byte.find(ch);
            if (it != u8_to_byte.end()) out.push_back(static_cast<char>(it->second));
            else out.append(ch);
            i += len;
        }
        return out;
    }

private:
    static std::string cp_to_utf8(int cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    void build_byte_tables() {
        bool direct[256]{};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 0;
        u8_to_byte.clear();
        for (int b = 0; b < 256; ++b) {
            const int cp = direct[b] ? b : (256 + extra++);
            byte_to_u8[b] = cp_to_utf8(cp);
            u8_to_byte[byte_to_u8[b]] = static_cast<uint8_t>(b);
        }
    }

    static bool is_ascii_alpha(uint8_t c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static bool is_ascii_digit(uint8_t c) { return (c >= '0' && c <= '9'); }
    static bool is_word_byte(uint8_t c) { return is_ascii_alpha(c) || c >= 0x80; }
    static bool is_punct_byte(uint8_t c) { return c > ' ' && c < 0x80 && !is_ascii_alpha(c) && !is_ascii_digit(c); }
    static bool is_horiz_ws(uint8_t c) { return c == ' ' || c == '\t'; }
    static uint8_t to_lower_ascii(uint8_t c) { return (c >= 'A' && c <= 'Z') ? static_cast<uint8_t>(c + ('a' - 'A')) : c; }

    // Matches GPT-2 contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
    static std::size_t match_gpt2_contraction(const std::string &s, std::size_t i) {
        const std::size_t n = s.size();
        if (i >= n || s[i] != '\'') return 0;
        if (i + 2 < n) {
            const uint8_t c1 = to_lower_ascii(static_cast<uint8_t>(s[i + 1]));
            const uint8_t c2 = to_lower_ascii(static_cast<uint8_t>(s[i + 2]));
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        if (i + 1 < n) {
            const uint8_t c1 = to_lower_ascii(static_cast<uint8_t>(s[i + 1]));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        }
        return 0;
    }

    // GPT-2/Pixtral-compatible pre-tokenizer: contractions ('s/'t/'re/'ve/'m/'ll/'d), words, 1-3 digit numbers,
    // whitespace runs (\s+), and punctuation runs (e.g. !=, ::, ->)
    void encode_plain(const std::string &s, std::vector<int32_t> &out) const {
        std::size_t i = 0;
        const std::size_t n = s.size();
        while (i < n) {
            std::size_t start = i;
            const uint8_t c = static_cast<uint8_t>(s[i]);
            if (const std::size_t clen = match_gpt2_contraction(s, i); clen > 0) {
                i += clen;
            } else if (c == '\r' || c == '\n') {
                while (i < n && (s[i] == '\r' || s[i] == '\n')) ++i;
            } else if (c == ' ' && i + 1 < n && is_word_byte(static_cast<uint8_t>(s[i + 1]))) {
                ++i;
                while (i < n && is_word_byte(static_cast<uint8_t>(s[i]))) ++i;
            } else if (c == ' ' && i + 1 < n && is_punct_byte(static_cast<uint8_t>(s[i + 1]))) {
                ++i;
                while (i < n && is_punct_byte(static_cast<uint8_t>(s[i])) && match_gpt2_contraction(s, i) == 0) ++i;
            } else if (is_word_byte(c)) {
                while (i < n && is_word_byte(static_cast<uint8_t>(s[i]))) ++i;
            } else if (is_ascii_digit(c)) {
                const int max_d = single_digit_split ? 1 : 3;
                int cnt = 0;
                while (i < n && is_ascii_digit(static_cast<uint8_t>(s[i])) && cnt < max_d) { ++i; ++cnt; }
            } else if (is_punct_byte(c)) {
                ++i;
                while (i < n && is_punct_byte(static_cast<uint8_t>(s[i])) && match_gpt2_contraction(s, i) == 0) ++i;
            } else if (is_horiz_ws(c)) {
                ++i;
                while (i < n && is_horiz_ws(static_cast<uint8_t>(s[i])) &&
                       (s[i] != ' ' || i + 1 >= n ||
                        (!is_word_byte(static_cast<uint8_t>(s[i + 1])) && !is_punct_byte(static_cast<uint8_t>(s[i + 1]))))) {
                    ++i;
                }
            } else {
                ++i;
            }
            bpe_chunk(s.substr(start, i - start), out);
        }
    }

    // O(L log L) BPE merge using doubly-linked node indices + min-heap (avoids O(L^2) scan on long chunks)
    void bpe_chunk(const std::string &chunk, std::vector<int32_t> &out) const {
        const std::size_t n = chunk.size();
        if (n == 0) return;
        std::vector<std::string> syms(n);
        std::vector<int> prev(n), next(n);
        std::vector<uint8_t> alive(n, 1);
        for (std::size_t i = 0; i < n; ++i) {
            syms[i] = byte_to_u8[static_cast<unsigned char>(chunk[i])];
            prev[i] = static_cast<int>(i) - 1;
            next[i] = (i + 1 < n) ? static_cast<int>(i + 1) : -1;
        }

        struct Cand {
            int32_t rank;
            int left;
            int right;
            std::size_t left_len;
            std::size_t right_len;
            bool operator>(const Cand &o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        std::string key;
        auto push_pair = [&](int l, int r) {
            if (l < 0 || r < 0) return;
            key.clear();
            key.reserve(syms[static_cast<std::size_t>(l)].size() + 1 + syms[static_cast<std::size_t>(r)].size());
            key.append(syms[static_cast<std::size_t>(l)]);
            key.push_back(' ');
            key.append(syms[static_cast<std::size_t>(r)]);
            auto it = merge_rank.find(key);
            if (it != merge_rank.end()) {
                pq.push({it->second, l, r, syms[static_cast<std::size_t>(l)].size(), syms[static_cast<std::size_t>(r)].size()});
            }
        };

        for (std::size_t i = 0; i + 1 < n; ++i) push_pair(static_cast<int>(i), static_cast<int>(i + 1));

        while (!pq.empty()) {
            const Cand c = pq.top(); pq.pop();
            if (!alive[static_cast<std::size_t>(c.left)] || !alive[static_cast<std::size_t>(c.right)]) continue;
            if (next[static_cast<std::size_t>(c.left)] != c.right) continue;
            if (syms[static_cast<std::size_t>(c.left)].size() != c.left_len ||
                syms[static_cast<std::size_t>(c.right)].size() != c.right_len) continue;

            syms[static_cast<std::size_t>(c.left)] += syms[static_cast<std::size_t>(c.right)];
            alive[static_cast<std::size_t>(c.right)] = 0;
            const int rnext = next[static_cast<std::size_t>(c.right)];
            next[static_cast<std::size_t>(c.left)] = rnext;
            if (rnext >= 0) prev[static_cast<std::size_t>(rnext)] = c.left;

            push_pair(prev[static_cast<std::size_t>(c.left)], c.left);
            push_pair(c.left, rnext);
        }

        for (int idx = 0; idx >= 0; idx = next[static_cast<std::size_t>(idx)]) {
            auto it = tok_to_id.find(syms[static_cast<std::size_t>(idx)]);
            if (it != tok_to_id.end()) out.push_back(it->second);
        }
    }
};

} // namespace nem

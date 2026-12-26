// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// Hardened GGUF v2/v3 single-fd mmap loader + dynamic hparams reader for nemotron_h_moe.

#include "bpe_tokenizer.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <functional>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace nem {

struct TensorDesc {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct NemotronHparams {
    int n_layers = 52;
    int d_model = 2688;
    int vocab_size = 131072;
    int n_head = 32;
    int n_head_kv = 0; // scalar KV head count (used by maple; nemotron uses n_head_kv_arr)
    int head_dim = 128;
    int ssm_d_conv = 4;
    int ssm_d_inner = 4096;
    int ssm_d_state = 128;
    int ssm_n_group = 8;
    int ssm_n_head = 64;
    int n_experts = 128;
    int n_experts_used = 6;
    int ffn_exp = 1856;
    int ffn_shexp = 3712;
    int ffn_dim = 0;        // scalar FFN width (used by qwen3)
    int context_length = 0; // model max context length from GGUF
    float rms_eps = 1e-5f;
    float expert_weights_scale = 2.5f;
    bool expert_weights_norm = true;
    int expert_gating_func = 1; // 1 = softmax
    float rope_freq_base = 10000.0f;
    int rope_dim = 0;
    int sliding_window = 0;
    int32_t bos_id = 1;
    int32_t eos_id = 11;
    std::vector<int> n_head_kv_arr;
    std::vector<int> ff_len_arr;
    std::vector<uint8_t> sliding_window_pattern;
    std::vector<float> swiglu_clamp_exp;
};

class GgufFile {
public:
    static constexpr uint64_t MAX_STR_LEN   = 16ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t MAX_ARRAY_CNT = 2000000ULL;
    static constexpr uint64_t MAX_TENSORS   = 100000ULL;
    static constexpr uint64_t MAX_KV_PAIRS  = 100000ULL;
    static constexpr uint64_t MAX_ALIGNMENT = 4096ULL;

    NemotronHparams hp{};
    std::string arch;
    std::string model_name;
    std::string tok_model;
    std::string tok_pre;
    uint64_t alignment = 32;
    std::vector<std::string> vocab;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    BpeTokenizer tokenizer;
    std::unordered_map<std::string, TensorDesc> tensors;
    uint64_t data_base = 0;
    const uint8_t *mapped = nullptr;
    std::size_t file_size = 0;
    int fd = -1;

    ~GgufFile() { close_file(); }

    void close_file() {
        if (mapped && mapped != MAP_FAILED) {
            munmap(const_cast<uint8_t *>(mapped), file_size);
            mapped = nullptr;
        }
        if (fd >= 0) { ::close(fd); fd = -1; }
    }

    void reset_meta() {
        hp = NemotronHparams{};
        arch.clear();
        model_name.clear();
        tok_model.clear();
        tok_pre.clear();
        alignment = 32;
        tensors.clear();
        vocab.clear();
        token_types.clear();
        merges.clear();
        data_base = 0;
        file_size = 0;
    }

    static std::string peek_arch(const std::string &path) {
        const int pfd = ::open(path.c_str(), O_RDONLY);
        if (pfd < 0) return "";
        struct stat st{};
        if (::fstat(pfd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24) {
            ::close(pfd);
            return "";
        }
        const std::size_t fsz = static_cast<std::size_t>(st.st_size);
        const std::size_t map_sz = std::min<std::size_t>(fsz, 16ULL * 1024ULL * 1024ULL);
        void *p = mmap(nullptr, map_sz, PROT_READ, MAP_PRIVATE, pfd, 0);
        ::close(pfd);
        if (p == MAP_FAILED) return "";
        const auto *buf = static_cast<const uint8_t *>(p);
        std::string found;
        auto cleanup = [&]() { munmap(p, map_sz); };
        std::size_t off = 0;
        auto rem = [&]() -> std::size_t { return map_sz - off; };
        auto rpod = [&](auto &v) -> bool {
            if (sizeof(v) > rem()) return false;
            std::memcpy(&v, buf + off, sizeof(v));
            off += sizeof(v);
            return true;
        };
        std::function<bool(uint32_t, int)> skip_v = [&](uint32_t vt, int depth) -> bool {
            if (depth > 8) return false;
            if (vt == 0 || vt == 1 || vt == 7) { if (rem() < 1) return false; off += 1; return true; }
            if (vt == 2 || vt == 3) { if (rem() < 2) return false; off += 2; return true; }
            if (vt == 4 || vt == 5 || vt == 6) { if (rem() < 4) return false; off += 4; return true; }
            if (vt == 10 || vt == 11 || vt == 12) { if (rem() < 8) return false; off += 8; return true; }
            if (vt == 8) { uint64_t sl = 0; if (!rpod(sl) || sl > rem()) return false; off += static_cast<std::size_t>(sl); return true; }
            if (vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!rpod(et) || !rpod(cnt) || cnt > 2000000ULL) return false;
                auto scalar_sz = [](uint32_t t) -> std::size_t {
                    if (t == 0 || t == 1 || t == 7) return 1;
                    if (t == 2 || t == 3) return 2;
                    if (t == 4 || t == 5 || t == 6) return 4;
                    if (t == 10 || t == 11 || t == 12) return 8;
                    return 0;
                };
                const std::size_t esz = scalar_sz(et);
                if (esz > 0) {
                    if (cnt > rem() / esz) return false;
                    off += static_cast<std::size_t>(cnt) * esz;
                    return true;
                }
                for (uint64_t j = 0; j < cnt; ++j) if (!skip_v(et, depth + 1)) return false;
                return true;
            }
            return false;
        };
        if (rem() < 24 || std::memcmp(buf, "GGUF", 4) != 0) { cleanup(); return ""; }
        off = 4;
        uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
        if (!rpod(ver) || !rpod(n_tensors) || !rpod(n_kv) || ver < 2 || ver > 3) { cleanup(); return ""; }
        const uint64_t lim = std::min<uint64_t>(n_kv, 16384ULL);
        for (uint64_t i = 0; i < lim; ++i) {
            uint64_t klen = 0;
            if (!rpod(klen) || klen > 4096 || klen > rem()) break;
            std::string k(reinterpret_cast<const char *>(buf + off), static_cast<std::size_t>(klen));
            off += static_cast<std::size_t>(klen);
            uint32_t vt = 0;
            if (!rpod(vt)) break;
            if (k == "general.architecture" && vt == 8) {
                uint64_t vlen = 0;
                if (rpod(vlen) && vlen <= 256 && vlen <= rem()) {
                    found.assign(reinterpret_cast<const char *>(buf + off), static_cast<std::size_t>(vlen));
                }
                break;
            }
            if (!skip_v(vt, 0)) break;
        }
        cleanup();
        return found;
    }

    void open(const std::string &path) {
        close_file();
        reset_meta();

        // Single open() + fstat() + mmap() avoids TOCTOU races between stat/ifstream/open
        const int new_fd = ::open(path.c_str(), O_RDONLY);
        if (new_fd < 0) throw std::runtime_error("Cannot open GGUF file: " + path);

        struct stat st{};
        if (::fstat(new_fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24) {
            ::close(new_fd);
            throw std::runtime_error("Invalid or inaccessible GGUF file: " + path);
        }
        const std::size_t fsz = static_cast<std::size_t>(st.st_size);
        void *p = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, new_fd, 0);
        if (p == MAP_FAILED) {
            ::close(new_fd);
            throw std::runtime_error("mmap() failed for GGUF: " + path);
        }

        fd = new_fd;
        mapped = static_cast<const uint8_t *>(p);
        file_size = fsz;

        try {
            parse_mapped(path);
        } catch (...) {
            close_file();
            reset_meta();
            throw;
        }
    }

    const TensorDesc &get(const std::string &name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const uint8_t *ptr(const std::string &name, std::size_t min_bytes,
                       int32_t expected_type = -1, std::size_t min_align = 0,
                       std::initializer_list<uint64_t> expected_dims = {}) const {
        if (!mapped) throw std::runtime_error("GGUF file is not mapped");
        const auto &td = get(name);
        if (expected_type >= 0 && static_cast<int32_t>(td.type) != expected_type) {
            throw std::runtime_error("GGUF tensor type mismatch for " + name +
                                     " (got " + std::to_string(td.type) + ", expected " + std::to_string(expected_type) + ")");
        }
        if (expected_dims.size() > 0) {
            bool match = (td.dims.size() == expected_dims.size());
            if (match) {
                std::size_t i = 0;
                for (uint64_t d : expected_dims) {
                    if (td.dims[i++] != d) { match = false; break; }
                }
            }
            if (!match) {
                throw std::runtime_error("GGUF tensor shape mismatch for " + name);
            }
        }
        if (td.offset > file_size || data_base > file_size - td.offset) {
            throw std::runtime_error("GGUF tensor offset out of bounds: " + name);
        }
        const std::size_t start = static_cast<std::size_t>(data_base + td.offset);
        if (min_bytes > file_size - start) {
            throw std::runtime_error("GGUF tensor truncated (exceeds file size): " + name);
        }
        // Default alignment guard: F32 tensors (type 0) require alignof(float) to prevent UB on direct float* loads
        const std::size_t req_align = (min_align > 0) ? min_align : ((expected_type == 0) ? alignof(float) : 1ULL);
        if (req_align > 1 && (start % req_align) != 0) {
            throw std::runtime_error("GGUF tensor offset misaligned for " + name +
                                     " (offset=" + std::to_string(start) + ", align=" + std::to_string(req_align) + ")");
        }
        return mapped + start;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || static_cast<std::size_t>(id) >= vocab.size()) return "";
        const int32_t tt = (static_cast<std::size_t>(id) < token_types.size()) ? token_types[static_cast<std::size_t>(id)] : 1;
        return tokenizer.decode_piece(vocab[static_cast<std::size_t>(id)], tt);
    }

private:
    static std::size_t min_elem_bytes(uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 8: case 10: case 11: case 12: return 8;
            case 9: return 12;
            default: return 1;
        }
    }

    void parse_mapped(const std::string &path) {
        std::size_t off = 0;

        auto remaining = [&]() -> std::size_t { return file_size - off; };

        auto rpod = [&](auto &v) {
            if (sizeof(v) > remaining()) {
                throw std::runtime_error("Unexpected EOF while reading GGUF header: " + path);
            }
            std::memcpy(&v, mapped + off, sizeof(v));
            off += sizeof(v);
        };
        auto rstr = [&](uint64_t max_len = MAX_STR_LEN) -> std::string {
            uint64_t n = 0; rpod(n);
            if (n > max_len || n > remaining()) {
                throw std::runtime_error("GGUF string length out of bounds: " + std::to_string(n));
            }
            std::string s(reinterpret_cast<const char *>(mapped + off), static_cast<std::size_t>(n));
            off += static_cast<std::size_t>(n);
            return s;
        };
        auto skip_bytes = [&](uint64_t nb) {
            if (nb > remaining()) throw std::runtime_error("Unexpected EOF while skipping GGUF field");
            off += static_cast<std::size_t>(nb);
        };
        auto skip = [&](auto &self, uint32_t vt, int depth) -> void {
            if (depth > 8) throw std::runtime_error("GGUF nested array depth exceeded");
            switch (vt) {
                case 0: case 1: case 7: skip_bytes(1); break;
                case 2: case 3: skip_bytes(2); break;
                case 4: case 5: case 6: skip_bytes(4); break;
                case 10: case 11: case 12: skip_bytes(8); break;
                case 8: { uint64_t n = 0; rpod(n); skip_bytes(n); break; }
                case 9: {
                    uint32_t et = 0; uint64_t cnt = 0; rpod(et); rpod(cnt);
                    const std::size_t eb = min_elem_bytes(et);
                    if (cnt > MAX_ARRAY_CNT || cnt > remaining() / eb) {
                        throw std::runtime_error("GGUF array count exceeds bounds");
                    }
                    if (et <= 7 || (et >= 10 && et <= 12)) {
                        skip_bytes(cnt * eb);
                    } else {
                        for (uint64_t i = 0; i < cnt; ++i) self(self, et, depth + 1);
                    }
                    break;
                }
                default: throw std::runtime_error("Unknown GGUF value type: " + std::to_string(vt));
            }
        };
        auto read_u32_as_int = [&](const char *field) -> int {
            uint32_t v = 0; rpod(v);
            if (v > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                throw std::runtime_error(std::string("GGUF integer overflow in ") + field);
            }
            return static_cast<int>(v);
        };
        auto read_i32_arr = [&](std::vector<int> &dst, const char *field) {
            uint32_t et = 0; uint64_t cnt = 0; rpod(et); rpod(cnt);
            if (et != 4 && et != 5) {
                throw std::runtime_error(std::string("GGUF i32 array type mismatch in ") + field);
            }
            if (cnt > MAX_ARRAY_CNT || cnt > remaining() / 4ULL) {
                throw std::runtime_error(std::string("GGUF i32 array count exceeds bounds in ") + field);
            }
            dst.resize(static_cast<std::size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) {
                if (et == 4) { dst[static_cast<std::size_t>(i)] = read_u32_as_int(field); }
                else { int32_t v = 0; rpod(v); dst[static_cast<std::size_t>(i)] = v; }
            }
        };
        auto read_bool_arr = [&](std::vector<uint8_t> &dst, const char *field) {
            uint32_t et = 0; uint64_t cnt = 0; rpod(et); rpod(cnt);
            if (et != 7) {
                throw std::runtime_error(std::string("GGUF bool array type mismatch in ") + field);
            }
            if (cnt > MAX_ARRAY_CNT || cnt > remaining()) {
                throw std::runtime_error(std::string("GGUF bool array count exceeds bounds in ") + field);
            }
            dst.resize(static_cast<std::size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) {
                uint8_t v = 0; rpod(v);
                dst[static_cast<std::size_t>(i)] = (v != 0) ? 1U : 0U;
            }
        };
        auto read_f32_arr = [&](std::vector<float> &dst, const char *field) {
            uint32_t et = 0; uint64_t cnt = 0; rpod(et); rpod(cnt);
            if (et != 6) {
                throw std::runtime_error(std::string("GGUF f32 array type mismatch in ") + field);
            }
            if (cnt > MAX_ARRAY_CNT || cnt > remaining() / 4ULL) {
                throw std::runtime_error(std::string("GGUF f32 array count exceeds bounds in ") + field);
            }
            dst.resize(static_cast<std::size_t>(cnt));
            for (uint64_t i = 0; i < cnt; ++i) {
                float v = 0.0f; rpod(v);
                dst[static_cast<std::size_t>(i)] = v;
            }
        };

        if (remaining() < 24 || std::memcmp(mapped, "GGUF", 4) != 0) {
            throw std::runtime_error("Bad GGUF magic (not a GGUF file): " + path);
        }
        off = 4;
        uint32_t ver = 0; uint64_t n_tensors = 0, n_kv = 0;
        rpod(ver); rpod(n_tensors); rpod(n_kv);
        if (ver < 2 || ver > 3) {
            throw std::runtime_error("Unsupported GGUF version: " + std::to_string(ver));
        }
        if (n_tensors > MAX_TENSORS || n_kv > MAX_KV_PAIRS) {
            throw std::runtime_error("GGUF header counts exceed safety limits");
        }

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = rstr(4096);
            uint32_t vt = 0; rpod(vt);
            if (k == "general.architecture" && vt == 8) { arch = rstr(256); }
            else if (k == "general.name" && vt == 8) { model_name = rstr(256); }
            else if (k == "general.alignment" && vt == 4) {
                uint32_t a = 0; rpod(a);
                if (a == 0 || a > MAX_ALIGNMENT || (a & (a - 1U)) != 0) {
                    throw std::runtime_error("Invalid GGUF general.alignment: " + std::to_string(a));
                }
                alignment = a;
            }
            else if (k == "tokenizer.ggml.model" && vt == 8) { tok_model = rstr(256); }
            else if (k == "tokenizer.ggml.pre" && vt == 8) { tok_pre = rstr(256); }
            else if ((k == "nemotron_h_moe.block_count" || k == "maple.block_count" || k == "qwen3.block_count") && vt == 4) { hp.n_layers = read_u32_as_int("block_count"); }
            else if ((k == "nemotron_h_moe.embedding_length" || k == "maple.embedding_length" || k == "qwen3.embedding_length") && vt == 4) { hp.d_model = read_u32_as_int("embedding_length"); }
            else if ((k == "nemotron_h_moe.vocab_size" || k == "maple.vocab_size" || k == "qwen3.vocab_size") && vt == 4) {
                hp.vocab_size = read_u32_as_int("vocab_size");
                if (hp.vocab_size <= 0 || hp.vocab_size > 2000000) {
                    throw std::runtime_error("Invalid GGUF vocab_size: " + std::to_string(hp.vocab_size));
                }
            }
            else if ((k == "nemotron_h_moe.attention.head_count" || k == "maple.attention.head_count" || k == "qwen3.attention.head_count") && vt == 4) { hp.n_head = read_u32_as_int("head_count"); }
            else if ((k == "maple.attention.head_count_kv" || k == "qwen3.attention.head_count_kv") && vt == 4) { hp.n_head_kv = read_u32_as_int("head_count_kv"); }
            else if ((k == "nemotron_h_moe.attention.key_length" || k == "maple.attention.key_length" || k == "qwen3.attention.key_length") && vt == 4) { hp.head_dim = read_u32_as_int("key_length"); }
            else if (k == "qwen3.feed_forward_length" && vt == 4) { hp.ffn_dim = read_u32_as_int("feed_forward_length"); }
            else if (k == "qwen3.context_length" && vt == 4) { hp.context_length = read_u32_as_int("context_length"); }
            else if (k == "nemotron_h_moe.attention.head_count_kv" && vt == 9) { read_i32_arr(hp.n_head_kv_arr, "head_count_kv"); }
            else if (k == "nemotron_h_moe.feed_forward_length" && vt == 9) { read_i32_arr(hp.ff_len_arr, "feed_forward_length"); }
            else if ((k == "nemotron_h_moe.attention.layer_norm_rms_epsilon" || k == "maple.attention.layer_norm_rms_epsilon" || k == "qwen3.attention.layer_norm_rms_epsilon") && vt == 6) { rpod(hp.rms_eps); }
            else if (k == "maple.attention.sliding_window" && vt == 4) { hp.sliding_window = read_u32_as_int("sliding_window"); }
            else if (k == "maple.attention.sliding_window_pattern" && vt == 9) { read_bool_arr(hp.sliding_window_pattern, "sliding_window_pattern"); }
            else if ((k == "maple.rope.freq_base" || k == "qwen3.rope.freq_base") && vt == 6) { rpod(hp.rope_freq_base); }
            else if ((k == "maple.rope.dimension_count" || k == "qwen3.rope.dimension_count") && vt == 4) { hp.rope_dim = read_u32_as_int("rope.dimension_count"); }
            else if (k == "maple.swiglu_clamp_exp" && vt == 9) { read_f32_arr(hp.swiglu_clamp_exp, "swiglu_clamp_exp"); }
            else if (k == "nemotron_h_moe.ssm.conv_kernel" && vt == 4) { hp.ssm_d_conv = read_u32_as_int("ssm.conv_kernel"); }
            else if (k == "nemotron_h_moe.ssm.inner_size" && vt == 4) { hp.ssm_d_inner = read_u32_as_int("ssm.inner_size"); }
            else if (k == "nemotron_h_moe.ssm.state_size" && vt == 4) { hp.ssm_d_state = read_u32_as_int("ssm.state_size"); }
            else if (k == "nemotron_h_moe.ssm.group_count" && vt == 4) { hp.ssm_n_group = read_u32_as_int("ssm.group_count"); }
            else if (k == "nemotron_h_moe.ssm.time_step_rank" && vt == 4) { hp.ssm_n_head = read_u32_as_int("ssm.time_step_rank"); }
            else if ((k == "nemotron_h_moe.expert_count" || k == "maple.expert_count") && vt == 4) { hp.n_experts = read_u32_as_int("expert_count"); }
            else if ((k == "nemotron_h_moe.expert_used_count" || k == "maple.expert_used_count") && vt == 4) { hp.n_experts_used = read_u32_as_int("expert_used_count"); }
            else if ((k == "nemotron_h_moe.expert_feed_forward_length" || k == "maple.expert_feed_forward_length") && vt == 4) { hp.ffn_exp = read_u32_as_int("expert_feed_forward_length"); }
            else if (k == "nemotron_h_moe.expert_shared_feed_forward_length" && vt == 4) { hp.ffn_shexp = read_u32_as_int("expert_shared_feed_forward_length"); }
            else if ((k == "nemotron_h_moe.expert_weights_scale" || k == "maple.expert_weights_scale") && vt == 6) { rpod(hp.expert_weights_scale); }
            else if (k == "maple.expert_gating_func" && vt == 4) { hp.expert_gating_func = read_u32_as_int("expert_gating_func"); }
            else if ((k == "nemotron_h_moe.expert_weights_norm" || k == "maple.expert_weights_norm") && (vt == 4 || vt == 7)) {
                if (vt == 4) { uint32_t v; rpod(v); hp.expert_weights_norm = (v != 0); }
                else { uint8_t v; rpod(v); hp.expert_weights_norm = (v != 0); }
            }
            else if (k == "tokenizer.ggml.bos_token_id" && vt == 4) { hp.bos_id = read_u32_as_int("bos_token_id"); }
            else if (k == "tokenizer.ggml.eos_token_id" && vt == 4) { hp.eos_id = read_u32_as_int("eos_token_id"); }
            else if (k == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0; rpod(et); rpod(cnt);
                if (et != 8 || cnt > MAX_ARRAY_CNT || cnt > remaining() / 8ULL) {
                    throw std::runtime_error("Invalid GGUF vocab array");
                }
                vocab.resize(static_cast<std::size_t>(cnt));
                for (uint64_t t = 0; t < cnt; ++t) vocab[static_cast<std::size_t>(t)] = rstr(4096);
                hp.vocab_size = static_cast<int>(cnt);
            } else if (k == "tokenizer.ggml.token_type" && vt == 9) {
                read_i32_arr(token_types, "token_type");
            } else if (k == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0; rpod(et); rpod(cnt);
                if (et != 8 || cnt > MAX_ARRAY_CNT || cnt > remaining() / 8ULL) {
                    throw std::runtime_error("Invalid GGUF merges array");
                }
                merges.resize(static_cast<std::size_t>(cnt));
                for (uint64_t m = 0; m < cnt; ++m) merges[static_cast<std::size_t>(m)] = rstr(4096);
            } else {
                skip(skip, vt, 0);
            }
        }
        tokenizer.single_digit_split = (tok_pre == "qwen2");
        tokenizer.init(vocab, token_types, merges);
        merges.clear(); merges.shrink_to_fit();

        if (n_tensors > remaining() / 24ULL) {
            throw std::runtime_error("GGUF tensor table exceeds file size");
        }
        tensors.reserve(static_cast<std::size_t>(n_tensors) * 2ULL + 1ULL);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorDesc td;
            td.name = rstr(4096);
            uint32_t nd = 0; rpod(nd);
            if (nd > 8) throw std::runtime_error("GGUF tensor ndim out of bounds: " + std::to_string(nd));
            td.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) rpod(td.dims[d]);
            rpod(td.type);
            rpod(td.offset);
            tensors[td.name] = std::move(td);
        }

        const uint64_t pos = static_cast<uint64_t>(off);
        data_base = ((pos + alignment - 1ULL) / alignment) * alignment;
        if (data_base > file_size) throw std::runtime_error("GGUF data_base exceeds file size");
    }
};

} // namespace nem

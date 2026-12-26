// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once
// Offline zero-copy `.lutp` v1 shader-cache for pre-packed Vec-LUT 2b weights.
// Fixed-size header + descriptor table (zero dynamic KV parsing, strict bounds checks,
// GGUF fingerprint verification, 64-byte blob alignment with 2 MiB hugepage alignment for large arenas).

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace nem {

inline constexpr char LUTP_MAGIC[8] = {'L','U','T','P','0','0','0','1'};
inline constexpr uint32_t LUTP_VERSION = 2;
inline constexpr uint32_t LUTP_ARCH_MAPLE = 1;
inline constexpr uint32_t LUTP_FLAG_HAS_SIEVE = 1u << 0;
inline constexpr uint32_t LUTP_MAX_BLOBS = 1024;

enum class LutpBlobKind : uint32_t {
    TOKEN_EMBD_F16  = 1,
    OUTPUT_NORM_F32 = 2,
    OUTPUT_Q4K      = 3,
    SIEVE_BITS      = 4,
    SIEVE_NORMS     = 5,
    LAYER_META      = 6,
    LAYER_ARENA     = 7,
};

struct LutpHeader {
    char     magic[8];
    uint32_t version;
    uint32_t arch_id;
    uint64_t gguf_size;
    uint64_t gguf_fingerprint;
    uint64_t total_file_bytes;
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t vocab_size;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t ffn_exp;
    uint32_t n_experts;
    uint32_t n_experts_used;
    uint32_t rope_dim;
    uint32_t flags;
    uint32_t n_blobs;
    uint64_t dir_checksum;
    uint64_t reserved[4];
};
static_assert(sizeof(LutpHeader) == 128, "LutpHeader must be 128 bytes");

struct LutpBlobDesc {
    uint64_t offset;
    uint64_t size;
    uint32_t kind;
    uint32_t layer_idx;
    uint64_t payload_checksum;
};
static_assert(sizeof(LutpBlobDesc) == 32, "LutpBlobDesc must be 32 bytes");

inline uint64_t fnv1a_64_update(uint64_t h, const void *data, std::size_t n) noexcept {
    const auto *p = static_cast<const uint8_t *>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Word-at-a-time 64-bit payload checksum (hashes every byte; detects any single-bit flip at DDR4 speed).
inline uint64_t compute_lutp_payload_checksum(const void *data, std::size_t n) noexcept {
    uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(n);
    const auto *p = static_cast<const uint8_t *>(data);
    std::size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0x9e3779b185ebca87ULL;
        h ^= (h >> 33);
    }
    if (i < n) {
        h = fnv1a_64_update(h, p + i, n - i);
    }
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return h;
}

inline uint64_t compute_gguf_fingerprint(const uint8_t *mapped, std::size_t file_size) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const uint64_t sz = static_cast<uint64_t>(file_size);
    h = fnv1a_64_update(h, &sz, sizeof(sz));
    if (!mapped || file_size == 0) return h;
    constexpr std::size_t EDGE = 65536ULL;
    const std::size_t head_n = (file_size < EDGE) ? file_size : EDGE;
    h = fnv1a_64_update(h, mapped, head_n);
    if (file_size > EDGE) {
        h = fnv1a_64_update(h, mapped + (file_size - EDGE), EDGE);
    }
    return h;
}

inline uint64_t compute_lutp_dir_checksum(LutpHeader hdr, const LutpBlobDesc *blobs, uint32_t n_blobs) noexcept {
    hdr.dir_checksum = 0;
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_64_update(h, &hdr, sizeof(hdr));
    if (n_blobs > 0 && blobs) {
        h = fnv1a_64_update(h, blobs, static_cast<std::size_t>(n_blobs) * sizeof(LutpBlobDesc));
    }
    return h;
}

inline std::size_t align_up_sz(std::size_t v, std::size_t align) noexcept {
    return (v + align - 1ULL) & ~(align - 1ULL);
}

class LutpFile {
public:
    int fd = -1;
    const uint8_t *mapped = nullptr;
    std::size_t file_size = 0;
    LutpHeader hdr{};
    std::vector<LutpBlobDesc> blobs;

    LutpFile() = default;
    LutpFile(const LutpFile &) = delete;
    LutpFile &operator=(const LutpFile &) = delete;
    LutpFile(LutpFile &&o) noexcept
        : fd(o.fd), mapped(o.mapped), file_size(o.file_size), hdr(o.hdr), blobs(std::move(o.blobs)) {
        o.fd = -1; o.mapped = nullptr; o.file_size = 0;
    }
    LutpFile &operator=(LutpFile &&o) noexcept {
        if (this != &o) {
            close_file();
            fd = o.fd; mapped = o.mapped; file_size = o.file_size;
            hdr = o.hdr; blobs = std::move(o.blobs);
            o.fd = -1; o.mapped = nullptr; o.file_size = 0;
        }
        return *this;
    }
    ~LutpFile() { close_file(); }

    void close_file() noexcept {
        if (mapped && mapped != MAP_FAILED) {
            ::munmap(const_cast<uint8_t *>(mapped), file_size);
        }
        if (fd >= 0) ::close(fd);
        fd = -1; mapped = nullptr; file_size = 0;
        blobs.clear();
    }

    // Opens and strictly validates a .lutp cache file. Throws std::runtime_error on any mismatch/corruption.
    void open_and_validate(const std::string &path, uint64_t expected_gguf_size, uint64_t expected_gguf_fp) {
        close_file();
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("LutpFile: cannot open " + path);

        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < static_cast<off_t>(sizeof(LutpHeader))) {
            close_file();
            throw std::runtime_error("LutpFile: not a regular file, too small, or unreadable");
        }
        file_size = static_cast<std::size_t>(st.st_size);
        void *p = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED || !p) {
            close_file();
            throw std::runtime_error("LutpFile: mmap failed");
        }
        mapped = static_cast<const uint8_t *>(p);
#ifdef MADV_HUGEPAGE
        if (file_size >= (2ULL << 20)) {
            ::madvise(const_cast<uint8_t *>(mapped), file_size, MADV_HUGEPAGE);
        }
#endif
        std::memcpy(&hdr, mapped, sizeof(LutpHeader));
        if (std::memcmp(hdr.magic, LUTP_MAGIC, sizeof(LUTP_MAGIC)) != 0 || hdr.version != LUTP_VERSION) {
            close_file();
            throw std::runtime_error("LutpFile: invalid magic or unsupported version");
        }
        if (hdr.total_file_bytes != file_size) {
            close_file();
            throw std::runtime_error("LutpFile: file size mismatch (truncated or modified)");
        }
        if (hdr.gguf_size != expected_gguf_size || hdr.gguf_fingerprint != expected_gguf_fp) {
            close_file();
            throw std::runtime_error("LutpFile: source GGUF fingerprint mismatch (stale cache)");
        }
        if (hdr.n_blobs == 0 || hdr.n_blobs > LUTP_MAX_BLOBS) {
            close_file();
            throw std::runtime_error("LutpFile: invalid blob count");
        }
        const std::size_t dir_bytes = static_cast<std::size_t>(hdr.n_blobs) * sizeof(LutpBlobDesc);
        const std::size_t dir_end = sizeof(LutpHeader) + dir_bytes;
        if (dir_end > file_size) {
            close_file();
            throw std::runtime_error("LutpFile: descriptor table exceeds file size");
        }
        blobs.resize(hdr.n_blobs);
        std::memcpy(blobs.data(), mapped + sizeof(LutpHeader), dir_bytes);

        const uint64_t expected_cs = compute_lutp_dir_checksum(hdr, blobs.data(), hdr.n_blobs);
        if (hdr.dir_checksum != expected_cs) {
            close_file();
            throw std::runtime_error("LutpFile: directory checksum mismatch");
        }
        for (const auto &b : blobs) {
            if (b.offset < dir_end || (b.offset % 64ULL) != 0 ||
                b.offset > file_size || b.size > file_size - b.offset) {
                close_file();
                throw std::runtime_error("LutpFile: blob descriptor out of bounds or misaligned");
            }
            const uint64_t got_cs = compute_lutp_payload_checksum(mapped + b.offset, static_cast<std::size_t>(b.size));
            if (got_cs != b.payload_checksum) {
                close_file();
                throw std::runtime_error("LutpFile: blob payload checksum mismatch (corrupted cache)");
            }
        }
    }

    const LutpBlobDesc *find_blob(LutpBlobKind kind, uint32_t layer_idx = 0) const noexcept {
        const uint32_t k = static_cast<uint32_t>(kind);
        for (const auto &b : blobs) {
            if (b.kind == k && b.layer_idx == layer_idx) return &b;
        }
        return nullptr;
    }

    const uint8_t *blob_ptr(LutpBlobKind kind, uint32_t layer_idx, std::size_t expected_size) const {
        const LutpBlobDesc *b = find_blob(kind, layer_idx);
        if (!b || b->size != expected_size) {
            throw std::runtime_error("LutpFile: missing or size-mismatched blob");
        }
        return mapped + b->offset;
    }

    void read_blob_into(LutpBlobKind kind, uint32_t layer_idx, void *dst, std::size_t expected_size) const {
        const LutpBlobDesc *b = find_blob(kind, layer_idx);
        if (!b || b->size != expected_size) {
            throw std::runtime_error("LutpFile: missing or size-mismatched blob");
        }
        if (expected_size == 0) return;
        auto *out = static_cast<uint8_t *>(dst);
        std::size_t done = 0;
        while (done < expected_size) {
            const ssize_t n = ::pread(fd, out + done, expected_size - done,
                                      static_cast<off_t>(b->offset + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("LutpFile: pread failed");
            }
            if (n == 0) throw std::runtime_error("LutpFile: unexpected EOF in pread");
            done += static_cast<std::size_t>(n);
        }
    }
};

struct LutpWriteBlob {
    LutpBlobKind kind;
    uint32_t layer_idx;
    const void *data;
    std::size_t size;
    std::size_t align;
};

inline bool write_all_fd(int fd, const void *buf, std::size_t len) noexcept {
    const auto *p = static_cast<const uint8_t *>(buf);
    std::size_t done = 0;
    while (done < len) {
        const ssize_t n = ::write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<std::size_t>(n);
    }
    return true;
}

inline bool write_zero_pad_fd(int fd, std::size_t n) noexcept {
    static const uint8_t zeros[4096] = {0};
    while (n > 0) {
        const std::size_t chunk = (n < sizeof(zeros)) ? n : sizeof(zeros);
        if (!write_all_fd(fd, zeros, chunk)) return false;
        n -= chunk;
    }
    return true;
}

// Atomically writes a .lutp file via temporary file + rename().
inline void write_lutp_atomic(const std::string &final_path, LutpHeader hdr,
                              const std::vector<LutpWriteBlob> &items) {
    if (items.empty() || items.size() > LUTP_MAX_BLOBS) {
        throw std::invalid_argument("write_lutp_atomic: invalid blob count");
    }
    std::memcpy(hdr.magic, LUTP_MAGIC, sizeof(LUTP_MAGIC));
    hdr.version = LUTP_VERSION;
    hdr.n_blobs = static_cast<uint32_t>(items.size());

    std::vector<LutpBlobDesc> descs(items.size());
    std::size_t cur = sizeof(LutpHeader) + items.size() * sizeof(LutpBlobDesc);
    for (std::size_t i = 0; i < items.size(); ++i) {
        const std::size_t al = (items[i].align >= 64ULL) ? items[i].align : 64ULL;
        cur = align_up_sz(cur, al);
        descs[i].offset = static_cast<uint64_t>(cur);
        descs[i].size = static_cast<uint64_t>(items[i].size);
        descs[i].kind = static_cast<uint32_t>(items[i].kind);
        descs[i].layer_idx = items[i].layer_idx;
        descs[i].payload_checksum = compute_lutp_payload_checksum(items[i].data, items[i].size);
        cur += items[i].size;
    }
    hdr.total_file_bytes = static_cast<uint64_t>(cur);
    hdr.dir_checksum = compute_lutp_dir_checksum(hdr, descs.data(), hdr.n_blobs);

    const std::string tmp_path = final_path + ".tmp." + std::to_string(static_cast<unsigned long>(::getpid()));
    (void)::unlink(tmp_path.c_str());
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0) throw std::runtime_error("write_lutp_atomic: cannot create " + tmp_path);

    bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
              write_all_fd(fd, descs.data(), descs.size() * sizeof(LutpBlobDesc));
    std::size_t written = sizeof(hdr) + descs.size() * sizeof(LutpBlobDesc);
    for (std::size_t i = 0; ok && i < items.size(); ++i) {
        const std::size_t pad = static_cast<std::size_t>(descs[i].offset) - written;
        if (pad > 0) ok = write_zero_pad_fd(fd, pad);
        if (ok && items[i].size > 0) ok = write_all_fd(fd, items[i].data, items[i].size);
        written = static_cast<std::size_t>(descs[i].offset) + items[i].size;
    }
    int sync_rc = ok ? ::fsync(fd) : 0;
    const int close_rc = ::close(fd);
    if (!ok || sync_rc != 0 || close_rc != 0) {
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("write_lutp_atomic: write/sync failed for " + final_path);
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        throw std::runtime_error("write_lutp_atomic: rename failed for " + final_path);
    }
}

} // namespace nem

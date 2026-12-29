// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include "embed_runtime.hpp"
#include "gguf_nemotron.hpp"
#include "mini_json.hpp"
#include "nemotron_runtime.hpp"
#include "repeat_penalty.hpp"
#include "sampling.hpp"
#include "web_ui.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace nem {

inline constexpr const char *LUTCORE_VERSION = "0.3.0";
inline constexpr const char *LUTCORE_ISA_LABEL = "AVX2";

struct HttpServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_id = "lutcore";
    std::string api_key; // optional Bearer token
    std::vector<std::string> allowed_hosts; // extra allowed Host header names (optional)
    int default_max_tokens = 2048;
    float default_repeat_penalty = 1.0f;
    float default_temperature = 0.0f;
    float default_top_p = 0.95f;
    int default_top_k = 40;
    float default_min_p = 0.05f;
    int threads = 3;
    bool is_maple = false;
    bool no_think = false;
    std::atomic<int> *bound_port_out = nullptr; // optional: receives actual bound port (useful with port=0)
};

struct ServerTelemetry {
    double rss_mib = 0.0;
    double swap_mib = 0.0;
    double mem_total_mib = 0.0;
    double temp_c = -1.0;
};

inline ServerTelemetry read_server_telemetry() {
    ServerTelemetry t{};
    {
        uint64_t r = 0, s = 0;
        std::ifstream f("/proc/self/status");
        std::string l;
        while (std::getline(f, l)) {
            if (l.rfind("VmRSS:", 0) == 0) std::sscanf(l.c_str() + 6, "%lu", &r);
            else if (l.rfind("VmSwap:", 0) == 0) std::sscanf(l.c_str() + 7, "%lu", &s);
        }
        t.rss_mib = r / 1024.0;
        t.swap_mib = s / 1024.0;
    }
    {
        uint64_t mt = 0;
        std::ifstream f("/proc/meminfo");
        std::string l;
        while (std::getline(f, l)) {
            if (l.rfind("MemTotal:", 0) == 0) {
                std::sscanf(l.c_str() + 9, "%lu", &mt);
                break;
            }
        }
        t.mem_total_mib = mt / 1024.0;
    }
    {
        static std::string cached_zone;
        if (cached_zone.empty()) {
            for (int z = 0; z < 16; ++z) {
                const std::string base = "/sys/class/thermal/thermal_zone" + std::to_string(z);
                std::ifstream tf(base + "/type");
                std::string tname;
                if (tf && std::getline(tf, tname) && tname == "x86_pkg_temp") {
                    cached_zone = base + "/temp";
                    break;
                }
            }
            if (cached_zone.empty()) cached_zone = "/sys/class/thermal/thermal_zone0/temp";
        }
        std::ifstream f(cached_zone);
        long mc = -1;
        if (f >> mc) t.temp_c = mc / 1000.0;
    }
    return t;
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers; // lowercased keys
    std::string body;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

inline bool constant_time_eq(const std::string &a, const std::string &b) {
    const std::size_t max_n = std::max(a.size(), b.size());
    unsigned char diff = static_cast<unsigned char>(a.size() ^ b.size());
    for (std::size_t i = 0; i < max_n; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff |= static_cast<unsigned char>(ca ^ cb);
    }
    return diff == 0u;
}

inline std::string to_lower_ascii(std::string s) {
    for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline std::string trim_ascii(const std::string &s) {
    std::size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

inline bool send_all(int fd, const char *data, std::size_t len) {
    std::size_t sent = 0;
    while (sent < len) {
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

inline bool send_str(int fd, const std::string &s) {
    return send_all(fd, s.data(), s.size());
}

namespace http {

// Strips CR/LF and ASCII control chars so untrusted headers (e.g. X-Filename) cannot inject log lines.
inline std::string sanitize_header_for_log(const std::string &s) {
    std::string out;
    out.reserve(std::min<std::size_t>(s.size(), 256));
    for (unsigned char c : s) {
        if (out.size() >= 256) break;
        if (c >= 0x20u && c != 0x7Fu) out.push_back(static_cast<char>(c));
    }
    return out;
}

// Extracts the host component from an HTTP Host header value (stripping :port, handling [IPv6]:port).
inline std::string extract_host_only(const std::string &host_hdr) {
    const std::string trimmed = trim_ascii(host_hdr);
    if (trimmed.empty()) return "";
    if (trimmed.front() == '[') {
        const std::size_t close = trimmed.find(']');
        if (close == std::string::npos) return "";
        return to_lower_ascii(trimmed.substr(0, close + 1));
    }
    const std::size_t colon = trimmed.find(':');
    if (colon != std::string::npos) {
        return to_lower_ascii(trimmed.substr(0, colon));
    }
    return to_lower_ascii(trimmed);
}

inline bool is_ip_literal(const std::string &h) {
    if (h.empty()) return false;
    if (h.front() == '[' && h.back() == ']') {
        const std::string inner = h.substr(1, h.size() - 2);
        in6_addr a6{};
        return ::inet_pton(AF_INET6, inner.c_str(), &a6) == 1;
    }
    in_addr a4{};
    if (::inet_pton(AF_INET, h.c_str(), &a4) == 1) return true;
    in6_addr a6{};
    return ::inet_pton(AF_INET6, h.c_str(), &a6) == 1;
}

// Validates HTTP Host header to block DNS rebinding attacks.
// Loopback binds (127.0.0.1 / ::1 / localhost) only accept loopback Host headers (plus any explicit allowed_hosts).
// Non-loopback binds (0.0.0.0 / LAN IP) accept loopback, literal IPs, bind_host, allowed_hosts, and *.e2b.app preview hosts.
inline bool is_allowed_host(const std::string &host_hdr,
                            const std::string &bind_host,
                            const std::vector<std::string> &extra_allowed = {}) {
    const std::string h = extract_host_only(host_hdr);
    if (h.empty()) return false;
    if (h == "localhost" || h == "127.0.0.1" || h == "::1" || h == "[::1]") return true;

    const std::string bh = to_lower_ascii(trim_ascii(bind_host));
    const bool is_loopback_bind = (bh.empty() || bh == "127.0.0.1" || bh == "localhost" || bh == "::1" || bh == "[::1]");
    if (!is_loopback_bind && bh != "0.0.0.0" && bh != "::" && bh == h) return true;

    for (const auto &ah : extra_allowed) {
        if (!ah.empty() && to_lower_ascii(trim_ascii(ah)) == h) return true;
    }

    if (!is_loopback_bind) {
        if (is_ip_literal(h)) return true;
        if (h.size() > 8 && h.compare(h.size() - 8, 8, ".e2b.app") == 0) return true;
    }
    return false;
}

// Same-origin check when an Origin header is present (blocks cross-site browser requests).
inline bool is_same_origin(const std::string &origin_hdr, const std::string &host_hdr) {
    const std::string o = to_lower_ascii(trim_ascii(origin_hdr));
    if (o.empty() || o == "null") return false;
    std::string o_host;
    bool is_http = false;
    if (o.rfind("http://", 0) == 0) { o_host = o.substr(7); is_http = true; }
    else if (o.rfind("https://", 0) == 0) { o_host = o.substr(8); }
    else return false;
    const std::size_t slash = o_host.find('/');
    if (slash != std::string::npos) o_host.resize(slash);
    std::string h = to_lower_ascii(trim_ascii(host_hdr));
    if (is_http) {
        if (o_host.size() > 3 && o_host.compare(o_host.size() - 3, 3, ":80") == 0) o_host.resize(o_host.size() - 3);
        if (h.size() > 3 && h.compare(h.size() - 3, 3, ":80") == 0) h.resize(h.size() - 3);
    } else {
        if (o_host.size() > 4 && o_host.compare(o_host.size() - 4, 4, ":443") == 0) o_host.resize(o_host.size() - 4);
        if (h.size() > 4 && h.compare(h.size() - 4, 4, ":443") == 0) h.resize(h.size() - 4);
    }
    return !o_host.empty() && o_host == h;
}

// Constant-time Bearer auth check; returns true if api_key is empty (auth disabled) or token matches.
inline bool check_bearer_auth(const std::string &auth_hdr, const std::string &api_key) {
    if (api_key.empty()) return true;
    const std::string trimmed = trim_ascii(auth_hdr);
    if (trimmed.size() < 7 || to_lower_ascii(trimmed.substr(0, 6)) != "bearer") return false;
    if (trimmed[6] != ' ' && trimmed[6] != '\t') return false;
    const std::string token = trim_ascii(trimmed.substr(7));
    return constant_time_eq(token, api_key);
}

inline bool is_valid_chat_role(const std::string &role) {
    return role == "system" || role == "user" || role == "assistant" || role == "tool";
}

// Validates and clamps max_tokens JSON number without UB on NaN/Inf or max_seq <= 2.
inline bool parse_max_tokens_param(const JsonValue &v, int max_seq, int &out_val) {
    if (!v.is_number() || !std::isfinite(v.num)) return false;
    const int hi = std::max(1, max_seq - 2);
    const double clamped = std::max(1.0, std::min(static_cast<double>(hi), v.num));
    out_val = static_cast<int>(clamped);
    return true;
}

// Validates repeat_penalty JSON number (finite and within [1.0, 2.0]).
inline bool parse_repeat_penalty_param(const JsonValue &v, float &out_val) {
    if (!v.is_number() || !std::isfinite(v.num) || v.num < 1.0 || v.num > 2.0) return false;
    out_val = static_cast<float>(v.num);
    return true;
}

inline bool parse_temperature_param(const JsonValue &v, float &out_val) {
    if (!v.is_number() || !std::isfinite(v.num) || v.num < 0.0 || v.num > 2.0) return false;
    out_val = static_cast<float>(v.num);
    return true;
}

inline bool parse_top_p_param(const JsonValue &v, float &out_val) {
    if (!v.is_number() || !std::isfinite(v.num) || v.num <= 0.0 || v.num > 1.0) return false;
    out_val = static_cast<float>(v.num);
    return true;
}

inline bool parse_top_k_param(const JsonValue &v, int &out_val) {
    if (!v.is_number() || !std::isfinite(v.num) || v.num < 0.0 || v.num > 1024.0) return false;
    out_val = static_cast<int>(v.num);
    return true;
}

inline bool parse_min_p_param(const JsonValue &v, float &out_val) {
    if (!v.is_number() || !std::isfinite(v.num) || v.num < 0.0 || v.num > 1.0) return false;
    out_val = static_cast<float>(v.num);
    return true;
}

inline bool parse_seed_param(const JsonValue &v, uint64_t &out_val) {
    if (!v.is_number() || !std::isfinite(v.num) || v.num < 0.0) return false;
    out_val = static_cast<uint64_t>(v.num);
    return true;
}

inline bool parse_n_param(const JsonValue &v, int &out_val) {
    if (!v.is_number() || !std::isfinite(v.num)) return false;
    const double d = v.num;
    if (d != std::floor(d) || d != 1.0) return false;
    out_val = 1;
    return true;
}

inline std::string url_decode_percent(const std::string &s) {
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            const int hi = hex_val(s[i + 1]);
            const int lo = hex_val(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

} // namespace http

inline void send_http_response(int fd, int status, const char *reason,
                               const char *content_type, const std::string &body,
                               bool is_html = false) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n"
                      "Content-Type: " + std::string(content_type) + "\r\n"
                      "Content-Length: " + std::to_string(body.size()) + "\r\n"
                      "X-Content-Type-Options: nosniff\r\n"
                      "X-Frame-Options: DENY\r\n"
                      "Referrer-Policy: no-referrer\r\n";
    if (is_html) {
        hdr += "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; "
               "style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:; "
               "base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n";
    }
    hdr += "Connection: close\r\n\r\n";
    send_str(fd, hdr);
    if (!body.empty()) send_str(fd, body);
}

// Extracts UTF-8 text (preserving \f page breaks) from raw PDF bytes using system `pdftotext`
// via direct pipe()+fork()+execvp() (zero shell, zero temp files on disk, deadlock-free poll loop).
inline bool extract_pdf_via_pdftotext(const std::string &pdf_bytes, std::string &out_text, std::string &err) {
    out_text.clear();
    err.clear();
    if (pdf_bytes.size() < 5 || pdf_bytes.compare(0, 5, "%PDF-") != 0) {
        err = "Invalid PDF header (missing %PDF-)";
        return false;
    }
    int in_p[2] = {-1, -1};
    int out_p[2] = {-1, -1};
    if (::pipe(in_p) != 0) { err = "pipe() failed"; return false; }
    if (::pipe(out_p) != 0) {
        ::close(in_p[0]); ::close(in_p[1]);
        err = "pipe() failed";
        return false;
    }
    ::fcntl(in_p[0], F_SETFD, FD_CLOEXEC);
    ::fcntl(in_p[1], F_SETFD, FD_CLOEXEC);
    ::fcntl(out_p[0], F_SETFD, FD_CLOEXEC);
    ::fcntl(out_p[1], F_SETFD, FD_CLOEXEC);

    const pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_p[0]); ::close(in_p[1]);
        ::close(out_p[0]); ::close(out_p[1]);
        err = "fork() failed";
        return false;
    }
    if (pid == 0) {
        // Sandbox child process: RLIMITs, PR_SET_NO_NEW_PRIVS, and close all leaked server FDs >= 3
        ::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
        struct rlimit rl_cpu{12, 12};
        struct rlimit rl_fsize{4u * 1024u * 1024u, 4u * 1024u * 1024u};
        struct rlimit rl_as{512ULL * 1024ULL * 1024ULL, 512ULL * 1024ULL * 1024ULL};
        ::setrlimit(RLIMIT_CPU, &rl_cpu);
        ::setrlimit(RLIMIT_FSIZE, &rl_fsize);
        ::setrlimit(RLIMIT_AS, &rl_as);

        ::dup2(in_p[0], STDIN_FILENO);
        ::dup2(out_p[1], STDOUT_FILENO);
        const int devnull = ::open("/dev/null", O_WRONLY);
        if (devnull >= 0) { ::dup2(devnull, STDERR_FILENO); }
        const long max_fd = ::sysconf(_SC_OPEN_MAX);
        const int fd_cap = (max_fd > 0 && max_fd <= 65536) ? static_cast<int>(max_fd) : 1024;
        for (int fd = 3; fd < fd_cap; ++fd) ::close(fd);

        char arg0[] = "pdftotext";
        char arg1[] = "-enc";
        char arg2[] = "UTF-8";
        char arg3[] = "-";
        char arg4[] = "-";
        char *argv[] = {arg0, arg1, arg2, arg3, arg4, nullptr};
        // Prefer trusted absolute paths to avoid PATH hijacking
        static const char *const kPaths[] = {
            "/usr/bin/pdftotext", "/usr/local/bin/pdftotext", "/bin/pdftotext"
        };
        for (const char *p : kPaths) {
            ::execv(p, argv);
        }
        ::_exit(127);
    }

    ::close(in_p[0]);
    ::close(out_p[1]);
    ::fcntl(in_p[1], F_SETFL, O_NONBLOCK);
    ::fcntl(out_p[0], F_SETFL, O_NONBLOCK);

    static constexpr std::size_t MAX_OUT_TEXT = 16u * 1024u * 1024u;
    std::size_t written = 0;
    bool in_open = true;
    bool out_open = true;
    bool timed_out = false;
    bool truncated = false;
    const double t0 = now_ms();
    char rbuf[8192];

    while (in_open || out_open) {
        if (now_ms() - t0 > 15000.0) { timed_out = true; break; }
        pollfd pfds[2];
        int nfds = 0;
        int idx_in = -1, idx_out = -1;
        if (in_open) {
            idx_in = nfds++;
            pfds[idx_in].fd = in_p[1];
            pfds[idx_in].events = POLLOUT;
            pfds[idx_in].revents = 0;
        }
        if (out_open) {
            idx_out = nfds++;
            pfds[idx_out].fd = out_p[0];
            pfds[idx_out].events = POLLIN;
            pfds[idx_out].revents = 0;
        }
        const int pr = ::poll(pfds, static_cast<nfds_t>(nfds), 200);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;

        if (idx_in >= 0 && (pfds[idx_in].revents & (POLLOUT | POLLERR | POLLHUP))) {
            const std::size_t rem = pdf_bytes.size() - written;
            if (rem == 0) {
                ::close(in_p[1]); in_open = false;
            } else {
                const ssize_t n = ::write(in_p[1], pdf_bytes.data() + written, std::min<std::size_t>(rem, 16384u));
                if (n > 0) {
                    written += static_cast<std::size_t>(n);
                    if (written >= pdf_bytes.size()) { ::close(in_p[1]); in_open = false; }
                } else if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                    ::close(in_p[1]); in_open = false;
                }
            }
        }
        if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR))) {
            const ssize_t n = ::read(out_p[0], rbuf, sizeof(rbuf));
            if (n > 0) {
                if (out_text.size() + static_cast<std::size_t>(n) > MAX_OUT_TEXT) {
                    truncated = true;
                    break;
                }
                out_text.append(rbuf, static_cast<std::size_t>(n));
            } else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                ::close(out_p[0]); out_open = false;
            }
        }
    }
    if (in_open) ::close(in_p[1]);
    if (out_open) ::close(out_p[0]);
    if (timed_out || truncated) ::kill(pid, SIGKILL);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (timed_out) {
        err = "PDF extraction timed out (>15s)";
        return false;
    }
    if (truncated) {
        out_text.clear();
        err = "Extracted PDF text exceeds 16 MiB safety limit";
        return false;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        err = (code == 127)
            ? "pdftotext not found on system (install poppler-utils)"
            : "pdftotext failed to parse PDF (encrypted or corrupted)";
        return false;
    }
    return true;
}

inline void send_json_error(int fd, int status, const char *reason, const std::string &msg) {
    const char *etype = "invalid_request_error";
    if (status == 401) etype = "authentication_error";
    else if (status == 403) etype = "permission_error";
    else if (status >= 500) etype = "server_error";
    const std::string body = "{\"error\":{\"message\":\"" + json_escape(msg) +
                             "\",\"type\":\"" + etype + "\"}}";
    send_http_response(fd, status, reason, "application/json; charset=utf-8", body);
}

// Reads a single HTTP/1.1 request with strict size limits (32 KiB headers, 4 MiB body)
// and a hard total wall-clock deadline (15 s across all recv calls to defeat slowloris).
// Returns 0 on success, or an HTTP error status code (400, 408, 411, 413, 431) on failure.
inline int read_http_request(int fd, HttpRequest &req, double max_deadline_ms = 15000.0,
                             const volatile std::sig_atomic_t *stop_flag = nullptr) {
    static constexpr std::size_t MAX_HDR_BYTES     = 32u * 1024u;
    static constexpr std::size_t MAX_BODY_BYTES    = 4u * 1024u * 1024u;
    static constexpr std::size_t MAX_EXTRACT_BYTES = 16u * 1024u * 1024u;

    const double t_start = now_ms();
    auto recv_with_deadline = [&](char *dst, std::size_t cap) -> ssize_t {
        for (;;) {
            if (stop_flag && *stop_flag) { errno = EAGAIN; return -1; }
            const double rem_ms = max_deadline_ms - (now_ms() - t_start);
            if (rem_ms <= 0.0) { errno = EAGAIN; return -1; }
            pollfd pfd{};
            pfd.fd = fd;
            pfd.events = POLLIN;
            const int slice_ms = stop_flag ? std::min(200, std::max(1, static_cast<int>(rem_ms)))
                                           : std::max(1, static_cast<int>(rem_ms));
            const int pr = ::poll(&pfd, 1, slice_ms);
            if (pr == 0) {
                if (stop_flag && *stop_flag) { errno = EAGAIN; return -1; }
                if (now_ms() - t_start >= max_deadline_ms) { errno = EAGAIN; return -1; }
                continue;
            }
            if (pr < 0) return -1;
            return ::recv(fd, dst, cap, 0);
        }
    };

    std::string raw;
    raw.reserve(4096);
    std::size_t hdr_end = std::string::npos;
    char buf[4096];

    while (hdr_end == std::string::npos) {
        const ssize_t n = recv_with_deadline(buf, sizeof(buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            return (errno == EAGAIN || errno == EWOULDBLOCK) ? 408 : 400;
        }
        if (n == 0) return 400;
        raw.append(buf, static_cast<std::size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > MAX_HDR_BYTES) return 431;
    }

    const std::string hdr_block = raw.substr(0, hdr_end);
    std::size_t line_end = hdr_block.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    const std::size_t sp1 = req_line.find(' ');
    const std::size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return 400;

    req.method = req_line.substr(0, sp1);
    req.path = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const std::size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    req.headers.clear();
    if (line_end != std::string::npos) {
        std::size_t pos = line_end + 2;
        while (pos < hdr_block.size()) {
            std::size_t nl = hdr_block.find("\r\n", pos);
            const std::string line = (nl == std::string::npos)
                ? hdr_block.substr(pos) : hdr_block.substr(pos, nl - pos);
            const std::size_t colon = line.find(':');
            if (colon != std::string::npos) {
                req.headers[to_lower_ascii(trim_ascii(line.substr(0, colon)))] =
                    trim_ascii(line.substr(colon + 1));
            }
            if (nl == std::string::npos) break;
            pos = nl + 2;
        }
    }

    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        return 411;
    }

    std::size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end() && !cl_it->second.empty()) {
        const std::string &v = cl_it->second;
        for (char c : v) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return 400;
        }
        try {
            content_len = static_cast<std::size_t>(std::stoull(v));
        } catch (...) {
            return 400;
        }
        const std::size_t limit = (req.path == "/v1/extract") ? MAX_EXTRACT_BYTES : MAX_BODY_BYTES;
        if (content_len > limit) return 413;
    }

    req.body = raw.substr(hdr_end + 4);
    while (req.body.size() < content_len) {
        const std::size_t want = std::min<std::size_t>(sizeof(buf), content_len - req.body.size());
        const ssize_t n = recv_with_deadline(buf, want);
        if (n < 0) {
            if (errno == EINTR) continue;
            return (errno == EAGAIN || errno == EWOULDBLOCK) ? 408 : 400;
        }
        if (n == 0) return 400;
        req.body.append(buf, static_cast<std::size_t>(n));
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return 0;
}

// Encodes OpenAI chat messages into ChatML tokens with parse_special=false on message contents
// (prevents prompt injection via literal `<|im_start|>` tokens in user input).
// When `assistant_tok_cache` contains an exact match for a prior assistant reply, its exact
// generated token IDs (including any `<think>` prefix) are replayed so prefix KV-cache reuse
// hits 100% deterministically across multi-turn conversations.
inline std::vector<int32_t> encode_openai_messages(
    const BpeTokenizer &tok,
    const std::vector<ChatMessage> &messages,
    bool is_maple,
    bool no_think,
    const std::vector<std::pair<std::string, std::vector<int32_t>>> *assistant_tok_cache = nullptr) {
    std::vector<int32_t> out;
    auto append = [&](const std::vector<int32_t> &v) {
        out.insert(out.end(), v.begin(), v.end());
    };
    for (const auto &m : messages) {
        std::string role = (m.role == "system" || m.role == "user" || m.role == "assistant")
                               ? m.role : "user";
        append(tok.encode("<|im_start|>" + role + "\n", true));
        bool replayed = false;
        if (role == "assistant" && assistant_tok_cache) {
            for (auto it = assistant_tok_cache->rbegin(); it != assistant_tok_cache->rend(); ++it) {
                if (it->first == m.content) {
                    append(it->second);
                    replayed = true;
                    break;
                }
            }
        }
        if (!replayed) {
            if (role == "assistant" && is_maple) {
                const std::size_t tc = m.content.find("</think>");
                if (tc != std::string::npos) {
                    std::size_t body_start = 0;
                    if (m.content.rfind("<think>\n", 0) == 0) body_start = 8;
                    else if (m.content.rfind("<think>", 0) == 0) body_start = 7;
                    append(tok.encode("<think>\n", true));
                    append(tok.encode(m.content.substr(body_start, tc - body_start), false));
                    append(tok.encode("</think>", true));
                    append(tok.encode(m.content.substr(tc + 8), false));
                } else if (no_think) {
                    append(tok.encode("<think>\n\n</think>\n\n", true));
                    append(tok.encode(m.content, false));
                } else {
                    append(tok.encode(m.content, false));
                }
            } else {
                append(tok.encode(m.content, false));
            }
        }
        append(tok.encode("<|im_end|>\n", true));
    }
    if (is_maple) {
        append(tok.encode(no_think ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                                   : "<|im_start|>assistant\n<think>\n", true));
    } else {
        append(tok.encode("<|im_start|>assistant\n", true));
    }
    return out;
}

inline bool extract_messages_from_json(const JsonValue &root, std::vector<ChatMessage> &out, std::string &err) {
    const JsonValue *msgs = root.find("messages");
    if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
        err = "'messages' must be a non-empty array";
        return false;
    }
    out.clear();
    out.reserve(msgs->arr.size());
    for (const auto &item : msgs->arr) {
        if (!item.is_object()) { err = "each message must be an object"; return false; }
        const JsonValue *role_v = item.find("role");
        const JsonValue *cont_v = item.find("content");
        if (!role_v || !role_v->is_string()) { err = "message missing string 'role'"; return false; }
        if (!http::is_valid_chat_role(role_v->str)) {
            err = "invalid message role '" + role_v->str + "' (expected system, user, assistant, or tool)";
            return false;
        }
        std::string text;
        if (cont_v && cont_v->is_string()) {
            text = cont_v->str;
        } else if (cont_v && cont_v->is_array()) {
            for (const auto &part : cont_v->arr) {
                if (part.is_object()) {
                    const JsonValue *t = part.find("text");
                    if (t && t->is_string()) text += t->str;
                }
            }
        } else if (cont_v && !cont_v->is_null()) {
            err = "message 'content' must be a string or content-part array";
            return false;
        }
        out.push_back({role_v->str, std::move(text)});
    }
    return true;
}

inline bool extract_embed_inputs_from_json(
    const JsonValue &root, std::vector<std::string> &out_inputs,
    std::string &out_mode, std::string &out_instruction, std::string &err) {
    constexpr std::size_t MAX_EMBED_BATCH = 64;
    constexpr std::size_t MAX_EMBED_STR_BYTES = 256ULL * 1024ULL;
    out_inputs.clear();
    out_mode = "document";
    out_instruction.clear();

    const JsonValue *inp = root.find("input");
    if (!inp) { err = "missing 'input' field"; return false; }
    if (inp->is_string()) {
        if (inp->str.size() > MAX_EMBED_STR_BYTES) { err = "'input' string exceeds 256 KiB limit"; return false; }
        out_inputs.push_back(inp->str);
    } else if (inp->is_array()) {
        if (inp->arr.empty()) { err = "'input' array must not be empty"; return false; }
        if (inp->arr.size() > MAX_EMBED_BATCH) {
            err = "'input' batch exceeds maximum of " + std::to_string(MAX_EMBED_BATCH) + " items";
            return false;
        }
        out_inputs.reserve(inp->arr.size());
        for (const auto &el : inp->arr) {
            if (!el.is_string()) { err = "each element in 'input' array must be a string"; return false; }
            if (el.str.size() > MAX_EMBED_STR_BYTES) { err = "an 'input' item exceeds 256 KiB limit"; return false; }
            out_inputs.push_back(el.str);
        }
    } else {
        err = "'input' must be a string or an array of strings";
        return false;
    }

    if (const JsonValue *mv = root.find("mode")) {
        if (!mv->is_string() || (mv->str != "document" && mv->str != "query")) {
            err = "'mode' must be 'document' or 'query'";
            return false;
        }
        out_mode = mv->str;
    }
    if (const JsonValue *iv = root.find("instruction")) {
        if (!iv->is_string()) { err = "'instruction' must be a string"; return false; }
        if (iv->str.size() > 4096) { err = "'instruction' exceeds 4 KiB limit"; return false; }
        out_instruction = iv->str;
    }
    return true;
}

inline volatile std::sig_atomic_t g_http_stop = 0;
inline void http_sig_handler(int) { g_http_stop = 1; }

template <typename RuntimeT>
inline int run_http_server(RuntimeT &rt, const HttpServerConfig &cfg, Qwen3EmbedRuntime *embed_rt = nullptr) {
    const int srv_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (srv_fd < 0) {
        std::fprintf(stderr, "Error: socket() failed: %s\n", std::strerror(errno));
        return 1;
    }

    int opt = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "Error: invalid --host IPv4 address: %s\n", cfg.host.c_str());
        ::close(srv_fd);
        return 1;
    }
    if (::bind(srv_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        std::fprintf(stderr, "Error: bind(%s:%d) failed: %s\n", cfg.host.c_str(), cfg.port, std::strerror(errno));
        ::close(srv_fd);
        return 1;
    }
    if (::listen(srv_fd, 16) < 0) {
        std::fprintf(stderr, "Error: listen() failed: %s\n", std::strerror(errno));
        ::close(srv_fd);
        return 1;
    }

    int actual_port = cfg.port;
    {
        sockaddr_in bound_addr{};
        socklen_t bound_len = sizeof(bound_addr);
        if (::getsockname(srv_fd, reinterpret_cast<sockaddr *>(&bound_addr), &bound_len) == 0) {
            actual_port = ntohs(bound_addr.sin_port);
        }
    }
    if (cfg.bound_port_out) {
        cfg.bound_port_out->store(actual_port, std::memory_order_release);
    }

    g_http_stop = 0;
    struct sigaction sa{}, old_int{}, old_term{};
    sa.sa_handler = http_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, &old_int);
    ::sigaction(SIGTERM, &sa, &old_term);
    ::signal(SIGPIPE, SIG_IGN);

    std::fprintf(stderr,
        "[SERVE] lutcore OpenAI-compatible HTTP server listening on http://%s:%d\n"
        "[SERVE] Web UI: http://%s:%d/  |  API: POST http://%s:%d/v1/chat/completions\n"
        "[SERVE] Model: %s | ctx=%d | auth=%s | Press Ctrl+C to stop\n",
        cfg.host.c_str(), actual_port, cfg.host.c_str(), actual_port, cfg.host.c_str(), actual_port,
        cfg.model_id.c_str(), rt.max_seq, cfg.api_key.empty() ? "none" : "bearer");

    // Prefix KV-cache state across consecutive turns (bit-exact continuation when prompt extends cached_toks)
    std::vector<int32_t> cached_toks;
    std::vector<std::pair<std::string, std::vector<int32_t>>> assistant_tok_cache;
    bool assistant_cache_no_think = cfg.no_think;
    const std::vector<int32_t> maple_think_on_prefix =
        cfg.is_maple ? rt.gguf.tokenizer.encode("<think>\n", true) : std::vector<int32_t>{};
    const std::vector<int32_t> maple_think_off_prefix =
        cfg.is_maple ? rt.gguf.tokenizer.encode("<think>\n\n</think>\n\n", true) : std::vector<int32_t>{};
    std::atomic<uint64_t> req_counter{0};
    double last_prefill_tps = 0.0;
    double last_decode_tps = 0.0;
    std::size_t last_ctx_used = 0;
    std::size_t last_cached_tokens = 0;

    std::mutex infer_mtx; // serializes rt & embed_rt (OpenMP) without blocking /health, /v1/models, /v1/extract, or slow I/O
    std::mutex stats_mtx;
    std::mutex workers_mtx;
    static constexpr int MAX_CONCURRENT_CONNS = 16;
    std::atomic<int> active_conns{0};

    struct ClientWorker {
        std::thread thr;
        std::atomic<bool> done{false};
        int fd = -1;
    };
    std::vector<std::unique_ptr<ClientWorker>> workers;

    auto reap_finished_workers = [&]() {
        std::vector<std::unique_ptr<ClientWorker>> finished;
        {
            std::lock_guard<std::mutex> wlk(workers_mtx);
            auto it = workers.begin();
            while (it != workers.end()) {
                if ((*it)->done.load(std::memory_order_acquire)) {
                    finished.push_back(std::move(*it));
                    it = workers.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto &w : finished) {
            if (w->thr.joinable()) w->thr.join();
        }
    };

    auto handle_client = [&](ClientWorker *worker, int cfd) {
        struct ConnGuard {
            int fd;
            ClientWorker *worker;
            std::mutex &wmtx;
            std::atomic<int> &cnt;
            ~ConnGuard() {
                {
                    std::lock_guard<std::mutex> wlk(wmtx);
                    if (worker) worker->fd = -1;
                }
                if (fd >= 0) ::close(fd);
                cnt.fetch_sub(1, std::memory_order_release);
                if (worker) worker->done.store(true, std::memory_order_release);
            }
        } guard{cfd, worker, workers_mtx, active_conns};

        timeval rtv{15, 0}, stv{30, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
        ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));

        HttpRequest req;
        const int rerr = read_http_request(cfd, req, 15000.0, &g_http_stop);
        if (rerr != 0) {
            if (rerr == 413) send_json_error(cfd, 413, "Payload Too Large", "Request body exceeds size limit");
            else if (rerr == 411) send_json_error(cfd, 411, "Length Required", "Chunked encoding not supported");
            else if (rerr == 431) send_json_error(cfd, 431, "Request Header Fields Too Large", "Headers exceed 32 KiB");
            else if (rerr == 408) send_json_error(cfd, 408, "Request Timeout", "Client read timeout");
            else send_json_error(cfd, 400, "Bad Request", "Malformed HTTP request");
            return;
        }

        // Validate Host header (DNS rebinding protection) and Origin header (same-origin enforcement)
        const std::string host_hdr = req.headers.count("host") ? req.headers.at("host") : "";
        if (!http::is_allowed_host(host_hdr, cfg.host, cfg.allowed_hosts)) {
            send_json_error(cfd, 403, "Forbidden", "Host header not allowed (DNS rebinding protection)");
            return;
        }
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) {
            if (!http::is_same_origin(oit->second, host_hdr)) {
                send_json_error(cfd, 403, "Forbidden", "Cross-origin requests are not permitted");
                return;
            }
        }

        if (req.method == "OPTIONS") {
            send_json_error(cfd, 405, "Method Not Allowed", "CORS preflight is not enabled; use same-origin requests");
            return;
        }

        if (req.method == "GET" && req.path == "/") {
            send_http_response(cfd, 200, "OK", "text/html; charset=utf-8", LUTCORE_WEB_UI_HTML, true);
            return;
        }

        // Enforce Bearer API key on ALL data endpoints (including /health) whenever configured
        if (!cfg.api_key.empty()) {
            const auto it = req.headers.find("authorization");
            const std::string auth_val = (it != req.headers.end()) ? it->second : "";
            if (!http::check_bearer_auth(auth_val, cfg.api_key)) {
                send_json_error(cfd, 401, "Unauthorized", "Invalid or missing Bearer API key");
                return;
            }
        }

        if (req.method == "GET" && req.path == "/health") {
            const ServerTelemetry tel = read_server_telemetry();
            const bool embed_ready = (embed_rt && embed_rt->loaded);
            double pf_snap = 0.0, dec_snap = 0.0;
            std::size_t ctx_snap = 0, cached_snap = 0;
            {
                std::lock_guard<std::mutex> lk(stats_mtx);
                pf_snap = last_prefill_tps;
                dec_snap = last_decode_tps;
                ctx_snap = last_ctx_used;
                cached_snap = last_cached_tokens;
            }
            char num_buf[256];
            std::snprintf(num_buf, sizeof(num_buf),
                          "\"rss_mib\":%.1f,\"swap_mib\":%.1f,\"mem_total_mib\":%.1f,"
                          "\"temp_c\":%.1f,\"last_prefill_tps\":%.1f,\"last_decode_tps\":%.1f",
                          tel.rss_mib, tel.swap_mib, tel.mem_total_mib,
                          tel.temp_c, pf_snap, dec_snap);
            const std::string body =
                std::string("{\"status\":\"ok\",\"version\":\"") + LUTCORE_VERSION +
                "\",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"ctx\":" + std::to_string(rt.max_seq) +
                ",\"default_max_tokens\":" + std::to_string(cfg.default_max_tokens) +
                ",\"ctx_used\":" + std::to_string(ctx_snap) +
                ",\"cached_tokens\":" + std::to_string(cached_snap) +
                ",\"threads\":" + std::to_string(cfg.threads) +
                ",\"isa\":\"" + LUTCORE_ISA_LABEL + "\",\"is_maple\":" + (cfg.is_maple ? "true" : "false") +
                ",\"thinking\":" + ((cfg.is_maple && !cfg.no_think) ? "true" : "false") +
                ",\"embed_ready\":" + (embed_ready ? "true" : "false") +
                ",\"embed_model\":\"" + json_escape(embed_ready ? embed_rt->model_label : "") +
                "\",\"embed_dim\":" + std::to_string(embed_ready ? embed_rt->d_model : 0) +
                ",\"embed_weights\":\"" + json_escape(embed_ready ? embed_rt->weight_mode : "") +
                "\"," + num_buf + "}";
            send_http_response(cfd, 200, "OK", "application/json; charset=utf-8", body);
            return;
        }

        if (req.method == "GET" && req.path == "/v1/models") {
            const long long now_s = static_cast<long long>(std::time(nullptr));
            std::string body = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.model_id) +
                               "\",\"object\":\"model\",\"created\":" + std::to_string(now_s) +
                               ",\"owned_by\":\"lutcore\"}";
            if (embed_rt && embed_rt->loaded) {
                body += ",{\"id\":\"" + json_escape(embed_rt->model_label) +
                        "\",\"object\":\"model\",\"created\":" + std::to_string(now_s) +
                        ",\"owned_by\":\"lutcore-embed\"}";
            }
            body += "]}";
            send_http_response(cfd, 200, "OK", "application/json; charset=utf-8", body);
            return;
        }

        if (req.method == "POST" && req.path == "/v1/embeddings") {
            if (!embed_rt || !embed_rt->loaded) {
                send_json_error(cfd, 503, "Service Unavailable",
                                "Embedding model not loaded (start server with --embed-model <path.gguf>)");
                return;
            }
            JsonValue ejson;
            try {
                ejson = parse_json(req.body);
            } catch (const std::exception &e) {
                send_json_error(cfd, 400, "Bad Request", e.what());
                return;
            }
            if (!ejson.is_object()) {
                send_json_error(cfd, 400, "Bad Request", "JSON body must be an object");
                return;
            }
            std::vector<std::string> inputs;
            std::string emode, einst, eerr;
            if (!extract_embed_inputs_from_json(ejson, inputs, emode, einst, eerr)) {
                send_json_error(cfd, 400, "Bad Request", eerr);
                return;
            }

            std::lock_guard<std::mutex> ilk(infer_mtx);
            const double t_em0 = now_ms();
            int total_toks = 0;
            std::string resp;
            resp.reserve(inputs.size() * (static_cast<std::size_t>(embed_rt->d_model) * 11ULL + 64ULL) + 256ULL);
            resp += "{\"object\":\"list\",\"data\":[";
            char fbuf[32];
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                if (g_http_stop) {
                    send_json_error(cfd, 503, "Service Unavailable", "Server shutting down");
                    return;
                }
                int ntok = 0;
                const std::vector<float> vec = (emode == "query")
                    ? embed_rt->embed_query(inputs[i], einst, &ntok)
                    : embed_rt->embed(inputs[i], &ntok);
                total_toks += ntok;
                if (i > 0) resp += ",";
                resp += "{\"object\":\"embedding\",\"index\":" + std::to_string(i) + ",\"embedding\":[";
                for (std::size_t d = 0; d < vec.size(); ++d) {
                    if (d > 0) resp += ",";
                    const float val = std::isfinite(vec[d]) ? vec[d] : 0.0f;
                    std::snprintf(fbuf, sizeof(fbuf), "%.6g", val);
                    resp += fbuf;
                }
                resp += "]}";
            }
            const double em_ms = now_ms() - t_em0;
            resp += "],\"model\":\"" + json_escape(embed_rt->model_label) +
                    "\",\"usage\":{\"prompt_tokens\":" + std::to_string(total_toks) +
                    ",\"total_tokens\":" + std::to_string(total_toks) + "}}";
            send_http_response(cfd, 200, "OK", "application/json; charset=utf-8", resp);
            std::fprintf(stderr, "[SERVE] /v1/embeddings mode=%s n=%zu tok=%d (%.0fms, %.1f tok/s)\n",
                         emode.c_str(), inputs.size(), total_toks, em_ms,
                         (em_ms > 0.0 ? 1000.0 * total_toks / em_ms : 0.0));
            return;
        }

        if (req.method == "POST" && req.path == "/v1/extract") {
            const double t_ex0 = now_ms();
            std::string fname = "document.pdf";
            if (auto it = req.headers.find("x-filename"); it != req.headers.end() && !it->second.empty()) {
                fname = http::sanitize_header_for_log(http::url_decode_percent(it->second));
                if (fname.empty()) fname = "document.pdf";
            }
            std::string extracted, ex_err;
            if (!extract_pdf_via_pdftotext(req.body, extracted, ex_err)) {
                send_json_error(cfd, 422, "Unprocessable Entity", ex_err);
                return;
            }
            // Count non-empty pages separated by form-feed '\f'
            std::size_t pages = 0;
            std::size_t non_ws = 0;
            bool page_has_text = false;
            for (unsigned char ch : extracted) {
                if (ch == '\f') {
                    if (page_has_text) ++pages;
                    page_has_text = false;
                } else if (!std::isspace(ch)) {
                    page_has_text = true;
                    ++non_ws;
                }
            }
            if (page_has_text) ++pages;
            if (non_ws == 0) {
                send_json_error(cfd, 422, "Unprocessable Entity",
                                "PDF contains no selectable text (scanned image PDF — OCR required)");
                return;
            }
            const double ex_ms = now_ms() - t_ex0;
            char ms_buf[32];
            std::snprintf(ms_buf, sizeof(ms_buf), "%.1f", ex_ms);
            const std::string resp =
                "{\"filename\":\"" + json_escape(fname) +
                "\",\"pages\":" + std::to_string(pages) +
                ",\"chars\":" + std::to_string(extracted.size()) +
                ",\"extract_ms\":" + ms_buf +
                ",\"text\":\"" + json_escape(extracted) + "\"}";
            send_http_response(cfd, 200, "OK", "application/json; charset=utf-8", resp);
            std::fprintf(stderr, "[SERVE] /v1/extract %s (%zu pages, %zu chars, %.0fms)\n",
                         fname.c_str(), pages, extracted.size(), ex_ms);
            return;
        }

        if (req.method != "POST" || req.path != "/v1/chat/completions") {
            send_json_error(cfd, 404, "Not Found", "Endpoint not found");
            return;
        }

        JsonValue body_json;
        try {
            body_json = parse_json(req.body);
        } catch (const std::exception &e) {
            send_json_error(cfd, 400, "Bad Request", e.what());
            return;
        }
        if (!body_json.is_object()) {
            send_json_error(cfd, 400, "Bad Request", "JSON body must be an object");
            return;
        }

        std::vector<ChatMessage> messages;
        std::string merr;
        if (!extract_messages_from_json(body_json, messages, merr)) {
            send_json_error(cfd, 400, "Bad Request", merr);
            return;
        }

        if (const JsonValue *nv = body_json.find("n")) {
            int n_val = 1;
            if (!http::parse_n_param(*nv, n_val)) {
                send_json_error(cfd, 400, "Bad Request", "'n' must be 1 (multiple choices not supported)");
                return;
            }
        }

        bool stream = false;
        if (const JsonValue *sv = body_json.find("stream"); sv && sv->is_bool()) stream = sv->b;

        int max_tokens = cfg.default_max_tokens;
        if (const JsonValue *mv = body_json.find("max_tokens")) {
            if (!http::parse_max_tokens_param(*mv, rt.max_seq, max_tokens)) {
                send_json_error(cfd, 400, "Bad Request", "'max_tokens' must be a finite number");
                return;
            }
        } else if (const JsonValue *mcv = body_json.find("max_completion_tokens")) {
            if (!http::parse_max_tokens_param(*mcv, rt.max_seq, max_tokens)) {
                send_json_error(cfd, 400, "Bad Request", "'max_completion_tokens' must be a finite number");
                return;
            }
        }

        SamplingParams sp_cfg{};
        sp_cfg.repeat_penalty = cfg.default_repeat_penalty;
        sp_cfg.temperature = cfg.default_temperature;
        sp_cfg.top_p = cfg.default_top_p;
        sp_cfg.top_k = cfg.default_top_k;
        sp_cfg.min_p = cfg.default_min_p;
        if (const JsonValue *rv = body_json.find("repeat_penalty")) {
            if (!http::parse_repeat_penalty_param(*rv, sp_cfg.repeat_penalty)) {
                send_json_error(cfd, 400, "Bad Request", "'repeat_penalty' must be a finite number in [1.0, 2.0]");
                return;
            }
        }
        if (const JsonValue *tv = body_json.find("temperature")) {
            if (!http::parse_temperature_param(*tv, sp_cfg.temperature)) {
                send_json_error(cfd, 400, "Bad Request", "'temperature' must be a finite number in [0.0, 2.0]");
                return;
            }
        }
        if (const JsonValue *tpv = body_json.find("top_p")) {
            if (!http::parse_top_p_param(*tpv, sp_cfg.top_p)) {
                send_json_error(cfd, 400, "Bad Request", "'top_p' must be a finite number in (0.0, 1.0]");
                return;
            }
        }
        if (const JsonValue *tkv = body_json.find("top_k")) {
            if (!http::parse_top_k_param(*tkv, sp_cfg.top_k)) {
                send_json_error(cfd, 400, "Bad Request", "'top_k' must be an integer in [0, 1024]");
                return;
            }
        }
        if (const JsonValue *mpv = body_json.find("min_p")) {
            if (!http::parse_min_p_param(*mpv, sp_cfg.min_p)) {
                send_json_error(cfd, 400, "Bad Request", "'min_p' must be a finite number in [0.0, 1.0]");
                return;
            }
        }
        if (const JsonValue *sdv = body_json.find("seed")) {
            if (!sdv->is_null() && !http::parse_seed_param(*sdv, sp_cfg.seed)) {
                send_json_error(cfd, 400, "Bad Request", "'seed' must be a non-negative integer");
                return;
            }
        }
        std::mt19937_64 sampler_rng = make_sampler_rng(sp_cfg.seed);

        bool req_no_think = cfg.is_maple ? cfg.no_think : true;
        if (cfg.is_maple) {
            if (const JsonValue *et = body_json.find("enable_thinking")) {
                if (!et->is_bool()) {
                    send_json_error(cfd, 400, "Bad Request", "'enable_thinking' must be a boolean");
                    return;
                }
                req_no_think = !et->b;
            }
        }

        std::vector<std::string> stop_seqs;
        std::size_t max_stop_len = 0;
        if (const JsonValue *stv_j = body_json.find("stop")) {
            if (stv_j->is_string() && !stv_j->str.empty()) {
                stop_seqs.push_back(stv_j->str);
                max_stop_len = stv_j->str.size();
            } else if (stv_j->is_array()) {
                for (const auto &s : stv_j->arr) {
                    if (s.is_string() && !s.str.empty() && stop_seqs.size() < 8) {
                        stop_seqs.push_back(s.str);
                        max_stop_len = std::max(max_stop_len, s.str.size());
                    }
                }
            }
        }

        std::lock_guard<std::mutex> ilk(infer_mtx);

        const bool can_use_tok_cache = (!cfg.is_maple || req_no_think == assistant_cache_no_think);
        auto prompt_toks = encode_openai_messages(
            rt.gguf.tokenizer, messages, cfg.is_maple, req_no_think,
            can_use_tok_cache ? &assistant_tok_cache : nullptr);
        if (prompt_toks.empty() || static_cast<int>(prompt_toks.size()) >= rt.max_seq - 2) {
            send_json_error(cfd, 400, "Bad Request",
                            "Prompt length (" + std::to_string(prompt_toks.size()) +
                            " tok) exceeds model context (" + std::to_string(rt.max_seq) + ")");
            return;
        }
        max_tokens = std::min(max_tokens, rt.max_seq - static_cast<int>(prompt_toks.size()) - 2);

        // Reuse KV/Mamba state if cached_toks is a strict prefix of prompt_toks
        std::size_t start_idx = 0;
        if (!cached_toks.empty() && cached_toks.size() < prompt_toks.size() &&
            std::equal(cached_toks.begin(), cached_toks.end(), prompt_toks.begin())) {
            start_idx = cached_toks.size();
        } else {
            rt.reset_state();
            cached_toks.clear();
        }

        const uint64_t req_id = ++req_counter;
        const std::string cmpl_id = "chatcmpl-lutcore-" + std::to_string(req_id);
        const long long created = static_cast<long long>(std::time(nullptr));
        const std::size_t n_delta = prompt_toks.size() - start_idx;

        if (stream) {
            const std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n"
                "X-Content-Type-Options: nosniff\r\n"
                "X-Frame-Options: DENY\r\n"
                "Referrer-Policy: no-referrer\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(cfd, sse_hdr)) {
                return;
            }
            // Initial role chunk
            const std::string role_chunk =
                "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
            if (!send_str(cfd, role_chunk)) {
                return;
            }
            // Emit initial prefill progress immediately so UI displays total tokens + ETA
            double pf_est = 0.0;
            { std::lock_guard<std::mutex> lk(stats_mtx); pf_est = last_prefill_tps; }
            const double est_tps = (pf_est > 1.0) ? pf_est : (cfg.is_maple ? 90.0 : 20.0);
            const double est_eta = static_cast<double>(n_delta) / est_tps;
            char pbuf[256];
            std::snprintf(pbuf, sizeof(pbuf),
                          "event: progress\ndata: {\"phase\":\"prefill\",\"done\":0,\"total\":%zu,"
                          "\"cached\":%zu,\"prompt_total\":%zu,\"tps\":%.1f,\"eta_s\":%.2f}\n\n",
                          n_delta, start_idx, prompt_toks.size(), est_tps, est_eta);
            if (!send_str(cfd, pbuf)) {
                return;
            }
        }

        const double t_pf0 = now_ms();
        StepProfile pf{};
        int pos = static_cast<int>(start_idx);
        bool prefill_aborted = false;
        if (n_delta > 1) {
            const int n_pf = static_cast<int>(n_delta - 1);
            static constexpr int PREFILL_CHUNK = 64;
            int done = 0;
            while (done < n_pf && !g_http_stop) {
                const int step = std::min(PREFILL_CHUNK, n_pf - done);
                rt.step_prefill_batch(prompt_toks.data() + start_idx + done, step, pos, pf);
                pos += step;
                done += step;
                if (stream) {
                    const double elapsed_s = std::max((now_ms() - t_pf0) / 1000.0, 0.001);
                    const double cur_tps = static_cast<double>(done) / elapsed_s;
                    const double rem = static_cast<double>(n_delta - static_cast<std::size_t>(done));
                    const double eta_s = rem / std::max(cur_tps, 0.1);
                    char pbuf[256];
                    std::snprintf(pbuf, sizeof(pbuf),
                                  "event: progress\ndata: {\"phase\":\"prefill\",\"done\":%d,\"total\":%zu,"
                                  "\"cached\":%zu,\"prompt_total\":%zu,\"tps\":%.1f,\"eta_s\":%.2f}\n\n",
                                  done, n_delta, start_idx, prompt_toks.size(), cur_tps, eta_s);
                    if (!send_str(cfd, pbuf)) {
                        prefill_aborted = true;
                        break;
                    }
                }
            }
        }
        if (prefill_aborted || g_http_stop) {
            cached_toks.clear();
            { std::lock_guard<std::mutex> lk(stats_mtx); last_cached_tokens = 0; }
            std::fprintf(stderr, "[SERVE] #%lu SSE prefill aborted by client\n",
                         static_cast<unsigned long>(req_id));
            return;
        }
        int32_t next_id = rt.step_token(prompt_toks.back(), pos++, pf, true);
        if (sp_cfg.temperature > 0.0f) {
            next_id = sample_next_token(rt.logits, next_id, {}, sp_cfg, sampler_rng);
        }
        cached_toks = prompt_toks;
        const double prompt_ms = now_ms() - t_pf0;
        if (stream) {
            const double done_tps = (prompt_ms > 0.0 && n_delta > 0)
                ? (1000.0 * static_cast<double>(n_delta) / prompt_ms) : 0.0;
            char pbuf[256];
            std::snprintf(pbuf, sizeof(pbuf),
                          "event: progress\ndata: {\"phase\":\"prefill\",\"done\":%zu,\"total\":%zu,"
                          "\"cached\":%zu,\"prompt_total\":%zu,\"tps\":%.1f,\"eta_s\":0.00}\n\n",
                          n_delta, n_delta, start_idx, prompt_toks.size(), done_tps);
            (void)send_str(cfd, pbuf);
        }

        std::string full_text;
        std::string utf8_pending;
        std::string emit_hold; // holds tail up to max_stop_len-1 when stop_seqs are active
        std::vector<int32_t> recent_gen;
        std::vector<int32_t> turn_gen_toks =
            cfg.is_maple ? (req_no_think ? maple_think_off_prefix : maple_think_on_prefix)
                         : std::vector<int32_t>{};
        recent_gen.reserve(static_cast<std::size_t>(std::min(max_tokens, 512)));

        const char *finish_reason = "length";
        bool client_disconnected = false;
        bool hit_eos = false;
        bool stopped_by_seq = false;
        bool stopped_by_loop = false;
        int n_gen = 0;
        double gen_ms = 0.0;

        auto emit_sse_text = [&](const std::string &txt) -> bool {
            if (txt.empty()) return true;
            const std::string chunk =
                "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(txt) +
                "\"},\"finish_reason\":null}]}\n\n";
            return send_str(cfd, chunk);
        };

        for (int i = 0; i < max_tokens && pos < rt.max_seq - 2 && !g_http_stop; ++i) {
            if (next_id == rt.gguf.hp.eos_id) {
                StepProfile eos_p{};
                rt.step_token(next_id, pos++, eos_p, false);
                cached_toks.push_back(next_id);
                hit_eos = true;
                finish_reason = "stop";
                break;
            }
            recent_gen.push_back(next_id);
            turn_gen_toks.push_back(next_id);
            const std::string piece = rt.gguf.decode_token(next_id);
            full_text += piece;
            ++n_gen;

            bool hit_stop = false;
            if (!stop_seqs.empty()) {
                for (const auto &sq : stop_seqs) {
                    if (full_text.size() >= sq.size() &&
                        full_text.compare(full_text.size() - sq.size(), sq.size(), sq) == 0) {
                        full_text.resize(full_text.size() - sq.size());
                        hit_stop = true;
                        finish_reason = "stop";
                        break;
                    }
                }
            }

            if (stream) {
                utf8_pending += piece;
                std::string safe = flush_complete_utf8(utf8_pending);
                if (stop_seqs.empty()) {
                    if (!emit_sse_text(safe)) { client_disconnected = true; break; }
                } else {
                    emit_hold += safe;
                    if (hit_stop) {
                        for (const auto &sq : stop_seqs) {
                            if (emit_hold.size() >= sq.size() &&
                                emit_hold.compare(emit_hold.size() - sq.size(), sq.size(), sq) == 0) {
                                emit_hold.resize(emit_hold.size() - sq.size());
                                break;
                            }
                        }
                        if (!emit_sse_text(emit_hold)) client_disconnected = true;
                        emit_hold.clear();
                    } else if (emit_hold.size() >= max_stop_len) {
                        const std::size_t raw_flush_n = emit_hold.size() - (max_stop_len - 1);
                        // Align split to a valid UTF-8 codepoint boundary so we never emit invalid UTF-8 in SSE chunks
                        std::size_t flush_n = utf8_complete_prefix_len(emit_hold.substr(0, raw_flush_n));
                        if (flush_n > 0) {
                            if (!emit_sse_text(emit_hold.substr(0, flush_n))) { client_disconnected = true; break; }
                            emit_hold.erase(0, flush_n);
                        }
                    }
                }
            }
            if (hit_stop) stopped_by_seq = true;
            if (hit_stop || client_disconnected) break;
            if (detect_repetition_loop(recent_gen) > 0) {
                stopped_by_loop = true;
                finish_reason = "stop";
                break;
            }

            StepProfile sp{};
            const bool need_logits = (i + 1 < max_tokens && pos + 1 < rt.max_seq - 2);
            const int32_t cur_tok = next_id;
            next_id = rt.step_token(cur_tok, pos++, sp, need_logits);
            cached_toks.push_back(cur_tok);
            if (need_logits && (sp_cfg.temperature > 0.0f || sp_cfg.repeat_penalty > 1.0f)) {
                next_id = sample_next_token(rt.logits, next_id, recent_gen, sp_cfg, sampler_rng);
            }
            gen_ms += sp.total_ms;
        }

        if (!hit_eos && !client_disconnected && !stopped_by_seq && !stopped_by_loop && !g_http_stop && pos < rt.max_seq - 1) {
            StepProfile eos_p{};
            rt.step_token(rt.gguf.hp.eos_id, pos++, eos_p, false);
            cached_toks.push_back(rt.gguf.hp.eos_id);
        }
        if (client_disconnected || stopped_by_seq || stopped_by_loop || g_http_stop) {
            // Reset prefix cache on aborted or stop-trimmed stream so next request starts cleanly
            cached_toks.clear();
        } else if (!full_text.empty()) {
            if (assistant_cache_no_think != req_no_think) {
                assistant_tok_cache.clear();
                assistant_cache_no_think = req_no_think;
            }
            if (assistant_tok_cache.size() >= 16) assistant_tok_cache.erase(assistant_tok_cache.begin());
            assistant_tok_cache.emplace_back(full_text, std::move(turn_gen_toks));
        }

        const double tps = (gen_ms > 0.0 && n_gen > 0) ? (1000.0 * n_gen / gen_ms) : 0.0;
        const double pf_tps = (prompt_ms > 0.0 && n_delta > 0) ? (1000.0 * static_cast<double>(n_delta) / prompt_ms) : 0.0;
        {
            std::lock_guard<std::mutex> lk(stats_mtx);
            last_prefill_tps = pf_tps;
            if (tps > 0.0) last_decode_tps = tps;
            last_ctx_used = prompt_toks.size() + static_cast<std::size_t>(n_gen);
            last_cached_tokens = cached_toks.size();
        }

        char tps_buf[32], pf_buf[32], pf_tps_buf[32], gm_buf[32];
        std::snprintf(tps_buf, sizeof(tps_buf), "%.2f", tps);
        std::snprintf(pf_buf, sizeof(pf_buf), "%.1f", prompt_ms);
        std::snprintf(pf_tps_buf, sizeof(pf_tps_buf), "%.1f", pf_tps);
        std::snprintf(gm_buf, sizeof(gm_buf), "%.1f", gen_ms);

        if (stream && !client_disconnected) {
            if (!utf8_pending.empty()) emit_hold += utf8_pending;
            if (!emit_hold.empty()) emit_sse_text(emit_hold);
            const std::string end_chunk =
                "data: {\"id\":\"" + cmpl_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason +
                "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_toks.size()) +
                ",\"completion_tokens\":" + std::to_string(n_gen) +
                ",\"total_tokens\":" + std::to_string(prompt_toks.size() + n_gen) +
                "},\"timings\":{\"cached_tokens\":" + std::to_string(start_idx) +
                ",\"prompt_ms\":" + pf_buf + ",\"prompt_per_second\":" + pf_tps_buf +
                ",\"predicted_ms\":" + gm_buf + ",\"predicted_per_second\":" + tps_buf + "}}\n\ndata: [DONE]\n\n";
            send_str(cfd, end_chunk);
        } else if (!stream) {
            const std::string resp =
                "{\"id\":\"" + cmpl_id + "\",\"object\":\"chat.completion\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" +
                json_escape(full_text) + "\"},\"finish_reason\":\"" + finish_reason +
                "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_toks.size()) +
                ",\"completion_tokens\":" + std::to_string(n_gen) +
                ",\"total_tokens\":" + std::to_string(prompt_toks.size() + n_gen) +
                "},\"timings\":{\"cached_tokens\":" + std::to_string(start_idx) +
                ",\"prompt_ms\":" + pf_buf + ",\"prompt_per_second\":" + pf_tps_buf +
                ",\"predicted_ms\":" + gm_buf + ",\"predicted_per_second\":" + tps_buf + "}}";
            send_http_response(cfd, 200, "OK", "application/json; charset=utf-8", resp);
        }

        std::fprintf(stderr, "[SERVE] #%lu %s prompt=%zu (cached=%zu, %.0fms) gen=%d (%.2f tok/s) %s\n",
                     static_cast<unsigned long>(req_id), stream ? "SSE" : "JSON",
                     prompt_toks.size(), start_idx, prompt_ms, n_gen, tps,
                     client_disconnected ? "[client aborted]" : finish_reason);
    };

    while (!g_http_stop) {
        reap_finished_workers();

        pollfd pfd{};
        pfd.fd = srv_fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 250);
        if (pr <= 0) continue;

        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof(cli_addr);
        const int cfd = ::accept4(srv_fd, reinterpret_cast<sockaddr *>(&cli_addr), &cli_len, SOCK_CLOEXEC);
        if (cfd < 0) continue;

        if (active_conns.load(std::memory_order_acquire) >= MAX_CONCURRENT_CONNS) {
            send_json_error(cfd, 503, "Service Unavailable", "Too many concurrent connections");
            ::close(cfd);
            continue;
        }
        active_conns.fetch_add(1, std::memory_order_acq_rel);
        try {
            auto w = std::make_unique<ClientWorker>();
            w->fd = cfd;
            ClientWorker *w_raw = w.get();
            w->thr = std::thread(handle_client, w_raw, cfd);
            std::lock_guard<std::mutex> wlk(workers_mtx);
            workers.push_back(std::move(w));
        } catch (...) {
            active_conns.fetch_sub(1, std::memory_order_release);
            ::close(cfd);
        }
    }

    ::sigaction(SIGINT, &old_int, nullptr);
    ::sigaction(SIGTERM, &old_term, nullptr);
    ::close(srv_fd);

    // Wake any worker blocked in recv()/poll() on a slow/hanging client before joining
    std::vector<std::unique_ptr<ClientWorker>> remaining;
    {
        std::lock_guard<std::mutex> wlk(workers_mtx);
        for (auto &w : workers) {
            if (w->fd >= 0) ::shutdown(w->fd, SHUT_RDWR);
        }
        remaining = std::move(workers);
    }
    for (auto &w : remaining) {
        if (w->thr.joinable()) w->thr.join();
    }
    std::fprintf(stderr, "\n[SERVE] Server stopped cleanly.\n");
    return 0;
}

} // namespace nem

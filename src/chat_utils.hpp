// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
#pragma once

#include "cli_ui.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace nem {

struct CodeBlock {
    std::string lang;
    std::string code;
};

// Extracts Markdown fenced code blocks (```lang ... ```) from an assistant reply.
// Also captures an unclosed trailing block (e.g. when stopped early via Ctrl+C or max_gen).
inline std::vector<CodeBlock> extract_code_blocks(const std::string &text) {
    std::vector<CodeBlock> blocks;
    bool in_block = false;
    CodeBlock cur;
    std::size_t i = 0;
    const std::size_t n = text.size();

    while (i < n) {
        std::size_t eol = text.find('\n', i);
        const bool has_nl = (eol != std::string::npos);
        const std::size_t line_end = has_nl ? eol : n;
        std::string line = text.substr(i, line_end - i);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        i = has_nl ? (eol + 1) : n;

        std::size_t p = 0;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        if (p + 3 <= line.size() && line[p] == '`' && line[p + 1] == '`' && line[p + 2] == '`') {
            if (!in_block) {
                in_block = true;
                cur.lang = line.substr(p + 3);
                while (!cur.lang.empty() && (cur.lang.front() == ' ' || cur.lang.front() == '\t')) cur.lang.erase(cur.lang.begin());
                while (!cur.lang.empty() && (cur.lang.back() == ' ' || cur.lang.back() == '\t')) cur.lang.pop_back();
                cur.code.clear();
            } else {
                blocks.push_back(std::move(cur));
                cur = CodeBlock{};
                in_block = false;
            }
        } else if (in_block) {
            cur.code += line;
            if (has_nl) cur.code.push_back('\n');
        }
    }
    if (in_block && !cur.code.empty()) {
        blocks.push_back(std::move(cur));
    }
    return blocks;
}

// Neutralizes raw terminal escape/control bytes (ESC/BEL/C0 except \n and \t, DEL) when writing
// untrusted model output to an interactive TTY, preventing OSC 52 / CSI terminal injection.
inline std::string sanitize_terminal_output(const std::string &s, bool is_tty) {
    if (!is_tty) return s;
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c == '\n' || c == '\t') {
            out.push_back(static_cast<char>(c));
        } else if (c == '\r') {
            continue;
        } else if (c < 0x20 || c == 0x7f) {
            out.push_back('?');
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

// Streaming terminal formatter that renders Markdown ```lang ... ``` blocks inside clean ANSI frames
// while streaming normal text and code lines with zero perceptible latency.
class StreamingCodeFormatter {
public:
    explicit StreamingCodeFormatter(const CliUi &ui)
        : ui_(ui), tty_safe_(::isatty(STDOUT_FILENO) != 0) {}

    void feed(const std::string &piece) {
        const std::string safe = sanitize_terminal_output(piece, tty_safe_);
        for (char ch : safe) feed_char(ch);
        std::fflush(stdout);
    }

    void finish() {
        if (!pending_.empty()) {
            flush_pending_as_text();
        }
        if (in_code_) {
            if (!at_line_start_) std::putchar('\n');
            print_code_footer();
            in_code_ = false;
            at_line_start_ = true;
        }
        std::fflush(stdout);
    }

    int code_blocks_seen() const noexcept { return block_count_; }

private:
    const CliUi &ui_;
    bool tty_safe_ = false;
    bool in_code_ = false;
    bool at_line_start_ = true;
    bool reading_fence_line_ = false;
    int block_count_ = 0;
    std::string pending_;

    void print_line_prefix() const {
        if (in_code_) {
            std::printf("  %s│%s ", ui_.c_teal(), ui_.c_reset());
        } else {
            std::printf("  ");
        }
    }

    void print_code_header(const std::string &lang) {
        ++block_count_;
        const std::string tag = lang.empty()
            ? ("[code #" + std::to_string(block_count_) + "]")
            : ("[code #" + std::to_string(block_count_) + " · " + lang + "]");
        std::printf("  %s╭─ %s%s%s ", ui_.c_teal(), ui_.c_bold(), tag.c_str(), ui_.c_reset());
        const int rem = std::max(4, 54 - static_cast<int>(tag.size()));
        std::printf("%s", ui_.c_teal());
        for (int k = 0; k < rem; ++k) std::printf("─");
        std::printf("%s\n", ui_.c_reset());
    }

    void print_code_footer() const {
        std::printf("  %s╰──────────────────────────────────────────────────────────%s\n",
                    ui_.c_teal(), ui_.c_reset());
    }

    void flush_pending_as_text() {
        print_line_prefix();
        std::fwrite(pending_.data(), 1, pending_.size(), stdout);
        pending_.clear();
        at_line_start_ = false;
    }

    void feed_char(char ch) {
        if (reading_fence_line_) {
            if (ch == '\r') return;
            if (ch == '\n') {
                std::size_t p = 0;
                while (p < pending_.size() && (pending_[p] == ' ' || pending_[p] == '\t')) ++p;
                std::string lang = (p + 3 <= pending_.size()) ? pending_.substr(p + 3) : std::string();
                while (!lang.empty() && (lang.front() == ' ' || lang.front() == '\t')) lang.erase(lang.begin());
                while (!lang.empty() && (lang.back() == ' ' || lang.back() == '\t')) lang.pop_back();
                pending_.clear();
                reading_fence_line_ = false;
                if (!in_code_) {
                    in_code_ = true;
                    print_code_header(lang);
                } else {
                    in_code_ = false;
                    print_code_footer();
                }
                at_line_start_ = true;
            } else {
                pending_.push_back(ch);
            }
            return;
        }

        if (at_line_start_) {
            if (ch == '\r') return;
            if (ch == '\n') {
                if (!pending_.empty()) {
                    flush_pending_as_text();
                } else {
                    print_line_prefix();
                }
                std::putchar('\n');
                at_line_start_ = true;
                return;
            }
            // Buffer potential leading spaces (up to 4) and up to 3 backticks to detect ```
            if ((ch == ' ' && pending_.size() < 4 && pending_.find('`') == std::string::npos) || ch == '`') {
                pending_.push_back(ch);
                std::size_t p = 0;
                while (p < pending_.size() && pending_[p] == ' ') ++p;
                if (pending_.size() - p == 3 && pending_[p] == '`' && pending_[p + 1] == '`' && pending_[p + 2] == '`') {
                    reading_fence_line_ = true;
                }
                return;
            }
            // Not a fence: flush buffered chars and print current char immediately
            flush_pending_as_text();
            std::putchar(ch);
            return;
        }

        if (ch == '\r') return;
        std::putchar(ch);
        if (ch == '\n') {
            at_line_start_ = true;
        }
    }
};

inline std::string expand_tilde(const std::string &path) {
    if (path.empty() || path[0] != '~') return path;
    if (path.size() == 1 || path[1] == '/') {
        const char *home = std::getenv("HOME");
        if (home && *home) return std::string(home) + path.substr(1);
    }
    return path;
}

inline bool save_text_to_file(const std::string &path, const std::string &content,
                              std::string &resolved_out, std::string &err_out) {
    resolved_out = expand_tilde(path);
    std::ofstream f(resolved_out, std::ios::binary | std::ios::trunc);
    if (!f) {
        err_out = "cannot open file for writing: " + resolved_out;
        return false;
    }
    f.write(content.data(), static_cast<std::streamsize>(content.size()));
    if (!f) {
        err_out = "write failed: " + resolved_out;
        return false;
    }
    return true;
}

inline std::string base64_encode(const std::string &in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    std::size_t i = 0;
    const std::size_t n = in.size();
    while (i + 3 <= n) {
        const uint32_t v = (static_cast<uint32_t>(static_cast<unsigned char>(in[i])) << 16) |
                           (static_cast<uint32_t>(static_cast<unsigned char>(in[i + 1])) << 8) |
                           static_cast<uint32_t>(static_cast<unsigned char>(in[i + 2]));
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(kTab[(v >> 6) & 63]);
        out.push_back(kTab[v & 63]);
        i += 3;
    }
    if (i < n) {
        uint32_t v = static_cast<uint32_t>(static_cast<unsigned char>(in[i])) << 16;
        if (i + 1 < n) v |= static_cast<uint32_t>(static_cast<unsigned char>(in[i + 1])) << 8;
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < n) ? kTab[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

// Copies text to the system clipboard without ever passing text through a shell.
// Returns the backend name used ("wl-copy", "xclip", "xsel", "OSC 52") or empty string on failure.
inline std::string copy_to_clipboard(const std::string &text) {
    auto try_cmd = [&](const char *cmd) -> bool {
        FILE *p = ::popen(cmd, "w");
        if (!p) return false;
        const std::size_t written = text.empty() ? 0 : std::fwrite(text.data(), 1, text.size(), p);
        const int rc = ::pclose(p);
        return (written == text.size()) && (rc == 0);
    };

    if (std::getenv("WAYLAND_DISPLAY") && try_cmd("wl-copy >/dev/null 2>&1")) return "wl-copy";
    if (std::getenv("DISPLAY")) {
        if (try_cmd("xclip -selection clipboard >/dev/null 2>&1")) return "xclip";
        if (try_cmd("xsel --clipboard --input >/dev/null 2>&1")) return "xsel";
        // Zero-install fallback on GNOME/XFCE/MATE desktops where python3-gi (GTK3) is preinstalled
        if (try_cmd("python3 -c \"import sys,gi; gi.require_version('Gtk','3.0'); "
                    "from gi.repository import Gtk,Gdk; "
                    "cb=Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD); "
                    "cb.set_text(sys.stdin.read(),-1); cb.store(); "
                    "Gtk.main_iteration_do(False)\" >/dev/null 2>&1")) {
            return "gtk3";
        }
    }
    if (::isatty(STDOUT_FILENO) != 0) {
        const std::string b64 = base64_encode(text);
        std::printf("\033]52;c;%s\007", b64.c_str());
        std::fflush(stdout);
        return "OSC 52";
    }
    return "";
}

} // namespace nem

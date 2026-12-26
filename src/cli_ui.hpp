// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later
// Polished zero-dependency terminal UI (gradient banner, status cards, progress bar, chat chrome) for lutcore.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>

namespace nem {

struct CliUi {
    bool color_out = false;
    bool color_err = false;
    bool tty_err = false;
    bool tty_out = false;
    bool quiet = false;

    void init(bool no_color_flag, bool quiet_flag) {
        quiet = quiet_flag;
        tty_err = (::isatty(STDERR_FILENO) != 0);
        tty_out = (::isatty(STDOUT_FILENO) != 0);
        const bool env_no_color = (std::getenv("NO_COLOR") != nullptr);
        color_out = !no_color_flag && !env_no_color && tty_out;
        color_err = !no_color_flag && !env_no_color && tty_err;
    }

    // Stdout color helpers (used by chat output / print_rule)
    const char *c_cyan()    const { return color_out ? "\033[38;5;45m"  : ""; }
    const char *c_teal()    const { return color_out ? "\033[38;5;44m"  : ""; }
    const char *c_mint()    const { return color_out ? "\033[38;5;49m"  : ""; }
    const char *c_emerald() const { return color_out ? "\033[38;5;48m"  : ""; }
    const char *c_dim()     const { return color_out ? "\033[38;5;244m" : ""; }
    const char *c_muted()   const { return color_out ? "\033[38;5;240m" : ""; }
    const char *c_bold()    const { return color_out ? "\033[1;37m"     : ""; }
    const char *c_yellow()  const { return color_out ? "\033[38;5;221m" : ""; }
    const char *c_red()     const { return color_out ? "\033[38;5;203m" : ""; }
    const char *c_reset()   const { return color_out ? "\033[0m"        : ""; }

    // Stderr color helpers (used by banner / progress / ready card)
    const char *e_cyan()    const { return color_err ? "\033[38;5;45m"  : ""; }
    const char *e_teal()    const { return color_err ? "\033[38;5;44m"  : ""; }
    const char *e_mint()    const { return color_err ? "\033[38;5;49m"  : ""; }
    const char *e_emerald() const { return color_err ? "\033[38;5;48m"  : ""; }
    const char *e_dim()     const { return color_err ? "\033[38;5;244m" : ""; }
    const char *e_muted()   const { return color_err ? "\033[38;5;240m" : ""; }
    const char *e_bold()    const { return color_err ? "\033[1;37m"     : ""; }
    const char *e_yellow()  const { return color_err ? "\033[38;5;221m" : ""; }
    const char *e_red()     const { return color_err ? "\033[38;5;203m" : ""; }
    const char *e_reset()   const { return color_err ? "\033[0m"        : ""; }

    const char *c_temp(double temp_c) const {
        if (!color_out || temp_c < 0.0) return "";
        if (temp_c >= 85.0) return c_red();
        if (temp_c >= 75.0) return c_yellow();
        return c_emerald();
    }

    const char *e_temp(double temp_c) const {
        if (!color_err || temp_c < 0.0) return "";
        if (temp_c >= 85.0) return e_red();
        if (temp_c >= 75.0) return e_yellow();
        return e_emerald();
    }

    void print_banner() const {
        if (quiet) return;
        // 3x3 ternary LUT mark matching lutcorelab.vercel.app SVG:
        //   [■][□][■]
        //   [□][■][□]
        //   [■][■][□]
        const char *m = e_mint();
        const char *o = e_muted();
        const char *r = e_reset();
        const char *grad[6] = {e_cyan(), e_cyan(), e_teal(), e_teal(), e_mint(), e_emerald()};
        const char *word[6] = {
            "██╗     ██╗   ██╗████████╗ ██████╗ ██████╗ ██████╗ ███████╗",
            "██║     ██║   ██║╚══██╔══╝██╔════╝██╔═══██╗██╔══██╗██╔════╝",
            "██║     ██║   ██║   ██║   ██║     ██║   ██║██████╔╝█████╗  ",
            "██║     ██║   ██║   ██║   ██║     ██║   ██║██╔══██╗██╔══╝  ",
            "███████╗╚██████╔╝   ██║   ╚██████╗╚██████╔╝██║  ██║███████╗",
            "╚══════╝ ╚═════╝    ╚═╝    ╚═════╝ ╚═════╝ ╚═╝  ╚═╝╚══════╝"
        };
        std::fprintf(stderr, "\n");
        std::fprintf(stderr, "  %s████%s %s┌──┐%s %s████%s   %s%s%s\n", m, r, o, r, m, r, grad[0], word[0], r);
        std::fprintf(stderr, "  %s████%s %s└──┘%s %s████%s   %s%s%s\n", m, r, o, r, m, r, grad[1], word[1], r);
        std::fprintf(stderr, "  %s┌──┐%s %s████%s %s┌──┐%s   %s%s%s\n", o, r, m, r, o, r, grad[2], word[2], r);
        std::fprintf(stderr, "  %s└──┘%s %s████%s %s└──┘%s   %s%s%s\n", o, r, m, r, o, r, grad[3], word[3], r);
        std::fprintf(stderr, "  %s████%s %s████%s %s┌──┐%s   %s%s%s\n", m, r, m, r, o, r, grad[4], word[4], r);
        std::fprintf(stderr, "  %s████%s %s████%s %s└──┘%s   %s%s%s\n", m, r, m, r, o, r, grad[5], word[5], r);
        std::fprintf(stderr, "                   %sVec-LUT 2b C++20 Engine%s %s· AVX2/F16C · Zero-Swap · AGPL-3.0%s\n\n",
                     e_bold(), r, e_dim(), r);
    }

    void print_progress(int cur, int total, double elapsed_s) const {
        if (quiet || !tty_err || total <= 0) return;
        const int bar_w = 26;
        const int filled = (cur * bar_w) / total;
        const int pct = (cur * 100) / total;
        std::fprintf(stderr, "\r  %sPacking Vec-LUT%s %s[%s", e_dim(), e_reset(), e_muted(), e_emerald());
        for (int i = 0; i < filled; ++i) std::fprintf(stderr, "█");
        std::fprintf(stderr, "%s", e_muted());
        for (int i = filled; i < bar_w; ++i) std::fprintf(stderr, "░");
        std::fprintf(stderr, "%s]%s %s%3d%%%s %s(%d/%d · %.1fs)%s   ",
                     e_muted(), e_reset(), e_bold(), pct, e_reset(), e_dim(), cur, total, elapsed_s, e_reset());
        if (cur >= total) std::fprintf(stderr, "\r\033[K");
        std::fflush(stderr);
    }

    void print_ready_card(const char *mode_str, const char *sieve_str,
                          double load_s, double rss_mib, double swap_mib,
                          int threads, int ctx_len, int max_gen, double temp_c, double mhz,
                          const char *model_name = "Ternary-Nemotron-30B-A3B",
                          const char *arch_desc  = "(23M / 6A / 23E)") const {
        if (quiet) return;
        char tbuf[32], mbuf[32];
        if (temp_c >= 0.0) std::snprintf(tbuf, sizeof(tbuf), "%.0f°C", temp_c);
        else std::snprintf(tbuf, sizeof(tbuf), "N/A");
        if (mhz >= 0.0) std::snprintf(mbuf, sizeof(mbuf), "%.0f MHz", mhz);
        else std::snprintf(mbuf, sizeof(mbuf), "N/A");

        std::fprintf(stderr, "  %s╭─%s %slutcore · Ready%s %s─────────────────────────────────────────╮%s\n",
                     e_teal(), e_reset(), e_bold(), e_reset(), e_teal(), e_reset());
        std::fprintf(stderr, "  %s│%s  %sModel%s    %s%s%s %s%s%s\n",
                     e_teal(), e_reset(), e_dim(), e_reset(), e_bold(), model_name, e_reset(), e_dim(), arch_desc, e_reset());
        std::fprintf(stderr, "  %s│%s  %sKernel%s   %s%s%s + %s%s%s\n",
                     e_teal(), e_reset(), e_dim(), e_reset(), e_emerald(), mode_str, e_reset(), e_cyan(), sieve_str, e_reset());
        char mem_buf[128];
        if (rss_mib >= 0.0 && swap_mib >= 0.0) {
            std::snprintf(mem_buf, sizeof(mem_buf), "%.2f GiB RAM · %.1f MiB Swap", rss_mib / 1024.0, swap_mib);
        } else if (rss_mib >= 0.0) {
            std::snprintf(mem_buf, sizeof(mem_buf), "%.2f GiB RAM · Swap N/A", rss_mib / 1024.0);
        } else {
            std::snprintf(mem_buf, sizeof(mem_buf), "RAM N/A · Swap N/A");
        }
        std::fprintf(stderr, "  %s│%s  %sMemory%s   %s%s%s · loaded in %.1fs\n",
                     e_teal(), e_reset(), e_dim(), e_reset(), e_bold(), mem_buf, e_reset(), load_s);
        std::fprintf(stderr, "  %s│%s  %sRuntime%s  %dT · ctx %d · max_gen %d · %s%s%s · %s\n",
                     e_teal(), e_reset(), e_dim(), e_reset(), threads, ctx_len, max_gen,
                     e_temp(temp_c), tbuf, e_reset(), mbuf);
        std::fprintf(stderr, "  %s╰──────────────────────────────────────────────────────────╯%s\n\n",
                     e_teal(), e_reset());
    }

    void print_rule() const {
        if (quiet) return;
        std::printf("  %s──────────────────────────────────────────────────────────%s\n", c_muted(), c_reset());
    }

    void clear_screen() const {
        if (tty_out) std::printf("\033[2J\033[H");
        print_banner();
    }
};

} // namespace nem

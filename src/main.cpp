// Copyright (c) 2026 Marcin Titkin
// SPDX-License-Identifier: AGPL-3.0-or-later

#include "cli_ui.hpp"
#include "maple_runtime.hpp"
#include "nemotron_runtime.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static double read_pkg_temp_c() {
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
    long mc = -1; return (f >> mc) ? mc / 1000.0 : -1.0;
}
static double read_cpu_mhz() {
    std::ifstream f("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
    long khz = -1; return (f >> khz) ? khz / 1000.0 : -1.0;
}
static uint64_t read_throttle_count() {
    std::ifstream f("/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count");
    uint64_t c = 0; return (f >> c) ? c : 0;
}
static void read_mem_mib(double &rss, double &swp) {
    uint64_t r = 0, s = 0;
    std::ifstream f("/proc/self/status");
    std::string l;
    while (std::getline(f, l)) {
        if (l.rfind("VmRSS:", 0) == 0) std::sscanf(l.c_str() + 6, "%lu", &r);
        if (l.rfind("VmSwap:", 0) == 0) std::sscanf(l.c_str() + 7, "%lu", &s);
    }
    rss = r / 1024.0; swp = s / 1024.0;
}

// Encodes ChatML user turn safely: parses template special tokens, but treats user text strictly as plain text (no prompt injection).
static std::vector<int32_t> encode_chat_user_safe(const nem::BpeTokenizer &tok, const std::string &user_text,
                                                  bool first_turn, bool add_think = false) {
    const std::string prefix = first_turn ? "<|im_start|>user\n" : "\n<|im_start|>user\n";
    const std::string suffix = add_think ? "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                                         : "<|im_end|>\n<|im_start|>assistant\n";
    auto ids = tok.encode(prefix, true);
    auto body = tok.encode(user_text, false);
    auto tail = tok.encode(suffix, true);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.insert(ids.end(), tail.begin(), tail.end());
    return ids;
}

static int parse_int_arg(const char *flag, const char *val, int min_v, int max_v);

template <typename RuntimeT>
static void run_chat_loop(RuntimeT &rt, const nem::CliUi &ui, int max_gen) {
    const bool is_maple = (rt.gguf.arch == "maple");
    std::printf("  %sType your message below%s %s(/help for commands · /quit to exit)%s\n\n",
                ui.c_dim(), ui.c_reset(), ui.c_muted(), ui.c_reset());
    int pos = 0;
    int turns = 0;
    int total_gen_toks = 0;
    double total_gen_ms = 0.0;
    bool first_turn = true;
    std::string line;
    while (true) {
        std::printf("  %s❯%s ", ui.c_cyan(), ui.c_reset());
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line == "/quit" || line == "/exit") break;
        if (line == "/clear") {
            ui.clear_screen();
            continue;
        }
        if (line == "/help") {
            std::printf("\n  %s╭─ Commands ───────────────────────────────────────────────╮%s\n", ui.c_teal(), ui.c_reset());
            std::printf("  %s│%s  %s/max <N>%s   set max tokens per reply (current: %d)\n", ui.c_teal(), ui.c_reset(), ui.c_bold(), ui.c_reset(), max_gen);
            std::printf("  %s│%s  %s/stats%s     session throughput, thermals & memory\n", ui.c_teal(), ui.c_reset(), ui.c_bold(), ui.c_reset());
            std::printf("  %s│%s  %s/reset%s     clear Mamba-2 & KV conversation state\n", ui.c_teal(), ui.c_reset(), ui.c_bold(), ui.c_reset());
            std::printf("  %s│%s  %s/clear%s     clear terminal screen\n", ui.c_teal(), ui.c_reset(), ui.c_bold(), ui.c_reset());
            std::printf("  %s│%s  %s/quit%s      exit lutcore\n", ui.c_teal(), ui.c_reset(), ui.c_bold(), ui.c_reset());
            std::printf("  %s╰──────────────────────────────────────────────────────────╯%s\n\n", ui.c_teal(), ui.c_reset());
            continue;
        }
        if (line.rfind("/max ", 0) == 0) {
            try {
                const int v = parse_int_arg("/max", line.c_str() + 5, 16, rt.max_seq - 64);
                max_gen = v;
                std::printf("  %s✓ max_gen updated to %d tokens%s\n\n", ui.c_emerald(), max_gen, ui.c_reset());
            } catch (const std::exception &) {
                std::printf("  %s! valid range: 16..%d%s\n\n", ui.c_yellow(), rt.max_seq - 64, ui.c_reset());
            }
            continue;
        }
        if (line == "/stats") {
            double rss = 0, swp = 0; read_mem_mib(rss, swp);
            const double avg_tps = (total_gen_ms > 0.0) ? (1000.0 * total_gen_toks / total_gen_ms) : 0.0;
            const double T = read_pkg_temp_c();
            const double mhz = read_cpu_mhz();
            char tbuf[32], mbuf[32];
            if (T >= 0.0) std::snprintf(tbuf, sizeof(tbuf), "%.1f°C", T);
            else std::snprintf(tbuf, sizeof(tbuf), "N/A");
            if (mhz >= 0.0) std::snprintf(mbuf, sizeof(mbuf), "%.0f MHz", mhz);
            else std::snprintf(mbuf, sizeof(mbuf), "N/A");
            std::printf("\n  %s╭─ Session Stats ──────────────────────────────────────────╮%s\n", ui.c_teal(), ui.c_reset());
            std::printf("  %s│%s  %sTurns%s      %d  ·  %sGenerated%s %d tok  ·  %sAvg%s %s%.2f tok/s%s\n",
                        ui.c_teal(), ui.c_reset(), ui.c_dim(), ui.c_reset(), turns,
                        ui.c_dim(), ui.c_reset(), total_gen_toks, ui.c_dim(), ui.c_reset(), ui.c_emerald(), avg_tps, ui.c_reset());
            std::printf("  %s│%s  %sContext%s    %d / %d (%d%%)  ·  %smax_gen%s %d\n",
                        ui.c_teal(), ui.c_reset(), ui.c_dim(), ui.c_reset(), pos, rt.max_seq, (pos * 100) / rt.max_seq,
                        ui.c_dim(), ui.c_reset(), max_gen);
            std::printf("  %s│%s  %sHardware%s   %s%s%s · %s · %.2f GiB RAM · %.1f MiB Swap\n",
                        ui.c_teal(), ui.c_reset(), ui.c_dim(), ui.c_reset(), ui.c_temp(T), tbuf, ui.c_reset(),
                        mbuf, rss / 1024.0, swp);
            std::printf("  %s╰──────────────────────────────────────────────────────────╯%s\n\n", ui.c_teal(), ui.c_reset());
            continue;
        }
        if (line == "/reset") {
            rt.reset_state();
            pos = 0;
            first_turn = true;
            std::printf("  %s✓ conversation state cleared%s\n\n", ui.c_emerald(), ui.c_reset());
            continue;
        }
        if (line.empty()) continue;

        auto toks = encode_chat_user_safe(rt.gguf.tokenizer, line, first_turn, is_maple);
        if (static_cast<int>(toks.size()) >= rt.max_seq - 2) {
            std::printf("  %s! prompt too long (%zu tok >= ctx %d) — shorten prompt or increase --ctx%s\n\n",
                        ui.c_yellow(), toks.size(), rt.max_seq, ui.c_reset());
            continue;
        }
        if (pos + static_cast<int>(toks.size()) + max_gen + 2 >= rt.max_seq) {
            std::printf("  %s! context limit %d reached — resetting state%s\n", ui.c_yellow(), rt.max_seq, ui.c_reset());
            rt.reset_state();
            pos = 0;
            first_turn = true;
            toks = encode_chat_user_safe(rt.gguf.tokenizer, line, true, is_maple);
        }
        first_turn = false;

        nem::StepProfile pf{};
        int32_t next_id = 0;
        if (toks.size() > 1) {
            const int n_pf = static_cast<int>(toks.size()) - 1;
            rt.step_prefill_batch(toks.data(), n_pf, pos, pf);
            pos += n_pf;
        }
        next_id = rt.step_token(toks.back(), pos++, pf, true);

        double gen_ms = 0.0;
        int n_gen = 0;
        bool hit_eos = false;
        std::printf("\n  %s◆ lutcore%s\n  ", ui.c_emerald(), ui.c_reset());
        for (int i = 0; i < max_gen && pos < rt.max_seq - 2; ++i) {
            if (next_id == rt.gguf.hp.eos_id) {
                nem::StepProfile eos_p{};
                rt.step_token(next_id, pos++, eos_p, false);
                hit_eos = true;
                break;
            }
            const std::string piece = rt.gguf.decode_token(next_id);
            for (char ch : piece) {
                std::putchar(ch);
                if (ch == '\n') std::printf("  ");
            }
            std::fflush(stdout);
            nem::StepProfile sp{};
            const bool need_logits = (i + 1 < max_gen && pos + 1 < rt.max_seq - 2);
            next_id = rt.step_token(next_id, pos++, sp, need_logits);
            gen_ms += sp.total_ms;
            ++n_gen;
        }
        // Always close the assistant turn with <|im_end|> even when hitting max_gen so next user turn stays well-formed
        if (!hit_eos && pos < rt.max_seq - 1) {
            nem::StepProfile eos_p{};
            rt.step_token(rt.gguf.hp.eos_id, pos++, eos_p, false);
        }
        ++turns;
        total_gen_toks += n_gen;
        total_gen_ms += gen_ms;
        if (n_gen > 0) {
            const double tps = 1000.0 * n_gen / gen_ms;
            const double T = read_pkg_temp_c();
            std::printf("\n\n  %s⚡%s %s%.2f tok/s%s %s· %d tok ·%s %s%.0f°C%s %s· ctx %d/%d (%d%%)%s\n",
                        ui.c_emerald(), ui.c_reset(), ui.c_bold(), tps, ui.c_reset(),
                        ui.c_dim(), n_gen, ui.c_reset(), ui.c_temp(T), T, ui.c_reset(),
                        ui.c_dim(), pos, rt.max_seq, (pos * 100) / rt.max_seq, ui.c_reset());
        } else {
            std::printf("\n");
        }
        ui.print_rule();
        std::printf("\n");
    }
}

template <typename RuntimeT>
static void run_sustained(RuntimeT &rt, const std::vector<int32_t> &prompt_toks,
                          int threads, int sustained_sec, int window_gen, bool veclut, bool sieve) {
    const double t_start = nem::now_ms();
    const double T0 = read_pkg_temp_c();
    const uint64_t th0 = read_throttle_count();

    nem::StepProfile total_prof{};
    std::vector<double> all_ms;
    all_ms.reserve(static_cast<std::size_t>(sustained_sec) * 20ULL);

    double last_log_s = 0.0;
    double win_ms = 0.0;
    int win_toks = 0;
    double max_temp = T0;
    double min_mhz = 99999.0;

    std::printf("=== SUSTAINED RUN (%d s | %dT | window=%d tok) ===\n", sustained_sec, threads, window_gen);
    std::printf("t_s\ttok_win\ttok/s\tT_C\tMHz\tdTh\tRSS_MiB\tSwap_MiB\n");
    std::fflush(stdout);

    while ((nem::now_ms() - t_start) / 1000.0 < sustained_sec) {
        rt.reset_state();
        int pos = 0;
        nem::StepProfile pf{};
        int32_t next_id = 0;
        if (prompt_toks.size() > 1) {
            const int n_pf = static_cast<int>(prompt_toks.size()) - 1;
            rt.step_prefill_batch(prompt_toks.data(), n_pf, pos, pf);
            pos += n_pf;
        }
        next_id = rt.step_token(prompt_toks.back(), pos++, pf, true);
        for (int i = 0; i < window_gen; ++i) {
            if (next_id == rt.gguf.hp.eos_id) break;
            nem::StepProfile sp{};
            next_id = rt.step_token(next_id, pos++, sp, true);
            total_prof.mamba_ms += sp.mamba_ms;
            total_prof.gqa_ms   += sp.gqa_ms;
            total_prof.moe_ms   += sp.moe_ms;
            total_prof.lm_ms    += sp.lm_ms;
            total_prof.total_ms += sp.total_ms;
            all_ms.push_back(sp.total_ms);
            win_ms += sp.total_ms;
            ++win_toks;

            const double el_s = (nem::now_ms() - t_start) / 1000.0;
            if (el_s - last_log_s >= 15.0 || el_s >= sustained_sec) {
                const double T = read_pkg_temp_c();
                const double mhz = read_cpu_mhz();
                const uint64_t th = read_throttle_count();
                double rss = 0, swp = 0; read_mem_mib(rss, swp);
                if (T > max_temp) max_temp = T;
                if (mhz > 0 && mhz < min_mhz) min_mhz = mhz;
                std::printf("%.1f\t%d\t%.2f\t%.1f\t%.0f\t%lu\t%.1f\t%.1f\n",
                            el_s, win_toks, (win_ms > 0 ? 1000.0 * win_toks / win_ms : 0.0),
                            T, mhz, static_cast<unsigned long>(th - th0), rss, swp);
                std::fflush(stdout);
                last_log_s = el_s;
                win_ms = 0.0;
                win_toks = 0;
                if (el_s >= sustained_sec) break;
            }
        }
    }

    const double T1 = read_pkg_temp_c();
    const uint64_t th1 = read_throttle_count();
    double rss = 0, swp = 0; read_mem_mib(rss, swp);
    const int n_done = static_cast<int>(all_ms.size());
    if (n_done > 0) {
        std::sort(all_ms.begin(), all_ms.end());
        const double avg = total_prof.total_ms / n_done;
        const double p50 = all_ms[n_done / 2];
        const double p99 = all_ms[static_cast<std::size_t>(n_done * 0.99)];
        const double best = all_ms.front();
        const char *full_head_label = (rt.gguf.arch == "maple") ? "Full-Q4_K" : "Full-Q8_0";
        char min_mhz_buf[32];
        if (min_mhz < 99998.0) std::snprintf(min_mhz_buf, sizeof(min_mhz_buf), "%.0f", min_mhz);
        else std::snprintf(min_mhz_buf, sizeof(min_mhz_buf), "N/A");
        std::printf("[SUSTAINED %dT | %s | %s] %d tok in %.1f s | avg=%.1f ms (%.2f tok/s) | p50=%.1f ms (%.2f tok/s) | p99=%.1f ms | BEST=%.1f ms (%.2f tok/s)\n",
                    threads, veclut ? "Vec-LUT-2b" : "Exact-FP32", sieve ? "1bit-Sieve" : full_head_label,
                    n_done, (nem::now_ms() - t_start) / 1000.0,
                    avg, 1000.0 / avg, p50, 1000.0 / p50, p99, best, 1000.0 / best);
        std::printf("  breakdown: mamba=%.1f + gqa=%.1f + moe=%.1f + lm=%.1f ms/tok | T %.1f->%.1fC (max %.1fC) | minMHz=%s | dTh=%lu | RSS=%.1f MiB Swap=%.1f MiB\n",
                    total_prof.mamba_ms / n_done, total_prof.gqa_ms / n_done,
                    total_prof.moe_ms / n_done, total_prof.lm_ms / n_done,
                    T0, T1, max_temp, min_mhz_buf, static_cast<unsigned long>(th1 - th0), rss, swp);
    }
}

static std::string read_entire_file(const std::string &path) {
    static constexpr std::size_t MAX_FILE_BYTES = 64ULL * 1024ULL * 1024ULL;
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open file: " + path);
    std::string out;
    char buf[8192];
    while (f.read(buf, sizeof(buf)) || f.gcount() > 0) {
        const std::size_t got = static_cast<std::size_t>(f.gcount());
        if (out.size() + got > MAX_FILE_BYTES) {
            throw std::runtime_error("Input file exceeds 64 MiB safety limit: " + path);
        }
        out.append(buf, got);
        if (!f) break;
    }
    return out;
}

static int parse_int_arg(const char *flag, const char *val, int min_v, int max_v) {
    if (!val || *val == '\0') throw std::invalid_argument(std::string("Missing integer value for ") + flag);
    char *end = nullptr;
    const long v = std::strtol(val, &end, 10);
    if (!end || *end != '\0' || v < min_v || v > max_v) {
        throw std::invalid_argument(std::string("Invalid value for ") + flag + ": '" + val +
                                    "' (expected " + std::to_string(min_v) + ".." + std::to_string(max_v) + ")");
    }
    return static_cast<int>(v);
}

template <typename RuntimeT>
static void run_eval_ppl(RuntimeT &rt, const std::vector<int32_t> &toks,
                         const std::string &dump_path, const std::string &ref_path,
                         bool veclut, bool sieve, bool eval_sieve_top1 = false) {
    if (eval_sieve_top1) {
        if (ref_path.empty()) throw std::invalid_argument("--eval-sieve-top1 requires --ref-logp <bin>");
        if (!dump_path.empty()) throw std::invalid_argument("--eval-sieve-top1 cannot be combined with --dump-logp");
    }
    const int V = rt.gguf.hp.vocab_size;
    const int N = static_cast<int>(toks.size()) - 1;
    if (N <= 0) throw std::invalid_argument("--eval-ppl input must contain at least 2 tokens");
    if (N >= rt.max_seq) throw std::invalid_argument("--eval-ppl sequence exceeds --ctx limit; increase --ctx");

    std::ofstream fout;
    if (!dump_path.empty()) {
        fout.open(dump_path, std::ios::binary);
        if (!fout) throw std::runtime_error("Cannot open --dump-logp for writing: " + dump_path);
    }
    std::ifstream fin;
    if (!ref_path.empty()) {
        fin.open(ref_path, std::ios::binary);
        if (!fin) throw std::runtime_error("Cannot open --ref-logp for reading: " + ref_path);
    }

    std::vector<float> logp_cand(static_cast<std::size_t>(V));
    std::vector<float> logp_ref(static_cast<std::size_t>(V));
    const std::streamsize row_bytes = static_cast<std::streamsize>(static_cast<std::size_t>(V) * sizeof(float));

    double sum_nll_cand = 0.0, sum_nll_ref = 0.0, sum_kl = 0.0;
    int top1_hits = 0;
    const double t0 = nem::now_ms();

    rt.reset_state();
    for (int i = 0; i < N; ++i) {
        nem::StepProfile pf{};
        const int32_t pred_cand = rt.step_token(toks[i], i, pf, true);
        if (eval_sieve_top1) {
            fin.read(reinterpret_cast<char *>(logp_ref.data()), row_bytes);
            if (fin.gcount() != row_bytes) {
                throw std::runtime_error("Truncated --ref-logp file at token " + std::to_string(i));
            }
            int32_t pred_ref = 0;
            float best_r = logp_ref[0];
            for (int v = 1; v < V; ++v) if (logp_ref[v] > best_r) { best_r = logp_ref[v]; pred_ref = v; }
            if (pred_cand == pred_ref) ++top1_hits;
            continue;
        }
        const float *lg = rt.logits.data();
        double mx = -1e30;
        for (int v = 0; v < V; ++v) if (lg[v] > mx) mx = lg[v];
        double se = 0.0;
        for (int v = 0; v < V; ++v) se += std::exp(static_cast<double>(lg[v]) - mx);
        const double lse = mx + std::log(se);
        for (int v = 0; v < V; ++v) logp_cand[v] = static_cast<float>(static_cast<double>(lg[v]) - lse);

        const int32_t target = toks[i + 1];
        sum_nll_cand += -static_cast<double>(logp_cand[target]);

        if (fout.is_open()) {
            fout.write(reinterpret_cast<const char *>(logp_cand.data()), row_bytes);
            if (!fout) throw std::runtime_error("Write failed on --dump-logp");
        }
        if (fin.is_open()) {
            fin.read(reinterpret_cast<char *>(logp_ref.data()), row_bytes);
            if (fin.gcount() != row_bytes) {
                throw std::runtime_error("Truncated --ref-logp file at token " + std::to_string(i));
            }
            sum_nll_ref += -static_cast<double>(logp_ref[target]);
            int32_t pred_ref = 0;
            float best_r = logp_ref[0];
            double kl_i = 0.0;
            for (int v = 0; v < V; ++v) {
                if (logp_ref[v] > best_r) { best_r = logp_ref[v]; pred_ref = v; }
                const double lr = static_cast<double>(logp_ref[v]);
                const double pr = std::exp(lr);
                if (pr > 1e-12) kl_i += pr * (lr - static_cast<double>(logp_cand[v]));
            }
            if (pred_cand == pred_ref) ++top1_hits;
            sum_kl += (std::isnan(kl_i) ? kl_i : std::max(0.0, kl_i));
        }
    }
    const double el_s = (nem::now_ms() - t0) / 1000.0;
    if (eval_sieve_top1 || sieve) {
        std::printf("[EVAL-TOP1 | %s | 1bit-Sieve] N=%d tok in %.1f s (%.2f tok/s)",
                    veclut ? "Vec-LUT-2b" : "Exact-FP32", N, el_s, N / el_s);
        if (fin.is_open()) {
            std::printf(" | top1=%.2f%% (%d/%d) | note: PPL/KL omitted (1-bit Sieve masks non-top-K logits)",
                        100.0 * top1_hits / N, top1_hits, N);
        }
        std::printf("\n");
        return;
    }
    const double ppl_cand = std::exp(sum_nll_cand / N);
    const char *full_head_label = (rt.gguf.arch == "maple") ? "Full-Q4_K" : "Full-Q8_0";
    std::printf("[EVAL-PPL | %s | %s] N=%d tok in %.1f s (%.2f tok/s) | PPL=%.4f",
                veclut ? "Vec-LUT-2b" : "Exact-FP32", full_head_label, N, el_s, N / el_s, ppl_cand);
    if (fin.is_open()) {
        const double ppl_ref = std::exp(sum_nll_ref / N);
        const double ppl_rat = std::exp((sum_nll_cand - sum_nll_ref) / N);
        std::printf(" | REF_PPL=%.4f | PPL_ratio=%.5f | top1=%.2f%% (%d/%d) | KL=%.6f",
                    ppl_ref, ppl_rat, 100.0 * top1_hits / N, top1_hits, N, sum_kl / N);
    }
    std::printf("\n");
}

static void print_usage(const char *prog) {
    std::printf(
        "Usage: %s --model <path.gguf> [options]\n"
        "  (or set environment variable LUTCORE_MODEL_PATH / NEMOTRON_MODEL_PATH)\n\n"
        "Options:\n"
        "  --model <path>         Path to GGUF file (Ternary-Nemotron-30B-A3B or Maple-Preview)\n"
        "  --chat                 Interactive multi-turn BPE chat mode\n"
        "  --prompt <text>        Single ChatML-wrapped prompt\n"
        "  --prompt-file <path>   Read prompt from file\n"
        "  --raw-prompt <text>    Raw prompt without ChatML wrapper\n"
        "  --tokens <csv>         Comma-separated token IDs\n"
        "  --threads <N>          OpenMP threads (default: 3, recommended on 4C/4T)\n"
        "  --gen <N>              Max tokens to generate (default: 120)\n"
        "  --ctx <N>              Minimum KV context length (default: 2048, auto-scaled)\n"
        "  --sustained-sec <S>    Continuous thermal/throughput benchmark for S seconds\n"
        "  --eval-ppl <file>      Evaluate teacher-forced perplexity on text file\n"
        "  --eval-sieve-top1      Keep 1-bit Sieve enabled during --eval-ppl (reports top-1 match only)\n"
        "  --dump-logp <bin>      Dump FP32 log-probabilities during --eval-ppl\n"
        "  --ref-logp <bin>       Compare against reference log-probabilities (PPL_ratio, top-1, KL)\n"
        "  --dump-tokens          Print encoded prompt token IDs before generation\n"
        "  --exact-f32            Use exact FP32 Q2_0 reference GEMV instead of Vec-LUT 2b\n"
        "  --no-sieve             Use full Q8_0 lm_head instead of 1-bit Sieve\n"
        "  --sieve-k <K>          Top-K candidates for 1-bit Sieve (default: 1024)\n"
        "  --no-color             Disable ANSI terminal colors (also respects NO_COLOR)\n"
        "  --no-banner            Hide startup ASCII banner\n"
        "  --quiet                Suppress generated text and banner\n"
        "  -h, --help             Show this help message\n", prog);
}

int main(int argc, char **argv) {
try {
    const char *env_model = std::getenv("LUTCORE_MODEL_PATH");
    if (!env_model) env_model = std::getenv("NEMOTRON_MODEL_PATH");
    std::string model_path = env_model ? std::string(env_model) : std::string();
    std::string tokens_csv = "10,3263,1010,60795,1493,1294,6184,53073,9578,2606,1317,38086,29670,3518,98477,1408,1261,3709,3946,37086,6611,7555,1058,11,1010,10,118970,23718,1010";
    std::string prompt_text;
    std::string eval_file, dump_logp, ref_logp;
    bool has_prompt = false;
    bool raw_prompt = false;
    bool chat_mode = false;
    bool dump_tokens = false;
    int sustained_sec = 0;
    int threads = 3;
    int gen_n = 120;
    bool gen_explicit = false;
    int ctx_len = 2048;
    bool veclut = true;
    bool sieve = true;
    bool eval_sieve_top1 = false;
    int sieve_k = 1024;
    bool print_text = true;
    bool no_color = false;
    bool no_banner = false;

    auto require_next = [&](int &idx, const std::string &flag) -> const char * {
        if (idx + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
        return argv[++idx];
    };

    // Pre-scan for -h / --help (skip values of value-taking flags so --prompt "--help" does not trigger help)
    bool show_help = false;
    auto flag_takes_val = [](const std::string &f) {
        return f == "--model" || f == "--tokens" || f == "--prompt" || f == "--prompt-file" ||
               f == "--raw-prompt" || f == "--eval-ppl" || f == "--dump-logp" || f == "--ref-logp" ||
               f == "--sustained-sec" || f == "--threads" || f == "--gen" || f == "--ctx" || f == "--sieve-k";
    };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (flag_takes_val(a)) { ++i; continue; }
        if (a == "-h" || a == "--help") show_help = true;
        else if (a == "--no-color") no_color = true;
        else if (a == "--no-banner") no_banner = true;
    }
    if (show_help) {
        nem::CliUi ui; ui.init(no_color, false);
        if (!no_banner) ui.print_banner();
        print_usage(argv[0]);
        return 0;
    }

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model") model_path = require_next(i, a);
        else if (a == "--tokens") { tokens_csv = require_next(i, a); has_prompt = false; }
        else if (a == "--prompt") { prompt_text = require_next(i, a); has_prompt = true; raw_prompt = false; }
        else if (a == "--prompt-file") { prompt_text = read_entire_file(require_next(i, a)); has_prompt = true; raw_prompt = false; }
        else if (a == "--raw-prompt") { prompt_text = require_next(i, a); has_prompt = true; raw_prompt = true; }
        else if (a == "--eval-ppl") eval_file = require_next(i, a);
        else if (a == "--dump-logp") dump_logp = require_next(i, a);
        else if (a == "--ref-logp") ref_logp = require_next(i, a);
        else if (a == "--eval-sieve-top1") eval_sieve_top1 = true;
        else if (a == "--chat") chat_mode = true;
        else if (a == "--dump-tokens") dump_tokens = true;
        else if (a == "--sustained-sec") sustained_sec = parse_int_arg("--sustained-sec", require_next(i, a), 1, 86400);
        else if (a == "--threads") threads = parse_int_arg("--threads", require_next(i, a), 1, 64);
        else if (a == "--gen") { gen_n = parse_int_arg("--gen", require_next(i, a), 1, 65536); gen_explicit = true; }
        else if (a == "--ctx") ctx_len = parse_int_arg("--ctx", require_next(i, a), 512, 65536);
        else if (a == "--exact-f32") veclut = false;
        else if (a == "--no-sieve") sieve = false;
        else if (a == "--sieve-k") sieve_k = parse_int_arg("--sieve-k", require_next(i, a), 1, 262144);
        else if (a == "--no-color") no_color = true;
        else if (a == "--no-banner") no_banner = true;
        else if (a == "--quiet") print_text = false;
        else throw std::invalid_argument("Unknown option: " + a + " (use --help)");
    }

    if (eval_sieve_top1 && !sieve) {
        throw std::invalid_argument("--eval-sieve-top1 cannot be combined with --no-sieve");
    }

    // P0.2: --eval-ppl requires full logits for valid PPL/KL (disable 1-bit Sieve unless explicitly testing top-1)
    if (!eval_file.empty() && sieve && !eval_sieve_top1) {
        std::fprintf(stderr, "[INFO] --eval-ppl requires full logits: automatically disabling 1-bit Sieve (--no-sieve).\n");
        sieve = false;
    }

    nem::CliUi ui;
    ui.init(no_color, !print_text);
    if (!no_banner) ui.print_banner();

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: model path not specified. Pass --model <path.gguf> or set LUTCORE_MODEL_PATH.\n\n");
        print_usage(argv[0]);
        return 1;
    }

    if (chat_mode && !gen_explicit) gen_n = 512;

    // Fail fast on malformed --tokens syntax before loading the model
    if (!chat_mode && eval_file.empty() && !has_prompt) {
        std::stringstream ss(tokens_csv);
        std::string item;
        std::size_t n_tok_items = 0;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                (void)parse_int_arg("--tokens", item.c_str(), 0, 2147483647);
                ++n_tok_items;
            }
        }
        if (n_tok_items == 0) throw std::invalid_argument("--tokens must contain at least one token ID");
    }

    const int eff_ctx = std::min(65536, std::max(ctx_len, gen_n + 512));

    auto run_with_runtime = [&](auto &rt) -> int {
        rt.sieve_k = sieve_k;
        const double t_ld0 = nem::now_ms();
        rt.load(model_path, veclut, sieve, threads, eff_ctx,
                [&](int cur, int tot) { ui.print_progress(cur, tot, (nem::now_ms() - t_ld0) / 1000.0); });
        const double load_s = (nem::now_ms() - t_ld0) / 1000.0;
        const bool is_maple = (rt.gguf.arch == "maple");
        const char *full_head_label = is_maple ? "Full Q4_K" : "Full Q8_0";
        const char *arch_tag = is_maple ? "MAPLE" : "NEMOTRON";

        double rss0 = 0, swp0 = 0;
        read_mem_mib(rss0, swp0);
        if (chat_mode && !no_banner) {
            const char *m_name = is_maple ? "Maple-Preview-20B-A1B" : "Ternary-Nemotron-30B-A3B";
            const char *m_arch = is_maple ? "(18 SWA-512 / 6 Global / 256E top-8)" : "(23M / 6A / 23E)";
            ui.print_ready_card(veclut ? "Vec-LUT 2b" : "Exact-FP32",
                                sieve ? "1-bit Sieve" : full_head_label,
                                load_s, rss0, swp0, threads, eff_ctx, gen_n,
                                read_pkg_temp_c(), read_cpu_mhz(), m_name, m_arch);
        } else {
            std::fprintf(stderr, "[MEM-POST-LOAD] RSS=%.1f MiB | VmSwap=%.1f MiB | T=%.1fC | MHz=%.0f\n",
                         rss0, swp0, read_pkg_temp_c(), read_cpu_mhz());
        }

        if (chat_mode) {
            run_chat_loop(rt, ui, gen_n);
            return 0;
        }

        if (!eval_file.empty()) {
            const std::string text = read_entire_file(eval_file);
            auto toks = rt.gguf.tokenizer.encode(text, false);
            const std::size_t total_toks = toks.size();
            if (gen_explicit && static_cast<int>(toks.size()) > gen_n + 1) {
                toks.resize(static_cast<std::size_t>(gen_n + 1));
                std::fprintf(stderr, "[INFO] --eval-ppl truncated to %d/%zu tokens via --gen.\n", gen_n, total_toks);
            }
            run_eval_ppl(rt, toks, dump_logp, ref_logp, veclut, sieve, eval_sieve_top1);
            return 0;
        }

        std::vector<int32_t> prompt_toks;
        if (has_prompt) {
            prompt_toks = raw_prompt
                ? rt.gguf.tokenizer.encode(prompt_text, true)
                : encode_chat_user_safe(rt.gguf.tokenizer, prompt_text, true, is_maple);
            if (dump_tokens) {
                std::fprintf(stderr, "[BPE %zu tok]: ", prompt_toks.size());
                for (std::size_t i = 0; i < prompt_toks.size(); ++i)
                    std::fprintf(stderr, "%d%s", prompt_toks[i], (i + 1 < prompt_toks.size() ? "," : "\n"));
            }
        } else {
            std::stringstream ss(tokens_csv);
            std::string item;
            while (std::getline(ss, item, ',')) {
                if (!item.empty()) {
                    prompt_toks.push_back(parse_int_arg("--tokens", item.c_str(), 0, rt.gguf.hp.vocab_size - 1));
                }
            }
        }
        if (prompt_toks.empty()) throw std::invalid_argument("Prompt cannot be empty");
        if (static_cast<int>(prompt_toks.size()) + gen_n > rt.max_seq) {
            throw std::invalid_argument("Prompt (" + std::to_string(prompt_toks.size()) + " tok) + --gen (" +
                                        std::to_string(gen_n) + ") exceeds --ctx (" + std::to_string(rt.max_seq) + ")");
        }

        if (sustained_sec > 0) {
            run_sustained(rt, prompt_toks, threads, sustained_sec, gen_n, veclut, sieve);
            return 0;
        }

        double T0 = read_pkg_temp_c();
        uint64_t th0 = read_throttle_count();

        const double t_pf0 = nem::now_ms();
        nem::StepProfile pf_prof{};
        int32_t next_id = 0;
        int pos = 0;
        if (prompt_toks.size() > 1) {
            const int n_pf = static_cast<int>(prompt_toks.size()) - 1;
            rt.step_prefill_batch(prompt_toks.data(), n_pf, pos, pf_prof);
            pos += n_pf;
        }
        next_id = rt.step_token(prompt_toks.back(), pos++, pf_prof, true);
        const double pf_s = (nem::now_ms() - t_pf0) / 1000.0;
        std::fprintf(stderr, "[PREFILL] %zu tok in %.2f s (%.2f tok/s)\n",
                     prompt_toks.size(), pf_s, (pf_s > 0 ? prompt_toks.size() / pf_s : 0.0));

        nem::StepProfile dec_prof{};
        std::vector<double> step_ms;
        step_ms.reserve(gen_n);

        if (print_text) std::printf("--- OUTPUT ---\n");
        for (int i = 0; i < gen_n; ++i) {
            if (print_text) {
                const std::string piece = rt.gguf.decode_token(next_id);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            if (next_id == rt.gguf.hp.eos_id) break;
            if (i + 1 == gen_n) break; // No need to run an extra forward pass whose output token is discarded
            nem::StepProfile sp{};
            next_id = rt.step_token(next_id, pos++, sp, true);
            dec_prof.mamba_ms += sp.mamba_ms;
            dec_prof.gqa_ms   += sp.gqa_ms;
            dec_prof.moe_ms   += sp.moe_ms;
            dec_prof.lm_ms    += sp.lm_ms;
            dec_prof.total_ms += sp.total_ms;
            step_ms.push_back(sp.total_ms);
        }
        if (print_text) std::printf("\n--- END ---\n");

        double T1 = read_pkg_temp_c();
        uint64_t th1 = read_throttle_count();
        double rss = 0, swp = 0;
        read_mem_mib(rss, swp);

        const int n_done = static_cast<int>(step_ms.size());
        if (n_done > 0) {
            std::vector<double> s = step_ms;
            std::sort(s.begin(), s.end());
            const double avg = dec_prof.total_ms / n_done;
            const double p50 = s[n_done / 2];
            const double best = s.front();
            std::printf("[%s %dT | %s | %s] %d tok | avg=%.1f ms (%.2f tok/s) | p50=%.1f ms (%.2f tok/s) | BEST=%.1f ms (%.2f tok/s)\n",
                        arch_tag, threads, veclut ? "Vec-LUT-2b" : "Exact-FP32", sieve ? "1bit-Sieve" : full_head_label,
                        n_done, avg, 1000.0 / avg, p50, 1000.0 / p50, best, 1000.0 / best);
            std::printf("  breakdown: mamba=%.1f + gqa=%.1f + moe=%.1f + lm=%.1f ms/tok | T %.1f->%.1fC | MHz=%.0f | dTh=%lu | RSS=%.1f MiB Swap=%.1f MiB\n",
                        dec_prof.mamba_ms / n_done, dec_prof.gqa_ms / n_done, dec_prof.moe_ms / n_done, dec_prof.lm_ms / n_done,
                        T0, T1, read_cpu_mhz(), static_cast<unsigned long>(th1 - th0), rss, swp);
        }
        return 0;
    };

    const std::string detected_arch = nem::GgufFile::peek_arch(model_path);
    if (detected_arch == "maple") {
        nem::MapleRuntime rt;
        return run_with_runtime(rt);
    }
    nem::NemotronRuntime rt;
    return run_with_runtime(rt);
} catch (const std::exception &e) {
    std::fprintf(stderr, "Error: %s\n", e.what());
    return 1;
}
}

# lutcore

![lutcore — A 30B model on a mini PC. No GPU. 15.39 tok/s avg vs llama.cpp 4.96 tok/s on Intel N100](assets/bg.jpeg)

[![CI](https://github.com/marcin-titkin/lutcore/actions/workflows/ci.yml/badge.svg)](https://github.com/marcin-titkin/lutcore/actions/workflows/ci.yml) · **Website:** [lutcorelab.vercel.app](https://lutcore.titkin.com/) · **License:** [GNU AGPL-3.0-or-later](LICENSE) · **Quickstart:** [QUICKSTART.md](QUICKSTART.md) · **Support:**[![Buy Me a Coffee](https://img.shields.io/badge/Buy_Me_a_Coffee-lutcore-FFDD00?logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/lutcore)

Native C++20 `Vec-LUT 2b` inference engine for **`Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF`** (`8.81 GiB`, 100% RAM-resident) and **`Maple-Preview-20B-A1B-GGUF`** (`5.49 GiB`, auto-dispatched from GGUF metadata) optimized for single-channel DDR4 **x86-64 CPUs with AVX2 + F16C** (tested on Intel N100 Gracemont). Zero third-party runtime dependencies.

> **New here?** See [QUICKSTART.md](QUICKSTART.md) or run the one-step installer:
> ```bash
> ./install.sh && lutcore --chat
> # or launch the built-in offline Web UI (PL/EN, BM25 RAG) + OpenAI-compatible API:
> lutcore --serve
> ```

## Author Benchmarks (Intel N100 / GMKtec NucBox G3, 1× DDR4-3200, 15.6 GiB RAM)

> *Measured by the author on 2026-12-23 against `llama.cpp` commit `e3473aa5c` using `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF`. Speeds below are decode-only (`tok/s`); the 150 s sustained run generated 1,870 tokens (`12.47 tok/s` wall-clock including prompt prefill across 120-tok windows).*

| Engine / Config | Cooling / Threads | `avg` (tok/s) | `p50` (tok/s) | `BEST` (tok/s) | `T` (°C) / `dTh` | `VmSwap` |
|---|---|---:|---:|---:|---|---:|
| `llama.cpp` (`e3473aa5c`, CPU `-ngl 0`, `-c 2048`) | `stock_closed` / `3T` | `4.96` | — | — | `N/A (stock_closed)` | — |
| `llama.cpp` (`e3473aa5c`, Vulkan `-ngl 99`) | `external_fan` / iGPU | `5.47` | — | — | `70→66` / `0` | — |
| `llama.cpp` (`e3473aa5c`, CPU `-ngl 0`) | `external_fan` / `4T` | `6.40` | — | — | `49→67` / `0` | — |
| **`lutcore` (150 s sustained, 1,870 tok)** | **`stock_closed` / `3T`** | **`15.39`** (`3.10×`) | **`15.82`** | **`17.50`** | **`68→86` / `0`** | **`0.0 MiB`** |
| **`lutcore` Opt #4 (tile-balanced MoE)** | **`external_fan` / `3T`** | **`17.09–17.39`** | **`17.13–17.55`** | **`18.17`** | **`53→72` / `0`** | **`0.0 MiB`** |

- **Parity vs `--exact-f32` (`N = 64 tok/domain`, EN + C++20 CODE):** `PPL_ratio = 0.9998` (EN) / `0.9897` (CODE), `D_KL = 0.013–0.014`, **`0/128` lost top-1** from `1-bit Sieve` *(Note: `--exact-f32` uses exact FP32 `Q2_0` GEMV with FP16 SSM state and Q8_0 router/`lm_head`)*.
- **Long Context (`1,196-tok` Needle-in-a-Haystack):** **PASS** (exact code recall, `pp = 17.26 tok/s`, decode `15.01 tok/s` p50 at `pos = 1,196`).
- **Qwen3-0.6B Embeddings (`bitnet-embeddings-0.6b-bf16-i2_s.gguf`, 3T):** `0.08 s` load, `+250 MiB` RSS (`Swap = 0.0 MiB`), **`137.2 tok/s`** prefill (`1.87 s` / 256-tok chunk), Golden Test `cos = 0.999115` vs exact W1.58A8 reference.

### Benchmark Methodology (Reproducibility)
- **Hardware & OS:** GMKtec NucBox G3 (Intel N100, 4C/4T Gracemont, 6W PL1 sustained TDP, AVX2 + F16C, no AVX-512), 1×16 GiB DDR4-3200 single-channel (`20.92 GB/s` STREAM Read), Ubuntu 24.04 Linux (`kernel 7.0.0`), GCC 13.3 (`-O3 -std=c++20 -march=x86-64-v3 -mf16c -fopenmp`).
- **Model file & thermal state:** `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf` (exact same file for both engines; `VmSwap = 0.0 MiB` verified via `/proc/self/status`). The 150 s `stock_closed` run measures steady-state 6W PL1 thermal equilibrium (`68→86 °C`, `0` throttle events); `external_fan` runs start from a cooled package (`53 °C`).
- **`lutcore` command (`3.10×` baseline, `stock_closed`):**
  ```bash
  OMP_PROC_BIND=true OMP_WAIT_POLICY=ACTIVE ./lutcore \
    --model Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf \
    --sustained-sec 150 --threads 3 --gen 120 --ctx 2048
  ```
- **`llama.cpp` baseline (`commit e3473aa5c`, default Release CMake build, CPU `-ngl 0`, FlashAttention off / default):**
  ```bash
  llama-cli -m Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf \
    -t 3 -ngl 0 -c 2048 -n 120 --temp 0 --no-warmup -p "<same prompt>"
  ```
- **Metric definition:** Decode-only `tok/s` excludes prompt prefill; wall-clock sustained throughput (`1,870 tok / 150 s = 12.47 tok/s`) includes repeated prompt prefill across 120-token windows. Package temperature (`x86_pkg_temp`) and throttle counter (`package_throttle_count`) are sampled before and after each run.

## Architecture & Key Optimizations
- **Two ternary MoE architectures + Qwen3-0.6B embeddings (auto-dispatched)**: 52-layer hybrid `nemotron_h_moe` (23 Mamba-2 SSM `FP16` state via hardware `F16C` + 6 GQA NoPE + 23 MoE `Top-6/128`), 24-layer `maple` (`18 SWA-512 + 6 Global | 256E top-8`) with atomic `.lutp` shader-cache, and `Qwen3EmbedRuntime` (`I2_S` 1.58-bit W1.58A8 + `Q4_K`/`Q8_0`/`Q6_K`/`F16`/`BF16` with optional `SubLN` and `QK-Norm`).
- **`Vec-LUT 2b` (32-row YMM `vpshufb`, `g=64`, 6-bit `vpaddb`)**: pre-biased `uint8` LUT (`0 vpxor` in hot loop, `0 vpextrb`), `_mm_prefetch`, `~97%` of 3T DDR4 bandwidth roof.
- **1-team OpenMP fusion**: tile-balanced MoE (`464` UP / `84` DOWN tiles → `~0.6%` imbalance: `155/155/154` tiles on 3T) + single-team Mamba-2 (`18.0 ms/tok`).
- **1-bit `lm_head` Sieve + full sampling**: cuts `lm_head` DDR4 traffic from `374 MB` to `44.6 MB/tok` (`3.6 ms/tok`), while supporting `temperature`, `top_k`, `top_p`, `min_p`, `seed`, and `repeat_penalty` directly over active Sieve candidates with zero speed loss (`temp == 0` uses a deterministic argmax fast-path; note that with the 1-bit Sieve active, the effective candidate ceiling is `top_k ≤ 1024`).
- **Zero-swap loader (`VmSwap = 0.0 MiB`)**: parallel 128-expert packing + `madvise`/`posix_fadvise(POSIX_FADV_DONTNEED)` evicts raw GGUF page cache during load (`~10.6 s`).
- **Built-in GPT-2 / Qwen2 byte-level BPE tokenizer**: `--chat`, `--prompt`, `--prompt-file`, `--ctx`, `--eval-ppl`, `--sustained-sec`, `--temp`, `--top-p`, `--top-k`, `--min-p`, `--seed`, `--repeat-penalty`, `--no-think`, `--embed-model`, `--embed-test`.
- **Zero-dependency HTTP server & offline Web UI (`--serve`)**: built-in local Web UI ([src/web_ui.html](src/web_ui.html) embedded at build time into `src/web_ui.hpp`; PL/EN, Dark/Light, Hybrid BM25 + RRF RAG with `IndexedDB` vector cache and non-blocking background indexing, PDF via `poppler-utils` + DOCX/TXT/MD), OpenAI-compatible `POST /v1/chat/completions` (JSON & SSE), `POST /v1/embeddings`, `GET /v1/models`, `GET /health`, Host/Origin DNS-rebinding protection, and optional Bearer `--api-key`.

## Build, Test & Verify ISA
```bash
make clean && make test && make test-asan && make check-isa
```

## Usage
```bash
export LUTCORE_MODEL_PATH=/path/to/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf
# or Maple-Preview-20B-A1B-GGUF.gguf

# Interactive chat (3T PASSIVE keeps CPU cool while typing)
OMP_PROC_BIND=true OMP_WAIT_POLICY=PASSIVE ./lutcore --chat --threads 3 --gen 512

# Offline Web UI (PL/EN, Hybrid BM25 + RRF RAG) & OpenAI-compatible HTTP API (localhost:8080)
./lutcore --model "$LUTCORE_MODEL_PATH" --serve --port 8080 --threads 3 --ctx 4096
# Optional Bearer auth & explicit extra hostnames (DNS-rebinding protection enabled by default):
# ./lutcore --serve --host 127.0.0.1 --port 8080 --api-key "secret" --allowed-host mybox.local
# Security note: do NOT expose `--host 0.0.0.0` on an untrusted LAN/WAN without `--api-key` and a
# TLS reverse proxy (HTTP is plaintext; `GET /` serves the static UI shell before auth, while all
# data endpoints `/health`, `/v1/*` enforce Bearer auth whenever `--api-key` is set).

# Single prompt with custom context length
OMP_PROC_BIND=true OMP_WAIT_POLICY=ACTIVE ./lutcore \
  --model "$LUTCORE_MODEL_PATH" --prompt "Write a Python merge_intervals function." \
  --threads 3 --gen 256 --ctx 2048

# Sustained thermal benchmark (150 s)
OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=ACTIVE ./lutcore \
  --sustained-sec 150 --threads 3 --gen 120
```

> **Thread tuning note (`--threads`):** `Vec-LUT 2b` is memory-bandwidth-bound. The default `--threads 3` is tuned for 4C/4T CPUs (like Intel N100); on wider CPUs with SMT/Hyper-Threading, set `--threads` to your **physical core count** (half the hardware threads, e.g. `--threads 8` on an 8C/16T Ryzen) with `OMP_PROC_BIND=true OMP_PLACES=cores`. Using all SMT threads typically reduces throughput due to L3/memory-controller contention.

## Website

The project site lives in [`website/`](website): English at the root, Polish under `/pl/`. It is static and needs only Node.js 18+ to build:

```bash
node website/build.mjs                                   # writes website/dist
python3 -m http.server 4173 --directory website/dist     # preview at http://localhost:4173
SITE_URL=https://example.com/ node website/build.mjs     # adds canonical and hreflang tags, social images and a sitemap
```

[`vercel.json`](vercel.json) deploys the site on Vercel: import the repository and keep the default settings. Every push to `main` then updates the site.

Page text and FAQ entries are in `website/src/en.mjs` and `website/src/pl.mjs`; benchmark numbers are in `website/src/data.mjs`.

## License

**Engine License:** Licensed under **GNU AGPL-3.0-or-later** (see [LICENSE](LICENSE)). Any derivative work, redistribution, or network service/API powered by this engine must release its complete corresponding source code under AGPL-3.0. Commercial licensing is available upon request.

**Model Weights:** The `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF` weights downloaded from HuggingFace are not part of this repository and are governed by their respective upstream model license.

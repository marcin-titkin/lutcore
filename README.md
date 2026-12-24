# lutcore

![lutcore — A 30B model on a mini PC. No GPU. 15.39 tok/s avg vs llama.cpp 4.96 tok/s on Intel N100](assets/bg.jpeg)

[![CI](https://github.com/marcin-titkin/lutcore/actions/workflows/ci.yml/badge.svg)](https://github.com/marcin-titkin/lutcore/actions/workflows/ci.yml) · **Website:** [lutcorelab.vercel.app](https://lutcorelab.vercel.app/) · **License:** [GNU AGPL-3.0-or-later](LICENSE) · **Quickstart:** [QUICKSTART.md](QUICKSTART.md) · **Support:**[![Buy Me a Coffee](https://img.shields.io/badge/Buy_Me_a_Coffee-lutcore-FFDD00?logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/lutcore)

Native C++20 `Vec-LUT 2b` inference engine for **`Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF`** (`8.81 GiB`, 100% RAM-resident) optimized for single-channel DDR4 **x86-64 CPUs with AVX2 + F16C** (tested on Intel N100 Gracemont). Zero third-party runtime dependencies.

> **New here?** See [QUICKSTART.md](QUICKSTART.md) or run the one-step installer:
> ```bash
> ./install.sh && lutcore --chat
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
- **Output fidelity vs `llama.cpp` (`e3473aa5c`, EN + PL):** factual hallucinations and Polish inflection errors appear identically in upstream `llama.cpp` on the same GGUF, confirming they come from the 1.58-bit weights rather than `lutcore` (details in [`benchmarks/README.md`](benchmarks/README.md)).
- **Long Context (`1,196-tok` Needle-in-a-Haystack):** **PASS** (exact code recall, `pp = 17.26 tok/s`, decode `15.01 tok/s` p50 at `pos = 1,196`).
- **Reproduce & full results:** see [`RESULTS.md`](RESULTS.md), [`benchmarks/`](benchmarks), and [`benchmarks/logs/stock_closed_3T_150s.txt`](benchmarks/logs/stock_closed_3T_150s.txt).

## Architecture & Key Optimizations
- **52-layer hybrid `nemotron_h_moe`**: 23 Mamba-2 SSM (`FP16` state via hardware `F16C`) + 6 GQA (NoPE) + 23 MoE (`Top-6/128` + 1 shared `3712` split into `2×1856` → 8 equal jobs, `ReLU²`).
- **`Vec-LUT 2b` (32-row YMM `vpshufb`, `g=64`)**: pre-biased `uint8` LUT (`0 vpxor` in hot loop, `0 vpextrb`), `_mm_prefetch`, `~97%` of 3T DDR4 bandwidth roof.
- **1-team OpenMP fusion**: tile-balanced MoE (`464` UP / `84` DOWN tiles → `~0.6%` imbalance: `155/155/154` tiles on 3T) + single-team Mamba-2 (`18.0 ms/tok`).
- **1-bit `lm_head` Sieve**: cuts `lm_head` DDR4 traffic from `374 MB` to `44.6 MB/tok` (`3.6 ms/tok`).
- **Zero-swap loader (`VmSwap = 0.0 MiB`)**: parallel 128-expert packing + `madvise`/`posix_fadvise(POSIX_FADV_DONTNEED)` evicts raw GGUF page cache during load (`~10.6 s`).
- **Built-in GPT-2 byte-level BPE tokenizer**: `--chat`, `--prompt`, `--prompt-file`, `--ctx`, `--eval-ppl`, `--sustained-sec`.

## Build, Test & Verify ISA
```bash
make clean && make test && make check-isa
```

## Usage
```bash
export LUTCORE_MODEL_PATH=/path/to/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf

# Interactive chat (3T PASSIVE keeps CPU cool while typing)
OMP_PROC_BIND=true OMP_WAIT_POLICY=PASSIVE ./lutcore --chat --threads 3 --gen 512

# Single prompt with custom context length
OMP_PROC_BIND=true OMP_WAIT_POLICY=ACTIVE ./lutcore \
  --model "$LUTCORE_MODEL_PATH" --prompt "Write a Python merge_intervals function." \
  --threads 3 --gen 256 --ctx 2048

# Sustained thermal benchmark (150 s)
OMP_PROC_BIND=true OMP_WAIT_POLICY=ACTIVE ./lutcore \
  --sustained-sec 150 --threads 3 --gen 120
```

<p align="center">
  <img src="assets/cli-screenshot.png" alt="lutcore interactive CLI chat running Ternary-Nemotron-30B-A3B at 16.51-16.86 tok/s, 64-65 C, 8.93 GiB RAM, 0.0 MiB Swap" width="560">
</p>

## Website

The project site lives in [`website/`](website): English at the root, Polish under `/pl/`. It is static and needs only Node.js 18+ to build:

```bash
node website/build.mjs                                   # writes website/dist
python3 -m http.server 4173 --directory website/dist     # preview at http://localhost:4173
SITE_URL=https://example.com/ node website/build.mjs     # adds canonical and hreflang tags, social images and a sitemap
```

[`vercel.json`](vercel.json) deploys the site on Vercel: import the repository and keep the default settings. Every push to `main` then updates the site.

Page text and FAQ entries are in `website/src/en.mjs` and `website/src/pl.mjs`; benchmark numbers are in `website/src/data.mjs`.

## Support

`lutcore` is built and maintained independently by one developer — from SIMD kernels and GGUF hardening to benchmarks, tests, and documentation. If it helps you run a 30B model locally on modest hardware and you'd like to support further work, you can buy me a coffee here:

[![Buy Me a Coffee](https://img.shields.io/badge/Buy_Me_a_Coffee-lutcore-FFDD00?logo=buy-me-a-coffee&logoColor=000000)](https://buymeacoffee.com/lutcore)

*(For bug reports, benchmark results on other CPUs, or commercial licensing inquiries, please open a GitHub issue.)*

## License

**Engine License:** Licensed under **GNU AGPL-3.0-or-later** (see [LICENSE](LICENSE)). Any derivative work, redistribution, or network service/API powered by this engine must release its complete corresponding source code under AGPL-3.0. Commercial licensing is available upon request.

**Model Weights:** The `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF` weights downloaded from HuggingFace are not part of this repository and are governed by their respective upstream model license.

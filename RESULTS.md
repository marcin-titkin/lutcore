# RESULTS.md — `lutcore` Author Measurement Ledger

Every number in this file carries an explicit **status** (`measured`, `THROTTLED`, `falsified`, or `unmeasured`) and applies solely to **`Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF`** (`8.81 GiB`, 52 layers: 23 Mamba-2 + 6 GQA + 23 MoE). Units: decimal `MB = 10^6 B`, `GB/s = 10^9 B/s`, binary `MiB` / `GiB` for RSS and swap.

---

## 1. Test Environment & Measurement Hygiene

| Parameter | Value |
|---|---|
| **Host / CPU** | GMKtec NucBox G3 — Intel N100 (4C/4T Gracemont, no SMT, AVX2 + FMA3 + F16C + BMI2; 700–3400 MHz) |
| **Caches** | L1d: `4 × 32 KiB`, L1i: `4 × 64 KiB`, L2: `2 MiB`, L3: `6 MiB` |
| **RAM / Swap** | `15,729 MiB` single-channel DDR4-3200 (`VmSwap = 0.0 MiB` on `3T` process runs) |
| **Kernel** | `Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC x86_64` |
| **Compiler** | `g++ (Ubuntu 13.3.0) 13.3.0` (`-std=c++20 -O3 -fopenmp`; public builds target `-march=x86-64-v3 -mf16c`) |
| **Power Limits** | RAPL `PL1 = 10 W`, `PL2 = 15 W` (`energy_uj` unreadable as non-root → `mJ/tok` is `unmeasured`) |
| **DDR4 Roof (`STREAM AVX2`, 4T ACTIVE, 80 MB/arr)** | Copy `best = 21.34 GB/s` (`p50 = 20.15 GB/s`); Triad `best = 20.66 GB/s` (`measured`, `Δth = 0`) |
| **Cooling Profiles** | `stock_closed` (sealed factory chassis, no extra fan) vs `external_fan` (diagnostic runs) |
| **Reference Baseline** | `llama.cpp` commit `e3473aa5c` (same GGUF file) |

---

## 2. Full 52-Layer Optimization Progression

All `lutcore` runs use `Vec-LUT 2b (g=64)` + `1-bit lm_head Sieve (Top-1024)` + `Top-6/128` native MoE routing unless noted. Speeds are **decode-only (`tok/s`)**.

| Engine / Revision | Mode / Cooling | `avg` (tok/s) | `p50` (tok/s) | `BEST` (tok/s) | `ms/tok` (`mamba / gqa / moe / lm`) | `T` (°C) / `dTh` | `VmRSS` / `VmSwap` | Status |
|---|---|---:|---:|---:|---|---|---|---|
| `llama.cpp` (`e3473aa5c`, Vulkan `-ngl 99`) | iGPU `tg32` (`external_fan`) | `5.47` | — | — | `182.8` total (`pp64 = 7.29 tok/s`) | `70→66` / `0` | — | `measured` |
| `llama.cpp` (`e3473aa5c`, CPU `-ngl 0`) | `3T` `--poll 50` (`external_fan`) | `5.70` | — | — | `175.4` total (`6.93 GB/s`) | `49→67` / `0` | — | `measured` |
| `llama.cpp` (`e3473aa5c`, CPU `-ngl 0`) | `4T` `--poll 50` (`external_fan`) | `6.40` | — | — | `156.3` total (`7.78 GB/s`) | `49→67` / `0` | — | `measured` |
| `llama.cpp` (`e3473aa5c`, CPU `-ngl 0`, `-c 2048`, `-st`) | `3T` (`stock_closed`) | `4.96` | — | — | `201.5` total (`pp15 = 6.97 tok/s`) | `N/A` | — | `measured` |
| `lutcore` v0 (`FP32` SSM) | `3T ACTIVE` (`gen 64`, `external_fan`) | `9.14` | `9.92` | `11.33` | `38.6 / 6.9 / 58.4 / 4.7` | `60→65` / `0` | `8.63 GiB` / `0.0 MiB` | `measured` |
| Opt #1 (AVX2 LUT + `FP16` SSM + `Q8_0` router + 0-alloc) | `3T ACTIVE` (`gen 120`, `external_fan`) | `12.41` | `13.37` | `16.10` | `26.1 / 4.1 / 45.2 / 4.6` | `55→64` / `0` | `8.58 GiB` / `0.0 MiB` | `measured` |
| Opt #1 | `4T ACTIVE` (`gen 120`, `external_fan`) | `10.77` | `11.71` | `14.71` | `31.9 / 5.6 / 49.5 / 5.1` | `61→68` / `0` | `8.58 GiB` / `0.0 MiB` | `measured` |
| Opt #2 (0 `vpxor` + prefetch + `8×1856` 1-team MoE) | `3T ACTIVE` (`gen 120`, `external_fan`) | `12.76` | `13.20` | `16.37` | `25.2 / 4.2 / 43.5 / 4.6` | `49→61` / `0` | `8.58 GiB` / `0.0 MiB` | `measured` |
| Opt #2 (parallel pack `11.61 s`) | `4T ACTIVE` (`gen 120`, `external_fan`) | `11.84` | `13.95` | `18.78` | `29.9 / 5.3 / 43.7 / 4.7` | `53→63` / `0` | `8.58 GiB` / `0.2 MiB` | `measured` |
| **`lutcore` 150 s sustained (`posix_fadvise`, 1,870 tok)** | **`3T ACTIVE` (`stock_closed`)** | **`15.39`** | **`15.82`** | **`17.50`** | **`20.8 / 3.5 / 36.7 / 3.8`** | **`68→86 (max 87)` / `0`** | **`8.58 GiB` / `0.0 MiB`** | **`measured`** |
| Opt #3 (Mamba-2 1-team fusion) | `3T ACTIVE` (`stock_closed` warm) | `15.63` | `16.03` | `17.42` | `19.4 / 3.4 / 36.4 / 3.8` | `79→86` / `278` | `8.58 GiB` / `0.0 MiB` | `THROTTLED` |
| **Opt #4 (tile-balanced MoE: 464 UP / 84 DOWN)** | **`3T ACTIVE` (`gen 120`, `external_fan`)** | **`17.09–17.39`** | **`17.13–17.55`** | **`18.17`** | **`18.0–18.2 / 3.2 / 32.3–32.5 / 3.6`** | **`53→72` / `0`** | **`8.58 GiB` / `0.0 MiB`** | **`measured`** |

- **Raw sustained log:** [`benchmarks/logs/stock_closed_3T_150s.txt`](benchmarks/logs/stock_closed_3T_150s.txt) (`1,870 tok` in `150.1 s` → `12.47 tok/s` wall-clock including prompt prefill across 120-tok windows; `p99 = 99.1 ms`, `minMHz = 2600`, `dTh = 0`).
- **Key single-change win (`posix_fadvise`):** evicting the `8.8 GiB` raw GGUF page cache during load eliminated `kswapd` pressure (`VmSwap = 0.0 MiB`), cutting `mamba` from `25.2 → 20.8 ms` and `moe` from `43.5 → 36.7 ms`.
- **Opt #4 follow-up clean run (`Top-6` default):** `17.48 tok/s avg`, `17.63 p50`, `18.14 BEST` (`mamba 18.2 + gqa 2.9 + moe 32.4 + lm 3.5 ms`, `pp29 = 18.82 tok/s`, `external_fan`, `dTh = 0`, `VmSwap = 0.0 MiB`).

---

## 3. Single-Layer `Vec-LUT 2b` Kernel Fidelity & Throughput

| Tensor (`M × K`) | Fidelity vs Exact `Q2_0` | Threads | `p50` (ms) | `GB/s` | `T` (°C) | `dTh` | `VmSwap` | Status |
|---|---|---|---:|---:|---|---:|---:|---|
| `blk.1.ffn_up_exps` (`1856×2688`) | `SNR 42.62 dB`, `cos 0.999973`, `max_abs 0.0166` | `4T ACTIVE` | `0.083` | `19.01` | `83→86` | `0` | `0.0 MiB` | `measured` |
| `blk.1.ffn_down_exps` (`2688×1856`) | `SNR 42.70 dB`, `cos 0.999973`, `max_abs 0.0168` | `3T ACTIVE` | `0.094` | `17.81` | `81→84` | `0` | `0.0 MiB` | `measured` |
| `blk.1.ffn_down_exps` (`2688×1856`) | `SNR 42.70 dB`, `cos 0.999973`, `max_abs 0.0168` | `4T ACTIVE` | `0.076` | `19.63` | `83→86` | `0` | `0.0 MiB` | `measured` |

*(Reproducible model-free unit test `make test` additionally verifies `SNR = 42.91 dB`, `cos = 0.999974`, bit-exact `1T` vs `3T` determinism, and a 3-layer synthetic mini-GGUF integration test.)*

---

## 4. Parity, Fidelity vs `llama.cpp`, and Functional Tests

### 4.1 `Vec-LUT 2b` vs `--exact-f32` (`N = 64 tok/domain`, `3T ACTIVE`, `external_fan`, `dTh = 0`)

| Domain | `--exact-f32` PPL | `Vec-LUT 2b` Full-`Q8_0` PPL | `PPL_ratio` | `D_KL` | `top-1` vs `--exact-f32` | `1-bit Sieve` lost `top-1` |
|---|---:|---:|---:|---:|---:|---:|
| `EN` (tech prose) | `156.8615` | `156.8218` | **`0.99975`** | `0.013907` | `85.94%` (`55/64`) | **`0/64`** |
| `CODE` (C++20) | `23.9564` | `23.7096` | **`0.98970`** | `0.013024` | `98.44%` (`63/64`) | **`0/64`** |

*Note:* `--exact-f32` runs exact FP32 `Q2_0` GEMV with FP16 SSM state and `Q8_0` router/`lm_head`. It isolates `Vec-LUT 2b` and `1-bit Sieve` approximation error; it does not compare against full-precision upstream weights.

### 4.2 Side-by-Side Output Check vs Upstream `llama.cpp` (`e3473aa5c`, `3T`, `-c 2048`, `--temp 0`, `stock_closed`)

| Prompt | Upstream `llama.cpp` (`4.96 tok/s`) | Conclusion |
|---|---|---|
| `who is prof Andrzej Dragan` (EN) | Describes him as a *"Polish mathematician"* (*algebraic topology and algebraic geometry*) at the University of Warsaw. | Same factual error as `lutcore` — intrinsic to the 1.58-bit weights. |
| `Kim jest prof Andrzej Dragan` (PL) | Outputs *"polski naukielak"* (English philology at Jagiellonian University in Kraków) with broken Polish inflection. | Same hallucination/inflection errors as `lutcore` — not caused by the engine. |

### 4.3 Functional Smoke Tests

- **Long Context (`1,196-tok` Needle-in-a-Haystack):** **PASS** — recalled `ALPHA-7942-DELTA` exactly (`pp = 17.26 tok/s`, `69.30 s`; decode `14.88 avg / 15.01 p50 / 15.22 BEST`, `mamba 19.3 + gqa 9.5 + moe 34.3 + lm 3.7 ms`, `T 59→72 °C`, `dTh = 0`, `VmSwap = 0.0 MiB`).
- **Python Coding (`merge_intervals`):** **4/4 assertions PASS** (empty list, overlapping, touching, unsorted/nested; decode `p50 = 16.45 tok/s`, `BEST = 18.20 tok/s`, `dTh = 0`, `VmSwap = 0.0 MiB`).

---

## 5. Falsified (Reverted) Experiments

| Experiment | Measured Speed | Quality Gate (`PPL_ratio ≤ 1.03`) | Status / Reason |
|---|---|---|---|
| `INT8` SSM state (per-row `128 B + 4 B` vs `F16C` `FP16`) | `16.20` vs `17.39 tok/s` (`mamba +2.8 ms/tok`) | `EN PPL_ratio = 1.0469` (**FAIL**) | `falsified` — 2-pass `amax` repack loses to 1-pass `F16C` |
| `--topk 5` MoE (vs native `Top-6`) | `18.47` vs `17.48 tok/s` (`+5.7%`, `moe 29.1 ms`) | `EN 1.0526 / CODE 1.0665` (**FAIL**) | `falsified` — not lossless (`top-1`: `82.8%` EN / `92.2%` CODE) |
| `--topk 4` MoE (vs native `Top-6`) | `20.37` vs `17.48 tok/s` (`+16.5%`, `moe 24.5 ms`) | `EN 1.1666 / CODE 1.1810` (**FAIL**) | `falsified` — severe degradation (`top-1`: `68.8%` EN) |
| Suffix / N-gram speculative decoding (`bs=2..4`, `L≥4`) | `11.66` vs `15.12 tok/s` (`47.0%` accept, `moe +11.8 ms/tok`) | exact (lossless) | `falsified` — batch `B=4` activates ~18–20 unique MoE experts instead of 6 |

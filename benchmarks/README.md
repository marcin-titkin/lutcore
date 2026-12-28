# Benchmarks

This directory contains the reproducible sustained benchmark script and raw author logs backing the numbers in the top-level [README.md](../README.md).

## Reproduce the Sustained Run

Build `lutcore` and run a 150-second sustained decode benchmark (3 threads, active spin):

```bash
make clean && make lutcore
export LUTCORE_MODEL_PATH=/path/to/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf
./benchmarks/run_sustained.sh --cooling stock_closed --duration 150 --threads 3 --gen 120
```

Options:
- `--cooling <label>` — label recorded in the log header (e.g. `stock_closed`, `external_fan`)
- `--duration <sec>` — total wall-clock run duration (default: `150`)
- `--threads <N>` — OpenMP thread count (default: `3`, recommended for 4C/4T N100; on wider CPUs with SMT/HT, use your **physical core count** — e.g. `--threads 8` on 8C/16T — as SMT threads contend for memory bandwidth)
- `--gen <tok>` — decode window size before resetting state (default: `120`)
- `--model <path>` — path to GGUF file (defaults to `$LUTCORE_MODEL_PATH`)
- `--out <file>` — output log file path

For fair comparison, close heavy background apps (browsers, Electron apps) and check that `dTh=0` (no thermal throttling) and `Swap=0.0 MiB` in the final summary line.

## Raw Author Logs

- [`logs/stock_closed_3T_150s.txt`](logs/stock_closed_3T_150s.txt) — 150 s sustained run on Intel N100 (GMKtec NucBox G3, closed stock chassis, 3T ACTIVE): `1870 tok in 150.1 s`, `avg=15.39 tok/s`, `p50=15.82 tok/s`, `BEST=17.50 tok/s`, `T 68.0->86.0C (max 87.0C)`, `dTh=0`, `RSS=8790.3 MiB`, `Swap=0.0 MiB`.

## Community Reports

Independent sustained runs produced with `./benchmarks/run_sustained.sh` are welcome as results-only PRs adding raw logs under `benchmarks/logs/`.

## Parity / Quality Verification (Author Results, 2026-12-23)

All quality checks below were measured on `Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF` (`3T ACTIVE`, `dTh=0`, `VmSwap=0.0 MiB`).

### 1. `Vec-LUT 2b` vs `--exact-f32` (`N = 64 tok/domain`)

| Domain | `--exact-f32` PPL | `Vec-LUT 2b` Full-`Q8_0` PPL | `PPL_ratio` | `D_KL` | `top-1` vs `--exact-f32` | `1-bit Sieve` lost `top-1` |
|---|---:|---:|---:|---:|---:|---:|
| `EN` (tech prose) | `156.8615` | `156.8218` | **`0.99975`** | `0.013907` | `85.94%` (`55/64`) | **`0/64`** |
| `CODE` (C++20) | `23.9564` | `23.7096` | **`0.98970`** | `0.013024` | `98.44%` (`63/64`) | **`0/64`** |

- **`0/128` lost `top-1`** from the `1-bit lm_head` Sieve (`Top-1024`) relative to full `Q8_0` logits.
- *Caveat:* `--exact-f32` uses exact FP32 `Q2_0` GEMV with FP16 SSM state and `Q8_0` router/`lm_head` (it isolates `Vec-LUT 2b` and Sieve error rather than comparing against full-precision upstream weights).

### 2. Errors Come from the 1.58-bit Weights — Side-by-Side vs `llama.cpp`

To verify that factual hallucinations and Polish inflection mistakes are intrinsic to the upstream ternary weights rather than `lutcore`, the same GGUF file was run in upstream `llama.cpp` (`e3473aa5c`, CPU `-ngl 0`, `3T`, `-c 2048`, `--temp 0`, `stock_closed`):

| Prompt | `llama.cpp` (`4.96 tok/s`) | Conclusion |
|---|---|---|
| `who is prof Andrzej Dragan` (EN) | Describes him as a *"Polish mathematician"* in *"algebraic topology and algebraic geometry"* at the University of Warsaw. | Same factual confusion as `lutcore` — caused by the 1.58-bit weights. |
| `Kim jest prof Andrzej Dragan` (PL) | Produces *"polski naukielak"* (English philology at Jagiellonian University in Kraków) with broken Polish inflection. | Same hallucination and inflection issues as `lutcore` — not caused by `Vec-LUT 2b` or Sieve. |

### 3. Functional Smoke Tests

- **Long Context (`1,196-tok` Needle-in-a-Haystack):** **PASS** — recalled hidden code `ALPHA-7942-DELTA` exactly (`pp = 17.26 tok/s`, decode `14.88 avg / 15.01 p50 / 15.22 BEST` at `pos = 1,196`, `T 59→72°C`, `dTh=0`, `VmSwap=0.0 MiB`).
- **Python Coding (`merge_intervals`):** **4/4 assertions PASS** (empty list, overlapping, touching, unsorted/nested; decode `p50 = 16.45 tok/s`, `BEST = 18.20 tok/s`).

### 4. Rejected (Falsified) Optimizations

Lossy shortcuts were tested with the same parity harness and **reverted** because they failed either the lossless gate (`PPL_ratio <= 1.03`) or speed:

| Experiment | Speed Impact | `EN` `PPL_ratio` | Decision |
|---|---|---:|---|
| `INT8` SSM state (vs hardware `F16C` `FP16`) | `16.20` vs `17.39 tok/s` (`mamba +2.8 ms/tok`) | `1.0469` (FAIL) | **Reverted** |
| `--topk 5` MoE (vs native `Top-6`) | `18.47` vs `17.48 tok/s` (`+5.7%`) | `1.0526` (FAIL) | **Reverted** |
| `--topk 4` MoE (vs native `Top-6`) | `20.37` vs `17.48 tok/s` (`+16.5%`) | `1.1666` (FAIL) | **Reverted** |
| Suffix/N-gram speculative decoding (`bs=2..4`) | `11.66` vs `15.12 tok/s` (`moe +11.8 ms/tok`) | — (exact) | **Reverted** |

### Reproduce Parity Checks

Parity checks use the built-in `--eval-ppl`, `--dump-logp`, `--ref-logp`, and `--eval-sieve-top1` flags:

```bash
# 1. Dump reference log-probabilities (full logits, 1-bit Sieve disabled automatically)
./lutcore --model "$LUTCORE_MODEL_PATH" --eval-ppl en_tech.txt \
  --exact-f32 --dump-logp ref_en.bin --threads 3 --ctx 2048

# 2. Evaluate Vec-LUT 2b parity (full logits, forces --no-sieve for valid PPL / KL)
./lutcore --model "$LUTCORE_MODEL_PATH" --eval-ppl en_tech.txt \
  --ref-logp ref_en.bin --threads 3 --ctx 2048

# 3. Verify 1-bit Sieve top-1 retention against reference
./lutcore --model "$LUTCORE_MODEL_PATH" --eval-ppl en_tech.txt \
  --eval-sieve-top1 --ref-logp ref_en.bin --threads 3 --ctx 2048
```

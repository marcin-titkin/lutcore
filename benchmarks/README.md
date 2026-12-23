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
- `--threads <N>` — OpenMP thread count (default: `3`, recommended for 4-core N100)
- `--gen <tok>` — decode window size before resetting state (default: `120`)
- `--model <path>` — path to GGUF file (defaults to `$LUTCORE_MODEL_PATH`)
- `--out <file>` — output log file path

For fair comparison, close heavy background apps (browsers, Electron apps) and check that `dTh=0` (no thermal throttling) and `Swap=0.0 MiB` in the final summary line.

## Raw Author Logs

- [`logs/stock_closed_3T_150s.txt`](logs/stock_closed_3T_150s.txt) — 150 s sustained run on Intel N100 (GMKtec NucBox G3, closed stock chassis, 3T ACTIVE): `1870 tok in 150.1 s`, `avg=15.39 tok/s`, `p50=15.82 tok/s`, `BEST=17.50 tok/s`, `T 68.0->86.0C (max 87.0C)`, `dTh=0`, `RSS=8790.3 MiB`, `Swap=0.0 MiB`.

## Parity / Quality Evaluation

Parity checks in the README use the built-in `--eval-ppl`, `--dump-logp`, `--ref-logp`, and `--eval-sieve-top1` flags:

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

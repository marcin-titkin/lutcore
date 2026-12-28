#!/usr/bin/env bash
# Copyright (c) 2026 Marcin Titkin
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Reproducible sustained thermal benchmark for lutcore.
# Usage:
#   ./benchmarks/run_sustained.sh [--duration 150] [--threads 3] [--gen 120] \
#       [--cooling stock_closed] [--model /path/to/model.gguf] [--out benchmarks/logs/run.txt]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${REPO_ROOT}/lutcore"
DURATION=150
THREADS=3
GEN_WIN=120
COOLING="unspecified"
MODEL="${LUTCORE_MODEL_PATH:-}"
OUT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --duration) DURATION="$2"; shift 2 ;;
    --threads)  THREADS="$2"; shift 2 ;;
    --gen)      GEN_WIN="$2"; shift 2 ;;
    --cooling)  COOLING="$2"; shift 2 ;;
    --model)    MODEL="$2"; shift 2 ;;
    --out)      OUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '5,8p' "$0" | sed 's/^# \?//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -x "${BIN}" ]]; then
  echo "ERROR: ${BIN} not found. Build it first with: make clean && make lutcore" >&2
  exit 1
fi

if [[ -z "${MODEL}" ]]; then
  echo "ERROR: set LUTCORE_MODEL_PATH or pass --model /path/to/model.gguf" >&2
  exit 1
fi

if [[ ! -f "${MODEL}" ]]; then
  echo "ERROR: model file not found: ${MODEL}" >&2
  exit 1
fi

if [[ -z "${OUT}" ]]; then
  STAMP="$(date +%Y%m%d_%H%M%S)"
  OUT="${REPO_ROOT}/benchmarks/logs/${COOLING}_${THREADS}T_${DURATION}s_${STAMP}.txt"
fi
mkdir -p "$(dirname "${OUT}")"

{
  echo "=== PRE-CHECK (cooling_profile=${COOLING}) ==="
  date -Iseconds
  echo "commit=$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "kernel=$(uname -sr)"
  echo "cpu=$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs || echo unknown)"
  free -m
  echo "=== TOP MEMORY CONSUMERS ==="
  ps -eo pid,pcpu,pmem,comm --sort=-pmem | head -n 6
  echo "=== RUN: lutcore --sustained-sec ${DURATION} --threads ${THREADS} --gen ${GEN_WIN} ==="
  OMP_PROC_BIND="${OMP_PROC_BIND:-true}" OMP_PLACES="${OMP_PLACES:-cores}" OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-ACTIVE}" \
    "${BIN}" --model "${MODEL}" --sustained-sec "${DURATION}" --threads "${THREADS}" --gen "${GEN_WIN}"
} 2>&1 | tee "${OUT}"

echo "Saved benchmark log to: ${OUT}"

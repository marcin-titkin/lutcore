#!/usr/bin/env bash
# Copyright (c) 2026 Marcin Titkin
# SPDX-License-Identifier: AGPL-3.0-or-later
# Beginner-friendly installer for lutcore (builds, verifies unit tests, installs ~/.local/bin/lutcore).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_URL="https://huggingface.co/boro64/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF/resolve/main/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf"
MODEL_SHA256="38854de649212dc2761006b75afbc41412e7531f763c3ff965bd31f969bb14f3"
DEFAULT_MODEL_DIR="${HOME}/models/lutcore"
DEFAULT_MODEL_FILE="${DEFAULT_MODEL_DIR}/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf"
DEFAULT_MODEL_PART="${DEFAULT_MODEL_FILE}.part"
BIN_DIR="${HOME}/.local/bin"
CONF_DIR="${HOME}/.config/lutcore"
CONF_FILE="${CONF_DIR}/config"

CUSTOM_MODEL=""
AUTO_DOWNLOAD=0

for arg in "$@"; do
  case "$arg" in
    --download-model) AUTO_DOWNLOAD=1 ;;
    --model=*) CUSTOM_MODEL="${arg#--model=}" ;;
    -h|--help)
      echo "Usage: ./install.sh [--download-model] [--model=/path/to/model.gguf]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $arg (use --help)" >&2
      exit 1
      ;;
  esac
done

echo ""
echo "=== lutcore Installer (AGPL-3.0-or-later) ==="

# 1. Check CPU ISA (x86-64-v3 + F16C required: avx2, f16c, fma, bmi1, bmi2, movbe)
MISSING_ISA=""
for flag in avx2 f16c fma bmi1 bmi2 movbe; do
  if ! grep -qw "${flag}" /proc/cpuinfo; then
    MISSING_ISA="${MISSING_ISA} ${flag}"
  fi
done
if [ -z "${MISSING_ISA}" ]; then
  echo "[OK] CPU supports x86-64-v3 + F16C (avx2, f16c, fma, bmi1, bmi2, movbe)."
else
  echo "[ERROR] Your CPU is missing required x86-64-v3/F16C flags:${MISSING_ISA}"
  echo "        lutcore requires an x86-64-v3 CPU with F16C (e.g. Intel N100, Haswell+, Zen+)."
  exit 1
fi

# 2. Check RAM (>= 10 GiB recommended)
TOTAL_RAM_MIB=$(awk '/MemTotal:/ {print int($2/1024)}' /proc/meminfo)
echo "[OK] Detected RAM: ${TOTAL_RAM_MIB} MiB."
if [ "${TOTAL_RAM_MIB}" -lt 10000 ]; then
  echo "[WARN] Less than 10 GiB RAM detected. Ternary-Nemotron-30B-A3B requires ~8.6 GiB RAM."
fi

# 3. Check build tools
if ! command -v g++ >/dev/null 2>&1 || ! command -v make >/dev/null 2>&1; then
  echo "[ERROR] Missing g++ or make."
  echo "        Install them on Ubuntu/Debian with:  sudo apt update && sudo apt install -y build-essential"
  echo "        On Fedora:                           sudo dnf install -y gcc-c++ make"
  echo "        On Arch:                             sudo pacman -S base-devel"
  exit 1
fi
if ! command -v pdftotext >/dev/null 2>&1; then
  echo "[INFO] Optional 'pdftotext' not found (needed only for PDF RAG in 'lutcore --serve')."
  echo "       Install poppler-utils to enable PDF attachment extraction."
fi

# 4. Build and verify model-free tests
echo "[1/3] Compiling lutcore and running unit tests..."
make -C "${SCRIPT_DIR}" clean >/dev/null
make -C "${SCRIPT_DIR}" test
make -C "${SCRIPT_DIR}" lutcore

# 5. Install binary + tuned wrapper into ~/.local/bin
echo "[2/3] Installing lutcore to ${BIN_DIR}..."
mkdir -p "${BIN_DIR}" "${CONF_DIR}"
install -m 755 "${SCRIPT_DIR}/lutcore" "${BIN_DIR}/lutcore-bin"

cat <<'WRAPPER' > "${BIN_DIR}/lutcore"
#!/usr/bin/env bash
# Auto-tuned launcher for lutcore (sets optimal OpenMP spinning and loads saved model path without eval/source).
set -euo pipefail
CONF_FILE="${HOME}/.config/lutcore/config"
if [ -z "${LUTCORE_MODEL_PATH:-}" ] && [ -f "${CONF_FILE}" ]; then
  while IFS= read -r line; do
    case "${line}" in
      LUTCORE_MODEL_PATH=*)
        val="${line#LUTCORE_MODEL_PATH=}"
        export LUTCORE_MODEL_PATH="${val}"
        break
        ;;
    esac
  done < "${CONF_FILE}"
fi
export OMP_PROC_BIND="${OMP_PROC_BIND:-true}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-300000}"
exec "${HOME}/.local/bin/lutcore-bin" "$@"
WRAPPER
chmod +x "${BIN_DIR}/lutcore"

# 6. Configure or download model (atomic .part download + SHA-256 verification)
echo "[3/3] Model setup..."
MODEL_PATH=""
if [ -n "${CUSTOM_MODEL}" ]; then
  if [ ! -f "${CUSTOM_MODEL}" ]; then
    echo "[ERROR] Model file not found: ${CUSTOM_MODEL}" >&2
    exit 1
  fi
  MODEL_PATH="$(readlink -f "${CUSTOM_MODEL}")"
elif [ -f "${DEFAULT_MODEL_FILE}" ]; then
  echo "[OK] Found existing model: ${DEFAULT_MODEL_FILE}"
  if command -v sha256sum >/dev/null 2>&1; then
    echo "Verifying existing model SHA-256..."
    if echo "${MODEL_SHA256}  ${DEFAULT_MODEL_FILE}" | sha256sum -c -; then
      MODEL_PATH="${DEFAULT_MODEL_FILE}"
    else
      echo "[ERROR] Existing model checksum mismatch (corrupt/incomplete). Remove or re-download it." >&2
      exit 1
    fi
  else
    echo "[ERROR] sha256sum not found; cannot verify model integrity." >&2
    exit 1
  fi
else
  if [ "${AUTO_DOWNLOAD}" -eq 0 ] && [ -t 0 ]; then
    echo ""
    echo "Ternary-Nemotron-30B-A3B-GGUF is 8.81 GiB."
    read -r -p "Download it now to ${DEFAULT_MODEL_DIR}? [y/N] " ans
    if [[ "${ans}" =~ ^[Yy]$ ]]; then
      AUTO_DOWNLOAD=1
    fi
  fi
  if [ "${AUTO_DOWNLOAD}" -eq 1 ]; then
    if ! command -v curl >/dev/null 2>&1; then
      echo "[ERROR] curl is required to download the model. Install curl or download manually:"
      echo "        ${MODEL_URL}"
      exit 1
    fi
    if ! command -v sha256sum >/dev/null 2>&1; then
      echo "[ERROR] sha256sum is required to verify the downloaded model." >&2
      exit 1
    fi
    mkdir -p "${DEFAULT_MODEL_DIR}"
    AVAIL_KB=$(df -Pk "${DEFAULT_MODEL_DIR}" | awk 'NR==2 {print $4}')
    if [ "${AVAIL_KB:-0}" -lt 9500000 ]; then
      echo "[ERROR] Not enough free disk space in ${DEFAULT_MODEL_DIR} (need >= 9.5 GB)." >&2
      exit 1
    fi
    echo "Downloading model to ${DEFAULT_MODEL_PART} (resumable, --fail enabled)..."
    curl -fSL -C - --progress-bar "${MODEL_URL}" -o "${DEFAULT_MODEL_PART}"
    echo "Verifying SHA-256 checksum..."
    if ! echo "${MODEL_SHA256}  ${DEFAULT_MODEL_PART}" | sha256sum -c -; then
      echo "[ERROR] Downloaded file checksum mismatch! Removing corrupt ${DEFAULT_MODEL_PART}." >&2
      rm -f "${DEFAULT_MODEL_PART}"
      exit 1
    fi
    mv -f "${DEFAULT_MODEL_PART}" "${DEFAULT_MODEL_FILE}"
    MODEL_PATH="${DEFAULT_MODEL_FILE}"
  fi
fi

if [ -n "${MODEL_PATH}" ]; then
  printf 'LUTCORE_MODEL_PATH=%s\n' "${MODEL_PATH}" > "${CONF_FILE}"
  echo "[OK] Saved model path to ${CONF_FILE}"
else
  echo "[INFO] Skipped model download. Later, run:"
  echo "       printf 'LUTCORE_MODEL_PATH=/path/to/model.gguf\\n' > ${CONF_FILE}"
fi

echo ""
echo "=== Installation complete! ==="
if [[ ":${PATH}:" != *":${BIN_DIR}:"* ]]; then
  echo "NOTE: Add ~/.local/bin to your PATH by running:"
  echo "  echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc && source ~/.bashrc"
  echo ""
fi
echo "Start chatting anytime with:"
echo "  lutcore --chat"
echo "  lutcore --serve   # offline Web UI (PL/EN, BM25 RAG) + OpenAI-compatible API"
echo ""

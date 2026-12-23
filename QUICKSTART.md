# lutcore — Quick Start Guide (for Beginners)

Run a **30-billion-parameter AI model** completely offline on a budget mini-PC (like an Intel N100 with 16 GB RAM) at **~15–17 tokens/sec** — no GPU, no cloud account, no Python environment required.

---

## Requirements
- **OS:** Linux (Ubuntu, Debian, Fedora, Arch, Mint, etc.)
- **CPU:** Any x86-64-v3 processor with **AVX2 + F16C + FMA + BMI1/2 + MOVBE** (Intel N100, Intel Core 4th gen or newer, AMD Ryzen)
- **RAM:** **16 GiB** recommended (~8.6 GiB used by the model, 0 swap)
- **Disk space:** **~10 GiB** free for the model file

---

## Step 1: Install Build Tools (if you don't have them)
On **Ubuntu / Debian / Linux Mint**:
```bash
sudo apt update && sudo apt install -y build-essential curl git
```

---

## Step 2: Run the Automatic Installer
```bash
./install.sh
```
The installer will:
1. Check your CPU and RAM,
2. Compile `lutcore` for `x86-64-v3 (AVX2 + F16C)` and run 25+ built-in unit & runtime integration self-tests,
3. Install the `lutcore` command into `~/.local/bin` (with optimal threading pre-configured),
4. Ask if you want to automatically download the **8.81 GiB** `Ternary-Nemotron-30B-A3B` model from HuggingFace.

*(Already have the `.gguf` file on disk? Pass it directly:)*
```bash
./install.sh --model=/path/to/Ternary-Nemotron-3.5-Lightning-30B-A3B-GGUF.gguf
```

---

## Step 3: Start Chatting!
```bash
lutcore --chat
```
Wait ~10 seconds for the progress bar (`Packing Vec-LUT 100%`), and start typing!

### Useful Commands Inside Chat
- `/help` — show all commands
- `/stats` — show speed (`tok/s`), CPU temperature, RAM, and context usage
- `/max 1024` — allow longer replies (up to context limit)
- `/reset` — start a fresh conversation
- `/clear` — clear the screen
- `/quit` — exit

---

## Troubleshooting
- **`lutcore: command not found`**: Add `~/.local/bin` to your `PATH`:
  ```bash
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc && source ~/.bashrc
  ```
- **Slower than 15 tok/s on Intel N100**: Close heavy background apps (browsers, Electron apps) — on a 4-core N100, background CPU/RAM load directly competes with memory bandwidth.
- **Want even longer answers or math proofs?**: Run `lutcore --chat --gen 1024 --ctx 4096`.
- **Single-command prompt (for scripts)**:
  ```bash
  lutcore --prompt "Explain how Linux page cache works in 3 bullet points."
  ```

# lutcore — Quick Start Guide (for Beginners)

Run a **30-billion-parameter AI model** completely offline on a budget mini-PC (like an Intel N100 with 16 GB RAM) at **~15–17 tokens/sec** — no GPU, no cloud account, no Python environment required.

---

## Requirements
- **OS:** Linux (Ubuntu, Debian, Fedora, Arch, Mint, etc.)
- **CPU:** Any x86-64-v3 processor with **AVX2 + F16C + FMA + BMI1/2 + MOVBE** (Intel N100, Intel Core 4th gen or newer, AMD Ryzen)
- **RAM:** **16 GiB** recommended for Nemotron-30B (~8.6 GiB used, 0 swap); **8 GiB** is sufficient for Maple-Preview 20B (~5.5 GiB)
- **Disk space:** **~6–10 GiB** free for the model file
- **Optional:** `poppler-utils` (`pdftotext`) if you want PDF text extraction in the built-in Web UI RAG

---

## Step 1: Install Build Tools (if you don't have them)
On **Ubuntu / Debian / Linux Mint**:
```bash
sudo apt update && sudo apt install -y build-essential curl git poppler-utils
```
*(You can omit `poppler-utils` if you don't need PDF RAG in the Web UI.)*

---

## Step 2: Run the Automatic Installer
```bash
./install.sh
```
The installer will:
1. Check your CPU and RAM,
2. Compile `lutcore` for `x86-64-v3 (AVX2 + F16C)` and run 150+ built-in unit & runtime integration self-tests,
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

Want a graphical local chat with document RAG (PDF/DOCX/TXT/MD) and OpenAI-compatible API instead?
```bash
lutcore --serve
# then open http://127.0.0.1:8080/ in your browser
```

### Useful Commands Inside Chat
- `/help` — show all commands
- `/stats` — show speed (`tok/s`), CPU temperature, RAM, and context usage
- `/max 1024` — allow longer replies (up to context limit)
- `/rp 1.10` — set repeat penalty (`1.00` = off, `1.05–1.20` reduces loops)
- `/think` — toggle thinking block on Maple-Preview
- `/retry` — re-run your last prompt cleanly
- `/copy`, `/save [file]`, `/save-code [file]` — copy or export the last reply / code block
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

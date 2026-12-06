# Everyday AI User Guide — Running Looped Qwen 3.8 Without Touching Code

You do **not** need Python, Git, or ML experience to use **Looped Qwen3.8-27B**. This guide walks you through chatting with it in your browser or connecting it to **Claude Code, Cursor, Cline / Roo Code, OpenCode, Codex, ChatBox, or OpenWebUI** in a couple of minutes.

---

## 1. What Is Looped Qwen 3.8 (in Plain English)?

Standard reasoning models solve hard coding and math questions by writing tens of thousands of words of `<think>` scratchpad out loud — which makes you wait minutes for an answer and eats up your context window.

**Looped Qwen3.8-27B** upgrades `Qwen 3.8 27B` so its middle layers loop internally before emitting each word:
- **Higher coding & math accuracy** (`72.6% → 78.9%` on LiveCodeBench v6; `85.0%` on our 60-problem `64k` coding suite; `96.7%` on AIME 2024).
- **Half the `<think>` text (`-52%` to `-73%` fewer tokens)** at the **same per-token speed (`~37 tok/s` on M5 Max)** — so answers finish **2× to 3.5× sooner**.
- **100% private & local** on your Mac or GPU.

---

## 2. Will It Fit on My Computer?

Check how much memory your Mac or GPU has:

| Your Computer | Memory Needed | What the Installer Picks Automatically |
|---|---|---|
| **Apple Silicon Mac (`24 GB` RAM)** *(M2/M3/M4 Pro or Mini)* | `~15 GB` | **4-bit** + auto `16k` context (`8-bit` KV, `--no-mtp` to save `1.3 GB` for KV/prefix cache) |
| **Apple Silicon Mac (`32 GB` RAM)** *(M1/M2/M3/M4 Max)* | `~16.5 GB` | **4-bit** (`ddalcu/Qwen3.8-27B-MLX-Serve-4bit`) + BF16 MTP speculative |
| **Apple Silicon Mac (`36 GB` RAM)** *(M3/M4 Pro or Max)* | `~23 GB` | **6-bit** (`ddalcu/Qwen3.8-27B-MLX-Serve-6bit`) |
| **Apple Silicon Mac (`48 GB+` RAM)** *(Max / Ultra / Studio)* | `~30 GB` | **8-bit** (`ddalcu/Qwen3.8-27B-MLX-Serve-8bit`) |
| **Linux / Windows PC (`1× 48 GB` GPU or `2× 24 GB` RTX 3090/4090)** | `~30 GB` VRAM | **FP8** (`Qwen/Qwen3.8-27B-FP8`) |
| **Cloud / Workstation GPU (`80 GB+` A100 / H100 / H200)** | `~55 GB` VRAM | **BF16** (`Qwen/Qwen3.8-27B`) |

> **Have an 8 GB or 16 GB laptop?** A 27-billion-parameter model is too large to run comfortably in 16 GB of RAM. Skip down to **[Section 5 (Rent a Cloud GPU in 3 Clicks)](#5-dont-have-a-24-gb-mac-run-on-a-cloud-gpu-in-3-clicks)** to run it for ~\$0.80–\$1.99/hr.

---

## 3. Install & Chat on a Mac (Apple Silicon)

Already use **[MLX-Serve](https://mlxserve.com/)** (`MLX-Serve.app` or `brew install mlx-serve`) and already downloaded `Qwen 3.8`? Our installer **automatically reuses your existing `Qwen 3.8` download (`0 GB` re-downloaded!)** and adds `Looped-Qwen3.8-27B` right alongside it.

Pick whichever way you prefer:

### Way A — Paste One Line in Terminal (Fastest, Zero macOS Popups)

1. Press **`Cmd + Space`**, type **`Terminal`**, and press **Enter**.
2. Copy and paste this single line, then press **Enter**:
   ```bash
   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash
   ```
3. Sit back while it downloads (first run only). As soon as the model is ready, **your browser will automatically open `http://127.0.0.1:11234` to a local ChatGPT-style chat window!**

### Way B — Download the `.dmg` Disk Image

1. Download **[`Looped-Qwen3.8-Mac-Installer.dmg`](https://github.com/jasontitus/loopedqwen/releases/latest/download/Looped-Qwen3.8-Mac-Installer.dmg)** from GitHub Releases and double-click it.
2. Right-click (or Control-click) **`Install Looped Qwen3.8.command`** → choose **Open** → click **Open**.
3. When setup finishes, **your browser opens `http://127.0.0.1:11234` automatically** so you can start chatting!

### Starting It Again Tomorrow

- **Using the MLX-Serve Mac App:** Download **[MLX-Serve.dmg](https://github.com/ddalcu/mlx-serve/releases/latest/download/MLX-Serve.dmg)** if you want a native macOS menu-bar & desktop app — `Looped-Qwen3.8-27B` is already installed in your model list!
- **From Terminal (Browser Chat + Local API):**
  ```bash
  ~/.local/bin/looped-qwen
  ```
- **Terminal-only Chat (Ollama style):**
  ```bash
  mlx-serve run Looped-Qwen3.8-27B
  ```

---

## 4. Connect Claude Code, Cursor, Cline, or Chat Apps

While Looped Qwen 3.8 is running (`http://127.0.0.1:11234` on Mac, or `http://localhost:8000` on NVIDIA CUDA), it speaks the **OpenAI**, **Anthropic**, and **Ollama** APIs simultaneously:

### Coding Agents (1 Command on Mac)

`mlx-serve` configures your coding CLI automatically with the model's full context window and tool calling:

```bash
mlx-serve launch claude     # Claude Code
mlx-serve launch codex      # OpenAI Codex CLI
mlx-serve launch opencode   # OpenCode
mlx-serve launch aider      # Aider
```

Or run **Claude Code** manually against Mac (`11234`) or CUDA (`8000`):

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:11234 ANTHROPIC_API_KEY=local claude --model Looped-Qwen3.8-27B
```

### Cursor / Cline / Roo Code / Continue / ChatBox / OpenWebUI

Choose **OpenAI Compatible** in your app's model settings and enter:

| Setting | On Apple Silicon Mac | On NVIDIA GPU (`vLLM`) |
|---|---|---|
| **API Base URL** | `http://127.0.0.1:11234/v1` | `http://<your-gpu-ip>:8000/v1` |
| **API Key** | `local` *(any text works)* | `local` *(any text works)* |
| **Model ID** | `Looped-Qwen3.8-27B` | `Qwen/Qwen3.8-27B` *(or `Qwen/Qwen3.8-27B-FP8`)* |

---

## 5. Don't Have a 24 GB+ Mac? Run on a Cloud GPU in 3 Clicks

1. Create a GPU pod on **RunPod**, **Vast.ai**, or **Lambda** using any standard PyTorch / `vllm/vllm-openai` template:
   - Budget pick: **`1× L40S (48 GB)`** or **`1× A6000 (48 GB)`** (runs the `FP8` model automatically).
   - Top-speed pick: **`1× H100 (80 GB)`** or **`1× A100 (80 GB)`** (runs full `BF16` at `80k` context).
   - Expose HTTP port **`8000`**.
2. Open the pod's Web Terminal and paste:
   ```bash
   curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_cuda.sh | bash
   ```
3. Point Cursor, Cline, OpenWebUI, or ChatBox at your pod's port `8000` URL (`https://<pod-id>-8000.proxy.runpod.net/v1`).

---

## 6. Troubleshooting & FAQ

- **macOS says `"Install Looped Qwen3.8.command Not Opened"` when using the `.dmg`:**
  Either right-click the file → **Open**, or use **Way A** (`curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash` in Terminal), which avoids macOS browser-download quarantine completely.
- **My 24 GB or 32 GB Mac says memory is tight:**
  Close memory-heavy browser tabs or Docker Desktop, or run with `--4bit --no-mtp` (`curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash -s -- --4bit --no-mtp`) to save an extra `~0.8 GB` of RAM.
- **How do I uninstall cleanly?**
  Delete `~/.mlx-serve/models/Looped-Qwen3.8-27B`, `~/.mlx-serve/plugins/liblooped_qwen38.dylib`, `~/.looped-qwen`, and `~/.local/bin/looped-qwen`. Your original `mlx-serve` models stay untouched.

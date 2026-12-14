# ColabLLM — Colab GPU/TPU OpenAI-Compatible LLM Workbench

Run frontier open-weight LLMs (**Qwen4**, **Qwen3.8**, **Qwen3.5**, **Qwen3**, **Gemma 4**, **Nemotron 3.5**, **GLM-5.3-Flash**, **DeepSeek-V4.1-Flash**) on your own **Google Colab GPUs & TPUs**, exposed as a stable local OpenAI-compatible API at `http://127.0.0.1:3020/v1` with an **interactive Pareto launcher** (GPU/TPU & model filters + omni-search), **multi-strategy VM requester** (*Parallel Race*, *Priority Waterfall*, unlimited `0–1000` retries), **one-click recipe hot-swap & disk flush**, **full-screen Mermaid diagram viewer**, **14 unified developer themes**, **8-language UI** (`EN`, `PL`, `FR`, `NO`, `ES`, `DE`, `ZH`, `JA`), live SSE logs, and one-click **`pi`** / **`omp`** setup.

> You pay Google directly in Colab compute units only while a VM is running; **ColabLLM** itself is free, local, and MIT-licensed.

![Workbench UI with Pareto launcher, unified themes, language selector, and Cmd+K command palette](https://raw.githubusercontent.com/PythonicNinja/ColabLLM/assets/workbench-ui.webp?v=1.0.2)

---

## Quick Start

### 1. Clone, install (isolated `uv` venv), and run

```bash
git clone https://github.com/PythonicNinja/ColabLLM.git
cd ColabLLM
make dev_install   # creates isolated .venv via uv, installs google-colab-cli, validates recipes
make dev_run       # launches the workbench at http://127.0.0.1:3020
```

| Make target | What it does |
|---|---|
| `make dev_install` | Creates an isolated `.venv` via `uv` (Python 3.15, override with `PYTHON_VERSION=`), installs/upgrades `google-colab-cli`, and validates `recipes.json` |
| `make dev_run` | Launches the app using `.venv/bin/python` at `http://127.0.0.1:3020` (override with `PORT=`, `HOST=`, `ARGS="--no-browser"`) |
| `make dev_mock` | Starts rehearsal mode (`--mock`) — explore the full UI with **0 CU billed** |
| `make test` | Runs `recipe.py check` plus all offline `scripts` & `frontend` unit tests |
| `make check` | Validates `recipes.json` and runs `bash -n` on VM scripts |
| `make clean` | Removes `.venv` and `__pycache__` directories |
| `make help` | Lists all available targets |

*(Without `make`/`uv`, you can also run directly with Python 3.12+: `python3 frontend/colabllm.py`.)*

### 2. Connect your Google Colab account (first time only)

In the right-hand **Colab** section:

1. Click **Install** — ensures `google-colab-cli` is ready (skipped automatically if already installed via `make dev_install`).
2. Click **Connect Google account** — completes Google's OAuth consent flow in your browser (credentials stay locally in your OS keyring / `~/.config/colab-cli`).
3. Confirm your compute-unit balance appears.

### 3. Pick a recipe and start

1. Press **`⌘K`** (or use the **Pareto frontier chart** / **All · GPUs · TPUs** cards) to compare and pick a recipe.
2. Click **Start**, review the estimated **CU/h** and startup time, then confirm **Start — billing begins**.
3. Once status shows **Ready**, chat in the left pane or point your tools at `http://127.0.0.1:3020/v1`.
4. Click **Stop** when done. (An idle timer also auto-stops unused VMs after 20 minutes by default.)

---

## Requirements

- **[uv](https://docs.astral.sh/uv/)** (recommended — creates an isolated `.venv` automatically via `make dev_install`) or **Python 3.12+**
- **Google account with Colab compute units** (Colab Pro / Pro+ or pay-as-you-go units from [colab.research.google.com/signup](https://colab.research.google.com/signup))
- macOS, Linux, or Windows (no WSL required on Windows)

---

## What's included

1. **Main-stage Pareto frontier launcher** — whenever no VM is running, a collapsible launcher sits directly above the chat with an interactive **Intelligence (AA v5.0) vs. Cost (CU/h) vs. Decode Speed (Tokens/s)** chart and three curated quick-pick cards (*Best value*, *Peak intelligence*, *Fastest decode*). Click any point or card to open a prefilled configuration modal with editable engine flags, `pi`/`omp` snippets, and billing-confirmed start.
2. **Multi-strategy Custom Colab VM requests & Live VMs panel** — allocate scarce Colab GPUs/TPUs without babysitting retries:
   - **Race (Parallel, default):** probe multiple targets at once (e.g. `G4` + `A100 High-RAM` + `H100`); the first VM assigned wins and all other in-flight requests cancel automatically (with duplicate-win auto-termination so you never double-bill).
   - **Waterfall (Priority):** try an ordered list (`#1 → #2 → #3`) each round with custom exponential or fixed backoff until one succeeds.
   - **Live VMs Refresh, Hot-Swap / Flush & Terminate:** started a GPU/TPU directly in Colab UI or want to switch models on a running VM? Click **Refresh** to detect it, **Hot-swap** / **Apply recipe** (with live disk-space checks and optional **Flush all** cache cleanup) without spawning a second VM, or **Terminate** to stop billing immediately.
3. **14 unified developer themes (zero flash, synced with chat)** — switch seamlessly via the grouped header **Theme Picker** or `⌘K`: **System (Auto)**, **9 Dark** (**Obsidian Dark**, **Dark Terminal**, **Everforest**, **Tokyo Night**, **Catppuccin Mocha**, **Nord**, **Dracula**, **Gruvbox Dark**, **Rosé Pine**) and **4 Light** (**Paper Light**, **Catppuccin Latte**, **Solarized Light**, **GitHub Light**), paired with **Inter** + **JetBrainsMono Nerd Font**.
4. **8-language UI & full button tooltips** — compact globe dropdown supporting **English (`EN`)**, **Polski (`PL`)**, **Français (`FR`)**, **Norsk (`NO`)**, **Español (`ES`)**, **Deutsch (`DE`)**, **中文 (`中`)**, and **日本語 (`日`)**, with descriptive tooltips on every action button.
5. **Keyboard-first UX (`⌘K`, `/`, `?`, `⌘J`, `⌘B`)** — fuzzy-search all **46 GPU & TPU recipes**, themes, and actions via **`⌘K` / `Ctrl+K`**, filter hardware cards (`All · GPUs · TPUs`) via **`/`**, open shortcuts & local API info with **`?`**, and stream live server logs via **`⌘J` / `Ctrl+J`**.
6. **8 Colab GPU & TPU tiers · 46 pinned recipes (12/2026)** — supports **T4-16G**, **L4-24G**, **A100-40G**, **A100-80G High-RAM**, **G4 · RTX PRO 6000 Blackwell 96G**, **H100-80G**, **TPU v5e-1 (16G HBM)**, and **TPU v6e-1 Trillium (32G HBM)** across `exl3`, `vllm`, `vllm-tpu`, `sglang`, `infernix`, `ninfer`, `llamacpp`, `strata`, and `maya` engines, plus one-click **`pi` / `omp`** config and `google-colab-cli 0.8+` OS keyring auth.
7. **Live Telemetry, Engram RAM Cache & Tasks/Slots Control** — VM-side `status_proxy.py` streams live GPU utilization/VRAM/temp/power, dual-segment Host RAM (active + OS page cache), **Engram RAM** `O_DIRECT` warming progress (`Warming % · MB/s · ETA` → `Done · Hot in RAM`), and a **Tasks & slots** panel to kill active streams, abort orphaned VM slots in `<50ms`, erase slot KV cache, or restart the model server without reprovisioning.

---

## Screenshots

### 14 Unified Developer Themes (9 Dark · 4 Light · Auto)
![Dark Terminal unified theme with header theme picker open](https://raw.githubusercontent.com/PythonicNinja/ColabLLM/assets/themes-terminal.webp?v=1.0.2)

### Multi-Strategy Custom VM Request (Parallel Race & Priority Waterfall)
![Multi-strategy custom Colab VM request modal in Everforest theme](https://raw.githubusercontent.com/PythonicNinja/ColabLLM/assets/vm-request-strategies.webp?v=1.0.2)

### Pareto Frontier (Cost · Intelligence · Tokens/s)
![Interactive Pareto frontier chart comparing Intelligence (AA v5), Colab Units/hour, and Tokens/s](https://raw.githubusercontent.com/PythonicNinja/ColabLLM/assets/pareto-frontier.webp?v=1.0.2)

### Command Palette (`⌘K` / `Ctrl+K`)
![Command palette fuzzy searching Gemma 4 recipes across GPU and TPU tiers](https://raw.githubusercontent.com/PythonicNinja/ColabLLM/assets/command-palette.webp?v=1.0.2)

### Help & Keyboard Shortcuts (`?`)
![Help and keyboard shortcuts dialog with quick workflow and local API endpoint](https://raw.githubusercontent.com/PythonicNinja/ColabLLM/assets/help-shortcuts.webp?v=1.0.2)

---

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `⌘K` / `Ctrl+K` | Open **Command Palette** (fuzzy-search all 46 recipes, switch themes & Pareto views, request VMs, configure clients, stop VM) |
| `/` | Focus **Hardware & Recipe filter** (`All · GPUs · TPUs` cards) |
| `?` | Open **Help & Keyboard Shortcuts** dialog |
| `⌘J` / `Ctrl+J` | Toggle **Live Server Logs** console (SSE stream) |
| `⌘B` / `Ctrl+B` | Show / hide the right control panel |
| `↑` `↓` `↵` / `Esc` | Navigate & run items in Command Palette / dismiss dialogs |

---

## Supported Hardware & Recipes

Run `python3 scripts/recipe.py list` for the full list of 46 pinned recipes:

| Accelerator | Type | Memory | Est. CU/h | Engines | Example models |
|---|---|---:|---:|---|---|
| **T4-16G** | GPU | 16 GB VRAM | ~1.17 | `vllm` | Qwen3-14B (AWQ), Qwen3.5-9B (AWQ), Qwen3-8B (AWQ) |
| **L4-24G** | GPU | 24 GB VRAM | ~1.80 | `exl3`, `vllm` | Qwen4-35B-A3B (EXL3 3.17 + RAM PLE), Qwen3.8-27B (4-bit), Gemma 4 26B A4B (AWQ) |
| **TPU v5e-1** | TPU | 16 GB HBM | ~2.95 | `vllm-tpu` | Qwen3-8B (FP8), Gemma 4 E2B (BF16), Qwen3.5-4B (BF16) |
| **TPU v6e-1 (Trillium)** | TPU | 32 GB HBM | ~4.05 | `vllm-tpu` | Gemma 4 26B A4B (FP8), Qwen3-14B (FP8), Gemma 4 E4B (BF16), Qwen3.5-9B (BF16) |
| **A100-40G** | GPU | 40 GB VRAM | 8.16* | `exl3`, `vllm`, `strata` | Qwen4-35B-A3B (EXL3 4.17 + RAM PLE), Qwen3.8-27B (4/6-bit), Qwen3.8-Flash-Next (Strata), Gemma 4 31B & 26B A4B |
| **A100-80G High-RAM** | GPU | 80 GB VRAM | 10.99* | `exl3`, `vllm`, `maya` | Qwen4-35B-A3B (EXL3 5.13 · 1M ctx), Qwen3.8-Flash-Next (500K ctx), Nemotron 3.5 Lightning (BF16), GLM-5.3-Flash (Maya-L) |
| **G4 · RTX PRO 6000** | GPU | 96 GB VRAM | 11.20* | `exl3`, `vllm`, `sglang`, `infernix`, `ninfer`, `llamacpp` | Qwen4-35B-A3B (Heretic NVFP4 + DFlash2 Infernix, NVFP4 vLLM & SGLang NEXTN, FP8 & Uncensored BF16 · 1M ctx), DeepSeek-V4.1-Flash-1214 763B (NInfer v3, GSQ IQ1_M & AD IQ1_M + DSpark), DeepSeek-V4.1-Flash Coder (GSQ-RCO + DSpark), DeepSeek-V4.1-Flash 763B (IQ1_M + DSpark), Qwen3.8-Flash-Next, Nemotron 3.5 Super VL (NVFP4), Qwen3.8-27B (6-bit) |
| **H100-80G** | GPU | 80 GB VRAM | ~18.00 | `exl3`, `vllm` | Qwen4-35B-A3B (FP8 & Uncensored BF16 + RAM PLE · NVFP4 KV), Qwen3.8-Flash-Next, Nemotron 3.5 Lightning (BF16), Qwen3.8-27B (FP8) |

*\*Measured via Colab `/tun/m/ccu-info`; other rates are Colab published/reported estimates.*

### Live Measured G4 (`llama.cpp` & `NInfer` + DSpark) Highlights

| Recipe | Engine / Layout | Context | VRAM | Prefill | Decode |
|---|---|---:|---:|---:|---:|
| **`g4/deepseek-v41-flash-coder`** | `llama.cpp b12897` · 192/384 pruned 100% VRAM + `103 GiB` `O_DIRECT` RAM-warmed Engram + vision (`-np 2 --kv-unified`) | 131K | 86.6 GiB | **844 tok/s** | **104.8 tok/s** sustained (138 tok/s peak) |
| **`g4/deepseek-v41-flash-iq1m`** | `llama.cpp b12897` · Full 763B unpruned (`72.7 GiB` `/dev/shm` split + `70 GiB` `--moe-cache-mib` + lazy Engram, `-np 2`) | 64K | 90.7 GiB | **944 tok/s** | **45.8 tok/s** (86.1 tok/s 3s peak) |
| **`g4/deepseek-v41-flash-1214-ninfer`** | `NInfer 2026-12-14.9` · Dec 14 763B (`109.2 GiB` pinned host experts + `72.8 GiB` auto GDDR7 cache + `io_uring` Engram + DSpark `draft=3`) | 131K | 96.7 GiB | **331.2 tok/s** (616 tok/s peak) | **46.8 tok/s** sustained (**112.6 tok/s** 5s peak) |
| **`g4/deepseek-v41-flash-1214-iq1m`** | `llama.cpp b13265` · Dec 14 763B unpruned (`59.9 GiB` `/dev/shm` split + `66 GiB` `--moe-cache-mib` + 1214 DSpark, `-np 2`) | 64K | 90.4 GiB | **53.6 tok/s** | **35.1 tok/s** sustained (65.7 tok/s 3s peak) |

---

## Use with `pi`, `omp`, and other OpenAI clients

While a VM is **Ready**, the local proxy exposes a fixed endpoint (so clients never need to track rotating Cloudflare tunnel URLs or the VM's real key):

| Setting | Value |
|---|---|
| **Base URL** | `http://127.0.0.1:3020/v1` |
| **API key** | `local_key` from the UI (or any placeholder like `sk-local`; the local proxy injects the real VM key) |
| **Model** | Active `served_id` shown in the UI or `GET http://127.0.0.1:3020/v1/models` |

- **`pi` & `omp`**: open the **Clients** section in the UI and click **Configure** to upsert the `colabllm` provider into `~/.pi/agent/models.json` or `~/.omp/agent/models.yml` (click **Remove** to cleanly undo).
- **Codex / ModelDock / Open WebUI / SDKs**: point any OpenAI-compatible client at `http://127.0.0.1:3020/v1`. Both `/v1/chat/completions` and `/v1/responses` are supported on `exl3`, `vllm`, `llamacpp`, and `strata` (note: `maya` is text-only Chat Completions).

---

## Command-line usage

Use the isolated Colab CLI Python (`~/.colabllm/colab-cli/bin/python` on macOS/Linux, `~/.local/share/uv/tools/google-colab-cli/bin/python` if installed via `uv`, or `.colabllm\colab-cli\Scripts\python` on Windows):

```bash
python3 scripts/recipe.py list                                   # list all GPU & TPU recipes
python3 scripts/recipe.py check                                  # validate recipes.json
<python> scripts/provision.py up --recipe tpu-v6e-1/qwen3-14b-fp8 # start a specific recipe
<python> scripts/provision.py sessions                           # check live billing VMs on Colab
<python> scripts/provision.py down                               # stop the running VM
```

Run tests locally (offline, zero billing):

```bash
python3 -m unittest discover -s scripts -p 'test_*.py' -v
python3 -m unittest discover -s frontend -p 'test_*.py' -v
```

---

## Session keep-alive, timeouts & cost guardrails

Google Colab does **not** count Cloudflare tunnel / LLM API traffic or an open ColabLLM browser tab as runtime activity — headless CLI VMs are reclaimed after ~20–25 minutes (and web UI tabs after ~90 minutes) without notebook kernel execution.

ColabLLM manages runtime lifetime automatically from its local Python backend (`frontend/colabllm.py`):

- **Automatic kernel heartbeat (every 10 min while in use):** as long as any API or chat request happened within `--idle-stop-min`, ColabLLM runs `scripts/heartbeat.py` directly on Colab's notebook kernel (`scripts/colab_keepalive.py --heartbeat`). This resets Colab's inactivity timer, refreshes the ~hourly runtime-proxy token, and logs GPU/RAM/disk/tunnel health to `~/.colabllm/heartbeat.jsonl`.
- **Browser tab optional:** closing the ColabLLM browser tab does **not** disconnect the VM — heartbeats continue as long as the local `colabllm.py` process stays running on an awake machine. Conversely, if your computer sleeps or `colabllm.py` exits for >20 minutes, heartbeats stop and Colab reclaims the VM.
- **Idle auto-stop & session guardrails:** when no requests arrive for `--idle-stop-min`, ColabLLM stops heartbeating and shuts down the VM automatically so you do not burn compute units while away. Override any guardrail when starting the app:

| Flag | Default | What it controls |
|---|---|---|
| `--idle-stop-min` | `20` | Minutes of zero chat/API traffic before stopping heartbeats and shutting down the VM (`0` = off, keep alive up to `--max-session-h`; also editable per-session in the **+ VM** modal and recipe confirmation card) |
| `--max-session-h` | `6.0` | Hard maximum hours per VM session before auto-stop (Colab Pro/Pro+ also enforces its own ~12–24 h max runtime ceiling) |
| `--budget-cu` | `200.0` | Local compute-unit budget guardrail tracked in `~/.colabllm/ledger.json` |

---

## Troubleshooting

- **`503 Service Unavailable` (`rc=4`) when starting G4 or A100-80G High-RAM**: Google Colab's scarce GPU pools occasionally run out of capacity in a region (~30s backend timeout). No VM is left running and 0 CU are billed by Colab — use **+ VM** in **Race (Parallel)** or **Waterfall (Priority)** mode (e.g. `G4` + `A100 High-RAM` + `L4`) with exponential backoff and **Max attempts `0–1000`** (`0` = unlimited until assigned or cancelled), or pick **A100-40G**, **L4-24G**, or **TPU v6e-1 / v5e-1**.
- **TPU first-run startup takes longer**: `vllm-tpu` (`tpu-inference`) runs XLA graph compilation on first boot (~3–8 extra minutes). Watch live progress with `Ctrl/⌘ + J`.
- **Closing the app does not stop a running VM**: always click **Stop** (or run `provision.py down`) before closing the terminal or clicking **Quit** (`⏻`).
- **Update**: stop any running VM, run `git pull`, and restart `python3 frontend/colabllm.py`.

---

## Further documentation

- [AGENTS.md](AGENTS.md) — rules and control API reference for AI coding agents
- [docs/DEVELOPER.md](docs/DEVELOPER.md) — architecture, control API, and test harness
- [docs/RUNBOOK.md](docs/RUNBOOK.md) — operational notes and Colab runtime caveats
- [docs/MEASURED.md](docs/MEASURED.md) & [docs/CONCURRENCY.md](docs/CONCURRENCY.md) — measured benchmarks

## Licence & Attribution

MIT Licence (see [LICENSE](LICENSE)). Model weights carry their respective upstream licences (see [NOTICE](NOTICE)).

Built on top of the [collabosm](https://github.com/architectds/collabosm) project.

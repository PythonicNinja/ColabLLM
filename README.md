# colabllm — Colab GPU/TPU OpenAI-Compatible LLM Workbench

Run frontier open-weight LLMs (**Qwen3.8**, **Qwen3.5**, **Qwen3**, **Gemma 4**, **Nemotron 3.5**, **GLM-5.3-Flash**) on your own **Google Colab GPUs & TPUs**, exposed as a stable local OpenAI-compatible API at `http://127.0.0.1:3020/v1` with an interactive **Pareto frontier launcher**, **8-language UI** (`EN`, `PL`, `FR`, `NO`, `ES`, `DE`, `ZH`, `JA`), live server logs, and one-click **`pi`** / **`omp`** setup.

> You pay Google directly in Colab compute units only while a VM is running; `colabllm` itself is free, local, and MIT-licensed.

![Workbench UI with Pareto chart, All/GPUs/TPUs filter, and Cmd+K command palette trigger](docs/images/workbench-ui.png)

---

## What's included

1. **Interactive Pareto frontier selector** — compare **Intelligence (Artificial Analysis v5.0)**, **cost (Colab Units / hour)**, and **speed (Tokens/s)** across `Intel / CU`, `Intel / t/s`, and `t/s / CU` views. Hover any point for full details, or click a point to open a prefilled configuration modal with editable engine flags, `pi`/`omp` snippets, and billing-confirmed start.
2. **Keyboard-first UX (`⌘K`, `/`, `?`)** — fuzzy-search all 25 GPU & TPU recipes and actions via **`⌘K` / `Ctrl+K`** Command Palette, filter hardware cards (`All · GPUs · TPUs`) via **`/`**, open the shortcuts & workflow guide with **`?`**, and monitor live SSE server logs with **`⌘J` / `Ctrl+J`**.
3. **8 Colab GPU & TPU tiers · 28 pinned recipes (12/2026)** — supports **T4-16G**, **L4-24G**, **A100-40G**, **A100-80G High-RAM**, **G4 · RTX PRO 6000 Blackwell 96G**, **H100-80G**, **TPU v5e-1 (16G HBM)**, and **TPU v6e-1 Trillium (32G HBM)** across `exl3`, `vllm`, `vllm-tpu`, `strata`, and `maya` engines.
4. **Live Colab VM detection, Refresh & Apply** — started a GPU/TPU directly in the Colab web UI? Click **Refresh** under **Live Colab VMs** (or run it from `⌘K`) to fetch your currently assigned Colab runtime and deploy any fitting recipe straight onto that existing VM without creating a second one.
5. **One-click `omp` & `pi` client config & `google-colab-cli 0.8+` keyring auth** — merges the local endpoint into `~/.omp/agent/models.yml` and `~/.pi/agent/models.json` without touching other providers or keys, with native OS keyring auth and automatic API-key redaction in logs.

---

## Screenshots

### Pareto Frontier (Cost · Intelligence · Tokens/s)
![Interactive Pareto frontier chart comparing Intelligence (AA v5), Colab Units/hour, and Tokens/s](docs/images/pareto-frontier.png)

### Command Palette (`⌘K` / `Ctrl+K`)
![Command palette fuzzy searching Gemma 4 recipes across GPU and TPU tiers](docs/images/command-palette.png)

### Help & Keyboard Shortcuts (`?`)
![Help and keyboard shortcuts dialog with quick workflow and local API endpoint](docs/images/help-shortcuts.png)

---

## Requirements

- **[uv](https://docs.astral.sh/uv/)** (recommended — creates an isolated `.venv` automatically via `make dev_install`) or **Python 3.12+**
- **Google account with Colab compute units** (Colab Pro / Pro+ or pay-as-you-go units from [colab.research.google.com/signup](https://colab.research.google.com/signup))
- macOS, Linux, or Windows (no WSL required on Windows)

---

## Install & Quick Start

### 1. Clone, install (isolated `uv` venv), and run

```bash
git clone https://github.com/PythonicNinja/colabllm.git
cd colabllm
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

## Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `⌘K` / `Ctrl+K` | Open **Command Palette** (fuzzy-search all 25 recipes, switch Pareto views, configure clients, stop VM) |
| `/` | Focus **Hardware & Recipe filter** (`All · GPUs · TPUs` cards) |
| `?` | Open **Help & Keyboard Shortcuts** dialog |
| `⌘J` / `Ctrl+J` | Toggle **Live Server Logs** console (SSE stream) |
| `⌘B` / `Ctrl+B` | Show / hide the right control panel |
| `↑` `↓` `↵` / `Esc` | Navigate & run items in Command Palette / dismiss dialogs |

---

## Supported Hardware & Recipes

Run `python3 scripts/recipe.py list` for the full list of 28 pinned recipes:

| Accelerator | Type | Memory | Est. CU/h | Engines | Example models |
|---|---|---:|---:|---|---|
| **T4-16G** | GPU | 16 GB VRAM | ~1.17 | `vllm` | Qwen3-14B (AWQ), Qwen3.5-9B (AWQ), Qwen3-8B (AWQ) |
| **L4-24G** | GPU | 24 GB VRAM | ~1.80 | `exl3`, `vllm` | Qwen3.8-27B (4-bit), Gemma 4 26B A4B (AWQ) |
| **TPU v5e-1** | TPU | 16 GB HBM | ~2.95 | `vllm-tpu` | Qwen3-8B (FP8), Gemma 4 E2B (BF16), Qwen3.5-4B (BF16) |
| **TPU v6e-1 (Trillium)** | TPU | 32 GB HBM | ~4.05 | `vllm-tpu` | Gemma 4 26B A4B (FP8), Qwen3-14B (FP8), Gemma 4 E4B (BF16), Qwen3.5-9B (BF16) |
| **A100-40G** | GPU | 40 GB VRAM | ~5.37 | `exl3`, `vllm`, `strata` | Qwen3.8-27B (4/6-bit), Qwen3.8-Flash-Next (Strata), Gemma 4 31B & 26B A4B |
| **A100-80G High-RAM** | GPU | 80 GB VRAM | 6.77* | `exl3`, `vllm`, `maya` | Qwen3.8-Flash-Next (500K ctx), Nemotron 3.5 Lightning (BF16), GLM-5.3-Flash (Maya-L) |
| **G4 · RTX PRO 6000** | GPU | 96 GB VRAM | ~8.50 | `exl3`, `vllm` | Qwen3.8-Flash-Next, Nemotron 3.5 Super VL (NVFP4), Nemotron 3.5 Lightning (NVFP4), Qwen3.8-27B (6-bit) |
| **H100-80G** | GPU | 80 GB VRAM | ~18.00 | `exl3`, `vllm` | Qwen3.8-Flash-Next, Nemotron 3.5 Lightning (BF16), Qwen3.8-27B (FP8) |

*\*Measured via Colab `/tun/m/ccu-info`; other rates are Colab published/reported estimates.*

---

## Use with `pi`, `omp`, and other OpenAI clients

While a VM is **Ready**, the local proxy exposes a fixed endpoint (so clients never need to track rotating Cloudflare tunnel URLs or the VM's real key):

| Setting | Value |
|---|---|
| **Base URL** | `http://127.0.0.1:3020/v1` |
| **API key** | `local_key` from the UI (or any placeholder like `sk-local`; the local proxy injects the real VM key) |
| **Model** | Active `served_id` shown in the UI or `GET http://127.0.0.1:3020/v1/models` |

- **`pi` & `omp`**: open the **Clients** section in the UI and click **Configure** to upsert the `colabllm` provider into `~/.pi/agent/models.json` or `~/.omp/agent/models.yml` (click **Remove** to cleanly undo).
- **Codex / ModelDock / Open WebUI / SDKs**: point any OpenAI-compatible client at `http://127.0.0.1:3020/v1`. Both `/v1/chat/completions` and `/v1/responses` are supported on `exl3`, `vllm`, and `strata` (note: `maya` is text-only Chat Completions).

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

## Troubleshooting

- **`503 Service Unavailable` (`rc=4`) when starting A100-80G High-RAM**: Google Colab's `A100` High-RAM pool occasionally runs out of capacity in a region (~30s proxy timeout). No VM is left running and 0 CU are billed by Colab — try **G4 (96G)**, **H100-80G**, **A100-40G**, **L4-24G**, or **TPU v6e-1 / v5e-1**, or retry later.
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

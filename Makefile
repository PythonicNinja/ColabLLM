.PHONY: help dev_install dev_run dev_mock test check clean

UV ?= uv
PYTHON_VERSION ?= 3.15
VENV ?= .venv
VENV_PY := $(VENV)/bin/python
HOST ?= 127.0.0.1
PORT ?= 3020
ARGS ?=

help: ## Show available targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[1m%-14s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

dev_install: ## Create isolated uv venv, install google-colab-cli, and verify recipes
	@command -v $(UV) >/dev/null 2>&1 || { \
		echo "uv is required. Install it from https://docs.astral.sh/uv/ (e.g. curl -LsSf https://astral.sh/uv/install.sh | sh)"; \
		exit 1; \
	}
	$(UV) venv --python $(PYTHON_VERSION) --allow-existing $(VENV)
	$(UV) tool install --upgrade google-colab-cli
	$(VENV_PY) scripts/recipe.py check

dev_run: ## Run the workbench locally using the isolated uv venv (ARGS=--no-browser, PORT=3020)
	@test -x "$(VENV_PY)" || { echo "Missing $(VENV) — run 'make dev_install' first."; exit 1; }
	$(VENV_PY) frontend/colabllm.py --host $(HOST) --port $(PORT) $(ARGS)

dev_mock: ## Run in rehearsal mode (no Colab VM rented, 0 CU billed)
	@test -x "$(VENV_PY)" || { echo "Missing $(VENV) — run 'make dev_install' first."; exit 1; }
	$(VENV_PY) frontend/colabllm.py --mock --host $(HOST) --port $(PORT) $(ARGS)

check: ## Validate recipes.json and VM shell scripts
	@PY=$$(test -x "$(VENV_PY)" && echo "$(VENV_PY)" || echo "python3"); \
	$$PY scripts/recipe.py check && bash -n scripts/vllm.sh scripts/bootstrap.sh scripts/serve.sh scripts/llamacpp.sh scripts/infernix.sh scripts/ninfer.sh

test: ## Run offline unit test suites (scripts + frontend)
	@PY=$$(test -x "$(VENV_PY)" && echo "$(VENV_PY)" || echo "python3"); \
	$$PY scripts/recipe.py check && \
	$$PY -m unittest discover -s scripts -p 'test_*.py' -v && \
	$$PY -m unittest discover -s frontend -p 'test_*.py' -v

clean: ## Remove local .venv and Python bytecode caches
	rm -rf $(VENV)
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +

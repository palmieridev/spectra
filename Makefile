## ─────────────────────────────────────────────────────────────────────────────
## Stellar Spectra Analyzer — developer commands
##
## ML tasks use the uv-managed environment at packages/ml/.venv.
## Run `make` or `make help` to list available targets.
## ─────────────────────────────────────────────────────────────────────────────

UV         := uv
ML_DIR     := packages/ml
VENV       := $(ML_DIR)/.venv
ML_RUN     := PYTHONPATH="$(abspath $(ML_DIR))$${PYTHONPATH:+:$$PYTHONPATH}" $(UV) run --project $(ML_DIR) --locked
PYTHON     := $(ML_RUN) python
PYTEST     := $(ML_RUN) pytest
SRC        := $(ML_DIR)/src
TESTS      := $(ML_DIR)/tests
OUTPUT_DIR := models
SDSS_DATASET ?= data/processed/sdss.npz
SDSS_STARS   ?= 2000
SDSS_MIN_SNR ?= 15

.DEFAULT_GOAL := help

# ── Environment ───────────────────────────────────────────────────────────────

.PHONY: install
install: ## Create the Python 3.14 environment and install PyTorch and test tools
	$(UV) sync --project $(ML_DIR) --locked --extra dev

.PHONY: venv
venv: ## Print the path to the active uv virtual environment
	@$(PYTHON) -c "import sys; print(sys.prefix)"

# ── Testing ───────────────────────────────────────────────────────────────────

.PHONY: test
test: ## Run the full test suite
	$(PYTEST) $(TESTS)/

.PHONY: test-cov
test-cov: ## Run tests with HTML coverage report (opens in browser)
	$(PYTEST) $(TESTS)/ --cov=$(SRC) --cov-report=term-missing --cov-report=html
	@echo "Coverage report → htmlcov/index.html"

.PHONY: test-fast
test-fast: ## Run tests, skip markers: slow, gpu, integration
	$(PYTEST) $(TESTS)/ -m "not slow and not gpu and not integration"

.PHONY: test-gpu
test-gpu: ## Run only GPU-marked tests
	$(PYTEST) $(TESTS)/ -m gpu

# ── Training ──────────────────────────────────────────────────────────────────

.PHONY: train-dense
train-dense: ## Train Dense model on synthetic dummy data
	$(PYTHON) -m src.train \
		--model-type dense \
		--data-source dummy \
		--epochs 50 \
		--batch-size 64 \
		--output-dir $(OUTPUT_DIR)

.PHONY: train-conv1d
train-conv1d: ## Train Conv1D model on synthetic dummy data
	$(PYTHON) -m src.train \
		--model-type conv1d \
		--data-source dummy \
		--epochs 50 \
		--batch-size 128 \
		--output-dir $(OUTPUT_DIR)

.PHONY: train-sdss
train-sdss: ## Train Conv1D on a saved SDSS dataset, fetching it if absent
	@test -f "$(SDSS_DATASET)" || $(MAKE) fetch-sdss
	$(PYTHON) -m src.train \
		--model-type conv1d \
		--data-source sdss \
		--sdss-snapshot "$(SDSS_DATASET)" \
		--epochs 100 \
		--batch-size 128 \
		--output-dir $(OUTPUT_DIR)

# ── Smoke-tests (quick sanity checks) ────────────────────────────────────────

.PHONY: smoke
smoke: ## Quick 2-epoch training smoke-test for both architectures
	$(PYTHON) -m src.train --model-type dense  --data-source dummy --epochs 2 --n-stars 64 --output-dir "$(OUTPUT_DIR)"
	$(PYTHON) -m src.train --model-type conv1d --data-source dummy --epochs 2 --n-stars 64 --output-dir "$(OUTPUT_DIR)"

.PHONY: gpu-info
gpu-info: ## Print PyTorch GPU and CUDA information
	@$(PYTHON) -c "from src.gpu_config import get_device_info; import json; print(json.dumps(get_device_info(), indent=2))"

# ── Data ──────────────────────────────────────────────────────────────────────

.PHONY: fetch-sdss
fetch-sdss: ## Download and save a fresh SDSS dataset with labels and observation IDs
	$(PYTHON) -c 'import sys; from src.sdss_loader import SDSSLoader; spectra, _ = SDSSLoader().build_dataset(n_stars=int(sys.argv[2]), min_snr=float(sys.argv[3]), snapshot_path=sys.argv[1]); print(f"Saved {len(spectra)} spectra to {sys.argv[1]}")' "$(SDSS_DATASET)" "$(SDSS_STARS)" "$(SDSS_MIN_SNR)"

# ── Cleanup ───────────────────────────────────────────────────────────────────

.PHONY: clean
clean: ## Remove compiled Python files and test caches
	find $(SRC) $(TESTS) -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find $(SRC) $(TESTS) -type f -name "*.pyc"     -delete 2>/dev/null || true
	rm -rf $(ML_DIR)/.pytest_cache .pytest_cache htmlcov .coverage

.PHONY: clean-models
clean-models: ## Remove saved model checkpoints
	rm -rf $(OUTPUT_DIR)

.PHONY: clean-all
clean-all: clean clean-models ## Remove everything including the virtual environment
	rm -rf $(VENV)

# ── Help ──────────────────────────────────────────────────────────────────────

.PHONY: help
help: ## Show this help message
	@grep -E '^[a-zA-Z0-9_-]+:.*## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

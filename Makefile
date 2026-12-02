# Reproduce everything with `make all`; `make` alone lists the targets.
# Works with GNU make 3.81, the version macOS ships.

UV ?= uv
CONFIGS ?= configs/flights.yaml configs/backblaze.yaml
QUICK_CONFIG ?= configs/quick.yaml
SMOKE_CONFIG ?= configs/smoke.yaml
ADVENT = $(UV) run --frozen advent
# smoke never talks to the API: variables that are already set win over .env
OFFLINE = PRIOR_LABS_API_KEY= TABPFN_TOKEN= ADVENT_ALLOW_API=0

.DEFAULT_GOAL := help
.NOTPARALLEL:
.PHONY: help setup data run plots report all quick smoke dry-run budget test lint format

# $(call each,COMMAND): COMMAND --config C for every config C in CONFIGS. A failing config does
# not stop the others; the target fails at the end.
each = status=0; for config in $(CONFIGS); do $(1) --config $$config || status=$$?; done; \
	exit $$status

# The pipeline checks (smoke, quick) keep their runs, figures and summary in results/checks/,
# which is not committed: on a fresh clone they really run, and the README only ever shows the
# real experiments. TabPFN runs of `make quick` (only with ADVENT_ALLOW_API=1) are recorded in
# results/checks/runs.csv, outside the experiments' budget; the account limit still applies.
CHECKS = ADVENT_RESULTS_DIR="$(CURDIR)/results/checks"

# $(call check,CONFIG,ENV): prepare, run and draw one config, then write results/checks/summary.md.
# Failed runs (advent run exits 3) fail the target, after the figures and the summary are drawn.
define check
	$(ADVENT) data --config $(1)
	$(CHECKS) $(2) $(ADVENT) run --config $(1); status=$$?; \
		$(CHECKS) $(ADVENT) plots --config $(1) && $(CHECKS) $(ADVENT) report --no-readme && \
		exit $$status
endef

help: ## List the targets
	@echo "make <target>   (CONFIGS = $(CONFIGS))"
	@awk 'BEGIN {FS = ":.*## "} /^[a-z-]+:.*## / {printf "  %-8s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: ## Install the locked dependencies
	$(UV) sync --frozen

data: ## Download and prepare the datasets of CONFIGS
	$(call each,$(ADVENT) data)

run: ## Run the experiments of CONFIGS (finished runs are kept, not repeated)
	$(call each,$(ADVENT) run)

plots: ## Draw the figures from results/runs.csv
	$(ADVENT) plots

report: ## Write results/summary.md and the results table in README.md
	$(ADVENT) report

all: data run plots report ## Everything: download, prepare, all runs, figures, report

quick: ## Real-data check: flights of Nov 2025 (train) and Dec 2025 (test), a few minutes
	$(call check,$(QUICK_CONFIG))

smoke: ## Offline check on synthetic data, about a minute; never calls the API
	$(call check,$(SMOKE_CONFIG),$(OFFLINE))

dry-run: ## Planned runs of CONFIGS with free token quotes (needs the data and the key)
	$(call each,$(ADVENT) run --dry-run)

budget: ## Tokens spent so far and what is left of the budgets of CONFIGS
	$(ADVENT) budget --config $(CONFIGS)

test: ## Offline tests
	$(UV) run --frozen pytest -m "not network"

lint: ## Lint and check the formatting
	$(UV) run --frozen ruff check src tests
	$(UV) run --frozen ruff format --check src tests

format: ## Sort imports and format the code
	$(UV) run --frozen ruff check --select I --fix src tests
	$(UV) run --frozen ruff format src tests

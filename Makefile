# =============================================================================
# Makefile for the multi-omic survival project.
#
# Everything runs OFFLINE by default via the synthetic cohorts (SYNTHETIC flag).
# To use real cBioPortal data instead, run `make download` and then invoke the
# individual targets with `SYNTHETIC=`.
#
#   make setup        # pip install -e .
#   make all          # full offline pipeline (synthetic data -> figures)
# =============================================================================

PYTHON    ?= python
CONFIG    ?= configs/default.yaml
SYNTHETIC ?= --synthetic
HARMONIZE ?= zscore

.PHONY: setup synthetic download harmonize pam50 survival nested-cv \
        multiomics external random-sigs figures all test clean

setup:
	pip install -e .

# ---- Data --------------------------------------------------------------- #
synthetic:
	$(PYTHON) scripts/00_download.py --config $(CONFIG) --synthetic

download:
	$(PYTHON) scripts/00_download.py --config $(CONFIG)

# ---- Pipeline steps ----------------------------------------------------- #
harmonize:
	$(PYTHON) scripts/01_qc_harmonize.py --config $(CONFIG) $(SYNTHETIC) --method $(HARMONIZE)

pam50:
	$(PYTHON) scripts/02_pam50.py --config $(CONFIG) $(SYNTHETIC)

survival:
	$(PYTHON) scripts/03_survival_baselines.py --config $(CONFIG) $(SYNTHETIC)

nested-cv:
	$(PYTHON) scripts/04_nested_cv.py --config $(CONFIG) $(SYNTHETIC)

multiomics:
	$(PYTHON) scripts/05_multiomics.py --config $(CONFIG) $(SYNTHETIC)

external:
	$(PYTHON) scripts/06_external_validation.py --config $(CONFIG) $(SYNTHETIC) --method $(HARMONIZE)

random-sigs:
	$(PYTHON) scripts/07_random_signatures.py --config $(CONFIG) $(SYNTHETIC)

figures:
	$(PYTHON) scripts/08_figures.py --config $(CONFIG) $(SYNTHETIC)

# ---- Aggregate ---------------------------------------------------------- #
all: synthetic harmonize pam50 survival nested-cv multiomics external random-sigs figures
	@echo "Pipeline complete. See results/ and figures/."

test:
	pytest -q

clean:
	rm -rf data results figures
	find . -type d -name '__pycache__' -exec rm -rf {} +
	find . -type f -name '*.pkl' -delete
	rm -rf .pytest_cache src/*.egg-info *.egg-info

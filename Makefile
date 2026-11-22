# EMORA — frozen Mark 3 baseline operations
#
# Every target changes to the repository root first, so the working directory
# is unambiguous in CI, in containers, and from sub-shell invocations.
#
# `make` is optional sugar: every recipe below is the literal command written in
# docs/reproducibility.md, so each target can be run by hand if make is absent.
ROOT := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))

ifeq ($(OS),Windows_NT)
VENV_PYTHON := .venv/Scripts/python.exe
else
VENV_PYTHON := .venv/bin/python
endif

PYTHON ?= $(if $(wildcard $(ROOT)/$(VENV_PYTHON)),$(ROOT)/$(VENV_PYTHON),python)

.PHONY: help repro guard-test dvc-status tests check-eol

help:
	@echo "make repro       - reproduce the frozen Mark 3 validation baseline (validation-only)"
	@echo "make guard-test  - prove the sealed test-split guard blocks and allows correctly"
	@echo "make dvc-status  - show the DVC pipeline status (local only; no remote configured)"
	@echo "make tests       - run the Python test suite"

repro:
	cd "$(ROOT)" && $(PYTHON) -m emora.eval.baseline

guard-test:
	cd "$(ROOT)" && $(PYTHON) -m emora.protection --self-test

dvc-status:
	cd "$(ROOT)" && $(PYTHON) -m dvc status

tests:
	cd "$(ROOT)" && $(PYTHON) -m pytest tests -q --no-header -p no:cacheprovider

check-eol:
	python scripts/check_eol.py

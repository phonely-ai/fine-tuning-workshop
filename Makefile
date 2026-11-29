# Developer commands. Everything here runs on a laptop with no GPU and no AWS account.
PY ?= .venv/bin/python
SHELL := /bin/bash

.PHONY: help venv test lint data notebooks dev dev-stop check

help:
	@echo "make venv       create .venv with everything needed to develop and test"
	@echo "make test       unit + integration tests, then run every notebook headless (dev mode)"
	@echo "make lint       ruff, shellcheck, cfn-lint"
	@echo "make data       regenerate content/data from bankdesk (deterministic)"
	@echo "make notebooks  rebuild content/notebooks from content/build_notebooks.py"
	@echo "make dev        start the API, a mock LLM and a mock worker on localhost"
	@echo "make dev-stop   stop them"
	@echo "make check      lint + test"

venv:
	uv venv .venv --python 3.12
	uv pip install --python $(PY) -e '.[api,hub,notebook,dev]'

test:
	$(PY) -m pytest

lint:
	.venv/bin/ruff check src dev tests content
	.venv/bin/shellcheck workshop bootstrap/*.sh bootstrap/*/*.sh dev/*.sh $$(grep -rl '^#!/bin/bash\|^#!/usr/bin/env bash' bootstrap/*/ 2>/dev/null | grep -v '\.sh$$' | sort -u)
	.venv/bin/cfn-lint infra/*.yaml

data:
	$(PY) -m bankdesk.make_data
	$(PY) -m bankdesk.make_data --habits
	$(PY) -m bankdesk.wording

notebooks:
	$(PY) content/build_notebooks.py

dev:
	./dev/run_dev.sh

dev-stop:
	./dev/stop_dev.sh

check: lint test

PYTHON ?= .venv/bin/python
PYTHON39 ?= .venv39/bin/python

.PHONY: help install install-39 test test-matrix simulate coverage typecheck docs dist

help:
	@echo "notproven"
	@echo ""
	@echo "  make install      editable install with dev extras (3.13)"
	@echo "  make install-39   the same on 3.9, the floor of the support range"
	@echo "  make test         run the suite on 3.13"
	@echo "  make test-matrix  run it on both ends of the support range"
	@echo "  make simulate     re-run the coverage simulations (~4 min)"
	@echo "  make coverage     the suite with line coverage"
	@echo "  make typecheck    mypy over the package (py.typed promises this passes)"
	@echo "  make docs         regenerate docs/api.md from the code"
	@echo "  make dist         build sdist and wheel, then twine check"
	@echo ""
	@echo "3.9 is not aspirational: prognostic-optimism, one of the three"
	@echo "back-fill targets, runs on it. Both interpreters are installed"
	@echo "locally, so the matrix is verified here and not only in CI."

install:
	$(PYTHON) -m pip install --only-binary=:all: -e ".[dev]"

install-39:
	$(PYTHON39) -m pip install --only-binary=:all: -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

# Coverage simulations behind docs/why-clustered-bootstrap.md. numpy only,
# about four minutes. Results are committed because the write-up cites them and
# a test checks every figure against them.
simulate:
	$(PYTHON) simulations/clustering.py
	$(PYTHON) simulations/observed_icc.py

# Runs both. The 3.9 leg is the one that catches `X | None` and other syntax
# that a 3.13-only run would wave through.
test-matrix:
	@echo "--- 3.13 ---" && $(PYTHON) -m pytest -q
	@echo "--- 3.9 ----" && $(PYTHON39) -m pytest -q

coverage:
	$(PYTHON) -m pytest -q --cov --cov-report=term-missing

typecheck:
	$(PYTHON) -m mypy notproven

docs:
	$(PYTHON) scripts/api_docs.py

# Builds only. Uploading to PyPI is a separate, deliberate step.
dist:
	rm -rf dist build
	$(PYTHON) -m build
	$(PYTHON) -m twine check --strict dist/*

.DEFAULT_GOAL := help

POETRY ?= poetry run
PYTHON_DIRS := examples src tests docs
PACKAGE_DIR := src/tedi
DOCS_BUILD_DIR ?= docs/_build/html
MPLBACKEND ?= Agg

.PHONY: help check-format fix-format check-lint check-type check-docstring \
	check-static fix-static run-tests run-examples build-docs build-package \
	check-package check-all

help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "Code quality:"
	@echo "  check-format     Check Black formatting and import order"
	@echo "  fix-format       Apply Black formatting and sort imports"
	@echo "  check-lint       Run flake8"
	@echo "  check-type       Run mypy on the package"
	@echo "  check-docstring  Run pydocstyle on the package"
	@echo "  check-static     Run all non-mutating static checks"
	@echo "  fix-static       Format code, then run the remaining static checks"
	@echo ""
	@echo "Tests and builds:"
	@echo "  run-tests        Run tests with coverage and strict runtime warnings"
	@echo "  run-examples     Run all examples"
	@echo "  build-docs       Build documentation with warnings as errors"
	@echo "  build-package    Build wheel and source distribution"
	@echo "  check-package    Validate package metadata, lock file, and artifacts"
	@echo "  check-all        Run static checks, tests, docs, and package checks"

check-format:
	find $(PYTHON_DIRS) -name '*.py' -exec $(POETRY) black --check {} \;
	$(POETRY) isort --check-only --profile black $(PYTHON_DIRS)

fix-format:
	find $(PYTHON_DIRS) -name '*.py' -exec $(POETRY) black {} \;
	$(POETRY) isort --profile black $(PYTHON_DIRS)

check-lint:
	$(POETRY) flake8 --extend-ignore=E203 $(PYTHON_DIRS)

check-type:
	$(POETRY) mypy $(PACKAGE_DIR)

check-docstring:
	$(POETRY) pydocstyle $(PACKAGE_DIR)

check-static: check-format check-lint check-type check-docstring

fix-static: fix-format
	$(MAKE) check-lint check-type check-docstring

run-tests:
	$(POETRY) pytest --cov=$(PACKAGE_DIR) --cov-report=term-missing -vv \
		-W error::RuntimeWarning

run-examples:
	MPLBACKEND=$(MPLBACKEND) examples/run_examples.sh

build-docs:
	$(POETRY) sphinx-build -W --keep-going -b html docs $(DOCS_BUILD_DIR)

build-package:
	poetry build

check-package: build-package
	poetry check --lock
	$(POETRY) twine check dist/*

check-all: check-static run-tests build-docs check-package

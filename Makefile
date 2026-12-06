PYTHON ?= python3
LOOPQ := $(PYTHON) -m loopq.cli

.PHONY: help doctor config test test-core test-mlx test-torch test-quality smoke lint ci

help:
	@echo "Targets:"
	@echo "  doctor       environment/dependency/path report"
	@echo "  config       resolved runtime configuration"
	@echo "  test         deterministic offline unit suites (core + available MLX/Torch)"
	@echo "  test-core    engineering-layer unit tests only"
	@echo "  test-mlx     MLX offline tests (CPU-pinned)"
	@echo "  test-torch   Torch CPU tests"
	@echo "  test-quality environment-sensitive mixed-precision quality gate"
	@echo "  smoke        import and CLI --help smoke checks"
	@echo "  lint         ruff check on the engineering package"
	@echo "  ci           doctor + test + smoke + lint"

doctor:
	$(LOOPQ) doctor

config:
	$(LOOPQ) config

test:
	$(LOOPQ) test --suite all

test-core:
	$(LOOPQ) test --suite core

test-mlx:
	$(LOOPQ) test --suite mlx

test-torch:
	$(LOOPQ) test --suite torch

test-quality:
	$(LOOPQ) test --suite quality

smoke:
	$(LOOPQ) smoke

lint:
	$(PYTHON) -m ruff check loopq tests/test_engineering.py

ci: doctor test smoke lint

.PHONY: preflight test verify check-claims demo

preflight:
	@python3 scripts/preflight.py

test:
	uv run --locked pytest -q

verify:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy
	uv run --locked pytest -q

# The two targets below fail on purpose until their phase, so nothing looks done early.
check-claims:
	@echo "check-claims: not built yet (Phase 6)"; exit 1

demo:
	@echo "demo: not built yet (Phase 5)"; exit 1

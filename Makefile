.PHONY: preflight test verify verify-web check-claims demo

preflight:
	@python3 scripts/preflight.py

test:
	uv run --locked pytest -q

verify:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy
	uv run --locked pytest -q

# The demo page. Needs Node and a browser: cd web && npx playwright install chromium
verify-web:
	cd web && npm ci && npm run build && npm test

demo:
	cd web && npm ci && npm run build && npm run preview

# Fails on purpose until it is written, so nothing looks done early.
check-claims:
	@echo "check-claims: not built yet"; exit 1

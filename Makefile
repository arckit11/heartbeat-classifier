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

# Every number in the README must come from a file in reports/.
check-claims:
	uv run --locked python scripts/check_claims.py

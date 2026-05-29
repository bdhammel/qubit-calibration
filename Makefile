.PHONY: tidy lint

# Auto-fix imports, formatting, and safe lint issues
tidy:
	ruff check --select I --fix .
	ruff format .

# Static analysis — no changes, just report
lint:
	ruff check .
	mypy .

pip-install:
	uv pip compile requirements.in -o requirements.txt
	uv pip sync requirements.txt
	uv pip install -e ./calibration_envs

.PHONY: test snapshot report bench

test:
	uv run pytest

snapshot:
	uv run python -m volsurf.data.snapshot

bench:
	uv run python -m volsurf.benchmarks

report:
	uv run python scripts/run_all.py

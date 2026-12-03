.PHONY: test lint typecheck demo

test:
	python -m pytest -q

lint:
	ruff check src tests examples

typecheck:
	python -m mypy src/reasontree

demo:
	reasontree demo

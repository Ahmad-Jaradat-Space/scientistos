.PHONY: test lint check demo
test:
	pytest
lint:
	ruff check src tests
check: lint test
	python -m compileall -q src
demo:
	python examples/minimal.py

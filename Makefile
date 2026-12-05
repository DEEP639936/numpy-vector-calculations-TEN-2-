.PHONY: install test lint typecheck demo clean
install:
	pip install -e ".[dev]"
test:
	pytest
lint:
	ruff check . && ruff format --check .
typecheck:
	mypy src
demo:
	python -m numpy_vector_calc
clean:
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache .coverage *.egg-info

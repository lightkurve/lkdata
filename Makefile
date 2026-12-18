.PHONY: all clean pytest coverage flake8 black mypy isort

CMD:=uvx nox -s
PYMODULE:=src
TESTS:=tests

install:
	uv sync
	uv run prek install

# Run the unit tests using `pytest`
pytest:
	$(CMD) tests

lint:
	$(CMD) lint

# Generate a unit test coverage report using `pytest-cov`
coverage:
#	$(CMD) pytest --cov=$(PYMODULE) $(TESTS) --cov-report html
	uv run coverage run -m pytest $(PYMODULE) $(TESTS)

# Perform static type checking using `mypy`
mypy:
	uv run mypy $(PYMODULE) $(TESTS)

# Check all the files against pre-commit hooks
check:
	uvx prek run

docs:
	$(CMD) --non-interactive docs

build:
	$(CMD) build

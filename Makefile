
PYTHON ?= python
VENV = .venv

# Detect the virtual environment Python executable
ifeq ($(OS),Windows_NT)
    VENV_PYTHON = $(VENV)/Scripts/python.exe
    PYTHON_CMD = python
else
    VENV_PYTHON = $(VENV)/bin/python
    PYTHON_CMD = python3
endif

.PHONY: install test run clean

install:
	$(PYTHON_CMD) -m venv $(VENV)
	$(VENV_PYTHON) -m pip install --upgrade pip setuptools wheel
	$(VENV_PYTHON) -m pip install --only-binary=:all: numpy pandas scikit-learn statsmodels matplotlib plotly pytest

test:
	$(VENV_PYTHON) -m pytest tests/ -v

run:
	$(VENV_PYTHON) src/main.py

clean:
	$(PYTHON_CMD) -c "import pathlib, shutil; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__') if p.is_dir()]"
	$(PYTHON_CMD) -c "import shutil; shutil.rmtree('.venv', ignore_errors=True)"

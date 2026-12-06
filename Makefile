
PYTHON ?= python3
VENV = .venv

# Detect the virtual environment Python executable
ifeq ($(OS),Windows_NT)
    VENV_PYTHON = $(VENV)/Scripts/python.exe
else
    VENV_PYTHON = $(VENV)/bin/python
endif

.PHONY: install test run clean

install:
	$(PYTHON) -m venv $(VENV)
	$(VENV_PYTHON) -m pip install --upgrade pip
	$(VENV_PYTHON) -m pip install numpy pandas scikit-learn statsmodels matplotlib plotly pytest

test:
	$(VENV_PYTHON) -m pytest tests/ -v

run:
	$(VENV_PYTHON) src/main.py

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p) for p in pathlib.Path('.').rglob('__pycache__') if p.is_dir()]"
	$(PYTHON) -c "import shutil; shutil.rmtree('.venv', ignore_errors=True)"

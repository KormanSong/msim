# Repository Guidelines

## Project Structure & Module Organization
The top level holds `main.py` for quick smoke tests and the `msimlib/` package that powers the library entry point (`msimlib/__main__.py`) and shared defaults (`msimlib/default_config.yml`). Keep reusable logic inside `msimlib/` subpackages; reserve `main.py` for thin CLI wiring. Place any new configuration templates alongside `default_config.yml`, and keep experimental notebooks or data out of the repository root.

## Build, Test, and Development Commands
Set up a local environment with `python -m venv .venv && source .venv/bin/activate`, then install the project in editable mode via `pip install -e .`. Run `python main.py` for a fast end-to-end check, or `python -m msimlib` to execute the package module directly. When adding dependencies, update `pyproject.toml` (and `requirements.txt` if you mirror them) before committing.

## Coding Style & Naming Conventions
Code targets Python 3.12; stick to PEP 8 defaults (4-space indents, 88-character lines). Use `snake_case` for functions and variables, `PascalCase` for classes, and keep module names short and descriptive. Prefer explicit imports from `msimlib` over relative wildcards, and document public entry points with concise docstrings. YAML configuration keys should remain lowercase with hyphen separators for readability.

## Testing Guidelines
We use `pytest`; create a `tests/` directory when adding coverage. Name files `test_<feature>.py`, mirror the package layout, and isolate external resources behind fixtures. Run `pytest -q` before opening a pull request, and include regression tests alongside any bug fix. Aim to cover new branch paths and configuration handling logic in `default_config.yml`.

## Commit & Pull Request Guidelines
Write commits in the imperative mood (e.g., "Add CLI runner"); keep the subject under 72 characters and include detail in the body when changing behavior. For pull requests, link related issues, summarize user-visible effects, list commands or tests exercised, and attach configuration updates or screenshots when UI-facing. Small, focused PRs speed up review and reduce merge risk.

## Configuration Tips
Edit `msimlib/default_config.yml` sparingly and document format changes in the pull request. When introducing new settings, provide safe defaults and note any required secrets in the PR description—never commit credentials.

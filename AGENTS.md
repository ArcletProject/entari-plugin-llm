# AGENTS.md

## Repository shape

- `entari-plugin-llm` is a Python >=3.11 LLM & agent application framework built on top of `arclet-entari`. The only published package is `src/entari_plugin_llm/` (`[tool.pdm.build] includes = ["src"]`).
- Root-level scripts and fixtures are a manual test bed, not library code: `main*.py`, `exam*.py`, `sysmod_test.py`, `example_plugin*.py`, `example_plugins/`, `example*.yml`, `*.db`, `out_new.json`. Most are untracked. Do not move, format, or commit them unless asked.
- Version is defined in pyproject.toml metadata.

## Commands and verification

- Lint: `ruff check .`
- Format: `ruff format .` (fixes imports, docstrings, and whitespace; does not reformat code) + `ruff check --select I --fix .` (fixes import order). `black` is not installed here; `ruff` is.
- Tests: there is one `tests/` directory with unittest. pytest is not a dev dependency. Verify changes with ruff plus a focused script/manual run; never claim tests passed.

- PDM/WSL trap: this checkout may be opened from WSL while `.pdm-python` points at a Windows venv (`D:/.../.venv/Scripts/python.exe`). If the venv layout does not match the host (e.g. WSL sees `Scripts/` instead of `bin/`), do not reuse it or let PDM recreate `.venv`—create a separate venv with a different directory name instead (`python -m venv .venv-linux` then `pdm use .venv-linux/bin/python`). Running `pdm run ...` against the mismatched venv **recreates `.venv`**, destroying the Windows environment.
- Line endings: the worktree is CRLF while the index is LF, so `git status` marks every tracked file modified. `git diff --ignore-space-at-eol` is empty. Review with that flag and never commit whitespace-only churn.

## Conventions

- Format at 120 columns, target py311. Public re-exports use explicit `from x import y as y`.
- Add comments only for non-obvious invariants; hot-reload code uses Chinese docstrings—match local style there.

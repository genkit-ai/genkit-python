# Genkit Python

Read `.agents/skills/contributing-to-genkit-python/SKILL.md` before adding or changing anything a user imports, calls, passes in, or gets back, in core or a plugin. Its `references/` directory covers plugin layout, generated wire types, PR descriptions, and running the Dev UI on a shared machine.

## Workspace & Dependencies

- Use `uv` only (never `pip install` or `poetry`).
- Run `uv sync --frozen` by default when dependencies are unchanged.
- When `pyproject.toml` changes, resolve PyPI packages with `uv lock` and `uv sync` (or `uv add --package <package>` / `uv remove --package <package>`, or `--group dev`/`lint` for root dependency groups, since bare `uv add` edits the root `pyproject.toml`) and include both `pyproject.toml` and `uv.lock` (do not pull from git, URL, or local path overrides). Follow `docs/dependencies.md` for version bounds enforced by `just check`.

## Tests & License Headers

- Place package tests in `packages/<package>/tests/*_test.py` (never beside source files under `src/`).
- Run a single test or file with `uv run --no-sync pytest <path>::<test>`.
- New `.py` files must carry the same Apache-2.0 `Copyright <year> Google LLC` header (with `SPDX-License-Identifier: Apache-2.0`) as neighboring files.

## Checks

Run these from the repo root before opening a PR:

- `just lint`: format with `ruff` and run `ty`, `pyrefly`, and `pyright`
- `just test`: run `pytest`
- `just check`: verify workspace consistency (versions, naming, deps)
- `./bin/check_license`: check Apache-2.0 headers

## Commit & PR Titles

- Use Conventional Commits, max 120 chars (`.github/commitlint.config.js`).
- Scope commits and PRs as `py/<package>` with the `genkit-` prefix dropped (e.g., `fix(py/openai): ...`), or `py` for core `genkit` (e.g., `fix(py): ...`).

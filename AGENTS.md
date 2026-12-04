# Genkit Python

Read `.agents/skills/contributing-to-genkit-python/SKILL.md` before adding or changing anything a user imports, calls, passes in, or gets back, in core or a plugin. Its `references/` directory covers plugin layout, generated wire types, PR descriptions, and running the Dev UI on a shared machine.

## Checks

Run these from the repo root before opening a PR:

- `just lint`: format with `ruff` and run `ty`, `pyrefly`, and `pyright`
- `just test`: run `pytest`
- `just check`: verify workspace consistency (versions, naming, deps)
- `./bin/check_license`: check Apache-2.0 headers

PR titles use Conventional Commits, max 120 chars (`.github/commitlint.config.js`).

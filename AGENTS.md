# Contributor guidelines

- Write docstrings, comments, error messages, documentation, and tutorials in English with American spelling.
- Write commit messages in English as `type(scope): summary`.
- Run the standard checks before committing: `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, and `uv run --locked pytest`.
- Do not modify the SHA-pinned files in `src/cathamip/resources/` (`manifest.json`, `basis.json`, the model weights, and `DFT_DATA19.zip`).
- When you change a file ported from OpenMX, update its "Last modified" date and the table in `THIRD_PARTY_NOTICES.md`.

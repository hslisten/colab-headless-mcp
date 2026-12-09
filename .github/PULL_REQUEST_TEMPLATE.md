## Summary

- What changed and why?

## Checklist

- [ ] Keeps `src/colab_headless_mcp/` zero third-party runtime dependencies (Python 3.10+ stdlib only)
- [ ] Preserves credential isolation (`refresh_token` / secrets never leave localhost or leak in errors)
- [ ] `uv run --group dev ruff check .` passes
- [ ] `uv run --group dev ruff format --check .` passes
- [ ] `uv run --group dev mypy src/colab_headless_mcp` passes
- [ ] `uv run --group dev pytest -q` passes with unit tests covering new behavior

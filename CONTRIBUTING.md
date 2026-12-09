# Contributing to colab-headless-mcp

Contributions are welcome! Please keep these core principles in mind:

1. **Zero external runtime dependencies**: `src/colab_headless_mcp/` must remain pure Python 3.10+ standard library.
2. **Security first**: never log, echo, or persist long-lived tokens (`refresh_token`, `client_secret`) or arbitrary local files to remote Colab runtimes.
3. **Keep hardware specs single-source**: update `SPECS` and `SPEC_ALIASES` in `src/colab_headless_mcp/config.py`; tool schemas derive their spec lists automatically.
4. **Keep the MCP surface lean**: prefer clean, orthogonal parameters on existing tools over proliferating redundant tools.
5. **Run all quality gates before opening a PR**:
   ```bash
   uv run --group dev ruff check .
   uv run --group dev ruff format --check .
   uv run --group dev mypy src/colab_headless_mcp
   uv run --group dev pytest --cov=colab_headless_mcp -q
   uv build
   ```

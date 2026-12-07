# Contributing to colab-headless-mcp

Contributions are welcome! Please keep these core principles in mind:

1. **Zero external runtime dependencies**: `src/colab_headless_mcp/` must remain pure Python 3.10+ standard library.
2. **Security first**: never log, echo, or persist long-lived tokens or arbitrary local files to remote Colab runtimes.
3. **Test & lint before submitting**:
   ```bash
   uv run --group dev ruff check .
   uv run --group dev pytest -q
   ```
4. **Keep hardware specs single-source**: update `SPECS` and `SPEC_ALIASES` in `src/colab_headless_mcp/config.py`; tool schemas derive their spec lists automatically.

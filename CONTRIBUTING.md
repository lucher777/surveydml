# Contributing to surveydml

Contributions, bug reports, and methodological extensions are welcome.

## Development Workflow

1. Fork the repository and create a feature branch from `main`.
2. Install development dependencies: `pip install -e ".[dev]"` (or set `PYTHONPATH=src`).
3. Ensure all public classes and functions carry complete docstrings.
4. Run the full test suite before opening a pull request:

```bash
pytest
```

## Coding Standards

- Follow PEP 8 formatting with explicit type annotations.
- Keep `numpy`, `scipy`, and `scikit-learn` as the only hard runtime dependencies; keep `pandas` and `matplotlib` strictly optional.
- Add unit tests covering statistical accuracy, numerical parity, and input validation for every new estimator or variance method.

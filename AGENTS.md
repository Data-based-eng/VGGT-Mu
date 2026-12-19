# Agents

## Project overview for agents

VGGT-Mu is a Python package (`vggtmu`) that provides lightweight relative pose regression. The package source resides in `src/vggtmu/`, with primary entry points in `src/vggtmu/__init__.py`, `src/vggtmu/model.py`, `demo.py`, `eval.py`, and `train.py`. Subpackages include `src/vggtmu/benchmarks/`, `src/vggtmu/reconstruction/`, and `src/vggtmu/train/`. The project requires Python 3.10 or later and PyTorch 2.2 or later, as declared in `pyproject.toml`.

## Build, test, and verification commands

```bash
uv sync
uv build
uv run --isolated --no-project --with dist/*.whl tests/test_smoke.py
```

- Install dependencies: `uv sync`
- Build: `uv build`
- Smoke test: `tests/test_smoke.py`, executed in the continuous integration workflow through the `uv-build` composite action in `.github/actions/uv-build/action.yml`.
- Test files: `tests/test_smoke.py` and `tests/test_reconstruction.py`.
- Lint configuration: Ruff is declared in the `dev` optional dependencies in `pyproject.toml`, with `line-length = 140` under `[tool.ruff]`. No separate lint command is configured in the repository workflows.
- Format: No formatter is configured.
- Typecheck: No typechecker is configured.

## Repository structure

- `src/vggtmu/`: Package source, including model, geometry, solver, conditioning, odometry, and input and output modules.
- `src/vggtmu/benchmarks/`: Benchmark implementations for relative pose, visual localization, structure from motion, odometry, reconstruction, and complexity.
- `src/vggtmu/reconstruction/`: Reconstruction implementation, including matching and refinement.
- `src/vggtmu/train/`: Training data, loss, and teacher modules.
- `tests/`: Test files for smoke behavior and reconstruction.
- `assets/`: Repository media assets.
- `demo.py`: Demonstration entry point.
- `eval.py`: Evaluation entry point.
- `train.py`: Training entry point.
- `pyproject.toml`: Project metadata, dependencies, optional dependencies, build configuration, and Ruff configuration.
- `.github/workflows/`: Build and publish workflows.
- `docs/`: Documentation, including the documentation ruleset.

## Code style and conventions

- Python code follows the Ruff configuration in `pyproject.toml`, with a line length of 140.
- Package code uses the `src/` layout declared by the `uv_build` build backend in `pyproject.toml`.
- Optional feature dependencies are grouped in `pyproject.toml` under the `eval`, `sfm`, `odometry`, `reconstruction`, `train`, and `dev` extras.

## Boundaries and prohibitions

- Agents MUST comply with [the documentation rules](./docs/DOCUMENTATION_RULES.md).
- Agents MUST NOT commit secrets, credentials, or populated environment files.
- Agents MUST NOT modify the `LICENSE` file legal text.
- Agents MUST derive every command, version, and path in documentation from repository evidence.
- Agents MUST NOT disable tests or bypass verification to complete a change.

## Authoritative documentation references

- [Documentation rules](./docs/DOCUMENTATION_RULES.md)
- [Repository readme](./README.md)
- [Repository changelog](./CHANGELOG.md)

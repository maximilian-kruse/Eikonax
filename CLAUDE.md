# Eikonax

JAX-based differentiable solver for the anisotropic eikonal equation on triangulated meshes. Python >= 3.14, managed with pixi (no pip support). Source in `src/eikonax/`, tests in `test/`, tutorials as notebooks in `examples/`, Sphinx docs in `docs/`.

## Commands

- `pixi run test`: run the test suite (also executes the example notebooks)
- `pixi run lint` / `pixi run format`: ruff check / format
- `pixi run -e docs docs`: build the docs (warnings are errors)
- `pixi run pre-commit run --all-files`: all hooks

## Conventions

- Eikonax is low-level and explicit: no facade or implicit convenience layers.
- Keep `assert` statements as written; do not convert them to exceptions.
- Docstrings are reStructuredText (Google-style sections via napoleon).
- Computation is single precision (`float32`) by design.
- No coverage tooling. Keep things simple.
- Commit via pull requests to `main`; versions come from git tags (hatch-vcs), tags `v*` deploy the docs.

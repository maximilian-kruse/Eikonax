"""Regression tests for the example notebooks.

All code cells of each notebook in `examples/` are executed in-process, so no Jupyter kernel is
required. Besides checking that the notebooks run without errors, we pin key numerical results.
"""

import contextlib
import functools
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pytest

# Render off-screen, the notebooks are executed without a display
mpl.use("Agg")

pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")

EXAMPLES_DIR = Path(__file__).parents[2] / "examples"
NOTEBOOKS = sorted(path.stem for path in EXAMPLES_DIR.glob("*.ipynb"))
RTOL = 1e-3


# ==================================================================================================
def _remove_ipython_magics(source: str) -> str:
    """Drop line magics such as `%config`, which are not Python and have no effect off-screen."""
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith("%"))


# ==================================================================================================
@functools.cache
def run_notebook(name: str) -> dict:
    """Execute all code cells of an example notebook and return its namespace."""
    notebook = nbformat.read(EXAMPLES_DIR / f"{name}.ipynb", as_version=4)
    namespace = {"__name__": name}
    # Notebooks load data relative to their own directory
    with contextlib.chdir(EXAMPLES_DIR):
        for index, cell in enumerate(notebook.cells):
            if cell.cell_type == "code":
                source = _remove_ipython_magics(cell.source)
                exec(compile(source, f"{name}.ipynb[cell {index}]", "exec"), namespace)  # noqa: S102
    plt.close("all")
    return namespace


# ==================================================================================================
def test_all_notebooks_are_found():
    assert {"forward_solver", "parametric_derivatives"} <= set(NOTEBOOKS)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs(name):
    run_notebook(name)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_solution_is_converged(name):
    namespace = run_notebook(name)
    solution = namespace["solution"]
    assert solution.converged
    assert solution.num_unreached == 0
    assert np.asarray(solution.values).dtype == np.float32


def test_forward_solver_results():
    solution = run_notebook("forward_solver")["solution"]
    values = np.asarray(solution.values)
    assert solution.num_iterations == 151
    assert values[0] == 0
    assert values.max() == pytest.approx(1.14727, rel=RTOL)
    assert values.sum() == pytest.approx(7194.13, rel=RTOL)


def test_parametric_derivatives_results():
    namespace = run_notebook("parametric_derivatives")
    solution = namespace["solution"]
    values = np.asarray(solution.values)
    assert solution.num_iterations == 5
    assert values.max() == pytest.approx(1.57151, rel=RTOL)

    expected_gradient = [
        -0.33886573,
        -2.9612453,
        0.0,
        -0.6734411,
        0.0,
        -0.50177884,
        -0.28431192,
        -0.13747689,
    ]
    np.testing.assert_allclose(namespace["total_grad"], expected_gradient, rtol=RTOL, atol=1e-4)

    # The error against finite differences decreases with the step width, down to the round-off
    # level of single precision
    errors = np.asarray(namespace["errors"])
    assert errors.min() < 2e-3
    assert errors[-1] > 10 * errors.min()
    assert np.argmin(errors) > 0

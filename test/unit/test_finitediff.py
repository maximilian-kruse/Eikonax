from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np
import pytest

from eikonax import finitediff, solver, tensorfield


def _func(x: np.ndarray) -> np.ndarray:
    return np.array([x[0] ** 2, np.sin(x[1]), x[0] * x[1]])


def _exact_partial(x: np.ndarray, index: int) -> np.ndarray:
    if index == 0:
        return np.array([2 * x[0], 0.0, x[1]])
    return np.array([0.0, np.cos(x[1]), x[0]])


# step width, tolerance: first-order stencils lose O(h), the central one O(h^2)
@pytest.mark.parametrize(
    ("stencil", "tolerance"),
    [
        (finitediff.finite_diff_1_forward, 1e-4),
        (finitediff.finite_diff_1_backward, 1e-4),
        (finitediff.finite_diff_1_central, 1e-7),
    ],
    ids=["forward", "backward", "central"],
)
@pytest.mark.parametrize("index", [0, 1])
def test_finite_difference_stencils(stencil, tolerance, index):
    eval_point = np.array([0.7, 1.3])
    original_point = eval_point.copy()
    derivative = stencil(_func, eval_point, 1e-5, index)
    np.testing.assert_allclose(derivative, _exact_partial(original_point, index), atol=tolerance)
    # the stencils perturb the evaluation point in place and must restore it
    np.testing.assert_allclose(eval_point, original_point, rtol=1e-12)


# --------------------------------------------------------------------------------------------------
def _linear_map_mocks(matrix: np.ndarray) -> tuple[solver.Solver, tensorfield.TensorField]:
    """Mocks for which the solution is `matrix @ parameters`, so the exact Jacobian is `matrix`."""
    eikonax_solver = create_autospec(solver.Solver, instance=True)
    eikonax_solver.run.side_effect = lambda field: SimpleNamespace(values=matrix @ field)
    tensor_field = create_autospec(tensorfield.TensorField, instance=True)
    tensor_field.assemble_field.side_effect = lambda parameters: parameters
    return eikonax_solver, tensor_field


def test_compute_fd_jacobian_of_linear_map():
    """For a linear map every stencil is exact, so this checks the assembly of the Jacobian."""
    matrix = np.array([[1.0, -2.0, 0.5], [0.0, 3.0, 1.0], [4.0, 0.0, -1.0], [2.0, 2.0, 2.0]])
    eikonax_solver, tensor_field = _linear_map_mocks(matrix)
    jacobian = finitediff.compute_fd_jacobian(
        eikonax_solver=eikonax_solver,
        tensor_field=tensor_field,
        stencil=finitediff.finite_diff_1_central,
        eval_point=np.array([0.3, 0.6, 0.9]),
        step_width=1e-2,
    )
    assert jacobian.shape == matrix.shape
    np.testing.assert_allclose(jacobian, matrix, atol=1e-8)

import numpy as np
import pytest
import scipy.sparse as sp

from eikonax import derivator


def _causal_system_matrix() -> sp.coo_array:
    """G_u of a DAG whose topological order differs from the order of the solution values.

    Vertex 0 is the source, 1 is updated from 0, 2 from 0 and 3, 3 from 1: the update of vertex 2
    uses vertex 3, which has a larger solution value than vertex 2 (as on obtuse triangles).
    """
    rows = [1, 2, 2, 3]
    cols = [0, 0, 3, 1]
    values = [1.0, 0.4, 0.6, 1.0]
    return sp.coo_array((values, (rows, cols)), shape=(4, 4))


# Tolerances: the float32 solves agree with a float64 reference to about 7e-8 (eps = 1.2e-7)
def test_derivative_solver_follows_dependency_order():
    partial_solution = _causal_system_matrix()
    derivative_solver = derivator.DerivativeSolver(4, partial_solution)
    rhs = np.array([0.3, -1.0, 2.0, 0.5])
    system = np.eye(4) - partial_solution.toarray()
    np.testing.assert_allclose(
        derivative_solver.solve_backward(rhs), np.linalg.solve(system.T, rhs), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        derivative_solver.solve_forward(rhs), np.linalg.solve(system, rhs), rtol=1e-6, atol=1e-6
    )


def test_derivative_solver_handles_mutual_dependencies():
    """Two vertices updating each other form a strongly connected component of size two."""
    rows = [1, 2, 3, 3, 4]
    cols = [0, 3, 2, 1, 3]  # 2 <- 3 and 3 <- 2 (and 1), 4 <- 3
    values = [1.0, 1.0, 0.3, 0.7, 1.0]
    partial_solution = sp.coo_array((values, (rows, cols)), shape=(5, 5))
    derivative_solver = derivator.DerivativeSolver(5, partial_solution)
    rhs = np.array([0.3, -1.0, 2.0, 0.5, 1.5])
    system = np.eye(5) - partial_solution.toarray()
    np.testing.assert_allclose(
        derivative_solver.solve_backward(rhs), np.linalg.solve(system.T, rhs), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        derivative_solver.solve_forward(rhs), np.linalg.solve(system, rhs), rtol=1e-6, atol=1e-6
    )


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32_input", "float64_input"])
def test_derivative_solver_computes_in_float32(dtype):
    partial_solution = _causal_system_matrix().astype(dtype)
    derivative_solver = derivator.DerivativeSolver(4, partial_solution)
    rhs = np.ones(4, dtype=np.float64)
    assert derivative_solver.sparse_system_matrix.dtype == np.float32
    assert derivative_solver.sparse_permutation_matrix.dtype == np.float32
    assert derivative_solver.solve_backward(rhs).dtype == np.float32
    assert derivative_solver.solve_forward(rhs).dtype == np.float32


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method_name", ["solve_backward", "solve_forward"])
def test_derivative_solver_rejects_right_hand_side_of_wrong_size(method_name):
    derivative_solver = derivator.DerivativeSolver(4, _causal_system_matrix())
    with pytest.raises(ValueError):  # noqa: PT011 (the message is NumPy's, not ours)
        getattr(derivative_solver, method_name)(np.ones(3))

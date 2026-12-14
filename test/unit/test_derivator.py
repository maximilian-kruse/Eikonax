import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from eikonax import corefunctions, derivator, linalg, loops, preprocessing, solver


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
    derivative_solver = derivator.DerivativeSolver(partial_solution)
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
    derivative_solver = derivator.DerivativeSolver(partial_solution)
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
    derivative_solver = derivator.DerivativeSolver(partial_solution)
    rhs = np.ones(4, dtype=np.float64)
    assert derivative_solver.sparse_system_matrix.dtype == np.float32
    assert derivative_solver.sparse_permutation_matrix.dtype == np.float32
    assert derivative_solver.solve_backward(rhs).dtype == np.float32
    assert derivative_solver.solve_forward(rhs).dtype == np.float32


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method_name", ["solve_backward", "solve_forward"])
def test_derivative_solver_rejects_right_hand_side_of_wrong_size(method_name):
    derivative_solver = derivator.DerivativeSolver(_causal_system_matrix())
    with pytest.raises(ValueError):  # noqa: PT011 (the message is NumPy's, not ours)
        getattr(derivative_solver, method_name)(np.ones(3))


# --------------------------------------------------------------------------------------------------
def test_partial_derivator_takes_configuration_from_solver(mesh_small):
    vertices, simplices, _ = mesh_small
    update_rule = corefunctions.SoftUpdateRule(order=10, cutoff=1)
    solver_data = solver.SolverData(
        loop=loops.JittedForLoop(max_num_iterations=1), max_value=1000, update_rule=update_rule
    )
    initial_sites = preprocessing.InitialSites(inds=(0, 3), values=(0, 0.1))
    eikonax_solver = solver.Solver(
        preprocessing.MeshData(vertices=vertices, simplices=simplices), solver_data, initial_sites
    )
    eikonax_derivator = derivator.PartialDerivator(eikonax_solver)

    assert eikonax_derivator.update_rule is update_rule
    assert eikonax_derivator.mesh_data is eikonax_solver.mesh_data
    np.testing.assert_array_equal(eikonax_derivator.initial_guess, eikonax_solver.initial_guess())
    tensor_field = jnp.broadcast_to(jnp.identity(2), (simplices.shape[0], 2, 2))
    solution = eikonax_solver.run(tensor_field).values
    partial_solution, _ = eikonax_derivator.compute_partial_derivatives(solution, tensor_field)
    dense = linalg.convert_to_scipy_sparse(partial_solution).toarray()
    # Initial sites of the solver are fixed points: no sensitivity to other vertices
    np.testing.assert_array_equal(dense[[0, 3]], 0)
    assert np.abs(dense[[1, 2, 4]]).sum() > 0


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method_name", ["solve_backward", "solve_forward"])
@pytest.mark.parametrize("shape", [(0,), (3,), (5,)])
def test_derivative_solver_rejects_right_hand_side_of_wrong_shape(method_name, shape):
    derivative_solver = derivator.DerivativeSolver(_causal_system_matrix())
    with pytest.raises(ValueError, match=r"Right-hand side must have shape \(4,\)"):
        getattr(derivative_solver, method_name)(np.ones(shape))


# --------------------------------------------------------------------------------------------------
def test_derivative_solver_rejects_non_square_matrix():
    with pytest.raises(ValueError, match=r"square matrix.*\(4, 3\)"):
        derivator.DerivativeSolver(sp.coo_array(np.ones((4, 3))))


# --------------------------------------------------------------------------------------------------
def test_derivative_solver_matrices_are_sparse_arrays():
    derivative_solver = derivator.DerivativeSolver(sp.coo_array(np.array([[0, 0], [0.5, 0.0]])))
    assert isinstance(derivative_solver.sparse_system_matrix, sp.csc_array)
    assert isinstance(derivative_solver.sparse_permutation_matrix, sp.csc_array)

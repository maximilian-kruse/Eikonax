import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from eikonax import (
    corefunctions,
    derivator,
    finitediff,
    linalg,
    loops,
    preprocessing,
    solver,
    tensorfield,
)


@pytest.mark.parametrize("use_soft_update", [True, False], ids=["soft_update", "hard_update"])
def test_compute_partial_derivatives(setup_analytical_partial_derivative_tests, use_soft_update):
    input_data, fwd_solution, expected_partial_derivatives = (
        setup_analytical_partial_derivative_tests
    )
    vertices, simplices, parameter_vector, tensor_field, initial_sites, derivator_data = input_data
    initial_sites = preprocessing.InitialSites(**initial_sites)
    update_rule = (
        corefunctions.SoftUpdateRule(**derivator_data)
        if use_soft_update
        else corefunctions.HardUpdateRule()
    )
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    tensor_on_simplex = tensorfield.InvLinearScalarSimplexTensor(dimension=vertices.shape[1])
    tensor_field_mapping = tensorfield.LinearScalarMap()
    tensor_field_object = tensorfield.TensorField(
        num_simplices=simplices.shape[0],
        vector_to_simplices_map=tensor_field_mapping,
        simplex_tensor=tensor_on_simplex,
    )
    solver_data = solver.SolverData(
        loop=loops.JittedForLoop(max_num_iterations=1), max_value=1000, update_rule=update_rule
    )
    eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
    eikonax_derivator = derivator.PartialDerivator(eikonax_solver)
    tensor_partial_parameter = tensor_field_object.assemble_jacobian(parameter_vector)
    output_partial_solution, output_partial_tensor = eikonax_derivator.compute_partial_derivatives(
        fwd_solution, tensor_field
    )
    output_partial_parameter = linalg.contract_derivative_tensors(
        output_partial_tensor, tensor_partial_parameter
    )
    sparse_partial_solution = linalg.convert_to_scipy_sparse(output_partial_solution).todense()
    sparse_partial_parameter = linalg.convert_to_scipy_sparse(output_partial_parameter).todense()
    expected_sparse_partial_solution, expected_sparse_partial_parameter = (
        expected_partial_derivatives
    )

    np.testing.assert_allclose(
        sparse_partial_solution, expected_sparse_partial_solution, rtol=1e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        sparse_partial_parameter, expected_sparse_partial_parameter, rtol=1e-5, atol=1e-8
    )


# --------------------------------------------------------------------------------------------------
def test_derivative_solver_builds_block_triangular_system(representative_derivative_setup):
    num_vertices = representative_derivative_setup.solution_vector.size
    derivative_solver = representative_derivative_setup.derivative_solver
    system_matrix = derivative_solver.sparse_system_matrix.toarray()
    permutation_matrix = derivative_solver.sparse_permutation_matrix.toarray()
    assert system_matrix.shape == (num_vertices, num_vertices)
    np.testing.assert_array_equal(permutation_matrix.sum(axis=0), np.ones(num_vertices))
    np.testing.assert_array_equal(permutation_matrix.sum(axis=1), np.ones(num_vertices))
    np.testing.assert_allclose(permutation_matrix @ permutation_matrix.T, np.identity(num_vertices))

    # Mutually dependent vertices form diagonal blocks, everything below them must vanish
    _, component = connected_components(system_matrix != 0, directed=True, connection="strong")
    below_diagonal_rows, below_diagonal_cols = np.nonzero(np.tril(system_matrix, k=-1))
    np.testing.assert_array_equal(component[below_diagonal_rows], component[below_diagonal_cols])
    np.testing.assert_allclose(np.diag(system_matrix), 1.0)


# --------------------------------------------------------------------------------------------------
def _assert_matches_finite_differences(setup: object) -> None:
    eikonax_jacobian = derivator.compute_eikonax_jacobian(
        setup.derivative_solver, setup.partial_derivative_parameter
    )

    def relative_error(step_width: float) -> float:
        finite_diff_jacobian = finitediff.compute_fd_jacobian(
            eikonax_solver=setup.eikonal_solver,
            tensor_field=setup.tensor_field,
            stencil=finitediff.finite_diff_1_central,
            eval_point=setup.parameter_vector,
            step_width=step_width,
        )
        return np.linalg.norm(finite_diff_jacobian - eikonax_jacobian) / np.linalg.norm(
            eikonax_jacobian
        )

    # The finite-difference reference is limited by the float32 forward solver. Its error has two
    # parts: roundoff, about eps * |u| / h, and truncation of the central stencil, O(h^2) times
    # the curvature of the solution (large close to the switching points of the soft update).
    # The relative error over h has a V-shape with its minimum (3e-5 to 3e-4) at h = 1e-3 to 3e-3.
    # In addition, the solution is a minimum over updates and has kinks: a step that crosses one
    # measures the other branch (seen for a random draw at h = 3e-3, where one-sided differences
    # at h = 1e-3 agree with the analytic derivative). A wrong derivative would not depend on h,
    # so it is enough that one of the two steps matches.
    assert min(relative_error(1e-3), relative_error(3e-3)) < 1e-3


def test_derivative_solver_vs_finite_differences(derivative_setup):
    _assert_matches_finite_differences(derivative_setup)


# --------------------------------------------------------------------------------------------------
# The regular hard-update case gives identical results to the soft-update one (all update parameters
# are interior), hard update is covered by the jittered case.
@pytest.mark.parametrize("parameter_seed", [1, 2, 3])
@pytest.mark.parametrize(
    "case_name", ["regular-soft", "jittered-hard-two_sites", "regular-soft-two_parameters"]
)
def test_derivative_solver_vs_finite_differences_for_other_parameter_draws(
    derivative_setup_factory, case_name, parameter_seed
):
    _assert_matches_finite_differences(derivative_setup_factory(case_name, parameter_seed))


# --------------------------------------------------------------------------------------------------
def test_derivative_solver_jvp_consistent_with_vjp_and_jacobian(representative_derivative_setup):
    setup = representative_derivative_setup
    derivative_solver = setup.derivative_solver
    rng = np.random.default_rng(seed=1)
    direction = rng.standard_normal(setup.parameter_vector.size)
    cotangent = rng.standard_normal(setup.solution_vector.size)

    # JVP: J @ direction = (I - G_u)^{-1} G_m @ direction
    jvp = derivative_solver.solve_forward(setup.partial_derivative_parameter @ direction)
    # VJP: J^T @ cotangent = G_m^T (I - G_u)^{-T} cotangent
    vjp = setup.partial_derivative_parameter.T @ derivative_solver.solve_backward(cotangent)

    # Both sides only involve float32 linear solves (no finite differences). The relative error is
    # 5e-8 for the Jacobian check below and up to 2.5e-6 for this dot-product identity, where
    # terms of different sign cancel.
    # Consistency: <cotangent, J direction> == <J^T cotangent, direction>
    np.testing.assert_allclose(cotangent @ jvp, vjp @ direction, rtol=1e-5)

    # Full Jacobian from VJPs (rows) must reproduce the JVP
    jacobian = derivator.compute_eikonax_jacobian(
        derivative_solver, setup.partial_derivative_parameter
    )
    np.testing.assert_allclose(jacobian @ direction, jvp, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------------------------------
def test_jittered_mesh_has_updates_from_larger_solution_values(
    derivative_setup_jittered,
):
    """Guard: the jittered mesh must contain updates that use a vertex with a larger value.

    Only then do the derivative tests on this mesh check that the system is ordered by dependency
    and not by solution value.
    """
    setup = derivative_setup_jittered
    partial_solution = setup.partial_derivative_solution.tocoo()
    solution = np.asarray(setup.solution_vector)
    updates_from_larger_value = partial_solution.col[
        solution[partial_solution.col] >= solution[partial_solution.row]
    ]
    assert updates_from_larger_value.size > 0


# --------------------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------------------
def _autodiff_selected_candidate_derivatives(
    mesh_data: preprocessing.MeshData,
    update_rule: corefunctions.AbstractUpdateRule,
    solution: jax.Array,
    tensor_field: jax.Array,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference for G_u and G_M: autodiff of the minimal update candidate, through lambda."""
    num_vertices, num_simplices, dim = (
        mesh_data.num_vertices,
        mesh_data.num_simplices,
        tensor_field.shape[1],
    )
    partial_solution = np.zeros((num_vertices, num_vertices))
    partial_tensor = np.zeros((num_vertices, num_simplices, dim, dim))
    all_adjacency_data = np.asarray(mesh_data.adjacency_data)
    for i in range(num_vertices):
        vertex_adjacency = jnp.asarray(all_adjacency_data[all_adjacency_data[:, 0] == i])
        candidates = np.asarray(
            corefunctions.compute_update_candidates(
                solution, tensor_field, vertex_adjacency, mesh_data.vertices, update_rule
            )
        )
        row, candidate = np.unravel_index(np.argmin(candidates), candidates.shape)

        def selected_update(
            u: jax.Array,
            tensors: jax.Array,
            row: int = row,
            candidate: int = candidate,
            vertex_adjacency: jax.Array = vertex_adjacency,
        ) -> jax.Array:
            # Single incidence, differentiated on its own, without segment operations
            values, parameter_tensors, edges = corefunctions.gather_incidence_data(
                u, tensors, vertex_adjacency[row][None], mesh_data.vertices
            )
            update_candidates = corefunctions.compute_simplex_update_candidates(
                values[0], parameter_tensors[0], tuple(edge[0] for edge in edges), update_rule
            )
            return update_candidates[candidate]

        partial_solution[i], partial_tensor[i] = jax.grad(selected_update, argnums=(0, 1))(
            solution, tensor_field
        )
    return partial_solution, partial_tensor


@pytest.mark.parametrize("order", [10, 20], ids=["order_10", "order_20"])
def test_soft_update_partial_derivatives_include_update_parameter_sensitivity(order):
    """For a soft update, the clipped update parameter is not stationary.

    The partial derivatives then need the chain rule through the update parameter, which was
    previously dropped. This shows up for low softminmax orders, which is why the order is
    chosen low here.
    """
    rng = np.random.default_rng(0)
    vertices, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), 6, 6)
    vertices = vertices + rng.uniform(-0.04, 0.04, vertices.shape)
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    initial_sites = preprocessing.InitialSites(inds=(0,), values=(0,))
    tensor_field = np.array(
        [np.diag(rng.uniform(0.5, 2, 2)) for _ in range(simplices.shape[0])], dtype=np.float32
    )
    update_rule = corefunctions.SoftUpdateRule(order=order, cutoff=1)
    solver_data = solver.SolverData(
        loop=loops.JittedWhileLoop(max_num_iterations=1000, tolerance=1e-8),
        max_value=1000,
        update_rule=update_rule,
    )
    eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
    solution = eikonax_solver.run(tensor_field).values
    partial_solution, partial_tensor = derivator.PartialDerivator(
        eikonax_solver
    ).compute_partial_derivatives(solution, tensor_field)
    expected_solution, expected_tensor = _autodiff_selected_candidate_derivatives(
        mesh_data, update_rule, solution, jnp.asarray(tensor_field)
    )
    expected_solution[0] = 0
    expected_tensor[0] = 0

    assert np.isfinite(expected_solution).all()
    assert np.isfinite(expected_tensor).all()
    output_solution = linalg.convert_to_scipy_sparse(partial_solution).toarray()
    output_tensor = np.zeros_like(expected_tensor)
    np.add.at(
        output_tensor,
        (np.asarray(partial_tensor.vertex_inds), np.asarray(partial_tensor.simplex_inds)),
        np.asarray(partial_tensor.derivative_values),
    )
    np.testing.assert_allclose(
        output_solution,
        expected_solution,
        rtol=0,
        atol=1e-4,
    )
    np.testing.assert_allclose(
        output_tensor,
        expected_tensor,
        rtol=0,
        atol=1e-4,
    )


# ==================================================================================================
# Vertices that keep their initial value are constants, all other vertices are updated by their
# neighbors. Initial sites are only constants as long as no other wave lowers them.
@pytest.mark.parametrize("case_name", ["jittered-hard-lowered_site", "jittered-soft-lowered_site"])
def test_initial_site_lowered_by_other_site_is_differentiated_like_other_vertices(
    derivative_setup_factory, case_name
):
    setup = derivative_setup_factory(case_name, 0)
    initial_values = setup.case.initial_sites[1]
    assert setup.solution_vector[1] < 0.1 * initial_values[1]  # lowered, the test is meaningful
    assert setup.solution_vector[0] == initial_values[0]  # the other site keeps its value
    partial_solution = setup.partial_derivative_solution.tocsr()
    # Convex combination of the two other vertices of the triangle, weights sum to one
    np.testing.assert_allclose(partial_solution[1].sum(), 1.0, rtol=1e-5)
    assert partial_solution[0].nnz == 0


# --------------------------------------------------------------------------------------------------
def _two_disconnected_squares() -> tuple[np.ndarray, np.ndarray]:
    vertices, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), 4, 4)
    shifted_vertices = vertices + np.array([3.0, 0.0])
    return (
        np.vstack((vertices, shifted_vertices)),
        np.vstack((simplices, simplices + vertices.shape[0])),
    )


@pytest.mark.filterwarnings("ignore::eikonax.solver.UnreachedVerticesWarning")
def test_derivatives_for_mesh_with_vertices_not_reached_by_any_initial_site():
    """The unreached part stays at `max_value`, it is constant and must not make a singular system.

    Without special treatment, the rows of G_u of the unreached vertices are convex combinations of
    each other, and I - G_u is singular on this part.
    """
    vertices, simplices = _two_disconnected_squares()
    num_unreached = vertices.shape[0] // 2
    tensor_field = tensorfield.TensorField(
        simplices.shape[0],
        tensorfield.LinearScalarMap(),
        tensorfield.InvLinearScalarSimplexTensor(dimension=2),
    )
    solver_data = solver.SolverData(
        loop=loops.JittedWhileLoop(max_num_iterations=1000, tolerance=1e-8),
        max_value=1000,
        update_rule=corefunctions.HardUpdateRule(),
    )
    eikonax_solver = solver.Solver(
        preprocessing.MeshData(vertices=vertices, simplices=simplices),
        solver_data,
        preprocessing.InitialSites(inds=(0,), values=(0.0,)),
    )
    rng = np.random.default_rng(seed=0)
    parameter_vector = rng.uniform(0.5, 1.5, simplices.shape[0]).astype(np.float32)
    parameter_field = tensor_field.assemble_field(parameter_vector)
    solution = eikonax_solver.run(parameter_field)
    np.testing.assert_array_equal(solution.values[-num_unreached:], 1000)

    partial_solution, partial_tensor = derivator.PartialDerivator(
        eikonax_solver
    ).compute_partial_derivatives(solution.values, parameter_field)
    partial_parameter = linalg.contract_derivative_tensors(
        partial_tensor, tensor_field.assemble_jacobian(parameter_vector)
    )
    derivative_solver = derivator.DerivativeSolver(linalg.convert_to_scipy_sparse(partial_solution))
    eikonax_jacobian = derivator.compute_eikonax_jacobian(
        derivative_solver, linalg.convert_to_scipy_sparse(partial_parameter)
    )

    assert np.all(np.isfinite(eikonax_jacobian))
    assert np.abs(eikonax_jacobian).max() < 100  # garbage from a singular system is of order 1e8
    np.testing.assert_array_equal(eikonax_jacobian[-num_unreached:], 0)  # constants
    finite_diff_jacobian = finitediff.compute_fd_jacobian(
        eikonax_solver=eikonax_solver,
        tensor_field=tensor_field,
        stencil=finitediff.finite_diff_1_central,
        eval_point=parameter_vector,
        step_width=1e-3,
    )
    relative_error = np.linalg.norm(finite_diff_jacobian - eikonax_jacobian) / np.linalg.norm(
        eikonax_jacobian
    )
    assert relative_error < 1e-3

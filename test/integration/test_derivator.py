import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from eikonax import derivator, finitediff, linalg, preprocessing, tensorfield


@pytest.mark.parametrize("use_soft_update", [True, False], ids=["soft_update", "hard_update"])
def test_compute_partial_derivatives(setup_analytical_partial_derivative_tests, use_soft_update):
    input_data, fwd_solution, expected_partial_derivatives = (
        setup_analytical_partial_derivative_tests
    )
    vertices, simplices, parameter_vector, tensor_field, initial_sites, derivator_data = input_data
    initial_sites = preprocessing.InitialSites(**initial_sites)
    derivator_data = derivator.PartialDerivatorData(
        **(derivator_data | {"use_soft_update": use_soft_update})
    )
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    tensor_on_simplex = tensorfield.InvLinearScalarSimplexTensor(dimension=vertices.shape[1])
    tensor_field_mapping = tensorfield.LinearScalarMap()
    tensor_field_object = tensorfield.TensorField(
        num_simplices=simplices.shape[0],
        vector_to_simplices_map=tensor_field_mapping,
        simplex_tensor=tensor_on_simplex,
    )
    eikonax_derivator = derivator.PartialDerivator(mesh_data, derivator_data, initial_sites)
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

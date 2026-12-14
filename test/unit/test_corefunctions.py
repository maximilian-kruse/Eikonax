import jax
import jax.numpy as jnp
import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

from eikonax import corefunctions


@pytest.mark.parametrize("order", [1, 10, 1000], ids=["order_1", "order_10", "order_1000"])
@pytest.mark.parametrize(
    "input_value",
    [
        jnp.array(0),
        jnp.array(1),
        jnp.array(0.25),
        jnp.array(0.75),
        jnp.array(-1000),
        jnp.array(1000),
        jnp.array(-jnp.inf),
        jnp.array(jnp.inf),
    ],
)
def test_bounds_compute_softminmax(input_value, order):
    output = corefunctions.compute_softminmax(input_value, order)
    assert jnp.all(output >= 0)
    assert jnp.all(output <= 1)


# --------------------------------------------------------------------------------------------------
def test_values_compute_softminmax():
    order = 10
    input_values = jnp.linspace(-1, 2, 10, dtype=jnp.float32)
    expected_output_values = jnp.array(
        [
            4.5417501e-06,
            1.2718633e-04,
            3.5050693e-03,
            6.9309868e-02,
            3.3670986e-01,
            6.6328585e-01,
            9.3068784e-01,
            9.9649477e-01,
            9.9987280e-01,
            9.9999547e-01,
        ],
        dtype=jnp.float32,
    )
    output_values = corefunctions.compute_softminmax(input_values, order)
    np.testing.assert_allclose(output_values, expected_output_values, rtol=1e-5, atol=1e-8)


# --------------------------------------------------------------------------------------------------
def test_compute_edges():
    test_vertices = jnp.array(([-1, -1], [1, 0], [0.5, 2]))
    expected_edges = (jnp.array([-2, -1]), jnp.array([-1.5, -3]), jnp.array([-0.5, 2]))
    output_edges = corefunctions.compute_edges(
        jnp.array(0), jnp.array(1), jnp.array(2), test_vertices
    )
    for output_edge, expected_edge in zip(output_edges, expected_edges, strict=True):
        np.testing.assert_allclose(output_edge, expected_edge, rtol=1e-5, atol=1e-8)


# --------------------------------------------------------------------------------------------------
def test_compute_optimal_update_parameters(simplex_setup_and_optimal_lambda_candidates):
    *input_data, expected_lambda_values = simplex_setup_and_optimal_lambda_candidates
    output_lambda_values = corefunctions._compute_optimal_update_parameters(*input_data)
    for output_lambda, expected_lambda in zip(
        output_lambda_values, expected_lambda_values, strict=True
    ):
        np.testing.assert_allclose(output_lambda, expected_lambda, rtol=1e-5, atol=1e-8)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("lambda_input", "lambda_expected"),
    [
        ([0.25, 0.75], jnp.array((0, 1, 0.25, 0.75))),
        ([0.4, 0.4], jnp.array((0, 1, 0.4, -1))),
        ([0, 0.5], jnp.array((0, 1, -1, 0.5))),
        ([0.5, 0], jnp.array((0, 1, 0.5, -1))),
        ([-10, 0.1], jnp.array((0, 1, -1, 0.1))),
        ([0.1, 10], jnp.array((0, 1, 0.1, -1))),
        ([-10, 10], jnp.array((0, 1, -1, -1))),
    ],
)
def test_hard_update_rule_parameters(
    simplex_setup_and_optimal_lambda_candidates, lambda_input, lambda_expected, monkeypatch
):
    *input_data, _ = simplex_setup_and_optimal_lambda_candidates
    monkeypatch.setattr(
        "eikonax.corefunctions._compute_optimal_update_parameters", lambda *_: lambda_input
    )
    output_lambda_values = corefunctions.HardUpdateRule().update_parameters(*input_data)
    np.testing.assert_allclose(output_lambda_values, lambda_expected, rtol=1e-5, atol=1e-8)


# --------------------------------------------------------------------------------------------------
def test_soft_update_rule_parameters(simplex_setup_and_optimal_lambda_candidates, monkeypatch):
    order, cutoff = 1, 1
    lambda_input = [jnp.array(-1.1, dtype=jnp.float32), jnp.array(2.1, dtype=jnp.float32)]
    *input_data, _ = simplex_setup_and_optimal_lambda_candidates
    monkeypatch.setattr(
        "eikonax.corefunctions._compute_optimal_update_parameters", lambda *_: lambda_input
    )
    output_lambda_values = corefunctions.SoftUpdateRule(
        order=order, cutoff=cutoff
    ).update_parameters(*input_data)
    np.testing.assert_allclose(
        output_lambda_values, jnp.array((0, 1, -1, -1)), rtol=1e-5, atol=1e-8
    )


# --------------------------------------------------------------------------------------------------
def test_optimal_update_parameters_imaginary_roots_are_infinite(simplex_geometry_and_tensor):
    parameter_tensor, edges = simplex_geometry_and_tensor
    solution_values = jnp.array([0.0, 100.0], dtype=jnp.float32)
    lambda_1, lambda_2 = corefunctions._compute_optimal_update_parameters(
        solution_values, parameter_tensor, edges
    )
    assert lambda_1 == jnp.inf
    assert lambda_2 == -jnp.inf


# --------------------------------------------------------------------------------------------------
_UPDATE_RULES = pytest.mark.parametrize(
    "update_rule",
    [corefunctions.HardUpdateRule(), corefunctions.SoftUpdateRule(order=20, cutoff=1)],
    ids=["hard", "soft"],
)


@_UPDATE_RULES
@pytest.mark.parametrize("delta_u", [0.6, 100.0], ids=["real_roots", "imaginary_roots"])
def test_update_parameters_jacobians_are_finite(simplex_geometry_and_tensor, update_rule, delta_u):
    """Jacobians must not contain NaN, even where the unused branch of a where is singular."""
    parameter_tensor, edges = simplex_geometry_and_tensor
    solution_values = jnp.array([0.0, delta_u], dtype=jnp.float32)
    jacobian_solution = jax.jacobian(update_rule.update_parameters, argnums=0)(
        solution_values, parameter_tensor, edges
    )
    jacobian_parameter = jax.jacobian(update_rule.update_parameters, argnums=1)(
        solution_values, parameter_tensor, edges
    )
    assert jacobian_solution.shape == (4, 2)
    assert jacobian_parameter.shape == (4, *parameter_tensor.shape)
    assert np.isfinite(jacobian_solution).all()
    assert np.isfinite(jacobian_parameter).all()
    # Boundary values 0 and 1 do not depend on the solution or the tensor
    np.testing.assert_array_equal(jacobian_solution[:2], 0)
    np.testing.assert_array_equal(jacobian_parameter[:2], 0)


# --------------------------------------------------------------------------------------------------
@_UPDATE_RULES
@pytest.mark.parametrize("delta_u", [0.6, 100.0], ids=["real_roots", "imaginary_roots"])
def test_simplex_update_candidates_derivatives_are_finite(
    simplex_geometry_and_tensor, update_rule, delta_u
):
    """Derivatives of the update candidates are used for the partial derivatives of the solver."""
    parameter_tensor, edges = simplex_geometry_and_tensor
    solution_values = jnp.array([0.0, delta_u], dtype=jnp.float32)
    for argnum in (0, 1):
        jacobian = jax.jacobian(corefunctions.compute_simplex_update_candidates, argnums=argnum)(
            solution_values, parameter_tensor, edges, update_rule
        )
        assert np.isfinite(jacobian).all()


# --------------------------------------------------------------------------------------------------
@_UPDATE_RULES
def test_update_parameters_jacobian_solution_matches_finite_differences(
    simplex_setup_and_update, update_rule
):
    solution_values, parameter_tensor, _, edges, _ = simplex_setup_and_update
    jacobian = jax.jacobian(update_rule.update_parameters, argnums=0)(
        solution_values, parameter_tensor, edges
    )
    step = 1e-3
    for i in range(2):
        direction = jnp.zeros(2, dtype=jnp.float32).at[i].set(step)
        forward = update_rule.update_parameters(
            solution_values + direction, parameter_tensor, edges
        )
        backward = update_rule.update_parameters(
            solution_values - direction, parameter_tensor, edges
        )
        np.testing.assert_allclose(
            jacobian[2:, i], ((forward - backward) / (2 * step))[2:], rtol=0, atol=2e-2
        )


# --------------------------------------------------------------------------------------------------
def test_update_rule_validation():
    with pytest.raises(TypeError):
        corefunctions.AbstractUpdateRule()
    with pytest.raises(BeartypeCallHintViolation):
        corefunctions.SoftUpdateRule(order=0, cutoff=1)
    with pytest.raises(BeartypeCallHintViolation):
        corefunctions.SoftUpdateRule(order=10, cutoff=-1)


# --------------------------------------------------------------------------------------------------
def test_compute_fixed_update(simplex_setup_and_update):
    *input_data, expected_update_value = simplex_setup_and_update
    update_value = corefunctions.compute_fixed_update(*input_data)
    np.testing.assert_allclose(update_value, expected_update_value, rtol=1e-5, atol=1e-8)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("gradient_function", "expected_name"),
    [
        (jax.grad(corefunctions.compute_fixed_update, argnums=0), "solution"),
        (jax.grad(corefunctions.compute_fixed_update, argnums=1), "parameter"),
        (jax.grad(corefunctions.compute_fixed_update, argnums=2), "lambda"),
    ],
    ids=["solution", "parameter", "lambda"],
)
def test_grad_update(simplex_data_update_derivative, gradient_function, expected_name):
    simplex_setup_and_update, expected_gradients = simplex_data_update_derivative
    *input_data, _ = simplex_setup_and_update
    np.testing.assert_allclose(
        gradient_function(*input_data), expected_gradients[expected_name], rtol=1e-5, atol=1e-8
    )


# --------------------------------------------------------------------------------------------------
def test_compute_global_update_candidates(update_case):
    update_setup, use_soft_update, solution_values, expected_update_candidates = update_case
    vertices, adjacency_data, tensor_field, softminmax_order, softminmax_cutoff = update_setup
    vertices = jnp.array(vertices, dtype=jnp.float32)
    adjacency_data = jnp.array(adjacency_data, dtype=jnp.int32)
    update_rule = (
        corefunctions.SoftUpdateRule(order=softminmax_order, cutoff=softminmax_cutoff)
        if use_soft_update
        else corefunctions.HardUpdateRule()
    )

    update_candidates = corefunctions.compute_update_candidates(
        solution_values, tensor_field, adjacency_data, vertices, update_rule
    )
    np.testing.assert_allclose(update_candidates, expected_update_candidates, rtol=1e-5, atol=1e-8)

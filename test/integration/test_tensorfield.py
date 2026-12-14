import jax.numpy as jnp
import numpy as np

from eikonax import tensorfield


def test_tensor_field_assemble(
    small_tensorfield_setup_linear_scalar_map_linear_scalar_simplex_tensor,
):
    dimension, num_simplices, parameter_vector, expected_tensor_field, _ = (
        small_tensorfield_setup_linear_scalar_map_linear_scalar_simplex_tensor
    )
    tensorfield_object = tensorfield.TensorField(
        num_simplices,
        tensorfield.LinearScalarMap(),
        tensorfield.InvLinearScalarSimplexTensor(dimension),
    )
    field = tensorfield_object.assemble_field(parameter_vector)
    np.testing.assert_allclose(field, expected_tensor_field, rtol=1e-5, atol=1e-8)


# --------------------------------------------------------------------------------------------------
def test_tensor_field_assemble_with_linear_scalar_simplex_tensor():
    parameter_vector = jnp.array((1.0, 2.0, 3.0))
    tensorfield_object = tensorfield.TensorField(
        3, tensorfield.LinearScalarMap(), tensorfield.LinearScalarSimplexTensor(2)
    )
    expected = parameter_vector[:, jnp.newaxis, jnp.newaxis] * jnp.identity(2)
    np.testing.assert_allclose(tensorfield_object.assemble_field(parameter_vector), expected)


# --------------------------------------------------------------------------------------------------
def test_tensor_field_assemble_jacobian(
    small_tensorfield_setup_linear_scalar_map_linear_scalar_simplex_tensor,
):
    dimension, num_simplices, parameter_vector, _, expected_derivative = (
        small_tensorfield_setup_linear_scalar_map_linear_scalar_simplex_tensor
    )
    tensorfield_object = tensorfield.TensorField(
        num_simplices,
        tensorfield.LinearScalarMap(),
        tensorfield.InvLinearScalarSimplexTensor(dimension),
    )
    jacobian = tensorfield_object.assemble_jacobian(parameter_vector)
    np.testing.assert_allclose(jacobian.derivative_values, expected_derivative)
    np.testing.assert_array_equal(jacobian.parameter_inds, [[0], [1], [2]])
    assert jacobian.num_parameters_global == num_simplices


# --------------------------------------------------------------------------------------------------
def test_tensor_field_assemble_jacobian_linear_scalar_simplex_tensor():
    parameter_vector = jnp.array((1.0, 2.0, 3.0))
    tensorfield_object = tensorfield.TensorField(
        3, tensorfield.LinearScalarMap(), tensorfield.LinearScalarSimplexTensor(2)
    )
    jacobian = tensorfield_object.assemble_jacobian(parameter_vector)
    expected = jnp.broadcast_to(jnp.identity(2)[..., jnp.newaxis], (3, 2, 2, 1))
    np.testing.assert_allclose(jacobian.derivative_values, expected)

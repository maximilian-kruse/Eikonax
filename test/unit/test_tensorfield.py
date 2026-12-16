import jax
import jax.numpy as jnp
import numpy as np
import pytest

from eikonax import tensorfield


# ==================================================================================================
# A custom parametrization: simplex s uses the parameter m[N-1-s] and the tensor p^2 * I
class _ReversedMap(tensorfield.AbstractVectorToSimplicesMap):
    num_parameters: int

    def map(self, simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
        return parameters[self.num_parameters - 1 - simplex_ind][jnp.newaxis]

    def derivative(self, simplex_ind: jax.Array, _parameters: jax.Array) -> tuple:
        return jnp.identity(1), jnp.array([self.num_parameters - 1 - simplex_ind])


class _SquaredSimplexTensor(tensorfield.AbstractSimplexTensor):
    def assemble(self, _simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
        return parameters[0] ** 2 * jnp.identity(self.dimension)

    def derivative(self, _simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
        return 2 * parameters[0] * jnp.identity(self.dimension)[..., jnp.newaxis]


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "abstract_class",
    [tensorfield.AbstractVectorToSimplicesMap, tensorfield.AbstractSimplexTensor],
)
def test_abstract_classes_cannot_be_instantiated(abstract_class):
    with pytest.raises(TypeError, match="abstract"):
        abstract_class()


# --------------------------------------------------------------------------------------------------
def test_vector_to_simplices_map_requires_all_methods():
    class _OnlyMap(tensorfield.AbstractVectorToSimplicesMap):
        def map(self, simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
            return parameters[simplex_ind][jnp.newaxis]

    with pytest.raises(TypeError, match="derivative"):
        _OnlyMap()


# --------------------------------------------------------------------------------------------------
def test_simplex_tensor_requires_all_methods():
    class _OnlyAssemble(tensorfield.AbstractSimplexTensor):
        def assemble(self, _simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
            return parameters[0] * jnp.identity(self.dimension)

    with pytest.raises(TypeError, match="derivative"):
        _OnlyAssemble(2)


# --------------------------------------------------------------------------------------------------
def test_custom_parametrization_works_with_tensor_field():
    parameter_vector = jnp.array((1.0, 2.0, 3.0, 4.0))
    num_simplices = parameter_vector.size
    tensor_field = tensorfield.TensorField(
        num_simplices, _ReversedMap(num_simplices), _SquaredSimplexTensor(2)
    )
    reversed_parameters = parameter_vector[::-1]

    field = tensor_field.assemble_field(parameter_vector)
    expected_field = reversed_parameters[:, None, None] ** 2 * jnp.identity(2)
    np.testing.assert_allclose(field, expected_field, rtol=1e-6)

    jacobian = tensor_field.assemble_jacobian(parameter_vector)
    expected_derivative = 2 * reversed_parameters[:, None, None, None] * jnp.identity(2)[..., None]
    np.testing.assert_allclose(jacobian.derivative_values, expected_derivative, rtol=1e-6)
    np.testing.assert_array_equal(jacobian.parameter_inds, [[3], [2], [1], [0]])
    assert jacobian.num_parameters_global == num_simplices

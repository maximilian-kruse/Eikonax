import functools
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.spatial import Delaunay

from eikonax import derivator, linalg, preprocessing, solver, tensorfield

if TYPE_CHECKING:
    import scipy.sparse as sp


# ================================= Setup for Tensor Field Check ===================================
@pytest.fixture
def small_tensorfield_setup_linear_scalar_map_linear_scalar_simplex_tensor():
    dimension = 2
    num_simplices = 3
    parameter_vector = jnp.array((1, 2, 3), dtype=jnp.float32)
    expected_tensor_field = jnp.array(
        (
            1 * jnp.identity(dimension),
            1 / 2 * jnp.identity(dimension),
            1 / 3 * jnp.identity(dimension),
        ),
        dtype=jnp.float32,
    )
    expected_field_derivative = -jnp.expand_dims(jnp.square(expected_tensor_field), axis=-1)
    data = (
        dimension,
        num_simplices,
        parameter_vector,
        expected_tensor_field,
        expected_field_derivative,
    )

    return data


# ============================== Setup for Parametric Derivatives ==================================
@pytest.fixture(scope="module")
def setup_analytical_partial_derivative_tests(mesh_small, solution_small_unit_tensor):
    vertices, simplices, _ = mesh_small
    tensor_dim = 2
    parameter_vector = np.ones(simplices.shape[0], dtype=np.float32)
    tensor_field = np.repeat(np.identity(tensor_dim)[np.newaxis, :, :], simplices.shape[0], axis=0)
    derivator_data = {
        "use_soft_update": True,
        "softminmax_order": 20,
        "softminmax_cutoff": 1,
    }
    initial_sites = {"inds": (0,), "values": (0,)}
    input_data = (
        vertices,
        simplices,
        parameter_vector,
        tensor_field,
        initial_sites,
        derivator_data,
    )

    fwd_solution = jnp.array(solution_small_unit_tensor)
    expected_sparse_partial_solution = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0],
        ],
        dtype=np.float32,
    )
    expected_sparse_partial_parameter = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -0.25, 0.0, 0.0, 0.0, 0.0],
            [0.0, -0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.17677669, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -0.17677669, -0.17677669, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -0.25, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, -0.17677669, -0.17677669, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.17677669],
        ],
        dtype=np.float32,
    )

    expected_partial_derivatives = (
        expected_sparse_partial_solution,
        expected_sparse_partial_parameter,
    )

    return input_data, fwd_solution, expected_partial_derivatives


# --------------------------------------------------------------------------------------------------
class TwoParameterMap(tensorfield.AbstractVectorToSimplicesMap):
    """Every simplex s takes two parameters, m[2s] and m[2s+1], from the global vector."""

    def map(self, simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
        """Parameters 2s and 2s+1."""
        return jax.lax.dynamic_slice(parameters, (2 * simplex_ind,), (2,))

    def derivative(self, simplex_ind: jax.Array, _parameters: jax.Array) -> tuple:
        """Identity Jacobian, columns 2s and 2s+1."""
        return jnp.identity(2), 2 * simplex_ind + jnp.arange(2, dtype=jnp.int32)


class AnisotropicSimplexTensor(tensorfield.AbstractSimplexTensor):
    """Tensor p0 * I + p1 * e e^T, anisotropic along the first axis, linear in both parameters."""

    def assemble(self, _simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
        """Tensor p0 * I + p1 * e e^T."""
        return parameters[0] * jnp.identity(self.dimension) + parameters[1] * self._outer()

    def derivative(self, _simplex_ind: jax.Array, _parameters: jax.Array) -> jax.Array:
        """Derivatives w.r.t. p0 and p1, stacked along the last axis."""
        return jnp.stack((jnp.identity(self.dimension), self._outer()), axis=-1)

    def _outer(self) -> jax.Array:
        axis = jnp.zeros(self.dimension).at[0].set(1.0)
        return jnp.outer(axis, axis)


class DerivativeCase(NamedTuple):
    """Configuration of one forward solve plus derivative computation."""

    mesh_kind: str  # "regular", "jittered" or "surface"
    use_soft_update: bool
    tensor_kind: str  # "inverse_scalar", "scalar" or "two_parameters"
    initial_sites: tuple[tuple[int, ...], tuple[float, ...]]
    num_points_per_axis: int = 5
    parameter_bounds: tuple[float, float] = (0.5, 1.5)


DERIVATIVE_CASES = {
    "regular-soft": DerivativeCase("regular", True, "inverse_scalar", ((0,), (0.0,))),
    "regular-hard": DerivativeCase("regular", False, "inverse_scalar", ((0,), (0.0,))),
    "regular-soft-scalar_tensor": DerivativeCase("regular", True, "scalar", ((0,), (0.0,))),
    "jittered-soft-two_sites": DerivativeCase(
        "jittered", True, "inverse_scalar", ((0, 12), (0.0, 0.3))
    ),
    "jittered-hard-two_sites": DerivativeCase(
        "jittered", False, "inverse_scalar", ((0, 12), (0.0, 0.3))
    ),
    "surface-soft": DerivativeCase("surface", True, "inverse_scalar", ((0,), (0.0,))),
    "regular-soft-two_parameters": DerivativeCase(
        "regular", True, "two_parameters", ((0,), (0.0,))
    ),
    "jittered-hard-two_parameters": DerivativeCase(
        "jittered", False, "two_parameters", ((0, 12), (0.0, 0.3))
    ),
    "jittered-large-high_contrast": DerivativeCase(
        "jittered", True, "inverse_scalar", ((0, 27), (0.0, 0.2)), 8, (0.2, 3.0)
    ),
}


class DerivativeSetup(NamedTuple):
    """Forward solve and derivative pipeline for a small mesh with a random parameter vector."""

    case: DerivativeCase
    parameter_vector: jnp.ndarray
    solution_vector: jnp.ndarray
    tensor_field: tensorfield.TensorField
    eikonal_solver: solver.Solver
    derivative_solver: derivator.DerivativeSolver
    partial_derivative_solution: "sp.coo_array"
    partial_derivative_parameter: "sp.coo_array"


# --------------------------------------------------------------------------------------------------
def _jittered_mesh(
    num_points: int = 5, jitter: float = 0.12, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Jittered grid whose obtuse triangles make some updates depend on larger solution values."""
    rng = np.random.default_rng(seed)
    axis = np.linspace(0, 1, num_points)
    grid = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    points = grid + rng.uniform(-jitter, jitter, grid.shape)
    points[0] = (0.0, 0.0)  # keep the initial site at the corner
    triangulation = Delaunay(points)
    return triangulation.points.astype(np.float32), triangulation.simplices.astype(np.int32)


# --------------------------------------------------------------------------------------------------
def _surface_mesh(num_points: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Triangulated surface embedded in 3D: a smooth bump over a regular grid."""
    vertices_2d, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), num_points, num_points)
    height = 0.3 * np.sin(np.pi * vertices_2d[:, 0]) * np.cos(np.pi * vertices_2d[:, 1])
    vertices = np.column_stack((vertices_2d, height)).astype(np.float32)
    return vertices, simplices.astype(np.int32)


# --------------------------------------------------------------------------------------------------
@functools.cache
def _derivative_setup(case_name: str, parameter_seed: int = 0) -> DerivativeSetup:
    case = DERIVATIVE_CASES[case_name]
    if case.mesh_kind == "regular":
        vertices, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), 3, 3)
    elif case.mesh_kind == "jittered":
        vertices, simplices = _jittered_mesh(case.num_points_per_axis)
    else:
        vertices, simplices = _surface_mesh(case.num_points_per_axis)
    softminmax = {"softminmax_order": 100, "softminmax_cutoff": 1} if case.use_soft_update else {}
    solver_data = solver.SolverData(
        tolerance=1e-8,
        max_num_iterations=1000,
        loop_type="jitted_while",
        max_value=1000,
        use_soft_update=case.use_soft_update,
        softminmax_order=softminmax.get("softminmax_order"),
        softminmax_cutoff=softminmax.get("softminmax_cutoff"),
        log_interval=1,
    )
    derivator_data = derivator.PartialDerivatorData(
        use_soft_update=case.use_soft_update, softminmax_order=100, softminmax_cutoff=1
    )
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    initial_sites = preprocessing.InitialSites(*case.initial_sites)
    dimension = vertices.shape[1]
    vector_to_simplices_map, simplex_tensor, num_parameters_per_simplex = {
        "inverse_scalar": (
            tensorfield.LinearScalarMap(),
            tensorfield.InvLinearScalarSimplexTensor(dimension),
            1,
        ),
        "scalar": (
            tensorfield.LinearScalarMap(),
            tensorfield.LinearScalarSimplexTensor(dimension),
            1,
        ),
        "two_parameters": (TwoParameterMap(), AnisotropicSimplexTensor(dimension), 2),
    }[case.tensor_kind]
    rng = np.random.default_rng(seed=parameter_seed)
    parameter_vector = jnp.array(
        rng.uniform(*case.parameter_bounds, num_parameters_per_simplex * simplices.shape[0])
    )
    tensor_field = tensorfield.TensorField(
        simplices.shape[0], vector_to_simplices_map, simplex_tensor
    )
    parameter_field = tensor_field.assemble_field(parameter_vector)
    eikonal_solver = solver.Solver(mesh_data, solver_data, initial_sites)
    solution = eikonal_solver.run(parameter_field)
    eikonax_derivator = derivator.PartialDerivator(mesh_data, derivator_data, initial_sites)
    output_partial_solution, output_partial_tensor = eikonax_derivator.compute_partial_derivatives(
        solution.values, parameter_field
    )
    tensor_partial_parameter = tensor_field.assemble_jacobian(parameter_vector)
    output_partial_parameter = linalg.contract_derivative_tensors(
        output_partial_tensor, tensor_partial_parameter
    )
    output_partial_solution = linalg.convert_to_scipy_sparse(output_partial_solution)
    output_partial_parameter = linalg.convert_to_scipy_sparse(output_partial_parameter)
    derivative_solver = derivator.DerivativeSolver(solution.values.size, output_partial_solution)

    return DerivativeSetup(
        case=case,
        parameter_vector=parameter_vector,
        solution_vector=solution.values,
        tensor_field=tensor_field,
        eikonal_solver=eikonal_solver,
        derivative_solver=derivative_solver,
        partial_derivative_solution=output_partial_solution,
        partial_derivative_parameter=output_partial_parameter,
    )


# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module", params=list(DERIVATIVE_CASES))
def derivative_setup(request) -> DerivativeSetup:
    return _derivative_setup(request.param)


# --------------------------------------------------------------------------------------------------
REPRESENTATIVE_DERIVATIVE_CASES = (
    "regular-soft",
    "jittered-hard-two_parameters",
    "jittered-large-high_contrast",
)


@pytest.fixture(scope="module", params=REPRESENTATIVE_DERIVATIVE_CASES)
def representative_derivative_setup(request) -> DerivativeSetup:
    """For properties of the matrices, that do not depend on update type or tensor parametrization.

    A regular mesh, a jittered mesh with mutually dependent vertices (hard update, two parameters
    per simplex, two sources), and the largest mesh with high-contrast parameters.
    """
    return _derivative_setup(request.param)


# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def derivative_setup_jittered() -> DerivativeSetup:
    return _derivative_setup("jittered-soft-two_sites")


# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def derivative_setup_factory():
    """Build (and cache) the setup for a case name and a seed of the random parameter vector."""
    return _derivative_setup

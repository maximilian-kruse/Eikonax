import jax.numpy as jnp
import numpy as np
import pytest


# ===================================== Single Simplex Setup =======================================
@pytest.fixture(scope="module")
def simplex_geometry_and_tensor():
    edges = (
        jnp.array([1, 0], dtype=jnp.float32),
        jnp.array([0, 1], dtype=jnp.float32),
        jnp.array([1, -1], dtype=jnp.float32),
    )
    parameter_tensor = jnp.identity(2, dtype=jnp.float32)
    return parameter_tensor, edges


# --------------------------------------------------------------------------------------------------
@pytest.fixture
def simplex_setup_and_optimal_lambda_candidates(simplex_geometry_and_tensor):
    parameter_tensor, edges = simplex_geometry_and_tensor
    solution_values = jnp.array([0.0, 0.0], jnp.float32)
    lambda_values = (jnp.array(0.5, dtype=jnp.float32), jnp.array(0.5, dtype=jnp.float32))
    return solution_values, parameter_tensor, edges, lambda_values


# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def simplex_setup_and_update(simplex_geometry_and_tensor):
    parameter_tensor, edges = simplex_geometry_and_tensor
    solution_values = jnp.array([0.1, 0.7], dtype=jnp.float32)
    lambda_value = jnp.array(0.4, dtype=jnp.float32)
    update_value = jnp.array(0.34 + jnp.sqrt(0.52), dtype=jnp.float32)
    return (solution_values, parameter_tensor, lambda_value, edges, update_value)


# --------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def simplex_data_update_derivative(simplex_setup_and_update):
    grad_update_solution = jnp.array([0.6, 0.4], dtype=jnp.float32)
    grad_update_parameter = jnp.array(
        [[0.2496151, 0.16641007], [0.16641006, 0.11094004]], dtype=jnp.float32
    )
    grad_update_lambda = jnp.array(0.32264987, dtype=jnp.float32)
    expected_gradients = {
        "solution": grad_update_solution,
        "parameter": grad_update_parameter,
        "lambda": grad_update_lambda,
    }
    return simplex_setup_and_update, expected_gradients


# ==================================== Single Global Update Step ===================================
@pytest.fixture
def global_update_setup(mesh_and_adjacency_data_small):
    mesh, adjacency_data = mesh_and_adjacency_data_small
    vertices, simplices, _ = mesh
    tensor_field = jnp.repeat(
        jnp.identity(2, dtype=jnp.float32)[jnp.newaxis, :, :], simplices.shape[0], axis=0
    )
    softminmax_order = 20
    softminmax_cutoff = 1

    return vertices, adjacency_data, tensor_field, softminmax_order, softminmax_cutoff


# --------------------------------------------------------------------------------------------------


# ============================== Expected Global Update Candidates ===============================
_SOLUTION_VALUES = jnp.array(
    (0.0, 0.5, 1.0, 0.5, 0.8535534, 1.2071068, 1.0, 1.2071068, 1.5606602), dtype=jnp.float32
)


def _vertex_candidates(*rows: list[float]) -> np.ndarray:
    """Update candidates of one vertex, missing entries are infeasible (`inf`)."""
    candidates = np.full((4, 4), np.inf, dtype=np.float32)
    for i, row in enumerate(rows):
        candidates[i, : len(row)] = row
    return candidates


# Update candidates for the vertices of `mesh_small` (padded to four rows), by their number of
# adjacent simplices:
# vertices 0, 2, 6, 8 are corners (one simplex), 1, 3, 5, 7 are edge midpoints (four), 4 is central
_CORNER_0 = _vertex_candidates([1.0, 1.0, 0.8535534])
_CORNER_2 = _vertex_candidates([1.0, 1.7071068])
_CORNER_6 = _vertex_candidates([1.7071068, 1.0])
_CORNER_8 = _vertex_candidates([1.7071068, 1.7071068, 1.5606602])
_CENTER = _vertex_candidates(
    [1.0, 1.0, 0.8535534],
    [1.7071068, 1.0],
    [1.0, 1.7071068],
    [1.7071068, 1.7071068, 1.5606602],
)
_MIDPOINT_1_3_HARD = _vertex_candidates(
    [1.2071068, 1.3535534], [1.2071068, 0.5], [1.9142137, 1.3535534], [1.9142137, 1.5, 1.6435943]
)
_MIDPOINT_5_7_HARD = _vertex_candidates(
    [1.2071068, 1.3535534], [1.2071068, 1.5], [1.9142137, 1.3535534], [1.9142137, 2.0606604]
)
_MIDPOINT_1_3_SOFT = _vertex_candidates(
    [1.2071068, 1.3535534, 1.3535534, 1.2072148],
    [1.2071068, 0.5],
    [1.9142137, 1.3535534, 1.8898153, 1.3535534],
    [1.9142137, 1.5, 1.6435962, 1.5000012],
)
_MIDPOINT_5_7_SOFT = _vertex_candidates(
    [1.2071068, 1.3535534, 1.3535534, 1.2072148],
    [1.2071068, 1.5],
    [1.9142137, 1.3535534, 1.8898153, 1.3535534],
    [1.9142137, 2.0606604, 2.0606604, 1.9143217],
)
_EXPECTED_CANDIDATES_HARD = jnp.array(
    [
        _CORNER_0,
        _MIDPOINT_1_3_HARD,
        _CORNER_2,
        _MIDPOINT_1_3_HARD,
        _CENTER,
        _MIDPOINT_5_7_HARD,
        _CORNER_6,
        _MIDPOINT_5_7_HARD,
        _CORNER_8,
    ],
    dtype=jnp.float32,
)
_EXPECTED_CANDIDATES_SOFT = jnp.array(
    [
        _CORNER_0,
        _MIDPOINT_1_3_SOFT,
        _CORNER_2,
        _MIDPOINT_1_3_SOFT,
        _CENTER,
        _MIDPOINT_5_7_SOFT,
        _CORNER_6,
        _MIDPOINT_5_7_SOFT,
        _CORNER_8,
    ],
    dtype=jnp.float32,
)


# --------------------------------------------------------------------------------------------------
@pytest.fixture(params=[False, True], ids=["hard_update", "soft_update"])
def update_case(request, global_update_setup):
    use_soft_update = request.param
    expected = _EXPECTED_CANDIDATES_SOFT if use_soft_update else _EXPECTED_CANDIDATES_HARD
    # The expected candidates are listed per vertex, padded with rows of `inf`. Every real
    # incidence has at least the two feasible boundary candidates, so padding rows are all `inf`.
    expected = expected.reshape(-1, 4)
    expected = expected[np.isfinite(expected).any(axis=1)]
    return global_update_setup, use_soft_update, _SOLUTION_VALUES, expected

import jax.numpy as jnp
import numpy as np
import pytest

from eikonax import corefunctions, loops, preprocessing, solver


def _solver_data(**overrides: object) -> solver.SolverData:
    settings = {
        "loop": loops.JittedForLoop(max_num_iterations=10),
        "max_value": 1000,
        "update_rule": corefunctions.HardUpdateRule(),
    }
    return solver.SolverData(**(settings | overrides))


@pytest.fixture
def mesh_data(mesh_small):
    vertices, simplices, _ = mesh_small
    return preprocessing.MeshData(vertices=vertices, simplices=simplices)


@pytest.fixture
def initial_sites():
    return preprocessing.InitialSites(inds=(0,), values=(0,))


@pytest.fixture
def tensor_field(mesh_small):
    _, simplices, _ = mesh_small
    return jnp.broadcast_to(jnp.identity(2), (simplices.shape[0], 2, 2))


# --------------------------------------------------------------------------------------------------
def test_run_rejects_wrong_number_of_simplices(mesh_data, initial_sites, tensor_field):
    eikonax_solver = solver.Solver(mesh_data, _solver_data(), initial_sites)
    with pytest.raises(ValueError, match="simplices"):
        eikonax_solver.run(tensor_field[:-1])


# --------------------------------------------------------------------------------------------------
def test_run_rejects_wrong_tensor_dimension(mesh_data, initial_sites):
    eikonax_solver = solver.Solver(mesh_data, _solver_data(), initial_sites)
    tensor_field = jnp.broadcast_to(jnp.identity(3), (mesh_data.num_simplices, 3, 3))
    with pytest.raises(ValueError, match="dimension"):
        eikonax_solver.run(tensor_field)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("index", [-1, 9], ids=["negative", "too_large"])
def test_run_rejects_initial_sites_out_of_range(mesh_data, tensor_field, index):
    initial_sites = preprocessing.InitialSites(inds=(index,), values=(0,))
    eikonax_solver = solver.Solver(mesh_data, _solver_data(), initial_sites)
    with pytest.raises(ValueError, match="Initial site indices"):
        eikonax_solver.run(tensor_field)


# --------------------------------------------------------------------------------------------------
def _tilted_surface(
    *, thin: bool
) -> tuple[preprocessing.MeshData, np.ndarray, np.ndarray, np.ndarray]:
    """Two triangles in the plane z = x + y of 3D.

    Returns the mesh, an orthonormal basis of the plane (two vectors) and the plane normal. With
    `thin`, the triangles are needles of aspect ratio 1e4.
    """
    height = 1e-4 if thin else 1.0
    vertices = np.array(
        [[0.0, 0, 0], [1, 0, 1], [1, height, 1 + height], [0, height, height]], dtype=np.float32
    )
    simplices = np.array([[0, 1, 2], [0, 2, 3]])
    normal = np.array([-1.0, -1.0, 1.0]) / np.sqrt(3.0)
    first = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    second = np.cross(normal, first)
    return preprocessing.MeshData(vertices, simplices), first, second, normal


def _metric(
    first: np.ndarray,
    second: np.ndarray,
    normal: np.ndarray,
    tangent_weights: tuple[float, float],
    normal_weight: float,
) -> np.ndarray:
    """Metric with the given weights along the two tangent vectors and the normal."""
    tensor = tangent_weights[0] * np.outer(first, first) + tangent_weights[1] * np.outer(
        second, second
    )
    return tensor + normal_weight * np.outer(normal, normal)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("thin", [False, True], ids=["regular", "thin triangles"])
@pytest.mark.parametrize(
    "normal_weight", [0.0, 2.0, -5.0], ids=["rank two", "positive", "negative"]
)
def test_run_accepts_a_metric_on_a_surface_that_is_positive_definite_on_the_tangent_plane(
    initial_sites, thin, normal_weight
):
    """The component along the surface normal is not evaluated by the update stencil.

    It may be zero (the metric of a surface has rank two) or have any sign, and the shape of the
    triangles does not matter.
    """
    mesh_data, first, second, normal = _tilted_surface(thin=thin)
    tensor = _metric(first, second, normal, (0.5, 1.0), normal_weight)
    eikonax_solver = solver.Solver(mesh_data, _solver_data(), initial_sites)

    solution = eikonax_solver.run(np.stack([tensor, tensor]))

    # The update stencil itself is not reliable on needles in single precision (NaN after a few
    # iterations); the point of those cases is that the metric is not rejected.
    if not thin:
        assert np.isfinite(np.asarray(solution.values)).all()


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "tangent_weights", [(1.0, -1.0), (0.0, 0.0), (np.nan, 1.0)], ids=["indefinite", "zero", "nan"]
)
def test_run_rejects_a_metric_on_a_surface_that_is_not_positive_definite_on_the_tangent_plane(
    initial_sites, tangent_weights
):
    mesh_data, first, second, normal = _tilted_surface(thin=False)
    valid = _metric(first, second, normal, (0.5, 1.0), 0.0)
    invalid = _metric(first, second, normal, tangent_weights, 3.0)
    eikonax_solver = solver.Solver(mesh_data, _solver_data(), initial_sites)

    with pytest.raises(ValueError, match=r"positive definite.*1 of 2 tensors.*simplex 1"):
        eikonax_solver.run(np.stack([valid, invalid]))


# --------------------------------------------------------------------------------------------------
def test_initial_guess_is_max_value_with_initial_values_at_sites(mesh_data):
    initial_sites = preprocessing.InitialSites(inds=(1, 3), values=(0.25, 0.5))
    eikonax_solver = solver.Solver(mesh_data, _solver_data(max_value=7), initial_sites)
    expected = np.full(mesh_data.num_vertices, 7.0)
    expected[[1, 3]] = (0.25, 0.5)
    np.testing.assert_array_equal(eikonax_solver.initial_guess(), expected)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "invalid_tensor",
    [np.diag([1.0, -1.0]), np.zeros((2, 2)), np.full((2, 2), np.nan), np.diag([1.0, np.inf])],
    ids=["indefinite", "zero", "nan", "infinite"],
)
def test_run_rejects_tensor_field_that_is_not_positive_definite(
    mesh_data, initial_sites, tensor_field, invalid_tensor
):
    tensor_field = np.array(tensor_field)
    tensor_field[2] = invalid_tensor
    eikonax_solver = solver.Solver(mesh_data, _solver_data(), initial_sites)
    with pytest.raises(ValueError, match=r"positive definite.*1 of \d+ tensors.*simplex 2"):
        eikonax_solver.run(tensor_field)

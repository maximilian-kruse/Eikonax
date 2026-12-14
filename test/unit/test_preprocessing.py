import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

from eikonax import preprocessing


def test_create_test_mesh(mesh_small):
    expected_vertices, expected_simplices, meta_data = mesh_small
    created_vertices, created_simplices = preprocessing.create_test_mesh(**meta_data)
    np.testing.assert_allclose(expected_vertices, created_vertices, rtol=1e-5, atol=1e-8)
    np.testing.assert_array_equal(created_simplices, expected_simplices)


# --------------------------------------------------------------------------------------------------
def test_get_adjacency_data(mesh_and_adjacency_data_small):
    benchmark_mesh, expected_adjacency_data = mesh_and_adjacency_data_small
    benchmark_vertices, benchmark_simplices, _ = benchmark_mesh
    adjacency_data = preprocessing.get_adjacency_data(
        benchmark_simplices, benchmark_vertices.shape[0]
    )
    np.testing.assert_array_equal(adjacency_data, expected_adjacency_data)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("bounds_x", "bounds_y"),
    [((1, 0), (0, 1)), ((0, 1), (1, 0)), ((0, 0), (0, 1))],
    ids=["x_reversed", "y_reversed", "x_empty"],
)
def test_create_test_mesh_rejects_invalid_bounds(bounds_x, bounds_y):
    with pytest.raises(ValueError, match="Lower domain bound"):
        preprocessing.create_test_mesh(bounds_x, bounds_y, 3, 3)


# --------------------------------------------------------------------------------------------------
def test_mesh_data_rejects_non_triangular_simplices():
    vertices = np.random.default_rng(seed=0).uniform(size=(5, 3)).astype(np.float32)
    tetrahedra = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int32)
    with pytest.raises(BeartypeCallHintViolation):
        preprocessing.MeshData(vertices=vertices, simplices=tetrahedra)

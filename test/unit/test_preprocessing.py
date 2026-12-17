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
def test_get_adjacency_data_is_flat_and_sorted_by_vertex(mesh_small):
    vertices, simplices, _ = mesh_small
    adjacency_data = np.asarray(preprocessing.get_adjacency_data(simplices, vertices.shape[0]))
    # Three incidences per simplex, no padding
    assert adjacency_data.shape == (3 * simplices.shape[0], 4)
    assert (adjacency_data >= 0).all()
    assert (np.diff(adjacency_data[:, 0]) >= 0).all()
    # Every row describes a vertex of the simplex, together with the two other vertices
    for vertex, j, k, simplex in adjacency_data:
        assert sorted((vertex, j, k)) == sorted(simplices[simplex])


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("invalid_index", [-1, 9])
def test_get_adjacency_data_rejects_out_of_range_vertices(mesh_small, invalid_index):
    vertices, simplices, _ = mesh_small
    simplices = simplices.copy()
    simplices[0, 0] = invalid_index
    with pytest.raises(ValueError, match="vertices"):
        preprocessing.get_adjacency_data(simplices, vertices.shape[0])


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


# --------------------------------------------------------------------------------------------------
def test_initial_sites_reject_empty_input():
    with pytest.raises(ValueError, match="At least one"):
        preprocessing.InitialSites(inds=(), values=())


# --------------------------------------------------------------------------------------------------
def test_initial_sites_reject_duplicate_vertex_indices():
    with pytest.raises(ValueError, match="unique"):
        preprocessing.InitialSites(inds=(3, 5, 3), values=(0.0, 0.1, 0.2))
    preprocessing.InitialSites(inds=(3, 5), values=(0.0, 0.1))  # unique indices are fine


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sequence_type", [list, tuple, np.array])
def test_sequence_inputs_are_accepted(sequence_type):
    sites = preprocessing.InitialSites(inds=sequence_type([3, 5]), values=sequence_type([0.0, 0.1]))
    np.testing.assert_array_equal(sites.inds, [3, 5])
    vertices, _ = preprocessing.create_test_mesh(sequence_type([0, 1]), sequence_type([0, 2]), 3, 3)
    assert vertices[:, 1].max() == 2


# --------------------------------------------------------------------------------------------------
def test_one_shot_iterators_are_rejected_by_the_type_check():
    with pytest.raises(BeartypeCallHintViolation):
        preprocessing.InitialSites(inds=iter((3, 5)), values=(0.0, 0.1))
    with pytest.raises(BeartypeCallHintViolation):
        preprocessing.create_test_mesh(iter((0, 1)), (0, 1), 3, 3)


def test_tangent_plane_bases_are_orthonormal_span_the_edges_and_exclude_the_normal():
    vertices = np.array([[0.0, 0, 0], [1, 0, 1], [1, 1e-4, 1 + 1e-4], [0, 1, 1]])
    simplices = np.array([[0, 1, 2], [0, 2, 3]])

    bases = preprocessing.get_tangent_plane_bases(vertices, simplices)

    corners = vertices[simplices]
    edges = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=-1)
    normals = np.cross(edges[..., 0], edges[..., 1])
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    np.testing.assert_allclose(
        np.swapaxes(bases, 1, 2) @ bases, np.broadcast_to(np.eye(2), (2, 2, 2)), atol=1e-12
    )
    np.testing.assert_allclose(bases @ (np.swapaxes(bases, 1, 2) @ edges), edges, atol=1e-12)
    # The cross product of the nearly parallel edges of the needle loses precision itself.
    np.testing.assert_allclose(np.einsum("nd,nda->na", normals, bases), 0.0, atol=1e-9)


def test_mesh_data_holds_tangent_plane_bases(mesh_small):
    vertices, simplices, _ = mesh_small
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    assert mesh_data.tangent_plane_bases.shape == (simplices.shape[0], vertices.shape[1], 2)

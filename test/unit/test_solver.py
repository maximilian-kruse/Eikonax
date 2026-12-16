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

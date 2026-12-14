import jax.numpy as jnp
import pytest

from eikonax import corefunctions, logging, preprocessing, solver


def _solver_data(**overrides: object) -> solver.SolverData:
    settings = {
        "loop_type": "jitted_for",
        "max_value": 1000,
        "update_rule": corefunctions.HardUpdateRule(),
        "max_num_iterations": 10,
        "tolerance": 1e-6,
        "log_interval": 1,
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
def test_update_rule_is_exposed_for_the_derivator(mesh_data, initial_sites):
    update_rule = corefunctions.SoftUpdateRule(order=10, cutoff=1)
    eikonax_solver = solver.Solver(mesh_data, _solver_data(update_rule=update_rule), initial_sites)
    assert eikonax_solver.update_rule is update_rule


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
def test_run_rejects_invalid_loop_type(mesh_data, initial_sites, tensor_field):
    solver_data = _solver_data()
    solver_data.loop_type = "invalid"  # bypass the validation in the data class
    eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
    with pytest.raises(ValueError, match="Invalid loop type"):
        eikonax_solver.run(tensor_field)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while"])
def test_while_loops_require_tolerance(mesh_data, initial_sites, tensor_field, loop_type):
    solver_data = _solver_data(loop_type=loop_type, tolerance=None)
    eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
    with pytest.raises(ValueError, match="Tolerance"):
        eikonax_solver.run(tensor_field)


# --------------------------------------------------------------------------------------------------
def test_nonjitted_while_requires_log_interval(mesh_data, initial_sites, tensor_field):
    solver_data = _solver_data(loop_type="nonjitted_while", log_interval=None)
    logger = logging.Logger(logging.LoggerSettings(log_to_console=False, logfile_path=None))
    eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites, logger)
    with pytest.raises(ValueError, match="Log interval"):
        eikonax_solver.run(tensor_field)


# --------------------------------------------------------------------------------------------------
def test_nonjitted_while_requires_logger(mesh_data, initial_sites, tensor_field):
    solver_data = _solver_data(loop_type="nonjitted_while")
    eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
    with pytest.raises(ValueError, match="Logger"):
        eikonax_solver.run(tensor_field)

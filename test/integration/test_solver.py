import dataclasses
import warnings

import numpy as np
import pytest

from eikonax import corefunctions, logs, loops, preprocessing, solver


def _loop(loop_type: str, max_num_iterations: int, tolerance: float = 1e-8) -> loops.AbstractLoop:
    match loop_type:
        case "jitted_for":
            return loops.JittedForLoop(max_num_iterations=max_num_iterations)
        case "jitted_while":
            return loops.JittedWhileLoop(max_num_iterations=max_num_iterations, tolerance=tolerance)
        case _:
            logger = logs.Logger(logs.LoggerSettings(log_to_console=False, logfile_path=None))
            return loops.NonJittedWhileLoop(
                max_num_iterations=max_num_iterations,
                tolerance=tolerance,
                log_interval=1,
                logger=logger,
            )


def _update_rule(use_soft_update: bool, order: int) -> corefunctions.AbstractUpdateRule:
    if use_soft_update:
        return corefunctions.SoftUpdateRule(order=order, cutoff=1)
    return corefunctions.HardUpdateRule()


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while", "jitted_for"])
@pytest.mark.parametrize("use_soft_update", [True, False], ids=["soft_update", "hard_update"])
def test_solver_run_reproduces_known_solution(
    mesh_small, solution_small_unit_tensor, loop_type, use_soft_update
):
    vertices, simplices, _ = mesh_small
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    solver_data = solver.SolverData(
        loop=_loop(loop_type, max_num_iterations=100),
        max_value=1000,
        update_rule=_update_rule(use_soft_update, order=100),
    )
    initial_sites = preprocessing.InitialSites(inds=(0,), values=(0,))
    eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
    tensor_field = np.repeat(np.identity(2)[np.newaxis], simplices.shape[0], axis=0)
    solution = eikonax_solver.run(tensor_field)
    np.testing.assert_allclose(solution.values, solution_small_unit_tensor, rtol=1e-5, atol=1e-6)


# ==================================================================================================
# The following tests use exact invariances of the discrete update: it only depends on the edge
# vectors e through the inner products e^T M e.
def _mesh_setup_10x10(use_soft_update: bool) -> tuple:
    vertices, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), 10, 10)
    solver_data = solver.SolverData(
        loop=_loop("jitted_while", max_num_iterations=1000),
        max_value=1000,
        update_rule=_update_rule(use_soft_update, order=20),
    )
    initial_sites = preprocessing.InitialSites(inds=(0,), values=(0,))
    return vertices, simplices, solver_data, initial_sites


@pytest.fixture(params=[True, False], ids=["soft_update", "hard_update"])
def mesh_setup_10x10(request):
    """Soft and hard update, for tests where the update code path matters."""
    return _mesh_setup_10x10(request.param)


@pytest.fixture
def hard_mesh_setup_10x10():
    """Hard update only, for tests of the solver's reporting, which do not depend on the update."""
    return _mesh_setup_10x10(use_soft_update=False)


def _solve(
    vertices: np.ndarray,
    simplices: np.ndarray,
    solver_data: solver.SolverData,
    initial_sites: preprocessing.InitialSites,
    tensor: np.ndarray,
) -> np.ndarray:
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    tensor_field = np.broadcast_to(tensor, (simplices.shape[0], *tensor.shape))
    return np.asarray(solver.Solver(mesh_data, solver_data, initial_sites).run(tensor_field).values)


# --------------------------------------------------------------------------------------------------
def test_solver_constant_anisotropic_tensor_equals_identity_on_transformed_mesh(mesh_setup_10x10):
    vertices, simplices, solver_data, initial_sites = mesh_setup_10x10
    metric = np.array([[2.0, 0.6], [0.6, 1.0]])
    eigenvalues, eigenvectors = np.linalg.eigh(metric)
    metric_sqrt = eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.T
    solution = _solve(vertices, simplices, solver_data, initial_sites, metric)
    transformed_solution = _solve(
        vertices @ metric_sqrt, simplices, solver_data, initial_sites, np.identity(2)
    )
    assert solution.max() > 1.0  # the metric actually changes the solution
    np.testing.assert_allclose(solution, transformed_solution, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------------------------------
def test_solver_on_isometrically_embedded_surface_equals_planar_solution(mesh_setup_10x10):
    vertices, simplices, solver_data, initial_sites = mesh_setup_10x10
    rng = np.random.default_rng(seed=0)
    rotation, _ = np.linalg.qr(rng.standard_normal((3, 2)))  # orthonormal frame of a tilted plane
    embedded_vertices = vertices @ rotation.T + np.array([0.3, -1.0, 2.0])
    planar_solution = _solve(vertices, simplices, solver_data, initial_sites, np.identity(2))
    embedded_solution = _solve(
        embedded_vertices, simplices, solver_data, initial_sites, np.identity(3)
    )
    np.testing.assert_allclose(embedded_solution, planar_solution, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------------------------------
def test_solver_with_multiple_initial_sites(hard_mesh_setup_10x10):
    vertices, simplices, solver_data, _ = hard_mesh_setup_10x10
    sites = [((0,), (0.0,)), ((99,), (0.3,))]
    single_solutions = [
        _solve(vertices, simplices, solver_data, preprocessing.InitialSites(*site), np.identity(2))
        for site in sites
    ]
    multi_solution = _solve(
        vertices,
        simplices,
        solver_data,
        preprocessing.InitialSites(inds=(0, 99), values=(0.0, 0.3)),
        np.identity(2),
    )
    np.testing.assert_allclose(multi_solution[[0, 99]], [0.0, 0.3], atol=1e-6)
    # The update operator is monotone, more sources can only decrease the solution
    for single_solution in single_solutions:
        assert np.all(multi_solution <= single_solution + 1e-5)
    assert np.any(multi_solution < single_solutions[0] - 1e-3)  # and the second site matters


# ==================================================================================================
def _run_solution(mesh_setup: tuple, loop: loops.AbstractLoop) -> solver.Solution:
    vertices, simplices, solver_data, initial_sites = mesh_setup
    solver_data = dataclasses.replace(solver_data, loop=loop)
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    tensor_field = np.broadcast_to(np.identity(2), (simplices.shape[0], 2, 2))
    return solver.Solver(mesh_data, solver_data, initial_sites).run(tensor_field)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while"])
def test_while_loops_report_convergence(hard_mesh_setup_10x10, loop_type):
    tolerance, max_num_iterations = 1e-6, 1000
    solution = _run_solution(
        hard_mesh_setup_10x10, _loop(loop_type, max_num_iterations, tolerance=tolerance)
    )
    assert 0 < solution.num_iterations < max_num_iterations
    assert solution.tolerance <= tolerance


# --------------------------------------------------------------------------------------------------
def test_jitted_for_loop_runs_all_iterations(hard_mesh_setup_10x10):
    solution = _run_solution(hard_mesh_setup_10x10, _loop("jitted_for", max_num_iterations=40))
    assert solution.num_iterations == 40
    assert solution.tolerance <= 1e-6  # converged long before, further iterations change nothing


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while"])
def test_solver_without_convergence_returns_partial_solution_and_warns(
    hard_mesh_setup_10x10, loop_type
):
    """Hitting `max_num_iterations` raises a warning, no error, and returns the partial solution."""
    tolerance = 1e-6
    loop = _loop(loop_type, max_num_iterations=2, tolerance=tolerance)
    with pytest.warns(loops.ConvergenceWarning, match="maximum number of 2 iterations") as record:
        solution = _run_solution(hard_mesh_setup_10x10, loop)
    assert record[0].filename == __file__  # points to the caller of `Solver.run`
    assert solution.num_iterations == 2
    assert solution.tolerance > tolerance
    assert solution.converged is False
    assert np.asarray(solution.values).max() == 1000  # vertices not reached keep `max_value`


# --------------------------------------------------------------------------------------------------
def test_solver_with_fixed_number_of_iterations_never_warns(hard_mesh_setup_10x10):
    """A fixed-iteration loop has no convergence criterion, thus there is nothing to warn about."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solution = _run_solution(hard_mesh_setup_10x10, _loop("jitted_for", max_num_iterations=2))
    assert solution.tolerance > 1e-6
    assert solution.converged is None


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while"])
def test_solver_that_converges_does_not_warn(hard_mesh_setup_10x10, loop_type):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solution = _run_solution(hard_mesh_setup_10x10, _loop(loop_type, max_num_iterations=1000))
    assert solution.converged is True


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("num_points", [12, 100])
def test_solution_for_unit_tensor_is_bracketed_by_known_distances(num_points):
    """For a unit tensor and a corner source, the exact distance is a lower, |x|+|y| an upper bound.

    Edge updates give the upper bound, convexity of the distance function and the triangle
    inequality give the lower bound. Along the axes the solution is exact.
    """
    vertices, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), num_points, num_points)
    solver_data = solver.SolverData(
        loop=_loop("jitted_while", max_num_iterations=2000),
        max_value=1000,
        update_rule=corefunctions.HardUpdateRule(),
    )
    initial_sites = preprocessing.InitialSites(inds=(0,), values=(0,))
    solution = _solve(vertices, simplices, solver_data, initial_sites, np.identity(2))
    euclidean = np.linalg.norm(vertices, axis=1)
    manhattan = np.abs(vertices).sum(axis=1)
    assert np.all(solution >= euclidean - 1e-5)
    assert np.all(solution <= manhattan + 1e-5)
    spacing = 1 / (num_points - 1)
    # the scheme is not exact off the grid lines, observed maximum gap is 0.5 to 0.75 * spacing
    assert np.any(solution > euclidean + 0.2 * spacing)
    for axis in (0, 1):
        on_axis = np.isclose(vertices[:, 1 - axis], 0.0)
        np.testing.assert_allclose(solution[on_axis], vertices[on_axis, axis], atol=1e-5)


# --------------------------------------------------------------------------------------------------
def test_loop_types_agree_for_random_anisotropic_tensor_field(mesh_setup_10x10):
    vertices, simplices, solver_data, initial_sites = mesh_setup_10x10
    rng = np.random.default_rng(seed=0)
    factors = rng.uniform(-0.5, 0.5, (simplices.shape[0], 2, 2))
    tensor_field = np.identity(2) + 0.5 * np.einsum("sij,skj->sik", factors, factors)  # SPD
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)

    solutions = {}
    for loop_type in ("jitted_while", "nonjitted_while", "jitted_for"):
        loop_solver_data = dataclasses.replace(
            solver_data, loop=_loop(loop_type, max_num_iterations=1000)
        )
        eikonax_solver = solver.Solver(mesh_data, loop_solver_data, initial_sites)
        solutions[loop_type] = np.asarray(eikonax_solver.run(tensor_field).values)

    uniform_solution = _solve(vertices, simplices, solver_data, initial_sites, np.identity(2))
    assert np.abs(solutions["jitted_while"] - uniform_solution).max() > 1e-2  # tensors matter
    for loop_type in ("nonjitted_while", "jitted_for"):
        np.testing.assert_allclose(solutions[loop_type], solutions["jitted_while"], rtol=1e-5)


# ==================================================================================================
def _two_disconnected_squares() -> tuple[np.ndarray, np.ndarray]:
    vertices, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), 5, 5)
    return (
        np.vstack((vertices, vertices + np.array([3.0, 0.0]))),
        np.vstack((simplices, simplices + vertices.shape[0])),
    )


def _solve_on(
    vertices: np.ndarray, simplices: np.ndarray, loop: loops.AbstractLoop, max_value: int
) -> solver.Solution:
    solver_data = solver.SolverData(
        loop=loop, max_value=max_value, update_rule=corefunctions.HardUpdateRule()
    )
    eikonax_solver = solver.Solver(
        preprocessing.MeshData(vertices=vertices, simplices=simplices),
        solver_data,
        preprocessing.InitialSites(inds=(0,), values=(0.0,)),
    )
    return eikonax_solver.run(np.broadcast_to(np.identity(2), (simplices.shape[0], 2, 2)))


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while"])
def test_solver_warns_about_vertices_that_no_initial_site_reaches(loop_type):
    vertices, simplices = _two_disconnected_squares()
    with pytest.warns(solver.UnreachedVerticesWarning, match="25 of 50 vertices") as record:
        solution = _solve_on(vertices, simplices, _loop(loop_type, 1000), max_value=1000)
    assert record[0].filename == __file__  # points to the caller of `Solver.run`
    assert solution.converged is True
    assert solution.num_unreached == 25
    np.testing.assert_array_equal(solution.values[25:], 1000)


# --------------------------------------------------------------------------------------------------
def test_solver_warns_if_max_value_is_smaller_than_the_solution():
    vertices, simplices = preprocessing.create_test_mesh((0, 3), (0, 3), 10, 10)
    with pytest.warns(solver.UnreachedVerticesWarning, match="max_value=2"):
        solution = _solve_on(vertices, simplices, _loop("jitted_while", 1000), max_value=2)
    assert 0 < solution.num_unreached < vertices.shape[0]
    assert solution.values.max() == 2  # the solution is clipped to max_value


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while", "jitted_for"])
def test_solver_without_unreached_vertices_does_not_warn(loop_type):
    vertices, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), 6, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solution = _solve_on(vertices, simplices, _loop(loop_type, 1000), max_value=1000)
    assert solution.num_unreached == 0


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while", "jitted_for"])
def test_solver_that_has_not_converged_reports_unreached_vertices_without_extra_warning(loop_type):
    """The wave has simply not arrived yet, the convergence warning is the relevant one."""
    vertices, simplices = preprocessing.create_test_mesh((0, 1), (0, 1), 6, 6)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        solution = _solve_on(vertices, simplices, _loop(loop_type, 2), max_value=1000)
    assert not any(issubclass(w.category, solver.UnreachedVerticesWarning) for w in record)
    assert solution.num_unreached > 0

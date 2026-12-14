import jax
import numpy as np

from eikonax import (
    corefunctions,
    derivator,
    linalg,
    loops,
    preprocessing,
    solver,
    tensorfield,
)


def test_float64_input_is_processed_in_package_precision(mesh_small):
    """Data enters the package as float64/int64, all results use float32 and int32."""
    vertices, simplices, _ = mesh_small
    vertices, simplices = vertices.astype(np.float64), simplices.astype(np.int64)
    mesh_data = preprocessing.MeshData(vertices=vertices, simplices=simplices)
    initial_sites = preprocessing.InitialSites(
        inds=np.array([0], dtype=np.int64), values=np.array([0.0], dtype=np.float64)
    )
    solver_data = solver.SolverData(
        loop=loops.JittedWhileLoop(max_num_iterations=100, tolerance=1e-8),
        max_value=1000,
        update_rule=corefunctions.SoftUpdateRule(order=20, cutoff=1),
    )
    eikonax_solver = solver.Solver(mesh_data, solver_data, initial_sites)
    tensor_field_object = tensorfield.TensorField(
        simplices.shape[0],
        tensorfield.LinearScalarMap(),
        tensorfield.InvLinearScalarSimplexTensor(2),
    )
    parameter_vector = np.ones(simplices.shape[0], dtype=np.float64)

    tensor_field = tensor_field_object.assemble_field(parameter_vector)
    solution = eikonax_solver.run(tensor_field)
    partial_solution, partial_tensor = derivator.PartialDerivator(
        eikonax_solver
    ).compute_partial_derivatives(np.asarray(solution.values, dtype=np.float64), tensor_field)
    partial_parameter = linalg.contract_derivative_tensors(
        partial_tensor, tensor_field_object.assemble_jacobian(parameter_vector)
    )

    assert mesh_data.vertices.dtype == np.float32
    assert mesh_data.simplices.dtype == np.int32
    assert mesh_data.adjacency_data.dtype == np.int32
    assert initial_sites.inds.dtype == np.int32
    assert initial_sites.values.dtype == np.float32
    assert tensor_field.dtype == np.float32
    assert solution.values.dtype == np.float32
    assert solution.tolerance.dtype == np.float32
    assert partial_solution.values.dtype == np.float32
    assert partial_tensor.derivative_values.dtype == np.float32
    assert partial_parameter.values.dtype == np.float32
    assert linalg.convert_to_scipy_sparse(partial_solution).dtype == np.float32


def test_enabling_x64_does_not_change_the_precision_of_the_results(mesh_small):
    """Eikonax computes in single precision, whatever the default dtype of JAX is."""
    vertices, simplices, _ = mesh_small
    solver_data = solver.SolverData(
        loop=loops.JittedWhileLoop(max_num_iterations=100, tolerance=1e-6),
        max_value=1000,
        update_rule=corefunctions.HardUpdateRule(),
    )
    with jax.enable_x64(True):
        eikonax_solver = solver.Solver(
            preprocessing.MeshData(vertices=vertices, simplices=simplices),
            solver_data,
            preprocessing.InitialSites(inds=(0,), values=(0.0,)),
        )
        tensor_field = np.broadcast_to(np.identity(2), (simplices.shape[0], 2, 2))
        solution = eikonax_solver.run(tensor_field)
        partial_solution, partial_tensor = derivator.PartialDerivator(
            eikonax_solver
        ).compute_partial_derivatives(solution.values, tensor_field)
    assert eikonax_solver.initial_guess().dtype == np.float32
    assert solution.values.dtype == np.float32
    assert partial_solution.values.dtype == np.float32
    assert partial_tensor.derivative_values.dtype == np.float32

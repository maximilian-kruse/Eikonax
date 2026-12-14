r"""Linear algebra utilities and sparse data structures for Eikonax.

This module provides specialized sparse data structures and utilities tailored to the Eikonax
solver's derivative computation workflow. Since the derivative operators are inherently sparse due
to the local nature of the Godunov update scheme, these structures efficiently store only the
non-zero entries along with their connectivity information.

The module defines three main sparse container classes:

1. [`EikonaxSparseMatrix`][eikonax.linalg.EikonaxSparseMatrix]: A COO-like (coordinate format)
   sparse matrix representation compatible with JAX arrays. Stores row indices, column indices,
   and values separately along with the matrix shape.

2. [`DerivatorSparseTensor`][eikonax.linalg.DerivatorSparseTensor]: Specialized tensor for storing
   partial derivatives $\mathbf{G}_M$ computed by the
   [`PartialDerivator`][eikonax.derivator.PartialDerivator]. Pairs derivative values with the
   vertex and simplex of each incidence of a vertex and an adjacent simplex.

3. [`TensorfieldSparseTensor`][eikonax.linalg.TensorfieldSparseTensor]: Container for the Jacobian
   $\frac{d\mathbf{M}}{d\mathbf{m}}$ computed by the
   [`TensorField`][eikonax.tensorfield.TensorField]. Stores derivative values together with
   parameter indices that indicate which global parameters each simplex depends on.

The key operation in this module is the tensor contraction
[`contract_derivative_tensors`][eikonax.linalg.contract_derivative_tensors], which efficiently
combines the derivatives from the Eikonax solver and the tensor field to compute the total
parametric derivative $\mathbf{G}_m = \mathbf{G}_M \frac{d\mathbf{M}}{d\mathbf{m}}$ required
for gradient computation.

Classes:
    EikonaxSparseMatrix: COO-style sparse matrix for JAX-compatible derivative storage
    DerivatorSparseTensor: Sparse tensor for partial derivatives w.r.t. metric tensors
    TensorfieldSparseTensor: Sparse tensor for tensor field Jacobian

Functions:
    convert_to_scipy_sparse: Convert EikonaxSparseMatrix to SciPy sparse array
    contract_derivative_tensors: Contract DerivatorSparseTensor with TensorfieldSparseTensor
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jaxtyping import Int as jtInt
from jaxtyping import Real as jtReal


# ==================================================================================================
class EikonaxSparseMatrix(eqx.Module):
    """COO-style sparse matrix representation compatible with JAX.

    This class stores a sparse matrix in coordinate (COO) format using JAX arrays. Unlike standard
    SciPy sparse matrices, this representation is JAX-compatible and can be used in JIT-compiled
    functions and automatic differentiation. The matrix is defined by three parallel arrays storing
    row indices, column indices, and corresponding values, along with the matrix shape.

    Attributes:
        row_inds (jax.Array): Row indices of non-zero entries with shape (num_entries,).
        col_inds (jax.Array): Column indices of non-zero entries with shape (num_entries,).
        values (jax.Array): Values of non-zero entries with shape (num_entries,).
        shape (tuple[int, int]): Shape of the matrix (num_rows, num_cols).
    """

    row_inds: jtInt[jax.Array, "num_entries"]
    col_inds: jtInt[jax.Array, "num_entries"]
    values: jtReal[jax.Array, "num_entries"]
    shape: tuple[int, int]


class DerivatorSparseTensor(eqx.Module):
    r"""Sparse tensor for partial derivatives from the PartialDerivator.

    This container stores the partial derivatives $\mathbf{G}_M$ of the Eikonax update operator
    with respect to the metric tensor field. For each incidence of a vertex and an adjacent
    simplex, it stores the derivative of the vertex update w.r.t. the metric tensor of that
    simplex, along with the vertex and simplex indices. This structure efficiently represents the
    sparse global tensor while maintaining JAX compatibility.

    The derivative values capture how changes in the metric tensor of each adjacent simplex affect
    the update value at each vertex.

    Attributes:
        derivative_values (jax.Array): Partial derivative tensors with shape
            (num_incidences, dim, dim). For each incidence, stores the (dim x dim) derivative of
            the vertex update w.r.t. the metric tensor of the adjacent simplex.
        vertex_inds (jax.Array): Vertex index of each incidence, with shape (num_incidences,).
        simplex_inds (jax.Array): Global simplex index of each incidence, with shape
            (num_incidences,).
        num_vertices (int): Total number of vertices of the mesh.
    """

    derivative_values: jtReal[jax.Array, "num_incidences dim dim"]
    vertex_inds: jtInt[jax.Array, "num_incidences"]
    simplex_inds: jtInt[jax.Array, "num_incidences"]
    num_vertices: int


class TensorfieldSparseTensor(eqx.Module):
    r"""Sparse tensor for the tensor field Jacobian.

    This container stores the Jacobian $\frac{d\mathbf{M}}{d\mathbf{m}}$ computed by the
    [`TensorField`][eikonax.tensorfield.TensorField] component. For each simplex, it stores
    how the metric tensor depends on the global parameters, along with indices indicating which
    global parameters affect each simplex.

    Since most tensor field parameterizations are local (each simplex depends on only a small
    subset of global parameters), this sparse representation is much more memory-efficient than
    storing the full dense Jacobian tensor.

    Attributes:
        derivative_values (jax.Array): Jacobian values with shape
            (num_simplices, dim, dim, num_parameters_mapped). For each simplex, stores how the
            (dim x dim) metric tensor changes with respect to the relevant parameters.
        parameter_inds (jax.Array): Global parameter indices with shape
            (num_simplices, num_parameters_mapped). Maps local parameter index to global parameter
            index for each simplex.
        num_parameters_global (int): Total number of global parameters in the full parameter
            vector. Used to determine output matrix dimensions in contractions.
    """

    derivative_values: jtReal[jax.Array, "num_simplices dim dim num_parameters_mapped"]
    parameter_inds: jtInt[jax.Array, "num_simplices num_parameters_mapped"]
    num_parameters_global: int


# ==================================================================================================
def convert_to_scipy_sparse(eikonax_sparse_matrix: EikonaxSparseMatrix) -> sp.coo_array:
    """Convert EikonaxSparseMatrix to SciPy sparse COO array.

    This function transforms the JAX-compatible
    [`EikonaxSparseMatrix`][eikonax.linalg.EikonaxSparseMatrix] format into a standard SciPy
    `coo_array`. The conversion involves:

    1. Extracting row indices, column indices, and values as NumPy arrays
    2. Filtering out zero entries to reduce memory footprint
    3. Constructing a SciPy COO array and summing duplicate entries

    This conversion is necessary when interfacing with SciPy's sparse linear algebra routines,
    such as in the [`DerivativeSolver`][eikonax.derivator.DerivativeSolver] which requires CSC
    format for the block-triangular solve.

    Args:
        eikonax_sparse_matrix (EikonaxSparseMatrix): Sparse matrix in JAX-compatible format.

    Returns:
        scipy.sparse.coo_array: SciPy sparse array in COO format with zeros removed and
            duplicate entries summed.
    """
    row_inds = np.array(eikonax_sparse_matrix.row_inds, dtype=np.int32)
    colinds = np.array(eikonax_sparse_matrix.col_inds, dtype=np.int32)
    values = np.array(eikonax_sparse_matrix.values, dtype=np.float32)

    nonzero_mask = np.nonzero(values)
    row_inds = row_inds[nonzero_mask]
    colinds = colinds[nonzero_mask]
    values = values[nonzero_mask]

    coo_matrix = sp.coo_array((values, (row_inds, colinds)), shape=eikonax_sparse_matrix.shape)
    coo_matrix.sum_duplicates()
    return coo_matrix


# --------------------------------------------------------------------------------------------------
@eqx.filter_jit
def contract_derivative_tensors(
    derivative_sparse_tensor: DerivatorSparseTensor,
    tensorfield_sparse_tensor: TensorfieldSparseTensor,
) -> EikonaxSparseMatrix:
    r"""Contract derivative tensors to compute total parametric derivative.

    This function performs the key operation in Eikonax's gradient computation pipeline: combining
    the partial derivatives from the solver ($\mathbf{G}_M$) with the tensor field Jacobian
    ($\frac{d\mathbf{M}}{d\mathbf{m}}$) to obtain the total parametric derivative
    $\mathbf{G}_m = \mathbf{G}_M \frac{d\mathbf{M}}{d\mathbf{m}}$.

    The contraction is performed efficiently by exploiting the sparse structure of both inputs:

    1. For each incidence of a vertex and an adjacent simplex, extract the (dim x dim) derivative
       matrix from `derivative_sparse_tensor`
    2. Contract (via Einstein summation) with the corresponding (dim x dim x num_params) Jacobian
       tensor of that simplex from `tensorfield_sparse_tensor`
    3. Map the result to the appropriate global parameter indices
    4. Assemble all contributions into a sparse matrix of shape (num_vertices, num_parameters)

    The operation is vectorized over all incidences and JIT-compiled for performance.

    Args:
        derivative_sparse_tensor (DerivatorSparseTensor): Partial derivatives $\mathbf{G}_M$
            from the [`PartialDerivator`][eikonax.derivator.PartialDerivator].
        tensorfield_sparse_tensor (TensorfieldSparseTensor): Tensor field Jacobian
            $\frac{d\mathbf{M}}{d\mathbf{m}}$ from the
            [`TensorField`][eikonax.tensorfield.TensorField].

    Returns:
        EikonaxSparseMatrix: Total parametric derivative $\mathbf{G}_m$ with shape
            (num_vertices, num_parameters_global). This can be transposed and multiplied with
            the adjoint vector to compute parametric gradients.
    """
    simplex_inds = derivative_sparse_tensor.simplex_inds
    values = jnp.einsum(
        "eij, eijp -> ep",
        derivative_sparse_tensor.derivative_values,
        tensorfield_sparse_tensor.derivative_values[simplex_inds],
    )
    col_inds = tensorfield_sparse_tensor.parameter_inds[simplex_inds]
    num_parameters_per_simplex = tensorfield_sparse_tensor.parameter_inds.shape[1]
    row_inds = jnp.repeat(derivative_sparse_tensor.vertex_inds, num_parameters_per_simplex)
    eikonax_sparse_matrix = EikonaxSparseMatrix(
        row_inds=row_inds,
        col_inds=col_inds.flatten(),
        values=values.flatten(),
        shape=(
            derivative_sparse_tensor.num_vertices,
            tensorfield_sparse_tensor.num_parameters_global,
        ),
    )
    return eikonax_sparse_matrix

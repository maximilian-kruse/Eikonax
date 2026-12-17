"""Eikonax forward solver."""

import warnings
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Annotated

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy.typing as npt
from beartype.vale import Is
from jaxtyping import Float as jtFloat
from jaxtyping import Int as jtInt

from . import corefunctions, loops, preprocessing

# Frames to skip, so that warnings point to the caller of `Solver.run`, also with the frames of the
# Equinox and beartype method wrappers in between
_INTERNAL_FRAMES = (str(Path(__file__).parent), str(Path(eqx.__file__).parent), "<@beartype(")


# ==================================================================================================
class UnreachedVerticesWarning(UserWarning):
    """Warning issued if vertices still have `max_value` after a converged solve.

    A converged solver has propagated the wave as far as it goes. Vertices that still have
    `max_value` were thus not reached from any initial site, e.g., in a part of the mesh that is
    disconnected from all initial sites. Alternatively, `max_value` is smaller than the solution at
    these vertices, which is then clipped. The warning is not issued if the solver did not converge,
    or if the loop has no convergence criterion, as the wave might simply not have arrived yet.
    """


# ==================================================================================================
@dataclass(frozen=True)
class SolverData:
    """Settings for the initialization of the Eikonax Solver.

    See the `tutorial notebooks <https://github.com/maximilian-kruse/Eikonax/tree/main/examples>`__
    for more detailed explanations.

    Args:
        loop (loops.AbstractLoop): Loop over the global update operator, with its own settings. One
            of :class:`~eikonax.loops.JittedForLoop`,
            :class:`~eikonax.loops.JittedWhileLoop`, or
            :class:`~eikonax.loops.NonJittedWhileLoop`.
        max_value (Real): Maximum value for the initialization of the solution vector.
        update_rule (corefunctions.AbstractUpdateRule): Treatment of the update parameters,
            either :class:`~eikonax.corefunctions.HardUpdateRule` or
            :class:`~eikonax.corefunctions.SoftUpdateRule`. The same object has to be
            passed to the partial derivator for consistent derivatives.
    """

    loop: loops.AbstractLoop
    max_value: Annotated[Real, Is[lambda x: x > 0]]
    update_rule: corefunctions.AbstractUpdateRule


# ==================================================================================================
@dataclass(slots=True, kw_only=True)
class Solution:
    """Eikonax solution object, returned by the solver.

    See the `tutorial notebooks <https://github.com/maximilian-kruse/Eikonax/tree/main/examples>`__
    for more detailed explanations.

    Args:
        values (jax.Array): Actual solution vector.
        num_iterations (int): Number of iterations performed in the solve.
        tolerance (jax.Array): Supremum norm of the difference between the last two iterates.
        num_unreached (int): Number of vertices that still have `max_value`, i.e., that were not
            (yet) reached by the wave of any initial site, see
            :class:`~eikonax.solver.UnreachedVerticesWarning`.
        converged (bool | None): Whether the solver reached its tolerance. A solver that stops at
            the maximum number of iterations does not fail, it returns the partial solution with
            `converged=False` and issues a :class:`~eikonax.loops.ConvergenceWarning`.
            `None` for loops with a fixed number of iterations, which have no convergence
            criterion.
    """

    values: jtFloat[jax.Array, "num_vertices"]
    num_iterations: int | jtInt[jax.Array, ""]
    tolerance: jtFloat[jax.Array, ""]
    converged: bool | None
    num_unreached: int


# ==================================================================================================
class Solver(eqx.Module):
    r"""Eikonax solver class.

    The solver class is the main component for computing the solution :math:`u` of the Eikonal
    equation for given geometry :math:`\Omega` of dimension :math:`d`, tensor field
    :math:`\mathbf{M}`, and initial sites :math:`\Gamma`,

    .. math::
       :nowrap:

       \begin{gather*}
       \sqrt{\big(\nabla u(\mathbf{x}),\mathbf{M}(\mathbf{x})\nabla u(\mathbf{x})\big)} = 1,\quad
       \mathbf{x}\in\Omega, \\
       \nabla u(\mathbf{x}) \cdot \mathbf{n}(\mathbf{x}) \geq 0,\quad
       \mathbf{x}\in\partial\Omega, \\
       u(\mathbf{x}_0) = u_0,\quad \mathbf{x}_0 \in \Gamma.
       \end{gather*}

    On the discrete level, we assume that the eikonal equation is solved on a triangulation formed
    by :math:`N_V` vertices and :math:`N_S` associated triangles. This means that for a tensor field
    :math:`\mathbf{M}\in\mathbb{R}^{N_S\times d\times d}`, the solver computes a solution vector
    :math:`\mathbf{u}\in\mathbb{R}^{N_V}` through iterative updates

    .. math::

       \mathbf{u}^{(j+1)} = \mathbf{G}(\mathbf{u}^{(j)}, \mathbf{M}),

    where global update function :math:`\mathbf{G}` is derived from Godunov-type upwinding
    principles. The solver can either be run with a fixed number of iterations, or until a
    user-defined tolerance for the difference between two consecutive iterates in supremum norm is
    undercut.

    The Eikonax solver works on the vertex level,
    meaning that it considers updates from all adjacent triangles to a vertex, instead of all
    updates for all vertices per triangle. This allows establishing causality in the final solution,
    which is important for the efficient computation of parametric derivatives.
    The solver class computes the global update with vectorized forms of the methods implemented in
    the :mod:`~eikonax.corefunctions` module. The iteration over this update is
    delegated to the loop object in the solver settings, see the :mod:`~eikonax.loops` module.

    .. admonition:: Precision

        Eikonax computes in single precision (`float32`) by design. Inputs are converted, and the
        solution values and all derivatives are `float32`, also if the `jax_enable_x64` flag of JAX
        is set. Double precision is not supported.

    Attributes:
        mesh_data (preprocessing.MeshData): Vertex-based mesh data.
        solver_data (SolverData): Settings for the solver.
        initial_sites (preprocessing.InitialSites): Vertices and values for source points.
    """

    # Equinox modules are data classes, so specify attributes on class level
    mesh_data: preprocessing.MeshData
    solver_data: SolverData
    initial_sites: preprocessing.InitialSites

    # ----------------------------------------------------------------------------------------------
    def run(
        self,
        tensor_field: jtFloat[jax.Array | npt.NDArray, "num_simplices dim dim"],
    ) -> Solution:
        """Main interface for conducting solver runs.

        The method validates the inputs, initializes the solution vector, and iterates the global
        update with the loop from the solver settings.

        .. note::

            The solver expects the metric tensor field as used in the inner product for the update
            stencil of the eikonal equation. This is the **INVERSE** of the conductivity tensor,
            which is the actual tensor field in the eikonal equation. The :class:`Tensorfield
            <eikonax.tensorfield.TensorField>` component provides the inverse tensor field.

        Args:
            tensor_field (jax.Array): Metric tensor field for which to solve the Eikonal equation,
                see the note above. Provides one tensor for each simplex of the mesh.

        Raises:
            ValueError: Checks that tensor field and initial sites are compatible with the mesh,
                and that the tensor field is finite and positive definite on the tangent planes of
                the simplices (for a surface mesh embedded in 3D the metric has no component
                along the surface normal, so it only needs to be positive definite on the plane).

        Warns:
            ConvergenceWarning: If a loop with a tolerance reaches its maximum number of
                iterations before the tolerance, see
                :class:`~eikonax.loops.ConvergenceWarning`.
            UnreachedVerticesWarning: If vertices still have `max_value` after a converged solve,
                see :class:`~eikonax.solver.UnreachedVerticesWarning`.

        Returns:
            Solution: Eikonax solution object.
        """
        if self.mesh_data.num_simplices != tensor_field.shape[0]:
            raise ValueError(
                f"Tensor field has {tensor_field.shape[0]} simplices, "
                f"but mesh has {self.mesh_data.num_simplices} simplices."
            )
        if self.mesh_data.vertices.shape[1] != tensor_field.shape[1]:
            raise ValueError(
                f"Vertex dimension is {self.mesh_data.vertices.shape[1]}, "
                f"but tensor field has dimension {tensor_field.shape[1]}."
            )
        if (
            not (self.initial_sites.inds >= 0).all()
            or not (self.initial_sites.inds < self.mesh_data.num_vertices).all()
        ):
            raise ValueError("Initial site indices need to be in the range [0, num_vertices-1].")

        tensor_field = jnp.asarray(tensor_field, dtype=jnp.float32)
        # The metric needs to be positive definite on the tangent plane of its simplex, which is all
        # the update stencil evaluates. Eigenvalues are sorted ascending, and the comparison is
        # False for NaN, which would otherwise spread silently through the solution.
        bases = self.mesh_data.tangent_plane_bases
        restricted_tensor_field = jnp.einsum("nda,nde,neb->nab", bases, tensor_field, bases)
        is_positive_definite = jnp.linalg.eigvalsh(restricted_tensor_field)[:, 0] > 0
        if not is_positive_definite.all():
            invalid_inds = jnp.flatnonzero(~is_positive_definite)
            raise ValueError(
                "Tensor field needs to be finite and positive definite, but "
                f"{invalid_inds.size} of {tensor_field.shape[0]} tensors are not "
                f"(first: simplex {int(invalid_inds[0])})."
            )
        solution_vector, num_iterations, tolerance = self.solver_data.loop.run(
            _GlobalUpdate(self, tensor_field), self.initial_guess()
        )
        converged = self.solver_data.loop.check_convergence(tolerance)
        num_unreached = int(jnp.sum(solution_vector >= self.solver_data.max_value))
        if converged and num_unreached > 0:
            warnings.warn(
                f"{num_unreached} of {solution_vector.shape[0]} vertices were not reached from any "
                f"initial site, and still have max_value={self.solver_data.max_value}. Either "
                "parts of the mesh are disconnected from the initial sites, or max_value is "
                "smaller than the solution there.",
                UnreachedVerticesWarning,
                skip_file_prefixes=_INTERNAL_FRAMES,
            )
        solution = Solution(
            values=solution_vector,
            num_iterations=num_iterations,
            tolerance=tolerance,
            converged=converged,
            num_unreached=num_unreached,
        )
        return solution

    # ----------------------------------------------------------------------------------------------
    def initial_guess(self) -> jtFloat[jax.Array, "num_vertices"]:
        """Initial solution vector of the iteration.

        All vertices start at `max_value`, except for the initial sites, which start at their
        initial values. As updates can only lower a value, a vertex that has exactly its initial
        value after a run was never updated by its neighbors, see
        :class:`~eikonax.derivator.PartialDerivator`.

        Returns:
            jax.Array: Initial solution vector
        """
        initial_guess = jnp.full(
            self.mesh_data.num_vertices, self.solver_data.max_value, dtype=jnp.float32
        )
        return initial_guess.at[self.initial_sites.inds].set(self.initial_sites.values)

    # ----------------------------------------------------------------------------------------------
    @eqx.filter_jit
    def _compute_global_update(
        self,
        solution_vector: jtFloat[jax.Array, "num_vertices"],
        tensor_field: jtFloat[jax.Array, "num_simplices dim dim"],
    ) -> jtFloat[jax.Array, "num_vertices"]:
        """Given a current state and tensor field, compute a new solution vector.

        The update candidates from all adjacent triangles of all vertices are evaluated with the
        functions in the :mod:`~eikonax.corefunctions` module. The new value of each
        vertex is the minimum of its candidates and of its current value.

        Args:
            solution_vector (jax.Array): Current state
            tensor_field (jax.Array): Parameter field

        Returns:
            jax.Array: New iterate
        """
        assert solution_vector.shape[0] == self.mesh_data.vertices.shape[0], (
            f"Solution vector needs to have shape {self.mesh_data.vertices.shape[0]}, "
            f"but has shape {solution_vector.shape}"
        )
        update_candidates = corefunctions.compute_update_candidates(
            solution_vector,
            tensor_field,
            self.mesh_data.adjacency_data,
            self.mesh_data.vertices,
            self.solver_data.update_rule,
        )
        vertex_inds = self.mesh_data.adjacency_data[:, 0]
        # Adjacency data is sorted by vertex, and every vertex has at least one adjacent triangle
        vertex_update_candidates = jax.ops.segment_min(
            jnp.min(update_candidates, axis=1),
            vertex_inds,
            num_segments=self.mesh_data.num_vertices,
            indices_are_sorted=True,
        )
        global_update = jnp.minimum(solution_vector, vertex_update_candidates)
        return global_update


# ==================================================================================================
class _GlobalUpdate(eqx.Module):
    """Global update operator of a solver for a fixed tensor field, as passed to the loops.

    The loops are independent of the solver, and only require a function that maps one iterate to
    the next one. This function is a JAX pytree, so that JIT-compiled loops are not recompiled for
    every new tensor field.

    Attributes:
        solver (Solver): Solver that provides the mesh, the initial sites, and the update rule
        tensor_field (jax.Array): Metric tensor field, fixed for all iterations
    """

    solver: Solver
    tensor_field: jtFloat[jax.Array, "num_simplices dim dim"]

    def __call__(
        self, solution_vector: jtFloat[jax.Array, "num_vertices"]
    ) -> jtFloat[jax.Array, "num_vertices"]:
        """Compute the next iterate.

        Args:
            solution_vector (jax.Array): Current iterate

        Returns:
            jax.Array: Next iterate
        """
        return self.solver._compute_global_update(solution_vector, self.tensor_field)  # noqa: SLF001

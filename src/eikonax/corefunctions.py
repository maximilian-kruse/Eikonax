"""Core functions for Eikonax forward solves and parametric derivatives.

This module contains atomic functions that make up the Eikonax solver routines. They (and their
automatic derivatives computed with JAX) are further used to evaluate parametric derivatives.

Classes:
    AbstractUpdateRule: Interface for the treatment of the update parameter
    HardUpdateRule: Discard update parameters outside of the feasible interval
    SoftUpdateRule: Map update parameters smoothly to the feasible interval

Functions:
    compute_softminmax: Smooth double ReLU-type approximation that restricts a variable to the
        interval [0, 1].
    compute_edges: Compute the edges of a triangle from vertex indices and coordinates.
    compute_fixed_update: Compute update for a given vertex, triangle, and update parameter.
    compute_simplex_update_candidates: Compute all possible update candidates from an adjacent
        triangle.
    gather_incidence_data: Gather the local data of the update for all incidences of vertices and
        triangles.
    compute_update_candidates: Compute all update candidates for all vertices.
"""

from abc import abstractmethod
from numbers import Real
from typing import Annotated, final, override

import equinox as eqx
import jax
import jax.numpy as jnp
from beartype.vale import Is
from jaxtyping import Float as jtFloat
from jaxtyping import Int as jtInt
from jaxtyping import Real as jtReal

type _PositiveInt = Annotated[int, Is[lambda x: x > 0]]
type _PositiveReal = Annotated[Real, Is[lambda x: x > 0]]


# ==================================================================================================
@jax.custom_gradient
def compute_softminmax(value, order):  # noqa: ANN001,ANN201
    r"""Smooth double ReLU-type approximation that restricts a variable to the interval $[0, 1]$.

    Given an input value $x$ and an order parameter $\kappa > 0$, the method performs a
    differentiable transformation according to

    $$
    \begin{gather*}
        f_{\text{lb}}(x) = \frac{1}{\kappa}\log\Big[ 1 + \exp\big( \kappa x \big) \Big], \\
        f_{\text{ub}}(x) = 1 - \frac{1}{\kappa}\log\Big[ 1 + \exp\big( -\kappa(x-1) \big) \Big], \\
        \tilde{\phi}(x) = f_{\text{ub}}(f_{\text{lb}}(x)), \\
        \phi_{\text{lb}} = 1 - \frac{\log\big(1+\exp(\kappa)\big)}{\kappa} < 0, \\
        \phi(x) = \frac{\tilde{\phi}(x) - \phi_{\text{lb}}}{1-\phi_{\text{lb}}}.
    \end{gather*}
    $$

    The method is numerically stable, obeys the value range, and does not introduce any new extrema.

    !!! note
        The function is not typed to avoid issues with the beartype type checker in combination
        with JAX's `custom_gradient` decorator.

    Args:
        value (jax.Array): variable to restrict to range [0,1]
        order (int): Approximation order of the smooth approximation

    Returns:
        jax.Array: Smoothed/restricted value
    """
    lower_bound = -jnp.log(1 + jnp.exp(-order)) / order
    soft_value = jnp.where(
        value <= 0,
        jnp.log(1 + jnp.exp(order * value)) / order,
        value + jnp.log(1 + jnp.exp(-order * value)) / order,
    )
    soft_value = jnp.where(
        soft_value <= 1,
        soft_value - jnp.log(1 + jnp.exp(order * (soft_value - 1))) / order,
        1 - jnp.log(1 + jnp.exp(-order * (soft_value - 1))) / order,
    )
    soft_value = (soft_value - lower_bound) / (1 - lower_bound)

    def _grad_softminmax(
        value_increment: jtReal[jax.Array, "..."],
    ) -> tuple[jtReal[jax.Array, "..."], None]:
        term_1 = 1 + jnp.exp(-order) + jnp.exp(order * (value - 1))
        term_2 = 1 + jnp.exp(-order * value)
        grad = 1 / (term_1 * term_2)
        grad = grad / (1 - lower_bound)
        return grad * value_increment, None

    return soft_value, _grad_softminmax


# --------------------------------------------------------------------------------------------------
def compute_edges(
    i: jtInt[jax.Array, ""],
    j: jtInt[jax.Array, ""],
    k: jtInt[jax.Array, ""],
    vertices: jtFloat[jax.Array, "num_vertices dim"],
) -> tuple[jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]]:
    r"""Compute the edges of a triangle from vertex indices and coordinates.

    Args:
        i (jax.Array): First vertex index of a triangle
        j (jax.Array): Second vertex index of a triangle
        k (jax.Array): Third vertex index of a triangle
        vertices (jax.Array): Coordinates of all vertices

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: Triangle edge vectors $\mathbf{e}_{ji} =
            \mathbf{x}_i - \mathbf{x}_j$, $\mathbf{e}_{ki} = \mathbf{x}_i - \mathbf{x}_k$, and
            $\mathbf{e}_{jk} = \mathbf{x}_k - \mathbf{x}_j$, in this order
    """
    e_ji = vertices[i] - vertices[j]
    e_ki = vertices[i] - vertices[k]
    e_jk = vertices[k] - vertices[j]
    return e_ji, e_ki, e_jk


# --------------------------------------------------------------------------------------------------
def _compute_optimal_update_parameters(
    solution_values: jtFloat[jax.Array, "2"],
    parameter_tensor: jtFloat[jax.Array, "dim dim"],
    edges: tuple[jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]],
) -> tuple[jtFloat[jax.Array, ""], jtFloat[jax.Array, ""]]:
    r"""Compute the optimal update parameter for the solution of the Eikonal equation.

    The function works for the update within a given triangle. The solutions of the unconstrained
    minimization problem are given as the roots of a quadratic polynomial. For the vertex $i$ to be
    updated from the triangle $(i, j, k)$, the edges are $\mathbf{e}_{ji} = \mathbf{x}_i -
    \mathbf{x}_j$ and $\mathbf{e}_{jk} = \mathbf{x}_k - \mathbf{x}_j$. For the local conductivity
    tensor $M_s$ for the given simplex (the function receives its inverse, the metric), the set of
    known solution values $\mathbf{U}_{jk}$, and the simplex edges $\mathbf{E}_{ijk}$, we have that

    $$
        \lambda_{1/2}(\mathbf{M}_{s},\mathbf{U}_{jk},\mathbf{E}_{ijk}) =
        \frac{(\mathbf{e}_{jk},\mathbf{M}_{s}^{-1}\mathbf{e}_{ji})
        \pm c(\mathbf{M}_{s},\mathbf{U}_{jk},\mathbf{E}_{ijk})}{(\mathbf{e}_{jk},
        \mathbf{M}_{s}^{-1}\mathbf{e}_{jk})},
    $$

    with

    $$
        c(\mathbf{M}_{s},\mathbf{U}_{jk},\mathbf{E}_{ijk}) =
        (u_k - u_j) \sqrt{\frac{(\mathbf{e}_{jk},\mathbf{M}_{s}^{-1}\mathbf{e}_{jk})
        (\mathbf{e}_{ji},\mathbf{M}_{s}^{-1}\mathbf{e}_{ji})
        - (\mathbf{e}_{jk},\mathbf{M}_{s}^{-1}\mathbf{e}_{ji})^2}
        {(\mathbf{e}_{jk},\mathbf{M}_{s}^{-1}\mathbf{e}_{jk}) - (u_k - u_j)^2}}.
    $$

    These roots may or may not lie inside the feasible region $[0,1]$. The function returns both
    solutions, which are then further processed in the calling wrapper. Only one of the two roots,
    $\lambda_2$ for the sign convention above, is a stationary point of the update, the other one
    solves the squared stationarity condition, but not the original one. Keeping it is harmless: the
    update is evaluated for every candidate, and the minimum is taken, so a spurious candidate
    only gives a valid upper bound. If $(u_k - u_j)^2 \geq (\mathbf{e}_{jk},
    \mathbf{M}_{s}^{-1}\mathbf{e}_{jk})$, the roots are imaginary, and the update is attained at
    the boundary of $[0,1]$. They are then returned as $\pm\infty$.

    Args:
        solution_values (jax.Array): Solution values $(u_j, u_k)$ at the opposite vertices
        parameter_tensor (jax.Array): Metric tensor of the triangle, i.e., the inverse of the
            conductivity tensor $\mathbf{M}_s$
        edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle, see
            [`compute_edges`][eikonax.corefunctions.compute_edges]

    Returns:
        tuple[jax.Array, jax.Array]: The two roots $\lambda_1$ and $\lambda_2$
    """
    u_j, u_k = solution_values
    e_ji, _, e_jk = edges
    delta_u = u_k - u_j
    a_1 = jnp.dot(e_jk, parameter_tensor @ e_jk)
    a_2 = jnp.dot(e_jk, parameter_tensor @ e_ji)
    a_3 = jnp.dot(e_ji, parameter_tensor @ e_ji)

    nominator = a_1 * a_3 - a_2**2
    denominator = a_1 - delta_u**2
    # Imaginary roots are treated as +-inf. The unused branch of a where has to be kept finite, as
    # JAX would otherwise propagate NaN (0 * inf) through the derivatives of the used branch.
    is_real = denominator > 0
    safe_denominator = jnp.where(is_real, denominator, 1.0)
    safe_sqrt_term = jnp.sqrt(jnp.where(is_real, nominator / safe_denominator, 1.0))
    c = delta_u * safe_sqrt_term
    infinity = jnp.where(delta_u >= 0, jnp.inf, -jnp.inf)

    lambda_1 = jnp.where(is_real, (a_2 + c) / a_1, infinity)
    lambda_2 = jnp.where(is_real, (a_2 - c) / a_1, -infinity)
    return lambda_1, lambda_2


# --------------------------------------------------------------------------------------------------
def compute_fixed_update(
    solution_values: jtFloat[jax.Array, "2"],
    parameter_tensor: jtFloat[jax.Array, "dim dim"],
    lambda_value: jtFloat[jax.Array, ""],
    edges: tuple[jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]],
) -> jtFloat[jax.Array, ""]:
    r"""Compute update for a given vertex, triangle, and update parameter.

    The update value is given by the solution at a point on the edge between the opposite vertices,
    plus the travel time from that point to the vertices under consideration. For a local metric
    tensor $M_s$ for the given simplex, the set of known solution values $\mathbf{U}_{jk}$, the
    simplex edges $\mathbf{E}_{ijk}$, and an optimal update parameter $\lambda$, it reads

    $$
        G_{\text{fix}}(\lambda,\mathbf{M}_s,\mathbf{U}_{jk}, \mathbf{E}_{ijk}) =
        u_j + \lambda (u_k-u_j) + \sqrt{\big((\mathbf{e}_{ji} - \lambda\mathbf{e}_{jk}),
        \mathbf{M}_{s}^{-1}(\mathbf{e}_{ji} - \lambda\mathbf{e}_{jk})\big)}
    $$

    Args:
        solution_values (jax.Array): Current solution values at opposite vertices j and k,
            as per the previous iteration
        parameter_tensor (jax.Array): Metric tensor of the current triangle, i.e., the inverse of
            the conductivity tensor $\mathbf{M}_s$
        lambda_value (jax.Array): Optimal update parameter
        edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle under
            consideration

    Returns:
        jax.Array: Updated solution value for the vertex under consideration
    """
    u_j, u_k = solution_values
    e_ji, _, e_jk = edges
    diff_vector = e_ji - lambda_value * e_jk
    transport_term = jnp.sqrt(jnp.dot(diff_vector, parameter_tensor @ diff_vector))
    update = lambda_value * u_k + (1 - lambda_value) * u_j + transport_term
    return update


# ==================================================================================================
class AbstractUpdateRule(eqx.Module):
    r"""ABC interface contract for the treatment of the update parameter $\lambda$.

    In every triangle, the update of a vertex is a minimization over the position $\lambda$ of the
    characteristic's foot point on the opposite edge. The optimal parameters have a closed form,
    but need to be restricted to the feasible interval $[0, 1]$. How this is done is the
    only difference between the concrete rules: a hard rule discards infeasible parameters, a soft
    rule maps them smoothly, which makes the update continuously differentiable.

    The solver and the partial derivator must use the same rule, otherwise the computed derivatives
    do not belong to the computed solution. Both components therefore take an update rule object,
    instead of separate settings.

    Update rules are differentiated with JAX to compute the partial derivatives of the update
    operator in the [`PartialDerivator`][eikonax.derivator.PartialDerivator]. Implementations
    therefore need finite derivatives for all inputs, including the branches of a `jnp.where` that
    are not selected, as `0 * inf` or `0 * nan` would otherwise spoil the derivatives. This is
    relevant, e.g., for imaginary roots of the update parameter, see
    [`_compute_optimal_update_parameters`][eikonax.corefunctions._compute_optimal_update_parameters].

    Methods:
        update_parameters: Interface for the computation of all update parameter candidates
    """

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def update_parameters(
        self,
        solution_values: jtFloat[jax.Array, "2"],
        parameter_tensor: jtFloat[jax.Array, "dim dim"],
        edges: tuple[
            jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]
        ],
    ) -> jtFloat[jax.Array, "4"]:
        r"""Interface for the computation of all update parameter candidates.

        The array always has four entries: the two vertices of the opposite edge ($\lambda = 0$
        and $\lambda = 1$) and the two stationary points of the update. Infeasible candidates
        are marked with $-1$.

        Args:
            solution_values (jax.Array): Solution values at the other two vertices of the triangle
            parameter_tensor (jax.Array): Metric tensor of the triangle
            edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle

        Raises:
            NotImplementedError: ABC error indicating that the method needs to be implemented
                in subclasses.

        Returns:
            jax.Array: Update parameter candidates
        """
        raise NotImplementedError


# --------------------------------------------------------------------------------------------------
@final
class HardUpdateRule(AbstractUpdateRule):
    """Discard update parameters outside of the feasible interval.

    The unconstrained solutions of the optimization problem for the update parameter, see
    [`_compute_optimal_update_parameters`][eikonax.corefunctions._compute_optimal_update_parameters],
    are kept if they lie strictly inside $(0, 1)$, and are masked with -1 otherwise. The update
    value is continuous, but its derivative jumps where a candidate becomes infeasible.
    The boundary values $0$ and $1$ are always candidates.
    """

    @override
    def update_parameters(
        self,
        solution_values: jtFloat[jax.Array, "2"],
        parameter_tensor: jtFloat[jax.Array, "dim dim"],
        edges: tuple[
            jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]
        ],
    ) -> jtFloat[jax.Array, "4"]:
        r"""Compute update parameter candidates with hard restriction to $[0, 1]$.

        Args:
            solution_values (jax.Array): Solution values at the other two vertices of the triangle
            parameter_tensor (jax.Array): Metric tensor of the triangle
            edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle

        Returns:
            jax.Array: Update parameter candidates $(0, 1, \lambda_1, \lambda_2)$
        """
        lambda_1, lambda_2 = _compute_optimal_update_parameters(
            solution_values, parameter_tensor, edges
        )
        lambda_1_clipped = jnp.where((lambda_1 <= 0) | (lambda_1 >= 1), -1, lambda_1)
        lambda_2_clipped = jnp.where(
            (lambda_2 <= 0) | (lambda_2 >= 1) | (lambda_2 == lambda_1), -1, lambda_2
        )
        return jnp.array((0, 1, lambda_1_clipped, lambda_2_clipped), dtype=jnp.float32)


# --------------------------------------------------------------------------------------------------
@final
class SoftUpdateRule(AbstractUpdateRule):
    """Map update parameters smoothly to the feasible interval.

    The unconstrained solutions of the optimization problem for the update parameter, see
    [`_compute_optimal_update_parameters`][eikonax.corefunctions._compute_optimal_update_parameters],
    are mapped to $[0, 1]$ by the soft minmax function
    [`compute_softminmax`][eikonax.corefunctions.compute_softminmax]. Solutions further than
    `cutoff` away from $[0, 1]$ are masked with -1. This makes the update continuously
    differentiable, at the price of a bias that decreases with the order. The boundary values
    $0$ and $1$ are always candidates.

    Attributes:
        order (int): Order of the soft minmax function, see
            [`compute_softminmax`][eikonax.corefunctions.compute_softminmax]
        cutoff (Real): Distance from $[0, 1]$ beyond which parameters are considered infeasible
    """

    order: _PositiveInt
    cutoff: _PositiveReal

    @override
    def update_parameters(
        self,
        solution_values: jtFloat[jax.Array, "2"],
        parameter_tensor: jtFloat[jax.Array, "dim dim"],
        edges: tuple[
            jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]
        ],
    ) -> jtFloat[jax.Array, "4"]:
        """Compute update parameter candidates with soft restriction to $[0, 1]$.

        Args:
            solution_values (jax.Array): Solution values at the other two vertices of the triangle
            parameter_tensor (jax.Array): Metric tensor of the triangle
            edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle

        Returns:
            jax.Array: Update parameter candidates
        """
        lambda_1, lambda_2 = _compute_optimal_update_parameters(
            solution_values, parameter_tensor, edges
        )
        lambda_1_clipped = compute_softminmax(lambda_1, self.order)
        lambda_2_clipped = compute_softminmax(lambda_2, self.order)
        lower_bound = -self.cutoff
        upper_bound = 1 + self.cutoff

        lambda_1_clipped = jnp.where(
            (lambda_1 < lower_bound) | (lambda_1 > upper_bound), -1, lambda_1_clipped
        )
        lambda_2_clipped = jnp.where(
            (lambda_2 < lower_bound) | (lambda_2 > upper_bound) | (lambda_2 == lambda_1),
            -1,
            lambda_2_clipped,
        )
        return jnp.array((0, 1, lambda_1_clipped, lambda_2_clipped), dtype=jnp.float32)


# --------------------------------------------------------------------------------------------------
def compute_simplex_update_candidates(
    solution_values: jtFloat[jax.Array, "2"],
    parameter_tensor: jtFloat[jax.Array, "dim dim"],
    edges: tuple[jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]],
    update_rule: AbstractUpdateRule,
) -> jtFloat[jax.Array, "4"]:
    """Compute all possible update candidates from an adjacent triangle.

    Given a vertex and an adjacent triangle, this method computes all optimal update parameter
    candidates and the corresponding update values. To obey JAX's homogeneous array requirement,
    update values are also computed for infeasible parameter values, and are masked with `jnp.inf`
    afterwards. This function basically collects all results from the
    [`update_parameters`][eikonax.corefunctions.AbstractUpdateRule.update_parameters]
    and [`compute_fixed_update`][eikonax.corefunctions.compute_fixed_update] functions.

    Args:
        solution_values (jax.Array): Solution values at the other two vertices of the triangle
        parameter_tensor (jax.Array): Metric tensor of the triangle
        edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle
        update_rule (AbstractUpdateRule): Treatment of the update parameter, hard or soft

    Returns:
        jax.Array: Update values for all four update parameter candidates, infeasible candidates
            are masked with jnp.inf
    """
    lambda_array = update_rule.update_parameters(solution_values, parameter_tensor, edges)
    update_candidates = jax.vmap(compute_fixed_update, in_axes=(None, None, 0, None))(
        solution_values, parameter_tensor, lambda_array, edges
    )
    # Infeasible update parameters are indicated with -1
    return jnp.where(lambda_array != -1, update_candidates, jnp.inf)


# --------------------------------------------------------------------------------------------------
def gather_incidence_data(
    solution_vector: jtFloat[jax.Array, "num_vertices"],
    tensor_field: jtFloat[jax.Array, "num_simplices dim dim"],
    adjacency_data: jtInt[jax.Array, "num_incidences 4"],
    vertices: jtFloat[jax.Array, "num_vertices dim"],
) -> tuple[
    jtFloat[jax.Array, "num_incidences 2"],
    jtFloat[jax.Array, "num_incidences dim dim"],
    tuple[
        jtFloat[jax.Array, "num_incidences dim"],
        jtFloat[jax.Array, "num_incidences dim"],
        jtFloat[jax.Array, "num_incidences dim"],
    ],
]:
    """Gather the local data of the update for all incidences of vertices and triangles.

    Args:
        solution_vector (jax.Array): Given solution vector, as per a previous iteration
        tensor_field (jax.Array): Metric tensors of all simplices
        adjacency_data (jax.Array): Flat adjacency data of the mesh
        vertices (jax.Array): Coordinates of all vertices

    Returns:
        tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array, jax.Array]]: For every incidence,
            the solution values at the two other vertices of the triangle, the tensor of the
            triangle, and the three edge vectors of the triangle
    """
    solution_values = solution_vector[adjacency_data[:, 1:3]]
    parameter_tensors = tensor_field[adjacency_data[:, 3]]
    edges = jax.vmap(compute_edges, in_axes=(0, 0, 0, None))(
        adjacency_data[:, 0], adjacency_data[:, 1], adjacency_data[:, 2], vertices
    )
    return solution_values, parameter_tensors, edges


# --------------------------------------------------------------------------------------------------
def compute_update_candidates(
    old_solution_vector: jtFloat[jax.Array, "num_vertices"],
    tensor_field: jtFloat[jax.Array, "num_simplices dim dim"],
    adjacency_data: jtInt[jax.Array, "num_incidences 4"],
    vertices: jtFloat[jax.Array, "num_vertices dim"],
    update_rule: AbstractUpdateRule,
) -> jtFloat[jax.Array, "num_incidences 4"]:
    """Compute all update candidates for all vertices.

    This method combines all updates from adjacent triangles, as computed in the function
    [`compute_simplex_update_candidates`][eikonax.corefunctions.compute_simplex_update_candidates],
    for all incidences of vertices and triangles. Infeasible candidates are masked with `jnp.inf`.

    Args:
        old_solution_vector (jax.Array): Given solution vector, as per a previous iteration
        tensor_field (jax.Array): Metric tensors of all simplices
        adjacency_data (jax.Array): Flat adjacency data of the mesh
        vertices (jax.Array): Coordinates of all vertices
        update_rule (AbstractUpdateRule): Treatment of the update parameter, hard or soft

    Returns:
        jax.Array: All possible update values for every incidence of a vertex and an adjacent
            triangle, infeasible candidates are masked with jnp.inf
    """
    solution_values, parameter_tensors, edges = gather_incidence_data(
        old_solution_vector, tensor_field, adjacency_data, vertices
    )
    return jax.vmap(compute_simplex_update_candidates, in_axes=(0, 0, 0, None))(
        solution_values, parameter_tensors, edges, update_rule
    )

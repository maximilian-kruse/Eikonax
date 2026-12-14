"""Core functions for Eikonax forward solves and parametric derivatives.

This module contains atomic functions that make up the Eikonax solver routines. They (and their
automatic derivatives computed with JAX) are further used to evaluate parametric derivatives.

Functions:
    compute_softminmax: Smooth double ReLU-type approximation that restricts a variable to the
        interval [0, 1].
    compute_edges: Compute the edges of a triangle from vertex indices and coordinates.
    _compute_optimal_update_parameters: Compute the optimal update parameter for the solution of the
        Eikonal equation.
    compute_fixed_update: Compute update for a given vertex, triangle, and update parameter.
    AbstractUpdateRule: Interface for the treatment of the update parameter
    HardUpdateRule: Discard update parameters outside of the feasible interval
    SoftUpdateRule: Map update parameters smoothly to the feasible interval
    compute_update_candidates_from_adjacent_simplex: Compute all possible update candidates from an
        adjacent triangle.
    compute_vertex_update_candidates: Compute all update candidates for a given vertex.
    grad_average: JAX-compatible computation of the gradient of the average function.
"""

from abc import abstractmethod
from numbers import Real
from typing import Annotated, final

import equinox as eqx
import jax
import jax.numpy as jnp
from beartype.vale import Is
from jaxtyping import Float as jtFloat
from jaxtyping import Int as jtInt
from jaxtyping import Real as jtReal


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
    """Compute the edges of a triangle from vertex indices and coordinates.

    Args:
        i (jax.Array): First vertex index of a triangle
        j (jax.Array): Second vertex index of a triangle
        k (jax.Array): Third vertex index of a triangle
        vertices (jax.Array): jax.Array of all vertex coordinates

    Returns:
        tuple[jax.Array, jax.Array, jax.Array]: Triangle edge vectors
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
    minimization problem are given as the roots of a quadratic polynomial. For the local metric
    tensor $M_s$ for the given simplex, the set of known solution values $\mathbf{U}_{jk}$, and the
    simplex edges $\mathbf{E}_{ijk}$, we have that

    $$
        \lambda_{1/2}(\mathbf{M}_{s},\mathbf{U}_{jk},\mathbf{E}_{ijk}) =
        \frac{(\mathbf{e}_{jk},\mathbf{M}_{s}^{-1}\mathbf{e}_{ki})
        \pm c(\mathbf{M}_{s},\mathbf{U}_{jk},\mathbf{E}_{ijk})}{(\mathbf{e}_{jk},
        \mathbf{M}_{s}^{-1}\mathbf{e}_{jk})},
    $$

    with

    $$
        c(\mathbf{M}_{s},\mathbf{U}_{jk},\mathbf{E}_{ijk}) =
        (u_k - u_j) \sqrt{\frac{(\mathbf{e}_{jk},\mathbf{M}_{s}^{-1}\mathbf{e}_{jk})
        (\mathbf{e}_{ki},\mathbf{M}_{s}^{-1}\mathbf{e}_{ki})
        - (\mathbf{e}_{jk},\mathbf{M}_{s}^{-1}\mathbf{e}_{ki})^2}
        {(\mathbf{e}_{jk},\mathbf{M}_{s}^{-1}\mathbf{e}_{jk}) - (u_k - u_j)^2}}.
    $$

    These roots may or may not lie inside the feasible region $[0,1]$.The function returns both
    solutions, which are then further processed in the calling wrapper.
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

    The update value is given by the solution at a point  on the edge between the opposite vertices,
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
        parameter_tensor (jax.Array): Conductivity tensor for the current triangle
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

    Methods:
        update_parameters: Interface for the computation of all update parameter candidates
        update_parameters_jacobian_solution: Jacobian of the candidates w.r.t. the solution values
        update_parameters_jacobian_parameter: Jacobian of the candidates w.r.t. the tensor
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
            parameter_tensor (jax.Array): Tensor of the triangle
            edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle

        Raises:
            NotImplementedError: ABC error indicating that the method needs to be implemented
                in subclasses.

        Returns:
            jax.Array: Update parameter candidates
        """
        raise NotImplementedError

    # ----------------------------------------------------------------------------------------------
    def update_parameters_jacobian_solution(
        self,
        solution_values: jtFloat[jax.Array, "2"],
        parameter_tensor: jtFloat[jax.Array, "dim dim"],
        edges: tuple[
            jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]
        ],
    ) -> jtFloat[jax.Array, "4 2"]:
        """Jacobian of the update parameter candidates w.r.t. the solution values.

        Args:
            solution_values (jax.Array): Solution values at the other two vertices of the triangle
            parameter_tensor (jax.Array): Tensor of the triangle
            edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle

        Returns:
            jax.Array: Jacobian with shape (4, 2)
        """
        return jax.jacobian(self.update_parameters, argnums=0)(
            solution_values, parameter_tensor, edges
        )

    # ----------------------------------------------------------------------------------------------
    def update_parameters_jacobian_parameter(
        self,
        solution_values: jtFloat[jax.Array, "2"],
        parameter_tensor: jtFloat[jax.Array, "dim dim"],
        edges: tuple[
            jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"], jtFloat[jax.Array, "dim"]
        ],
    ) -> jtFloat[jax.Array, "4 dim dim"]:
        """Jacobian of the update parameter candidates w.r.t. the parameter tensor.

        Args:
            solution_values (jax.Array): Solution values at the other two vertices of the triangle
            parameter_tensor (jax.Array): Tensor of the triangle
            edges (tuple[jax.Array, jax.Array, jax.Array]): Edge vectors of the triangle

        Returns:
            jax.Array: Jacobian with shape (4, dim, dim)
        """
        return jax.jacobian(self.update_parameters, argnums=1)(
            solution_values, parameter_tensor, edges
        )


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
            parameter_tensor (jax.Array): Tensor of the triangle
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

    order: Annotated[int, Is[lambda x: x > 0]]
    cutoff: Annotated[Real, Is[lambda x: x > 0]]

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
            parameter_tensor (jax.Array): Tensor of the triangle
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
def compute_update_candidates_from_adjacent_simplex(
    old_solution_vector: jtFloat[jax.Array, "num_vertices"],
    tensor_field: jtFloat[jax.Array, "num_simplices dim dim"],
    adjacency_data: jtInt[jax.Array, "max_num_adjacent_simplices"],
    vertices: jtFloat[jax.Array, "num_vertices dim"],
    update_rule: AbstractUpdateRule,
) -> tuple[jtFloat[jax.Array, "4"], jtFloat[jax.Array, "4"]]:
    """Compute all possible update candidates from an adjacent triangle.

    Given a vertex and an adjacent triangle, this method computes all optimal update parameter
    candidates and the corresponding update values. To obey JAX's homogeneous array requirement,
    update values are also computed for infeasible parameter values, and have to be masked in the
    calling routine. This methods basically collects all results from the
    [`update_parameters`][eikonax.corefunctions.AbstractUpdateRule.update_parameters]
    and [`compute_fixed_update`][eikonax.corefunctions.compute_fixed_update] functions.

    Args:
        old_solution_vector (jax.Array): Given solution vector, as per a previous iteration
        tensor_field (jax.Array): Array of all tensor fields
        adjacency_data (jax.Array): Index of one adjaccent triangle and corresponding vertices
        vertices (jax.Array): Array of all vertex coordinates
        update_rule (AbstractUpdateRule): Treatment of the update parameter, hard or soft

    Returns:
        tuple[jax.Array, jax.Array]: Update values and parameter candidates from the given
            triangle
    """
    i, j, k, s = adjacency_data
    solution_values = jnp.array((old_solution_vector[j], old_solution_vector[k]), dtype=jnp.float32)
    edges = compute_edges(i, j, k, vertices)
    parameter_tensor = tensor_field[s]
    lambda_array = update_rule.update_parameters(solution_values, parameter_tensor, edges)
    update_candidates = jnp.zeros(4)

    for i, lambda_candidate in enumerate(lambda_array):
        update = compute_fixed_update(solution_values, parameter_tensor, lambda_candidate, edges)
        update_candidates = update_candidates.at[i].set(update)
    return update_candidates, lambda_array


# --------------------------------------------------------------------------------------------------
def compute_vertex_update_candidates(
    old_solution_vector: jtFloat[jax.Array, "num_vertices"],
    tensor_field: jtFloat[jax.Array, "num_simplices dim dim"],
    adjacency_data: jtInt[jax.Array, "max_num_adjacent_simplices 4"],
    vertices: jtFloat[jax.Array, "num_vertices dim"],
    update_rule: AbstractUpdateRule,
) -> jtFloat[jax.Array, "max_num_adjacent_simplices 4"]:
    """Compute all update candidates for a given vertex.

    This method combines all updates from adjacent triangles to a given vertex, as computed in the
    function
    [`compute_update_candidates_from_adjacent_simplex`][eikonax.corefunctions.compute_update_candidates_from_adjacent_simplex].
    Infeasible candidates are masked with `jnp.inf`.

    Args:
        old_solution_vector (jax.Array): Given solution vector, as per a previous iteration
        tensor_field (jax.Array): jax.Array of all tensor fields
        adjacency_data (jax.Array): Data of all adjacent triangles and corresponding vertices
        vertices (jax.Array): jax.Array of all vertex coordinates
        update_rule (AbstractUpdateRule): Treatment of the update parameter, hard or soft

    Returns:
        jax.Array: All possible update values for the given vertex, infeasible vertices are masked
            with jnp.inf
    """
    max_num_adjacent_simplices = adjacency_data.shape[0]
    vertex_update_candidates = jnp.zeros((max_num_adjacent_simplices, 4), dtype=jnp.float32)
    lambda_arrays = jnp.zeros((max_num_adjacent_simplices, 4), dtype=jnp.float32)

    for i, indices in enumerate(adjacency_data):
        simplex_update_candidates, lambda_array_candidates = (
            compute_update_candidates_from_adjacent_simplex(
                old_solution_vector,
                tensor_field,
                indices,
                vertices,
                update_rule,
            )
        )
        vertex_update_candidates = vertex_update_candidates.at[i, :].set(simplex_update_candidates)
        lambda_arrays = lambda_arrays.at[i, :].set(lambda_array_candidates)

    # Mask infeasible updates
    # 1. Not an adjacent triangle, only buffer/fill value in adjacency data
    # 2. Infeasible update parameter, indicated with -1
    active_simplex_inds = adjacency_data[:, 3]
    vertex_update_candidates = jnp.where(
        (active_simplex_inds[..., None] != -1) & (lambda_arrays != -1),
        vertex_update_candidates,
        jnp.inf,
    )
    return vertex_update_candidates


# ==================================================================================================
"""Derivatives of elementary function based on JAX's AD capabilities."""
# Derivative of update value function w.r.t. current solution values, 1x2
grad_update_solution = jax.grad(compute_fixed_update, argnums=0)
# Deritative of update value function w.r.t. parameter tensor, 1xDxD
grad_update_parameter = jax.grad(compute_fixed_update, argnums=1)
# Derivative of update value function w.r.t. update parameter, 1x1
grad_update_lambda = jax.grad(compute_fixed_update, argnums=2)


# --------------------------------------------------------------------------------------------------
def grad_average(
    args: jtFloat[jax.Array, "num_args"], min_arg: jtFloat[jax.Array, ""]
) -> jtFloat[jax.Array, "num_args"]:
    """JAX-compatible computation of the gradient of the average function.

    This function is applied to actual minimum values, meaning it does not have a purpose
    on the evaluation level. It renders the minimum computation differentiable, however.
    Specifically, consider the scenario where a vertex can be updated identically from two different
    directions. Clearly, the mapping from the parameter field to the solution vector is not
    continuously differentiable at this point. Instead, we can only formulate a possible set
    of sub-gradients. One strategy to cope with sub-gradients is to employ simple averaging over
    all possible candidates.
    """
    num_min_args = jnp.count_nonzero(args == min_arg)
    average_grad = jnp.where(args == min_arg, 1 / num_min_args, 0)
    return average_grad

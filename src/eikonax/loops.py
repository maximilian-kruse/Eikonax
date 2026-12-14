"""Iteration loops for the Eikonax solver.

The solver evolves a solution vector through repeated application of the global update operator
until a termination criterion is met. How these iterations are performed is encapsulated in loop
objects. Every loop carries exactly the settings that it requires, so that no setting can be
missing for a specific loop type.

Classes:
    ConvergenceWarning: Warning for loops that stop before reaching their tolerance
    AbstractLoop: Interface for loops over the global update operator
    JittedForLoop: JIT-compiled loop with a fixed number of iterations
    JittedWhileLoop: JIT-compiled loop that runs until a tolerance is reached
    NonJittedWhileLoop: Python loop with logging that runs until a tolerance is reached
"""

import time
import warnings
from abc import abstractmethod
from collections.abc import Callable
from numbers import Real
from pathlib import Path
from typing import Annotated, final, override

import equinox as eqx
import jax
import jax.numpy as jnp
from beartype.vale import Is
from jaxtyping import Float as jtFloat
from jaxtyping import Int as jtInt

from . import logs

type _PositiveInt = Annotated[int, Is[lambda x: x > 0]]
type _PositiveReal = Annotated[Real, Is[lambda x: x > 0]]


# ==================================================================================================
class ConvergenceWarning(UserWarning):
    """Warning issued if a loop reaches its maximum number of iterations before its tolerance."""


_INTERNAL_FRAMES = (str(Path(__file__).parent), str(Path(eqx.__file__).parent), "<@beartype(")


# --------------------------------------------------------------------------------------------------
def _check_tolerance(
    tolerance: jtFloat[jax.Array, ""], target: Real, max_num_iterations: int
) -> bool:
    """Compare the final tolerance to the target, and warn if the target is missed.

    Args:
        tolerance (jax.Array): Final tolerance of a run, i.e., the change between the last iterates
        target (Real): Tolerance that the run should reach
        max_num_iterations (int): Maximum number of iterations of the loop, for the message

    Returns:
        bool: `True` if the target is reached, `False` otherwise
    """
    converged = bool(tolerance <= target)
    if not converged:
        warnings.warn(
            f"Solver stopped after the maximum number of {max_num_iterations} iterations without "
            f"reaching the tolerance: {float(tolerance):.3e} > {target:.3e}",
            ConvergenceWarning,
            # Point to the caller of Solver.run, whatever the number of frames in between, also
            # those of the Equinox and beartype method wrappers
            skip_file_prefixes=_INTERNAL_FRAMES,
        )
    return converged


# ==================================================================================================
class AbstractLoop(eqx.Module):
    """ABC interface contract for loops over the global update operator.

    A loop receives the global update function and an initial guess, and applies the update
    repeatedly. All loops report the same quantities, namely the final iterate, the number of
    performed iterations, and the change between the last two iterates in supremum norm. The latter
    is the only indication for convergence, as reaching the maximum number of iterations does not
    raise an error. Loops with a tolerance issue a
    [`ConvergenceWarning`][eikonax.loops.ConvergenceWarning] in that case, see `check_convergence`.

    Attributes:
        max_num_iterations (int): Maximum number of iterations after which to terminate

    Methods:
        run: Interface for the execution of the loop
        check_convergence: Evaluate if a run has converged, and warn if it has not
    """

    max_num_iterations: _PositiveInt

    # ----------------------------------------------------------------------------------------------
    @abstractmethod
    def run(
        self,
        update_function: Callable[[jax.Array], jax.Array],
        initial_guess: jtFloat[jax.Array, "num_vertices"],
    ) -> tuple[
        jtFloat[jax.Array, "num_vertices"], int | jtInt[jax.Array, ""], jtFloat[jax.Array, ""]
    ]:
        """Interface for the execution of the loop.

        Args:
            update_function (Callable[[jax.Array], jax.Array]): Global update operator, maps the
                solution vector of one iteration to the next one. Needs to be a JAX pytree for
                JIT-compiled loops.
            initial_guess (jax.Array): Initial solution vector

        Raises:
            NotImplementedError: ABC error indicating that the method needs to be implemented
                in subclasses.

        Returns:
            tuple[jax.Array, int | jax.Array, jax.Array]: Final solution vector, number of
                iterations, and supremum norm of the difference between the last two iterates
        """
        raise NotImplementedError

    # ----------------------------------------------------------------------------------------------
    def check_convergence(self, tolerance: jtFloat[jax.Array, ""]) -> bool | None:  # noqa: ARG002
        """Evaluate the convergence of a run, and warn if it has not converged.

        This is separate from `run`, so that the check happens outside of JIT-compiled code. Loops
        without a tolerance criterion, which always run a fixed number of iterations, have no
        notion of convergence. They return `None`, and never warn.

        Args:
            tolerance (jax.Array): Final tolerance returned by `run`

        Returns:
            bool | None: Whether the final tolerance meets the criterion of the loop, or `None` if
                the loop has no such criterion
        """
        return None


# ==================================================================================================
@final
class JittedForLoop(AbstractLoop):
    """JIT-compiled loop with a fixed number of iterations, using `jax.lax.fori_loop`."""

    # ----------------------------------------------------------------------------------------------
    @override
    @eqx.filter_jit
    def run(
        self,
        update_function: Callable[[jax.Array], jax.Array],
        initial_guess: jtFloat[jax.Array, "num_vertices"],
    ) -> tuple[
        jtFloat[jax.Array, "num_vertices"], int | jtInt[jax.Array, ""], jtFloat[jax.Array, ""]
    ]:
        """Run the loop for exactly `max_num_iterations` iterations.

        Args:
            update_function (Callable[[jax.Array], jax.Array]): Global update operator
            initial_guess (jax.Array): Initial solution vector

        Returns:
            tuple[jax.Array, int, jax.Array]: Final solution vector, number of iterations, and
                supremum norm of the difference between the last two iterates
        """

        def loop_body(
            _: jtInt[jax.Array, ""], carry: tuple[jax.Array, jax.Array]
        ) -> tuple[jax.Array, jax.Array]:
            old_solution_vector, _ = carry
            new_solution_vector = update_function(old_solution_vector)
            tolerance = jnp.max(jnp.abs(new_solution_vector - old_solution_vector))
            return new_solution_vector, tolerance

        initial_tolerance = jnp.zeros((), dtype=initial_guess.dtype)
        solution_vector, tolerance = jax.lax.fori_loop(
            0, self.max_num_iterations, loop_body, (initial_guess, initial_tolerance)
        )
        return solution_vector, self.max_num_iterations, tolerance


# ==================================================================================================
@final
class JittedWhileLoop(AbstractLoop):
    """JIT-compiled loop that runs until a tolerance is reached, using `jax.lax.while_loop`.

    Attributes:
        tolerance (Real): Absolute difference between iterates in supremum norm, below which the
            loop terminates
    """

    tolerance: _PositiveReal

    # ----------------------------------------------------------------------------------------------
    @override
    @eqx.filter_jit
    def run(
        self,
        update_function: Callable[[jax.Array], jax.Array],
        initial_guess: jtFloat[jax.Array, "num_vertices"],
    ) -> tuple[
        jtFloat[jax.Array, "num_vertices"], int | jtInt[jax.Array, ""], jtFloat[jax.Array, ""]
    ]:
        """Run the loop until the tolerance or `max_num_iterations` is reached.

        Args:
            update_function (Callable[[jax.Array], jax.Array]): Global update operator
            initial_guess (jax.Array): Initial solution vector

        Returns:
            tuple[jax.Array, jax.Array, jax.Array]: Final solution vector, number of iterations, and
                supremum norm of the difference between the last two iterates
        """

        def loop_condition(carry: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            _, iteration_counter, tolerance = carry
            return (tolerance > self.tolerance) & (iteration_counter < self.max_num_iterations)

        def loop_body(
            carry: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            old_solution_vector, iteration_counter, _ = carry
            new_solution_vector = update_function(old_solution_vector)
            tolerance = jnp.max(jnp.abs(new_solution_vector - old_solution_vector))
            return new_solution_vector, iteration_counter + 1, tolerance

        initial_carry = (
            initial_guess,
            jnp.zeros((), dtype=jnp.int32),
            jnp.array(jnp.inf, dtype=initial_guess.dtype),
        )
        solution_vector, num_iterations, tolerance = jax.lax.while_loop(
            loop_condition, loop_body, initial_carry
        )
        return solution_vector, num_iterations, tolerance

    # ----------------------------------------------------------------------------------------------
    @override
    def check_convergence(self, tolerance: jtFloat[jax.Array, ""]) -> bool:
        """Evaluate if the final tolerance meets the tolerance of the loop, warn if it does not.

        Args:
            tolerance (jax.Array): Final tolerance returned by `run`

        Returns:
            bool: `True` if the tolerance is reached, `False` otherwise
        """
        return _check_tolerance(tolerance, self.tolerance, self.max_num_iterations)


# ==================================================================================================
@final
class NonJittedWhileLoop(AbstractLoop):
    """Python loop that runs until a tolerance is reached, and writes log output.

    This loop is very slow, and should only be used for small, exploratory runs. The update
    function itself is still JIT-compiled.

    Attributes:
        tolerance (Real): Absolute difference between iterates in supremum norm, below which the
            loop terminates
        log_interval (int): Iteration interval after which log info is written
        logger (logs.Logger): Logger object for the output
    """

    tolerance: _PositiveReal
    log_interval: _PositiveInt
    logger: logs.Logger

    # ----------------------------------------------------------------------------------------------
    @override
    def run(
        self,
        update_function: Callable[[jax.Array], jax.Array],
        initial_guess: jtFloat[jax.Array, "num_vertices"],
    ) -> tuple[
        jtFloat[jax.Array, "num_vertices"], int | jtInt[jax.Array, ""], jtFloat[jax.Array, ""]
    ]:
        """Run the loop until the tolerance or `max_num_iterations` is reached.

        Args:
            update_function (Callable[[jax.Array], jax.Array]): Global update operator
            initial_guess (jax.Array): Initial solution vector

        Returns:
            tuple[jax.Array, int, jax.Array]: Final solution vector, number of iterations, and
                supremum norm of the difference between the last two iterates
        """
        iteration_counter = 0
        solution_vector = initial_guess
        tolerance = jnp.array(jnp.inf, dtype=initial_guess.dtype)
        start_time = time.perf_counter()
        log_values = {
            "time": logs.LogValue(f"{'Time[s]:':<15}", "<15.3e"),
            "iters": logs.LogValue(f"{'#Iterations:':<15}", "<15.3e"),
            "tol": logs.LogValue(f"{'Tolerance:':<15}", "<15.3e"),
        }
        self.logger.header(log_values.values())

        while (tolerance > self.tolerance) and (iteration_counter < self.max_num_iterations):
            new_solution_vector = update_function(solution_vector)
            tolerance = jnp.max(jnp.abs(new_solution_vector - solution_vector))
            solution_vector = new_solution_vector
            iteration_counter += 1

            if (iteration_counter % self.log_interval == 0) or (
                iteration_counter == self.max_num_iterations
            ):
                log_values["time"].value = time.perf_counter() - start_time
                log_values["iters"].value = iteration_counter
                log_values["tol"].value = tolerance
                self.logger.log(log_values.values())

        return solution_vector, iteration_counter, tolerance

    # ----------------------------------------------------------------------------------------------
    @override
    def check_convergence(self, tolerance: jtFloat[jax.Array, ""]) -> bool:
        """Evaluate if the final tolerance meets the tolerance of the loop, warn if it does not.

        Args:
            tolerance (jax.Array): Final tolerance returned by `run`

        Returns:
            bool: `True` if the tolerance is reached, `False` otherwise
        """
        return _check_tolerance(tolerance, self.tolerance, self.max_num_iterations)

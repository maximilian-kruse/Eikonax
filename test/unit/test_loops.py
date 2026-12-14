import warnings
from unittest.mock import create_autospec

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from beartype.roar import BeartypeCallHintViolation

from eikonax import logs, loops


class _Halve(eqx.Module):
    """Simple contraction as stand-in for the global update, iterates are x_k = x_0 / 2^k."""

    def __call__(self, solution_vector: jax.Array) -> jax.Array:
        return solution_vector / 2


_INITIAL_GUESS = jnp.array([1.0, 4.0], dtype=jnp.float32)


def _silent_logger() -> logs.Logger:
    return create_autospec(logs.Logger, instance=True)


# --------------------------------------------------------------------------------------------------
def test_jitted_for_loop_performs_all_iterations():
    solution, num_iterations, tolerance = loops.JittedForLoop(max_num_iterations=5).run(
        _Halve(), _INITIAL_GUESS
    )
    np.testing.assert_allclose(solution, _INITIAL_GUESS / 2**5)
    assert num_iterations == 5
    # Difference between the last two iterates: x_4 - x_5 = x_0 / 2^5
    np.testing.assert_allclose(tolerance, 4.0 / 2**5)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while"])
def test_while_loops_stop_when_tolerance_is_reached(loop_type):
    # The change in iteration k is 4 / 2^k, which first drops below 0.1 for k = 6
    settings = {"max_num_iterations": 100, "tolerance": 0.1}
    loop = (
        loops.JittedWhileLoop(**settings)
        if loop_type == "jitted_while"
        else loops.NonJittedWhileLoop(**settings, log_interval=1, logger=_silent_logger())
    )
    solution, num_iterations, tolerance = loop.run(_Halve(), _INITIAL_GUESS)
    assert num_iterations == 6
    np.testing.assert_allclose(solution, _INITIAL_GUESS / 2**6)
    np.testing.assert_allclose(tolerance, 4.0 / 2**6)
    assert tolerance <= 0.1


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("loop_type", ["jitted_while", "nonjitted_while"])
def test_while_loops_stop_at_maximum_number_of_iterations(loop_type):
    settings = {"max_num_iterations": 3, "tolerance": 1e-12}
    loop = (
        loops.JittedWhileLoop(**settings)
        if loop_type == "jitted_while"
        else loops.NonJittedWhileLoop(**settings, log_interval=1, logger=_silent_logger())
    )
    _, num_iterations, tolerance = loop.run(_Halve(), _INITIAL_GUESS)
    assert num_iterations == 3
    assert tolerance > 1e-12  # the only indication for missing convergence


# --------------------------------------------------------------------------------------------------
def test_nonjitted_while_loop_logs_header_and_every_interval():
    logger = _silent_logger()
    loops.NonJittedWhileLoop(
        max_num_iterations=7, tolerance=1e-12, log_interval=3, logger=logger
    ).run(_Halve(), _INITIAL_GUESS)
    logger.header.assert_called_once()
    # Iterations 3 and 6, and the last one (7)
    assert logger.log.call_count == 3


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "loop_class", [loops.JittedWhileLoop, loops.NonJittedWhileLoop], ids=["jitted", "nonjitted"]
)
def test_while_loops_require_a_tolerance(loop_class):
    with pytest.raises(TypeError, match="tolerance"):
        loop_class(max_num_iterations=10)


# --------------------------------------------------------------------------------------------------
def test_nonjitted_while_loop_requires_log_interval_and_logger():
    with pytest.raises(TypeError, match="log_interval"):
        loops.NonJittedWhileLoop(max_num_iterations=10, tolerance=1e-6, logger=_silent_logger())
    with pytest.raises(TypeError, match="logger"):
        loops.NonJittedWhileLoop(max_num_iterations=10, tolerance=1e-6, log_interval=1)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "construct",
    [
        lambda: loops.JittedForLoop(max_num_iterations=0),
        lambda: loops.JittedWhileLoop(max_num_iterations=10, tolerance=0),
        lambda: loops.NonJittedWhileLoop(
            max_num_iterations=10, tolerance=1e-6, log_interval=0, logger=_silent_logger()
        ),
    ],
    ids=["max_num_iterations", "tolerance", "log_interval"],
)
def test_loops_reject_non_positive_settings(construct):
    with pytest.raises(BeartypeCallHintViolation):
        construct()


# --------------------------------------------------------------------------------------------------
def test_abstract_loop_cannot_be_instantiated():
    with pytest.raises(TypeError):
        loops.AbstractLoop(max_num_iterations=1)


# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "loop",
    [
        loops.JittedWhileLoop(max_num_iterations=10, tolerance=1e-3),
        loops.NonJittedWhileLoop(
            max_num_iterations=10, tolerance=1e-3, log_interval=1, logger=_silent_logger()
        ),
    ],
    ids=["jitted", "nonjitted"],
)
def test_while_loops_warn_only_if_tolerance_is_not_reached(loop):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert loop.check_convergence(jnp.float32(1e-3)) is True  # reached, bound is inclusive
    with pytest.warns(loops.ConvergenceWarning, match="10 iterations.*2.000e-03 > 1.000e-03"):
        assert loop.check_convergence(jnp.float32(2e-3)) is False


# --------------------------------------------------------------------------------------------------
def test_fixed_iteration_loop_has_no_notion_of_convergence():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loop = loops.JittedForLoop(max_num_iterations=3)
        assert loop.check_convergence(jnp.float32(1e10)) is None

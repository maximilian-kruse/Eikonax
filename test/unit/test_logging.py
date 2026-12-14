import logging as pylogging
import types

import pytest

from eikonax import logging


@pytest.fixture(autouse=True)
def isolated_python_logger(monkeypatch):
    """Give every `Logger` a fresh, parentless Python logger.

    `Logger` only attaches handlers if its Python logger has none, including inherited ones, and
    pytest installs handlers on the root logger. A standalone logger makes the setup deterministic.
    Only the reference inside `eikonax.logging` is replaced, not the standard library module.
    """
    patched_module = types.ModuleType("patched_logging")
    patched_module.__dict__.update(vars(pylogging))
    patched_module.getLogger = lambda name: pylogging.Logger(name, level=pylogging.DEBUG)  # noqa: LOG001
    monkeypatch.setattr(logging, "logging", patched_module)


# --------------------------------------------------------------------------------------------------
def _log_values() -> list[logging.LogValue]:
    return [
        logging.LogValue("iter", "5d", 3),
        logging.LogValue("tol", "8.2e", 0.00123),
    ]


# --------------------------------------------------------------------------------------------------
def test_logger_writes_header_and_values_to_console(capsys):
    logger = logging.Logger(logging.LoggerSettings(log_to_console=True, logfile_path=None))
    logger.header(_log_values())
    logger.log(_log_values())
    output_lines = capsys.readouterr().out.splitlines()
    assert output_lines[0] == "iter| tol| "
    assert set(output_lines[1]) == {"-"}
    assert output_lines[2] == "    3| 1.23e-03| "


# --------------------------------------------------------------------------------------------------
def test_logger_writes_to_logfile_and_creates_parent_directory(tmp_path):
    logfile_path = tmp_path / "nested" / "run.log"
    logger = logging.Logger(logging.LoggerSettings(log_to_console=False, logfile_path=logfile_path))
    logger.info("first")
    logger.log(_log_values())
    assert logfile_path.read_text().splitlines() == ["first", "    3| 1.23e-03| "]


# --------------------------------------------------------------------------------------------------
def test_logger_without_handlers_is_silent(capsys):
    logger = logging.Logger(logging.LoggerSettings(log_to_console=False, logfile_path=None))
    logger.info("nobody listens")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""

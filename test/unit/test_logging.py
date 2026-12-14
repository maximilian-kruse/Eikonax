import logging as pylogging

from eikonax import logging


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


# --------------------------------------------------------------------------------------------------
def test_loggers_are_independent_of_each_other(tmp_path):
    first_path, second_path = tmp_path / "first.log", tmp_path / "second.log"
    first = logging.Logger(logging.LoggerSettings(log_to_console=False, logfile_path=first_path))
    second = logging.Logger(logging.LoggerSettings(log_to_console=False, logfile_path=second_path))
    first.info("for first")
    second.info("for second")
    assert first_path.read_text().splitlines() == ["for first"]
    assert second_path.read_text().splitlines() == ["for second"]


# --------------------------------------------------------------------------------------------------
def test_logger_works_with_handlers_on_root_logger(tmp_path, capsys):
    """Root handlers (Jupyter, pytest, basicConfig) must not matter."""
    logfile_path = tmp_path / "run.log"
    logger = logging.Logger(logging.LoggerSettings(log_to_console=True, logfile_path=logfile_path))
    logger.info("message")
    assert logfile_path.read_text().splitlines() == ["message"]
    assert capsys.readouterr().out.splitlines() == ["message"]


# --------------------------------------------------------------------------------------------------
def test_logger_does_not_propagate_to_root_logger(caplog):
    logger = logging.Logger(logging.LoggerSettings(log_to_console=False, logfile_path=None))
    with caplog.at_level(pylogging.DEBUG):
        logger.info("private")
    assert "private" not in caplog.text

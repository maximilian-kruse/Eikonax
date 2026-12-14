"""Custom logging, based on Python's built-in logger.

!!! info
    Logging can only be used for non-jitted solver loops, it is thus only recommended for
    exploratory runs on small test problems

Classes:
    LoggerSettings: Data class for logger settings
    LogValue: Data class for log values
    Logger: Custom logger class
"""

import logging
import sys
import weakref
from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real
from pathlib import Path


# ==================================================================================================
@dataclass(slots=True, kw_only=True)
class LoggerSettings:
    """Logger Settings.

    Args:
        log_to_console (bool): If True, log messages will be printed to the console.
        logfile_path (Path): Path to the logfile. If None, no logfile will be generated
    """

    log_to_console: bool
    logfile_path: Path | None


@dataclass(slots=True)
class LogValue:
    """Data class holding info to log.

    Args:
        str_id (str): String identifier to be shown at the top of the log table
        str_format (str): String format for the log value in log file and on consoles
        value (Real): Actual value to log
    """

    str_id: str
    str_format: str
    value: Real | None = None


# ==================================================================================================
class Logger:
    """Custom logger class.

    This class is a minimal wrapper around the Python logger class. It provides handles for logging
    to the console or a file, depending on the user settings. Each instance owns its Python logger,
    so that several loggers, e.g., with different logfiles, do not interfere. The class's main
    interface is the [`log`][eikonax.logs.Logger.log] method, which takes a list of
    [`LogValue`][eikonax.logs.LogValue] objects and logs them with the given values and string
    formats.

    A logfile stays open as long as the logger exists. It is closed by `close`, or at the latest
    when the logger is garbage-collected. After closing, the logger is silent.

    Methods:
        log: Log the values in the log_values list
        header: Log the header of the log table
        info: Log a message to the console and/or logfile
        close: Close the logfile and release all handlers
    """

    # ----------------------------------------------------------------------------------------------
    def __init__(
        self,
        logger_settings: LoggerSettings,
    ) -> None:
        """Constructor of the Logger.

        Sets up log file handlers for printing to console and to file, depending on the user
        settings.

        Args:
            logger_settings (LoggerSettings): Settings for initialization, see `LoggerSettings`
        """
        # A standalone logger is neither registered globally nor attached to the logger hierarchy.
        # Every Logger thus owns its handlers, and is independent of other Eikonax loggers and of
        # the logging configuration of the application (root handlers, e.g. in Jupyter or pytest).
        self._pylogger = logging.Logger(f"{__name__}.{id(self)}", level=logging.DEBUG)  # noqa: LOG001
        formatter = logging.Formatter("%(message)s")

        if logger_settings.log_to_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_handler.setFormatter(formatter)
            self._pylogger.addHandler(console_handler)

        if logger_settings.logfile_path is not None:
            logger_settings.logfile_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(logger_settings.logfile_path, mode="w")
            file_handler.setFormatter(formatter)
            file_handler.setLevel(logging.INFO)
            self._pylogger.addHandler(file_handler)

        # The finalizer must not reference the logger itself, only the handlers
        self._finalizer = weakref.finalize(self, _close_handlers, tuple(self._pylogger.handlers))

    # ----------------------------------------------------------------------------------------------
    def close(self) -> None:
        """Close the logfile and remove all handlers, so that the logger is silent afterwards.

        Calling this method more than once is safe.
        """
        self._finalizer()
        for handler in tuple(self._pylogger.handlers):
            self._pylogger.removeHandler(handler)

    # ----------------------------------------------------------------------------------------------
    def log(self, log_values: Iterable[LogValue]) -> None:
        """Log statistics with given values to initialized file handlers.

        Args:
            log_values (Iterable[LogValue]): List of log values
        """
        output_str = ""
        for log_value in log_values:
            value_str = f"{log_value.value:{log_value.str_format}}"
            output_str += f"{value_str}| "
        self.info(output_str)

    # ----------------------------------------------------------------------------------------------
    def header(self, log_values: Iterable[LogValue]) -> None:
        """Log the table header to console and file.

        This method should be invoked once at the beginning of the logging process.

        Args:
            log_values (Iterable[LogValue]): List of log values
        """
        log_header_str = ""
        for log_value in log_values:
            log_header_str += f"{log_value.str_id}| "
        self.info(log_header_str)
        self.info("-" * (len(log_header_str) - 1))

    # ----------------------------------------------------------------------------------------------
    def info(self, message: str) -> None:
        """Wrapper to Python logger `info` call.

        Args:
            message (str): Message to log
        """
        self._pylogger.info(message)


# --------------------------------------------------------------------------------------------------
def _close_handlers(handlers: Iterable[logging.Handler]) -> None:
    """Close log handlers, which releases the logfile."""
    for handler in handlers:
        handler.close()

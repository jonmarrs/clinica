from typing import Type

import pytest

from clinica.utils.exceptions import ClinicaMissingDependencyError
from clinica.utils.stream import LoggingLevel


@pytest.mark.parametrize(
    "level,expected",
    [
        ("debug", LoggingLevel.DEBUG),
        ("info", LoggingLevel.INFO),
        ("warning", LoggingLevel.WARNING),
        ("error", LoggingLevel.ERROR),
        ("critical", LoggingLevel.CRITICAL),
        (1, LoggingLevel.DEBUG),
        (2, LoggingLevel.INFO),
        (3, LoggingLevel.WARNING),
        (4, LoggingLevel.ERROR),
        (5, LoggingLevel.CRITICAL),
    ],
)
def test_get_logging_level(level, expected):
    from clinica.utils.stream import get_logging_level

    assert get_logging_level(level) == expected


def test_get_logging_level_error():
    from clinica.utils.stream import get_logging_level

    with pytest.raises(
        ValueError,
        match="Logging level foo is not valid.",
    ):
        get_logging_level("foo")


@pytest.mark.parametrize("level", [True, False, 2.0, None])
def test_get_logging_level_rejects_non_int_types(level):
    """Bools (an int subclass), floats and None are not valid levels."""
    from clinica.utils.stream import get_logging_level

    with pytest.raises(ValueError, match="is not valid"):
        get_logging_level(level)


@pytest.mark.parametrize("lvl", [0, "", False])
def test_cprint_rejects_falsy_invalid_level(lvl):
    """A falsy level must raise, not silently fall back to INFO."""
    from clinica.utils.stream import cprint

    with pytest.raises(ValueError):
        cprint("message", lvl=lvl)


def test_cprint_default_level_is_info(caplog):
    import logging

    from clinica.utils.stream import cprint

    with caplog.at_level(logging.DEBUG, logger="clinica"):
        cprint("default level message")
    assert [(r.levelno, r.message) for r in caplog.records] == [
        (logging.INFO, "default level message")
    ]


@pytest.mark.parametrize(
    "message,error_type",
    [
        ("foo bar error", FileNotFoundError),
        ("bar baz error", RuntimeError),
        ("missing dependency", ClinicaMissingDependencyError),
    ],
)
def test_log_and_raise(message: str, error_type: Type[Exception]):
    from clinica.utils.stream import log_and_raise

    with pytest.raises(
        error_type,
        match=message,
    ):
        log_and_raise(message, error_type)


@pytest.mark.parametrize(
    "message,warning_type",
    [
        ("foo bar warning", UserWarning),
        ("bar baz warning", DeprecationWarning),
        ("warning", FutureWarning),
    ],
)
def test_log_and_warn(message: str, warning_type: Type[Warning]):
    from clinica.utils.stream import log_and_warn

    with pytest.warns(
        warning_type,
        match=message,
    ):
        log_and_warn(message, warning_type)

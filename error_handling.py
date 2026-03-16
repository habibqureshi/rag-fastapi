"""
Minimal error display (NestJS-style): error type, message, file and line only.
Use globally via setup_minimal_errors() and register_unhandled_exception_handler(app).
"""
import logging
import os
import sys
from pathlib import Path


def _should_use_color() -> bool:
    """Use color if stderr is a TTY, FORCE_COLOR is set, or TERM suggests a color terminal (e.g. Cursor/IDE)."""
    if os.environ.get("FORCE_COLOR", "").strip().lower() in ("1", "true", "yes"):
        return True
    if getattr(sys.stderr, "isatty", lambda: False)():
        return True
    term = os.environ.get("TERM", "")
    return term in ("xterm", "xterm-256color", "screen", "screen-256color") or term.startswith("xterm") or term.startswith("screen")


def _short_location(tb):
    """Return 'path:line' for the top frame of the traceback."""
    if tb is None:
        return "?:?"
    frame = tb.tb_frame
    path = frame.f_code.co_filename
    try:
        path = str(Path(path).relative_to(Path.cwd()))
    except ValueError:
        path = Path(path).name
    return f"{path}:{tb.tb_lineno}"


def format_exception_short(exc: BaseException) -> str:
    """Format exception as one line: Type: message at path:line."""
    tb = getattr(exc, "__traceback__", None)
    location = _short_location(tb) if tb else "?:?"
    err_type = type(exc).__name__
    msg = str(exc).strip() or "(no message)"
    # Unwrap common wrapper messages
    if msg.startswith("(pymysql.err.") or msg.startswith("(psycopg2.") or "Background on this error" in msg:
        msg = msg.split("\n")[0].strip()
    return f"{err_type}: {msg} at {location}"


def _root_message(exc: BaseException) -> str:
    err = exc
    while getattr(err, "__cause__", None) is not None:
        err = err.__cause__
    return str(err).strip()


# ANSI colors (only used when output is a TTY)
_RESET = "\033[0m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_BOLD_RED = "\033[1;31m"


def _color_for_level(levelno: int) -> str:
    if levelno >= logging.CRITICAL:
        return _BOLD_RED
    if levelno >= logging.ERROR:
        return _RED
    if levelno >= logging.WARNING:
        return _YELLOW
    if levelno >= logging.INFO:
        return _GREEN
    return _RESET


class ColoredFormatter(logging.Formatter):
    """Adds level-based color (INFO=green, WARNING=yellow, ERROR=red) to any log format; keeps format unchanged.
    Injects default values for currentUser, ip, requestId when missing (so third-party loggers do not raise KeyError)."""

    _EXTRA_DEFAULTS = ("currentUser", "ip", "requestId")

    def format(self, record: logging.LogRecord) -> str:
        for key in self._EXTRA_DEFAULTS:
            if not hasattr(record, key):
                setattr(record, key, "-")
        out = super().format(record)
        if _should_use_color():
            out = f"{_color_for_level(record.levelno)}{out}{_RESET}"
        return out


class MinimalTracebackFormatter(logging.Formatter):
    """Formatter that replaces full tracebacks with a single line (type, message, file:line)."""

    def format(self, record: logging.LogRecord) -> str:
        out = super().format(record)
        if _should_use_color():
            color = _color_for_level(record.levelno)
            out = f"{color}{out}{_RESET}"
        return out

    def formatException(self, exc_info):
        if exc_info and exc_info[0] and exc_info[1]:
            exc = exc_info[1]
            tb = exc_info[2]
            location = _short_location(tb) if tb else "?:?"
            err_type = type(exc).__name__
            msg = _root_message(exc) or str(exc)
            return f"  {err_type}: {msg} at {location}"
        return super().formatException(exc_info)


# Same style as custom_logger (timestamp, levelname, file:line, message) + color + minimal tracebacks
UVICORN_LOG_FORMAT = "%(asctime)s %(levelname)s %(filename)s:%(lineno)d %(message)s"
UVICORN_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class ColoredDetailedFormatter(MinimalTracebackFormatter):
    """Timestamp + level + file:line + message (like custom_logger), with color and minimal tracebacks."""

    def __init__(self, fmt=UVICORN_LOG_FORMAT, datefmt=UVICORN_DATE_FORMAT, **kwargs):
        super().__init__(fmt=fmt, datefmt=datefmt, **kwargs)


def setup_minimal_errors():
    """
    Configure logging: uvicorn/root use timestamp + level + file:line + message (with color and minimal tracebacks).
    Stop the parent "uvicorn" logger from propagating to root so each log line is not printed twice.
    (Do not set propagate=False on uvicorn.error/uvicorn.access or they stop reaching uvicorn's handler.)
    """
    formatter = ColoredDetailedFormatter()
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        log = logging.getLogger(name) or logging.root
        for h in log.handlers:
            h.setFormatter(formatter)
    # Only disable propagation on the parent so uvicorn.error/uvicorn.access still bubble to uvicorn's handler
    logging.getLogger("uvicorn").propagate = False


def register_unhandled_exception_handler(app):
    """Register FastAPI global exception handler: HTTPException -> same status; other Exception -> minimal log + 500."""
    from fastapi.responses import JSONResponse
    from fastapi import HTTPException

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.detail if isinstance(exc.detail, dict) else {"detail": exc.detail},
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request, exc: Exception):
        if isinstance(exc, HTTPException):
            return JSONResponse(
                status_code=exc.status_code,
                content=exc.detail if isinstance(exc.detail, dict) else {"detail": exc.detail},
            )
        short = format_exception_short(exc)
        # Log at ERROR so formatter uses red when _should_use_color() is True
        _uvicorn_err = logging.getLogger("uvicorn.error")
        _uvicorn_err.error(short)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

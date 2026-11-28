"""Entry point: `workshop-api` (or `python -m workshop_api.main`). One uvicorn process, asyncio."""

from __future__ import annotations

import json
import logging
import os
import sys
import time

import uvicorn

from .app import create_app
from .config import Settings


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Messages that are already JSON objects are merged in."""

    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
            "level": record.levelname.lower(),
            "logger": record.name,
        }
        message = record.getMessage()
        try:
            parsed = json.loads(message)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            out.update(parsed)
        else:
            out["msg"] = message
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out)


def setup_logging(level: str = "INFO") -> None:
    """Send every logger (ours and uvicorn's) to stdout as JSON lines."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).handlers[:] = []
        logging.getLogger(name).propagate = True


def raise_open_file_limit(target: int = 65536) -> None:
    """Every in-flight chat holds two sockets; make sure the process may open enough of them."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        wanted = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft < wanted:
            resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
    except (ImportError, ValueError, OSError):
        pass


def run() -> None:
    """Start the API with settings from the environment."""
    settings = Settings.from_env()
    settings.validate()
    os.umask(0o077)  # the database holds tokens; uploads and adapters are private too
    setup_logging(os.environ.get("LOG_LEVEL", "INFO").upper())
    raise_open_file_limit()
    uvicorn.run(
        create_app(settings),
        host=settings.host,
        port=settings.port,
        log_config=None,
        access_log=False,
        timeout_keep_alive=30,
        backlog=4096,
    )


if __name__ == "__main__":
    run()

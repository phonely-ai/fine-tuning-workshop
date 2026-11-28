"""The one exception the SDK raises, shown as a single plain-English line in notebooks."""

from __future__ import annotations

from typing import Any


class WorkshopError(Exception):
    """Something the attendee can act on, explained in one line.

    `status` is the HTTP status (or None for local problems), `code` the API's error code,
    and `body` the full error response (for example, the existing job on a 409).
    """

    def __init__(self, message: str, *, status: int | None = None, code: str = "", body: Any = None) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code
        self.body = body

    def __str__(self) -> str:
        return self.message


def install_notebook_display() -> None:
    """In IPython/Jupyter, show WorkshopError as one red line instead of a long traceback."""
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]
    except ImportError:
        return
    try:
        ip = get_ipython()
        if ip is None:
            return

        def _show(shell: Any, etype: type, value: BaseException, tb: Any, tb_offset: Any = None) -> list[str]:
            return [f"\x1b[0;31mWorkshopError\x1b[0m: {value}"]

        ip.set_custom_exc((WorkshopError,), _show)
    except Exception:  # noqa: BLE001 - a display nicety must never break the import
        return

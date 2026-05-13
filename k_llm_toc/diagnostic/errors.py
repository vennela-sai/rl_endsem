from __future__ import annotations

from typing import Any


class DiagnosticError(Exception):
    """Raised when a diagnostic level fails irrecoverably."""

    def __init__(
        self,
        level: int,
        message: str,
        partial_output: dict[str, Any] | None = None,
    ) -> None:
        self.level = level
        self.message = message
        self.partial_output = partial_output
        super().__init__(f"Level {level}: {message}")

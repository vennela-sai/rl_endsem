from __future__ import annotations

from typing import Any


def ok(data: Any) -> dict[str, Any]:
    return {"status": "ok", "data": data, "error_msg": None}


def err(msg: str) -> dict[str, Any]:
    return {"status": "error", "data": None, "error_msg": msg}

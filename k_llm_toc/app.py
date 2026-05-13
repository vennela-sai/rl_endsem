from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from k_llm_toc.api.routes import router as api_router


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Log uncaught exceptions from background training threads (they do not stop Uvicorn by default)."""
    log = logging.getLogger("k_llm_toc")
    prev = threading.excepthook

    def _hook(args: Any) -> None:
        try:
            log.error(
                "Uncaught exception in thread %s",
                getattr(args.thread, "name", "?"),
                exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
            )
        finally:
            prev(args)

    threading.excepthook = _hook  # type: ignore[method-assign]
    try:
        yield
    finally:
        threading.excepthook = prev  # type: ignore[method-assign]


def create_app() -> FastAPI:
    app = FastAPI(title="K-LLM-TOC (local)", lifespan=_lifespan)

    @app.get("/")
    def _root() -> RedirectResponse:
        return RedirectResponse(url="/api/", status_code=307)

    app.include_router(api_router, prefix="/api")
    # UI is served from /api/ (templates). Keep room for future /static.
    app.mount("/static", StaticFiles(directory="artifacts", check_dir=False), name="static")
    return app


def main() -> None:
    import uvicorn

    uvicorn.run("k_llm_toc.app:create_app", factory=True, host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()


"""Entry point for `make api`.

Runs the FastAPI service via uvicorn, applying the configurable memory cap
(configs/data.yaml's resource_limits.max_memory_gb) before the app is
imported. This is deliberately NOT done inside src/api/main.py's lifespan
handler: that module is imported directly by the test suite via FastAPI's
TestClient, which really executes lifespan - applying a memory cap there
would cap the test runner's own process, not a real deployment's. This
wrapper is never imported by tests, so it's the safe place for the call.

It listens on 127.0.0.1 only: the API has no authentication
(docs/adr/0007-no-authentication-on-the-approval-api.md). `API_HOST` overrides
that, for a host behind an authenticating proxy. One worker: the per-thread
lock in the orchestrator is per process.
"""

from __future__ import annotations

import os

import uvicorn

from src.logging_config import configure_logging
from src.resource_limits import apply_memory_limit_from_config


def main() -> None:
    configure_logging()
    apply_memory_limit_from_config()
    uvicorn.run(
        "src.api.main:app", host=os.environ.get("API_HOST", "127.0.0.1"), port=8000, reload=True
    )


if __name__ == "__main__":
    main()

"""Entry point: ``python src/main/python/api/main.py`` starts the site on localhost.

The API key is checked before anything starts, so a missing key is reported right away instead of
in the middle of an analysis.
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

# Running this file as a script puts only api/ on the import path; the other packages live one up.
PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from api.routes import create_router  # noqa: E402
from core.config import ConfigError, Settings, load_settings  # noqa: E402
from services.learning_service import LearningService, create_learning_service  # noqa: E402

WEB_DIR = PYTHON_ROOT.parent / "resources" / "web"
DEFAULT_HOST = "127.0.0.1"  # this site is only for the local machine
DEFAULT_PORT = 8000


def create_app(service: LearningService, web_dir: Path | None = WEB_DIR) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        service.shutdown()  # let a running job finish before the process exits

    app = FastAPI(title="財經 Podcast 分析", lifespan=lifespan)
    app.include_router(create_router(service))
    if web_dir is not None and web_dir.is_dir():
        # Mounted last so the /api routes above take priority.
        app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app


def main(
    argv: Sequence[str] | None = None,
    load: Callable[..., Settings] = load_settings,
    build: Callable[[Settings], LearningService] = create_learning_service,
    run: Callable[..., None] = uvicorn.run,
) -> int:
    parser = argparse.ArgumentParser(description="Start the stock podcast analysis site.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)

    try:
        settings = load()  # requires ANTHROPIC_API_KEY
    except ConfigError as exc:
        print(f"Cannot start: {exc}", file=sys.stderr)
        return 1

    run(create_app(build(settings)), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

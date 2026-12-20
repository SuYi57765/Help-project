from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app import after_sales, chat
from app.config import Settings
from app.history import History
from app.model import build_model


def create_app(settings: Settings | None = None, model=None) -> FastAPI:
    settings = settings if settings is not None else Settings.from_env()
    app = FastAPI()
    app.state.settings = settings
    app.state.model = model if model is not None else build_model(settings)
    app.state.history = History(settings)
    app.include_router(chat.router)
    app.include_router(after_sales.router)
    app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True), name="chat_ui")
    return app

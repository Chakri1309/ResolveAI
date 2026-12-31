import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from app.config import BASE_DIR, Settings
from app.llm import get_embeddings
from app.main import create_app
from app.rag import RAGService

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def make_settings(workdir: Path, **overrides) -> Settings:
    values = {
        "_env_file": None,
        "llm_provider": "offline",
        "embedding_model": EMBEDDING_MODEL,
        "chroma_dir": workdir / "chroma",
        "sqlite_path": workdir / "resolveai.db",
        "orders_path": BASE_DIR / "data" / "orders.json",
        "documents_dir": BASE_DIR / "data" / "documents",
        "eval_questions_path": BASE_DIR / "data" / "eval" / "questions.json",
        "api_base_url": "http://127.0.0.1:8000",
        "seed_documents": True,
    }
    values.update(overrides)
    return Settings(**values)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="session", autouse=True)
def warm_embeddings():
    return get_embeddings(EMBEDDING_MODEL)._get_model()


@pytest.fixture(scope="session")
def seeded_rag(warm_embeddings, tmp_path_factory):
    workdir = tmp_path_factory.mktemp("seeded")
    settings = make_settings(workdir)
    rag = RAGService(settings)
    rag.seed_if_empty()
    return rag


@pytest.fixture(scope="session")
def live_server(warm_embeddings, tmp_path_factory):
    workdir = tmp_path_factory.mktemp("live")
    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    settings = make_settings(workdir, api_base_url=base_url)
    app = create_app(settings)
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 120
    ready = False
    last_error: str | None = None
    while time.time() < deadline and thread.is_alive():
        try:
            response = httpx.get(f"{base_url}/health", timeout=2.0)
            if response.status_code == 200:
                ready = True
                break
        except httpx.HTTPError as exc:
            last_error = str(exc)
        time.sleep(0.2)
    if not ready:
        server.should_exit = True
        thread.join(timeout=10)
        raise RuntimeError(f"Live API server failed to start: {last_error or 'thread exited'}")
    yield {"base_url": base_url, "app": app, "settings": settings}
    server.should_exit = True
    thread.join(timeout=20)


@pytest.fixture
def api(live_server):
    with httpx.Client(base_url=live_server["base_url"], timeout=60.0) as client:
        yield client

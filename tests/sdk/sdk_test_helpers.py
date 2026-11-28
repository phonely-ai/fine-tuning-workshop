"""Helpers for the SDK tests: the API served by uvicorn in a background thread."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from workshop_api.app import create_app
from workshop_api.config import Settings

WORKER_TOKEN = "sdk-worker-token"
ADMIN_TOKEN = "sdk-admin-token"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LiveApi:
    """The API served by uvicorn on a free port, in a thread of this process."""

    def __init__(self, data_dir: Path) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        settings = Settings(data_dir=data_dir, worker_token=WORKER_TOKEN, admin_token=ADMIN_TOKEN,
                            claude_backend="mock", reaper_interval_s=1000)
        config = uvicorn.Config(create_app(settings), host="127.0.0.1", port=self.port, log_level="warning")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> LiveApi:
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started:
            if time.time() > deadline:
                raise RuntimeError("API did not start")
            time.sleep(0.05)
        return self

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)

    def mint(self, username: str) -> str:
        resp = httpx.post(f"{self.url}/admin/users", json={"username": username},
                          headers={"Authorization": f"Bearer {ADMIN_TOKEN}"})
        resp.raise_for_status()
        return resp.json()["token"]

    def worker(self) -> httpx.Client:
        return httpx.Client(base_url=self.url, headers={"Authorization": f"Bearer {WORKER_TOKEN}"})

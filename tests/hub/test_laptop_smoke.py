"""Laptop smoke: real JupyterHub + configurable-http-proxy, SPAWNER=simple, stub workshop API.

Opt-in (it starts real processes and takes about 20 s):
    npm install --prefix dev/.state/chp configurable-http-proxy@5.4.0
    HUB_LAPTOP_SMOKE=1 .venv/bin/pytest tests/hub/test_laptop_smoke.py

Checks: the login page shows the username hint, a first login spawns JupyterLab, the stub API
was asked for the user's token, the content was copied into the home folder, the server's
environment has the WORKSHOP_* variables, and /services/workshop/ is proxied to the API.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

import httpx
import pytest

REPO = Path(__file__).resolve().parents[2]
CHP = REPO / "dev" / ".state" / "chp" / "node_modules" / ".bin" / "configurable-http-proxy"
CONFIG = REPO / "src" / "workshop_hub" / "jupyterhub_config.py"

pytestmark = pytest.mark.skipif(
    os.environ.get("HUB_LAPTOP_SMOKE") != "1" or not CHP.exists(),
    reason="opt-in: HUB_LAPTOP_SMOKE=1 and configurable-http-proxy in dev/.state/chp",
)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StubApi(BaseHTTPRequestHandler):
    calls: ClassVar[list] = []

    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/healthz", "/services/workshop/healthz"):
            return self._send(200, {"ok": True})
        if self.path.startswith("/services/workshop/leaderboard"):
            return self._send(200, "<html>stub leaderboard</html>", "text/html")
        return self._send(404, {"error": {"code": "not_found", "message": self.path}})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        StubApi.calls.append((self.path, self.headers.get("Authorization"), body))
        if self.path == "/admin/users":
            table = int(body["username"][:2])
            return self._send(200, {"user": body["username"], "table": table, "token": "tok-" + body["username"]})
        return self._send(404, {})


def wait_for(url, timeout=60, client=None):
    client = client or httpx.Client()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if client.get(url).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    return False


def test_login_spawns_lab_with_workshop_env(tmp_path):
    api_port, hub_port = free_port(), free_port()
    server = ThreadingHTTPServer(("127.0.0.1", api_port), StubApi)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    content = tmp_path / "content" / "v1"
    (content / "notebooks").mkdir(parents=True)
    (content / "notebooks" / "00_start_here.ipynb").write_text(json.dumps(
        {"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    (tmp_path / "content" / "current").symlink_to(content)
    data = tmp_path / "data"
    venv_bin = Path(sys.executable).parent
    env = {
        **os.environ,
        "PATH": f"{venv_bin}:{CHP.parent}:{os.environ['PATH']}",
        "SPAWNER": "simple",
        "DATA_DIR": str(data),
        "HUB_PORT": str(hub_port),
        "HUB_BIND_IP": "127.0.0.1",
        "HUB_INTERNAL_PORT": str(free_port()),
        "HUB_PROXY_API_PORT": str(free_port()),
        "HUB_PROXY_CMD": str(CHP),
        "ADMIN_TOKEN": "admintoken-for-laptop-smoke-0000000000",
        "WORKSHOP_API_URL": f"http://127.0.0.1:{api_port}",
        "WORKSHOP_CONTENT_DIR": str(tmp_path / "content" / "current"),
        "USER_VENV": str(venv_bin.parent),
    }
    log = (tmp_path / "hub.log").open("w")  # closed in finally
    hub = subprocess.Popen(
        [str(venv_bin / "jupyterhub"), "-f", str(CONFIG)], cwd=tmp_path, env=env,
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    base = f"http://127.0.0.1:{hub_port}"
    try:
        assert wait_for(f"{base}/hub/health"), (tmp_path / "hub.log").read_text()[-3000:]
        client = httpx.Client(base_url=base, follow_redirects=True, timeout=30)
        page = client.get("/hub/login")
        assert "Username: your table number and first name, for example 07-maria" in page.text
        xsrf = client.cookies.get("_xsrf")
        bad = client.post("/hub/login", data={"username": "maria", "password": "pa55word", "_xsrf": xsrf})
        assert bad.status_code == 403 and "two-digit table number" in bad.text

        r = client.post("/hub/login?next=", data={"username": "07-maria", "password": "pa55word", "_xsrf": xsrf})
        assert r.status_code == 200, r.text[-2000:]
        # Opening the lab runs the OAuth hand-off between the hub and the user's server. Until the
        # server is up, the hub answers with its "starting" page.
        deadline, lab = time.monotonic() + 90, None
        while time.monotonic() < deadline:
            lab = client.get("/user/07-maria/lab")
            if lab.url.path.startswith("/user/07-maria/lab") and "<title>JupyterLab" in lab.text:
                break
            time.sleep(1)
        assert lab is not None and "<title>JupyterLab" in lab.text, (lab.url, (tmp_path / "hub.log").read_text()[-4000:])

        assert ("/admin/users", "Bearer " + env["ADMIN_TOKEN"], {"username": "07-maria"}) in StubApi.calls
        home = data / "homes" / "07-maria"
        assert (home / "notebooks" / "00_start_here.ipynb").exists()

        # The single-user server's environment (ps shows the environment of our own processes).
        ps = subprocess.run(["ps", "-A", "-E", "-ww", "-o", "pid=,command="], check=False, capture_output=True, text=True).stdout
        marker = f"WORKSHOP_API_URL=http://127.0.0.1:{api_port}"
        line = next(ln for ln in ps.splitlines() if "jupyterhub-singleuser" in ln and marker in ln)
        assert "WORKSHOP_TOKEN=tok-07-maria" in line
        assert f"WORKSHOP_API_URL=http://127.0.0.1:{api_port}" in line
        assert "WORKSHOP_USER=07-maria" in line and "WORKSHOP_TABLE=7" in line
        assert "WORKSHOP_CONTENT_DIR=" in line
        assert "ADMIN_TOKEN=" not in line.replace("WORKSHOP_", "")  # the admin secret stays in the hub

        board = httpx.get(f"{base}/services/workshop/leaderboard")
        assert board.status_code == 200 and "stub leaderboard" in board.text

        # Second login with a wrong password is refused.
        other = httpx.Client(base_url=base, follow_redirects=True)
        other.get("/hub/login")
        r = other.post("/hub/login", data={"username": "07-maria", "password": "nope", "_xsrf": other.cookies.get("_xsrf")})
        assert r.status_code == 403 and "Wrong password" in r.text
    finally:
        os.killpg(hub.pid, signal.SIGTERM)
        try:
            hub.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(hub.pid, signal.SIGKILL)
        # JupyterHub starts the proxy in its own session; stop it by its unique port.
        subprocess.run(["pkill", "-f", f"configurable-http-proxy.*--port {hub_port} "], check=False)
        # cleanup_servers is False, so the user's server outlives the hub: stop it by its home.
        ps = subprocess.run(["ps", "-A", "-E", "-ww", "-o", "pid=,command="], check=False, capture_output=True, text=True).stdout
        for ln in ps.splitlines():
            if "jupyterhub-singleuser" in ln and f"127.0.0.1:{api_port}" in ln:
                try:
                    os.kill(int(ln.split()[0]), signal.SIGTERM)
                except ProcessLookupError:
                    pass
        server.shutdown()
        log.close()

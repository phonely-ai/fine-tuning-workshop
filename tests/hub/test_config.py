"""jupyterhub_config.py loads and is driven by the environment."""

from pathlib import Path

import pytest
from jupyterhub.app import JupyterHub

import workshop_hub

CONFIG = str(Path(workshop_hub.__file__).with_name("jupyterhub_config.py"))


def load(monkeypatch, tmp_path, **env):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    app = JupyterHub()
    app.load_config_file(CONFIG)
    return app.config


def test_simple_spawner_config_loads(monkeypatch, tmp_path):
    c = load(monkeypatch, tmp_path, SPAWNER="simple", ADMIN_TOKEN="tok", HUB_PORT="8888")
    assert c.JupyterHub.spawner_class == "jupyterhub.spawner.SimpleLocalProcessSpawner"
    assert c.JupyterHub.bind_url == "http://0.0.0.0:8888"
    assert c.JupyterHub.services == [{"name": "workshop", "url": "http://127.0.0.1:8090", "display": False}]
    assert c.WorkshopAuthenticator.admin_password == "tok"
    assert c.WorkshopAuthenticator.users_file == str(tmp_path / "hub-users.json")
    assert c.Spawner.default_url == "/lab"
    assert c.SimpleLocalProcessSpawner.home_dir_template == str(tmp_path / "homes" / "{username}")
    assert "Username: your table number and first name" in c.JupyterHub.template_vars["announcement_login"]
    assert callable(c.Spawner.pre_spawn_hook)
    assert (tmp_path / "jupyterhub").is_dir()


def test_systemd_spawner_config(monkeypatch, tmp_path):
    c = load(monkeypatch, tmp_path, SPAWNER="systemd", HUB_ADMIN_USERS="00-host, 00-organiser")
    assert c.JupyterHub.spawner_class == "systemdspawner.SystemdSpawner"
    assert c.SystemdSpawner.username_template == "ws-{USERNAME}"
    assert c.SystemdSpawner.mem_limit == "3G" and c.SystemdSpawner.cpu_limit == 2.0
    props = c.SystemdSpawner.unit_extra_properties
    assert props["IPAddressDeny"] == "169.254.169.254/32 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16"
    assert props["IPAddressAllow"] == "127.0.0.0/8"
    assert all(isinstance(v, str) for v in props.values())
    assert c.Authenticator.admin_users == {"00-host", "00-organiser"}
    assert c.Spawner.cmd == ["/opt/workshop/user-venv/bin/jupyterhub-singleuser"]
    assert c.JupyterHub.active_server_limit == 300 and c.WorkshopAuthenticator.max_users == 300


def test_limits_from_env(monkeypatch, tmp_path):
    c = load(monkeypatch, tmp_path, SPAWNER="simple", MAX_USERS="40", HUB_ACTIVE_SERVER_LIMIT="30")
    assert c.WorkshopAuthenticator.max_users == 40 and c.JupyterHub.active_server_limit == 30


def test_bad_spawner_value_fails(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="SPAWNER"):
        load(monkeypatch, tmp_path, SPAWNER="docker")

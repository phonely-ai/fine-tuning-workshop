"""JupyterHub configuration for the workshop hub. Driven by environment variables.

Run as: jupyterhub -f <path to this file>. bootstrap/hub/install.sh writes the environment to
/etc/workshop/hub.env and the systemd unit (or nohup command) loads it. See settings.py for the
variables and their defaults.
"""

import os

from workshop_hub.auth import WorkshopAuthenticator
from workshop_hub.settings import LOGIN_MESSAGE, HubSettings
from workshop_hub.spawn import make_pre_spawn_hook

c = get_config()  # noqa: F821  (provided by JupyterHub when it loads this file)
settings = HubSettings.from_env()

# ---------------------------------------------------------------- network and state
# Browsers reach the hub through CloudFront on port 8000 (HUB_PORT). The hub's own API stays on
# localhost, where the single-user servers reach it.
c.JupyterHub.bind_url = f"http://{settings.hub_bind_ip}:{settings.hub_port}"
c.JupyterHub.hub_ip = "127.0.0.1"
c.JupyterHub.hub_port = settings.hub_internal_port
c.ConfigurableHTTPProxy.api_url = f"http://127.0.0.1:{settings.proxy_api_port}"
hub_state = os.path.join(settings.state_dir, "jupyterhub")
os.makedirs(hub_state, mode=0o700, exist_ok=True)
c.JupyterHub.db_url = f"sqlite:///{os.path.join(hub_state, 'jupyterhub.sqlite')}"
c.JupyterHub.cookie_secret_file = os.path.join(hub_state, "jupyterhub_cookie_secret")
c.JupyterHub.pid_file = os.path.join(hub_state, "jupyterhub.pid")
if os.path.exists(settings.proxy_cmd):
    c.ConfigurableHTTPProxy.command = [settings.proxy_cmd]
c.ConfigurableHTTPProxy.pid_file = os.path.join(hub_state, "jupyterhub-proxy.pid")

# Restarting the hub must not stop people's running JupyterLabs.
c.JupyterHub.cleanup_servers = False
c.JupyterHub.concurrent_spawn_limit = settings.concurrent_spawn_limit
c.JupyterHub.active_server_limit = settings.active_server_limit
c.JupyterHub.template_vars = {"announcement_login": LOGIN_MESSAGE}
# One JSON object per log line (journald keeps them; `./workshop logs` shows them).
c.JupyterHub.logging_config = {"formatters": {"console": {"class": "workshop_hub.jsonlog.JsonFormatter"}}}

# ---------------------------------------------------------------- who can log in
c.JupyterHub.authenticator_class = WorkshopAuthenticator
c.WorkshopAuthenticator.users_file = settings.users_file
c.WorkshopAuthenticator.admin_password = settings.admin_password
c.WorkshopAuthenticator.max_users = settings.max_users
c.Authenticator.allow_all = True  # any well-formed NN-name; the authenticator checks the form
c.Authenticator.admin_users = set(settings.admin_users)

# ---------------------------------------------------------------- the workshop API
# External service: the proxy sends /services/workshop/ to the API, so the leaderboard and the
# admin page are reachable from the hub URL.
c.JupyterHub.services = [{"name": "workshop", "url": settings.api_url, "display": False}]

# ---------------------------------------------------------------- single-user servers
user_bin = os.path.join(settings.user_venv, "bin")
c.Spawner.cmd = [os.path.join(user_bin, "jupyterhub-singleuser")]
c.Spawner.default_url = "/lab"
c.Spawner.start_timeout = 120
c.Spawner.http_timeout = 120
c.Spawner.pre_spawn_hook = make_pre_spawn_hook(settings)
user_path = f"{user_bin}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

if settings.spawner == "systemd":
    # One Unix user per person; each server is a transient systemd unit with limits.
    c.JupyterHub.spawner_class = "systemdspawner.SystemdSpawner"
    c.SystemdSpawner.username_template = "ws-{USERNAME}"
    c.SystemdSpawner.mem_limit = settings.mem_limit
    c.SystemdSpawner.cpu_limit = settings.cpu_limit
    c.SystemdSpawner.isolate_tmp = True
    c.SystemdSpawner.disable_user_sudo = True
    c.SystemdSpawner.default_shell = "/bin/bash"
    c.SystemdSpawner.environment = {"PATH": user_path}
    # Notebooks reach the API on localhost, not the instance metadata service (which holds the
    # hub's AWS credentials) and not the private network (the GPU machines).
    # Values must be strings: systemdspawner 1.0.2 calls str.format on each value.
    c.SystemdSpawner.unit_extra_properties = {
        "IPAddressDeny": "169.254.169.254/32 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16",
        "IPAddressAllow": "127.0.0.0/8",
    }
else:
    # Single box or container: one shared OS user, no isolation. Pilots and dry runs only.
    c.JupyterHub.spawner_class = "jupyterhub.spawner.SimpleLocalProcessSpawner"
    c.SimpleLocalProcessSpawner.home_dir_template = os.path.join(settings.simple_home_root, "{username}")
    c.Spawner.environment = {"PATH": user_path}
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        c.Spawner.args = ["--allow-root"]

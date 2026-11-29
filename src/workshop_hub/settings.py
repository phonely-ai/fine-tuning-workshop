"""Hub settings, read from the environment (/etc/workshop/hub.env on the hub machine).

Every setting has a default that matches the hub machine layout, so the config also loads on a
laptop. Nothing here talks to the network.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

# Two-digit table number, a dash, a lowercase first name. Table = int(NN). See SPEC.md, Identity.
USERNAME_RE = re.compile(r"^(?P<table>\d{2})-(?P<name>[a-z][a-z0-9]{1,15})$")

LOGIN_MESSAGE = (
    "Username: your table number and first name, for example 07-maria. "
    "Pick a password; you will use it to log back in."
)


# Table 00 is kept for the organisers: their own login (an admin, with the admin password) and the
# service accounts the operator commands create (00-organiser, one 00-d... per pre-trained run).
RESERVED_TABLE = 0
RESERVED_MESSAGE = ("Table 00 is kept for the organisers. Use your own table number and first name, "
                    "for example 07-maria.")


def is_reserved(username: str) -> bool:
    """True for a table-00 name (organisers and service accounts), which attendees cannot claim."""
    parsed = parse_username(username)
    return parsed is not None and parsed[0] == RESERVED_TABLE


def parse_username(username: str) -> tuple[int, str] | None:
    """Return (table, name) for a valid workshop username, else None."""
    match = USERNAME_RE.match(username)
    if not match:
        return None
    return int(match["table"]), match["name"]


def unix_name(username: str) -> str:
    """The Unix account that runs this person's JupyterLab (one per person)."""
    return f"ws-{username}"


def _split(value: str) -> list[str]:
    return [part.strip() for part in value.replace(",", " ").split() if part.strip()]


@dataclass
class HubSettings:
    """Everything the JupyterHub config and the spawn hook need."""

    spawner: str = "systemd"  # systemd | simple
    hub_port: int = 8000
    hub_bind_ip: str = "0.0.0.0"  # where browsers (through CloudFront) reach JupyterHub
    hub_internal_port: int = 8081  # JupyterHub's own API, localhost only
    proxy_api_port: int = 8001  # configurable-http-proxy's API, localhost only
    state_dir: str = "/var/lib/workshop"
    users_file: str = "/var/lib/workshop/hub-users.json"
    spawned_dir: str = "/var/lib/workshop/spawned"  # root-owned: one marker per person whose content was copied
    api_url: str = "http://127.0.0.1:8090"  # the API as seen from the hub and from notebooks
    admin_token: str = ""
    admin_users: list[str] = field(default_factory=lambda: ["00-host"])
    admin_password: str = ""  # admins log in with this when set (defaults to ADMIN_TOKEN)
    content_dir: str = "/opt/workshop/content/current"
    # The event's own results (prepare writes baselines.json here once every evaluation completed);
    # a content refresh or hub reinstall copies them into the new content in place of the shipped file.
    results_dir: str = "/opt/workshop/results"
    # Where ./workshop prepare finds the organisers' adapter archives: s3://<bucket>/releases/adapters/ or a folder.
    adapters_source: str = ""
    event_id: str = ""  # names this event in its results files (bootstrap/hub/install.sh makes one)
    user_venv: str = "/opt/workshop/user-venv"
    proxy_cmd: str = "/opt/workshop/chp/node_modules/.bin/configurable-http-proxy"
    simple_home_root: str = "/var/lib/workshop/homes"
    mem_limit: str = "3G"
    cpu_limit: float = 2.0
    concurrent_spawn_limit: int = 200
    max_users: int = 300  # names that may enrol (MAX_USERS, shared with the API)
    active_server_limit: int = 300  # JupyterLabs running at once: one per name that may enrol

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> HubSettings:
        """Build settings from environment variables (os.environ by default)."""
        env = dict(os.environ if env is None else env)
        state_dir = env.get("DATA_DIR", "/var/lib/workshop")
        admin_token = env.get("ADMIN_TOKEN", "")
        spawner = env.get("SPAWNER", "systemd").strip().lower()
        if spawner not in ("systemd", "simple"):
            raise ValueError(f"SPAWNER must be systemd or simple, not {spawner!r}")
        return cls(
            spawner=spawner,
            hub_port=int(env.get("HUB_PORT", "8000")),
            hub_bind_ip=env.get("HUB_BIND_IP", "0.0.0.0"),
            hub_internal_port=int(env.get("HUB_INTERNAL_PORT", "8081")),
            proxy_api_port=int(env.get("HUB_PROXY_API_PORT", "8001")),
            state_dir=state_dir,
            users_file=env.get("HUB_USERS_FILE", os.path.join(state_dir, "hub-users.json")),
            spawned_dir=env.get("HUB_SPAWNED_DIR", os.path.join(state_dir, "spawned")),
            api_url=env.get("WORKSHOP_API_URL", "http://127.0.0.1:8090").rstrip("/"),
            admin_token=admin_token,
            admin_users=_split(env.get("HUB_ADMIN_USERS", "00-host")),
            admin_password=env.get("HUB_ADMIN_PASSWORD", "") or admin_token,
            content_dir=env.get("WORKSHOP_CONTENT_DIR", "/opt/workshop/content/current"),
            results_dir=env.get("WORKSHOP_RESULTS_DIR", "/opt/workshop/results"),
            adapters_source=env.get("EVENT_ADAPTERS", ""),
            event_id=env.get("WORKSHOP_EVENT_ID", ""),
            user_venv=env.get("USER_VENV", "/opt/workshop/user-venv"),
            proxy_cmd=env.get(
                "HUB_PROXY_CMD", "/opt/workshop/chp/node_modules/.bin/configurable-http-proxy"
            ),
            simple_home_root=env.get("HUB_SIMPLE_HOME_ROOT", os.path.join(state_dir, "homes")),
            mem_limit=env.get("HUB_MEM_LIMIT", "3G"),
            cpu_limit=float(env.get("HUB_CPU_LIMIT", "2")),
            concurrent_spawn_limit=int(env.get("HUB_CONCURRENT_SPAWN_LIMIT", "200")),
            max_users=int(env.get("MAX_USERS", "300")),
            active_server_limit=int(env.get("HUB_ACTIVE_SERVER_LIMIT", "300")),
        )

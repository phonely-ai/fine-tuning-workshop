"""Helpers shared by the API tests: settings, sample data, adapter archives and an in-process harness."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from workshop_api.config import Settings

WORKER = {"Authorization": "Bearer test-worker-token"}
ADMIN = {"Authorization": "Bearer test-admin-token"}


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    base = {
        "data_dir": tmp_path / "data",
        "worker_token": "test-worker-token",
        "admin_token": "test-admin-token",
        "claude_backend": "mock",
        "adapter_load_wait_s": 2.0,
        "capacity_wait_s": 1.0,
        "claude_wait_s": 0.5,
    }
    base.update(overrides)
    return Settings(**base)


def example(i: int = 0) -> dict[str, Any]:
    return {
        "prompt": [{"role": "system", "content": "be nice"}, {"role": "user", "content": f"question {i}"}],
        "completion": [{"role": "assistant", "content": f"answer {i}"}],
    }


def jsonl(rows: list[dict[str, Any]]) -> bytes:
    return ("\n".join(json.dumps(r) for r in rows) + "\n").encode()


def adapter_tar(extra: dict[str, bytes] | None = None, with_config: bool = True) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        files = {"adapter_model.safetensors": b"\0" * 16}
        if with_config:
            files["adapter_config.json"] = b'{"base_model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507"}'
        files.update(extra or {})
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class ApiHarness:
    """A TestClient plus helpers for minting users and acting as a worker."""

    def __init__(self, client: TestClient) -> None:
        self.c = client
        self.claims: dict[str, dict[str, Any]] = {}
        self.uploads = 0

    @property
    def svc(self) -> Any:
        return self.c.app.state.services  # type: ignore[attr-defined]

    def user(self, username: str) -> dict[str, str]:
        resp = self.c.post("/admin/users", json={"username": username}, headers=ADMIN)
        assert resp.status_code == 200, resp.text
        return {"Authorization": f"Bearer {resp.json()['token']}"}

    def upload(self, headers: dict[str, str], rows: list[dict[str, Any]] | None = None) -> str:
        """Upload training data. Without `rows`, every upload is different, so the training cache
        never joins two runs unless a test asks for it with the same rows."""
        self.uploads += 1
        resp = self.c.post("/v1/files", headers=headers,
                           files={"file": ("d.jsonl", jsonl(rows or [example(self.uploads)]))})
        assert resp.status_code == 200, resp.text
        return resp.json()["id"]

    def train(self, headers: dict[str, str], name: str, recipe: dict[str, Any] | None = None,
              rows: list[dict[str, Any]] | None = None) -> Any:
        return self.c.post(
            "/v1/training/jobs", headers=headers,
            json={"name": name, "file_id": self.upload(headers, rows), "recipe": recipe or {}},
        )

    def register(self, worker_id: str = "w1", vllm_url: str = "http://vllm.invalid:8000", rank: int = 64) -> None:
        resp = self.c.post(
            "/worker/register", headers=WORKER,
            json={"worker_id": worker_id, "gpu_name": "L4", "gpu_mem_gb": 24, "vllm_url": vllm_url,
                  "max_lora_rank": rank},
        )
        assert resp.status_code == 200, resp.text

    def heartbeat(self, worker_id: str = "w1", **fields: Any) -> list[dict[str, Any]]:
        body = {"worker_id": worker_id, "state": "idle", "vllm_healthy": True, "loaded_adapters": [],
                "inflight": 0, "gpu_mem_used_gb": 1.0, "job_id": None}
        body.update(fields)
        resp = self.c.post("/worker/heartbeat", headers=WORKER, json=body)
        assert resp.status_code == 200, resp.text
        return resp.json()["commands"]

    def claim(self, worker_id: str = "w1") -> dict[str, Any] | None:
        resp = self.c.post("/worker/jobs/claim", headers=WORKER, json={"worker_id": worker_id})
        assert resp.status_code in (200, 204), resp.text
        if resp.status_code == 204:
            return None
        job = resp.json()["job"]
        self.claims[job["id"]] = {"worker_id": worker_id, "attempt": job["attempt"]}
        return job

    def ident(self, job_id: str, **override: Any) -> dict[str, Any]:
        """The worker_id and attempt of the latest claim of a job (what a worker sends with reports)."""
        return {**self.claims.get(job_id, {"worker_id": "w1", "attempt": 1}), **override}

    def progress(self, job_id: str, **fields: Any) -> Any:
        ident = self.ident(job_id, **{k: fields.pop(k) for k in ("worker_id", "attempt") if k in fields})
        return self.c.post(f"/worker/jobs/{job_id}/progress", headers=WORKER, json={**ident, **fields})

    def fail(self, job_id: str, **fields: Any) -> Any:
        ident = self.ident(job_id, **{k: fields.pop(k) for k in ("worker_id", "attempt") if k in fields})
        return self.c.post(f"/worker/jobs/{job_id}/fail", headers=WORKER, json={**ident, **fields})

    def complete(self, job_id: str, archive: bytes | None = None, **override: Any) -> Any:
        ident = self.ident(job_id, **override)
        return self.c.post(
            f"/worker/jobs/{job_id}/complete", headers=WORKER,
            files={"adapter": ("a.tar.gz", archive or adapter_tar(), "application/gzip")},
            data={"metrics": json.dumps({"final_loss": 0.5}), "worker_id": ident["worker_id"],
                  "attempt": str(ident["attempt"])},
        )

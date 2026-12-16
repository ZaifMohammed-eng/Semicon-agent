"""HTTP control plane for the approval UI. Decisions need a per-engineer bearer token from
config (api.engineers); identity comes from the token, never from the request body."""
from __future__ import annotations

import hmac
import threading

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from .agent import Agent
from .config import load_config


class Decision(BaseModel):
    decision: str
    notes: str = ""


def create_app(config_path: str | None = None) -> FastAPI:
    cfg = load_config(config_path)
    agent = Agent(cfg)
    lock = threading.Lock()
    app = FastAPI(title="semicon-agent control plane")

    def engineer_for(token: str | None) -> str:
        if not token or not token.startswith("Bearer "):
            raise HTTPException(401, "missing bearer token")
        given = token.removeprefix("Bearer ")
        for eng, secret in (cfg.api.engineers or {}).items():
            if hmac.compare_digest(str(secret), given):
                return eng
        raise HTTPException(403, "unknown token")

    @app.post("/runs")
    def start_run(authorization: str | None = Header(default=None)):
        engineer_for(authorization)
        import time
        import uuid
        rid = time.strftime("run-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]

        def work():
            with lock:
                agent.start(rid)
        threading.Thread(target=work, daemon=True).start()
        return {"run_id": rid, "status": "started"}

    @app.get("/runs/{run_id}")
    def status(run_id: str):
        st = agent.status(run_id)
        if st["status"] is None:
            raise HTTPException(404, "unknown run")
        return st

    @app.post("/runs/{run_id}/decision")
    def decide(run_id: str, body: Decision, authorization: str | None = Header(default=None)):
        eng = engineer_for(authorization)
        if body.decision not in ("approve", "reject"):
            raise HTTPException(422, "decision must be approve or reject")
        if not agent.status(run_id)["awaiting_engineer"]:
            raise HTTPException(409, "run is not waiting for a decision")

        def work():
            with lock:
                agent.decide(run_id, body.decision, eng, body.notes)
        threading.Thread(target=work, daemon=True).start()
        return {"run_id": run_id, "decision": body.decision, "engineer": eng, "status": "resuming"}

    return app

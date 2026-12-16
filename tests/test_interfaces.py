"""API auth/decision flow, MCP tool registration, GRPO reward on the planner's real output format."""
import json
import time

import pytest

from semicon_agent import pipeline
from semicon_agent.rewards import make_reward
from tests.test_agent_flow import fake_evaluate


def test_reward_accepts_list_and_object_and_blocks_banned(cfg):
    r = make_reward(cfg)
    good = {"host": "ZrO2", "dopant": "none", "dopant_fraction": 0.0, "phase": "cubic",
            "precursors": ["TEMAZr"], "co_reactant": "H2O", "deposition_temp_k": 523.15}
    bad = {**good, "precursors": ["TEMAZr", "AsH3"]}
    scores = r([json.dumps(good), json.dumps([good, good]), json.dumps({"candidates": [good]}),
                json.dumps(bad), "not json"])
    assert scores[0] > 0 and scores[1] > 0 and scores[2] > 0
    assert scores[3] == -1.0 and scores[4] == -1.0


def test_api_requires_token_and_resumes(cfg, monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    import yaml
    monkeypatch.setattr(pipeline.Funnel, "evaluate", fake_evaluate)
    conf = {"workdir": str(tmp_path / "w"), "validation": {"require": []}, "batch_size": 2,
            "design_space": {"hosts": ["ZrO2", "HfO2"], "dopants": ["none"], "fractions": [0.0]},
            "api": {"engineers": {"eng-01": "s3cret"}}}
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(conf))
    from semicon_agent.api import create_app
    client = TestClient(create_app(str(p)))
    assert client.post("/runs").status_code == 401
    assert client.post("/runs", headers={"Authorization": "Bearer nope"}).status_code == 403
    rid = client.post("/runs", headers={"Authorization": "Bearer s3cret"}).json()["run_id"]
    for _ in range(100):
        st = client.get(f"/runs/{rid}")
        if st.status_code == 200 and st.json()["awaiting_engineer"]:
            break
        time.sleep(0.1)
    assert st.json()["awaiting_engineer"]
    r = client.post(f"/runs/{rid}/decision", json={"decision": "approve", "notes": "ok"},
                    headers={"Authorization": "Bearer s3cret"})
    assert r.json()["engineer"] == "eng-01"
    for _ in range(100):
        if client.get(f"/runs/{rid}").json()["status"] == "released":
            break
        time.sleep(0.1)
    assert client.get(f"/runs/{rid}").json()["status"] == "released"


def test_mcp_server_registers_tools(cfg, tmp_path):
    pytest.importorskip("mcp")
    import asyncio
    import yaml
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"workdir": str(tmp_path / "w")}))
    from semicon_agent.mcp_server import build_server
    srv = build_server(str(p))
    tools = asyncio.run(srv.list_tools())
    names = {t.name for t in tools}
    assert {"check_guardrails", "qe_gap_and_k", "lammps_oxygen_diffusion", "start_discovery_run",
            "run_status"} <= names
    out = asyncio.run(srv.call_tool("check_guardrails", {"host": "ZrO2", "precursors": ["TEMAZr", "PH3"]}))
    assert "banned" in json.dumps(out, default=str)

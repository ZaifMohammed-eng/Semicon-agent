"""Data models shared by the planner, the tools, the critic and the API."""
from __future__ import annotations

import re
from typing import Any, Literal, Optional, TypedDict

from pydantic import BaseModel, Field, field_validator

OXIDATION = {"Hf": 4, "Zr": 4, "Si": 4, "Ti": 4, "Ge": 4, "Al": 3, "Y": 3, "La": 3,
             "Gd": 3, "Ga": 3, "Sc": 3, "Sr": 2, "Ba": 2, "Mg": 2, "Ta": 5, "Nb": 5, "O": -2}


def host_metals(host: str) -> dict[str, float]:
    """'Hf0.5Zr0.5O2' -> {'Hf': 0.5, 'Zr': 0.5}; 'HfO2' -> {'Hf': 1.0}."""
    parts = re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", host)
    metals = {el: float(n) if n else 1.0 for el, n in parts if el != "O"}
    total = sum(metals.values())
    return {el: v / total for el, v in metals.items()}


class Candidate(BaseModel):
    host: str
    dopant: str = "none"
    dopant_fraction: float = Field(0.0, ge=0.0, lt=1.0)
    phase: Literal["cubic", "monoclinic"] = "cubic"
    precursors: list[str] = Field(default_factory=list)
    co_reactant: str = "H2O"
    deposition_temp_k: float = 573.15
    anneal_temp_k: float = 673.15
    rationale: str = ""

    @field_validator("dopant")
    @classmethod
    def _dopant(cls, v: str) -> str:
        return "none" if v.lower() in ("none", "", "undoped") else v

    @property
    def key(self) -> str:
        frac = 0.0 if self.dopant == "none" else self.dopant_fraction
        return f"{self.host}|{self.dopant}|{frac:.4f}|{self.phase}|{'+'.join(sorted(self.precursors))}"

    @property
    def chem_key(self) -> str:
        """Composition + phase only: what the physics depends on."""
        frac = 0.0 if self.dopant == "none" else self.dopant_fraction
        return f"{self.host}|{self.dopant}|{frac:.4f}|{self.phase}"

    @property
    def metals(self) -> list[str]:
        out = list(host_metals(self.host))
        if self.dopant != "none":
            out.append(self.dopant)
        return out


SpecStatus = Literal["pass", "fail", "unverified"]


class StageRecord(BaseModel):
    stage: str
    status: Literal["ok", "failed", "skipped", "error"]
    detail: str = ""
    seconds: float = 0.0
    core_hours: float = 0.0
    artifacts: dict[str, str] = Field(default_factory=dict)   # name -> sha256


class CandidateResult(BaseModel):
    candidate: Candidate
    metrics: dict[str, Any] = Field(default_factory=dict)
    specs: dict[str, SpecStatus] = Field(default_factory=dict)
    stages: list[StageRecord] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    approved_by_critic: bool = False
    workdir: Optional[str] = None


class DiscoveryState(TypedDict, total=False):
    run_id: str
    iteration: int
    max_iterations: int
    context: dict            # retrieved warnings, RAG snippets, KG facts
    feedback: str            # critic or engineer notes for the next plan
    proposed: list[dict]     # Candidate dicts for this iteration
    blocked: list[dict]      # guardrail rejections with reasons
    results: list[dict]      # CandidateResult dicts, all iterations
    approved: list[dict]     # CandidateResult dicts awaiting the fab gate
    decision: dict           # engineer decision payload
    status: str              # planning | simulating | awaiting_engineer | released | exhausted
    core_hours: float


def candidate_json_schema(design_space: dict, precursor_names: list[str], n: int) -> dict:
    """JSON schema for guided decoding: the LLM can only pick values inside the design space."""
    item = {
        "type": "object",
        "additionalProperties": False,
        "required": ["host", "dopant", "dopant_fraction", "phase", "precursors",
                     "co_reactant", "deposition_temp_k", "rationale"],
        "properties": {
            "host": {"type": "string", "enum": list(design_space["hosts"])},
            "dopant": {"type": "string", "enum": list(design_space["dopants"])},
            "dopant_fraction": {"type": "number", "enum": list(design_space["fractions"])},
            "phase": {"type": "string", "enum": list(design_space["phases"])},
            "precursors": {"type": "array", "items": {"type": "string", "enum": precursor_names},
                           "minItems": 1, "maxItems": 3},
            "co_reactant": {"type": "string", "enum": ["H2O", "O3"]},
            "deposition_temp_k": {"type": "number", "minimum": 373, "maximum": 1273},
            "rationale": {"type": "string", "maxLength": 400},
        },
    }
    return {"type": "object", "additionalProperties": False, "required": ["candidates"],
            "properties": {"candidates": {"type": "array", "items": item, "minItems": 1, "maxItems": n}}}

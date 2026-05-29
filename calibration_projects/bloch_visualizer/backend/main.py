"""FastAPI backend for the Bloch-sphere visualizer.

Start with:
    uvicorn main:app --reload --port 8000

Endpoints:
    POST /simulate   → run a pulse sequence for the given experiment
    GET  /health     → liveness check

Future extension point: add GET /ws/train WebSocket route here for streaming
RL training trajectories in real time (see plans/bloch_visualizer.md).
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from experiments import rabi as rabi_exp

app = FastAPI(title="Bloch Visualizer API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── request / response models ─────────────────────────────────────────────────

class PulseParams(BaseModel):
    omega_mhz: float = Field(10.0, description="Rabi frequency, MHz")     # MHz
    delta_mhz: float = Field(0.0, description="Detuning, MHz")            # MHz
    duration_ns: float = Field(50.0, description="Pulse duration, ns")    # ns
    phase_rad: float = Field(0.0, description="Drive phase, rad")          # rad


class SimulateRequest(BaseModel):
    experiment: str = Field("rabi", description="Experiment type")
    pulses: list[PulseParams] = Field(
        default_factory=lambda: [PulseParams()],
        description="Ordered list of pulse segments",
    )


class SegmentInfo(BaseModel):
    label: str
    color: str
    start: int   # index into trajectory
    end: int     # index into trajectory


class SimulateResponse(BaseModel):
    trajectory: list[list[float]]   # [[x, y, z], ...]
    t_ns: list[float]               # time axis, ns
    segments: list[SegmentInfo]


# ── routes ────────────────────────────────────────────────────────────────────

_EXPERIMENT_REGISTRY: dict[str, object] = {
    "rabi": rabi_exp,
    # "ramsey": ramsey_exp,   ← add here when implementing
    # "drag":   drag_exp,
}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest) -> SimulateResponse:
    exp = _EXPERIMENT_REGISTRY.get(req.experiment)
    if exp is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown experiment '{req.experiment}'. "
                   f"Available: {list(_EXPERIMENT_REGISTRY)}",
        )

    pulses_dicts = [p.model_dump() for p in req.pulses]
    result = exp.simulate(pulses_dicts)

    return SimulateResponse(
        trajectory=result["trajectory"],
        t_ns=result["t_ns"],
        segments=[SegmentInfo(**s) for s in result["segments"]],
    )

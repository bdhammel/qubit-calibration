# Bloch Sphere Visualizer

Interactive 3D Bloch sphere showing how physical pulse parameters rotate a qubit state.
Unlike gate-level tools (e.g. Q-CTRL Black Opal), this works directly with the rotating-frame
Hamiltonian, letting you see the effect of drive amplitude, detuning, and phase.

## Running

**Terminal 1 — backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

**Terminal 2 — frontend:**
```bash
cd frontend
npm install
npm run dev
# open http://localhost:5173
```

## How it works

Each pulse tile sets four physical parameters:

| Parameter | Symbol | Unit | Description |
|---|---|---|---|
| Rabi frequency | Ω | MHz | Drive amplitude → rotation speed |
| Detuning | Δ | MHz | ω_drive − ω_qubit → tilts rotation axis toward z |
| Duration | t | ns | How long the pulse is applied |
| Phase | φ | rad | Selects rotation axis in equatorial plane |

The backend integrates the rotating-frame Schrödinger equation with RK4 (dt=0.1 ns) and
returns Bloch vector trajectory as JSON. The frontend renders it with Three.js via React
Three Fiber.

**Key physics:**
- Δ=0, φ=0 → rotation around x-axis. Ω·t = π → |0⟩ to |1⟩ (π-pulse / X gate)
- Δ≠0 → rotation axis tilts toward z; qubit never fully reaches |1⟩
- Multiple pulses chain in sequence; the state carries forward between them

---

## Experiment catalog

### ✅ Rabi Oscillation (implemented)
**Purpose:** Calibrate the π-pulse amplitude.

Set Δ=0 and sweep Ω·t from 0 to 2π. The Bloch vector traces a great circle from |0⟩ to
|1⟩ and back. Finding the Ω·t=π condition gives you the X-gate amplitude. Adding detuning
Δ shows why frequency calibration matters (trajectory no longer reaches the south pole).

**Key insight:** generalised Rabi frequency Ω_eff = √(Ω² + Δ²); maximum P(|1⟩) = Ω²/Ω_eff².

---

### Ramsey Spectroscopy (planned — `backend/experiments/ramsey.py`)
**Purpose:** Measure the qubit transition frequency (calibrate Δ).

Sequence: π/2 pulse → free precession gap (τ) → π/2 pulse.
During τ, the Bloch vector precesses around z at rate Δ. Sweeping τ yields a sinusoidal
signal P(|1⟩) = ½(1 + cos(Δ·τ)) whose frequency directly reveals the detuning.

Adding T2* dephasing shows how the fringe contrast decays exponentially.

---

### DRAG Calibration (planned — `backend/experiments/drag.py`)
**Purpose:** Suppress leakage to the |2⟩ state in weakly-anharmonic qubits (transmon).

The DRAG technique adds a quadrature (Q) component proportional to dI/dt to the in-phase
(I) drive. This shifts the effective drive frequency away from the |1⟩→|2⟩ transition.

The visualisation would show:
- I(t) and Q(t) pulse shapes side by side
- Bloch sphere trajectory with and without DRAG
- The DRAG parameter β and how it affects leakage

Connects to: `calibration_projects/drag_calibration_env/physics.py`

---

### Other planned experiments

| Experiment | What it measures | Key sequence |
|---|---|---|
| **AllXY** | Systematic gate errors (over/under-rotation, phase offset) | 21 two-pulse combinations, all should give known final states |
| **Spin Echo (Hahn)** | T2 (not T2*): refocuses static inhomogeneity | π/2 → τ → π → τ → π/2 |
| **AC Stark shift** | Off-resonant drive shifts qubit frequency | off-resonant pulse → Ramsey readout |

---

## Adding a new experiment

1. **Backend:** create `backend/experiments/foo.py` with a `simulate(pulses: list[dict]) -> dict`
   function returning `{trajectory, t_ns, segments}`. See `experiments/rabi.py` as template.

2. **Register:** add `"foo": foo_exp` to `_EXPERIMENT_REGISTRY` in `backend/main.py`.

3. **Frontend tab:** add a tab button in `frontend/src/App.jsx` and pass `experiment="foo"`
   to the API call in `api.js`.

4. **Experiment-specific UI:** if the experiment needs extra parameters beyond the shared
   pulse sliders, add an `ExperimentPanel` component alongside `PulseEditor`.

### Future: real-time RL training visualization

The FastAPI backend is structured to support a future `GET /ws/train` WebSocket route for
streaming RL agent episode data in real time (e.g. PPO calibration from
`calibration_projects/drag_calibration_env/04_ppo_training.py`). Just add the route to
`backend/main.py` — no frontend refactoring required.

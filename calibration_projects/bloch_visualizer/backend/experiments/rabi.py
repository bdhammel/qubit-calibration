"""Rabi oscillation experiment.

Each pulse in the sequence is a constant-amplitude, constant-frequency drive.
The state is integrated forward and the resulting Bloch-sphere trajectory
is returned for each segment.

Planned experiments (not yet implemented):
    - Ramsey spectroscopy  (see ../experiments/ramsey.py when added)
    - DRAG calibration     (see ../experiments/drag.py when added)
"""

from __future__ import annotations

import numpy as np

from bloch import integrate_pulse

# palette shared with the frontend (keep in sync with frontend/src/store.js)
_SEGMENT_COLORS = [
    "#4fc3f7",  # light blue
    "#f48fb1",  # pink
    "#a5d6a7",  # green
    "#ffe082",  # amber
    "#ce93d8",  # purple
]


def simulate(pulses: list[dict]) -> dict:
    """Run Rabi simulation for a sequence of pulse segments.

    Args:
        pulses: list of dicts with keys:
            omega_mhz   : Rabi frequency, MHz
            delta_mhz   : detuning, MHz
            duration_ns : pulse duration, ns
            phase_rad   : drive phase, rad

    Returns:
        {
            "trajectory": [[x, y, z], ...],
            "t_ns": [t0, t1, ...],
            "segments": [{"label", "color", "start", "end"}, ...],
        }
    """
    # initial state: |0⟩ = [α_re=1, α_im=0, β_re=0, β_im=0]
    state = np.array([1.0, 0.0, 0.0, 0.0])

    all_bloch: list[list[float]] = []
    all_times: list[float] = []
    segments: list[dict] = []
    time_offset = 0.0

    for i, pulse in enumerate(pulses):
        start_idx = len(all_bloch)

        state, bvecs, times = integrate_pulse(
            state,
            omega_mhz=pulse["omega_mhz"],
            delta_mhz=pulse["delta_mhz"],
            duration_ns=pulse["duration_ns"],
            phase_rad=pulse["phase_rad"],
        )

        # drop the first point of each segment after the first to avoid duplicates
        if i == 0:
            all_bloch.extend(bvecs)
            all_times.extend(t + time_offset for t in times)
        else:
            all_bloch.extend(bvecs[1:])
            all_times.extend(t + time_offset for t in times[1:])

        end_idx = len(all_bloch) - 1
        time_offset += pulse["duration_ns"]

        segments.append(
            {
                "label": f"Pulse {i + 1}",
                "color": _SEGMENT_COLORS[i % len(_SEGMENT_COLORS)],
                "start": start_idx,
                "end": end_idx,
            }
        )

    return {
        "trajectory": all_bloch,
        "t_ns": all_times,
        "segments": segments,
    }

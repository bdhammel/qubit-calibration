"""Calibration environments for noisy quantum control.

Convention: user-facing frequencies in GHz, times in seconds. Internally,
Hamiltonians are built in angular frequency (rad/s); ``Signal.carrier_freq``
and the RWA cutoff are passed in Hz.

Top-level entry point configures JAX (x64 on CPU) BEFORE qiskit_dynamics
is imported anywhere downstream. Any module that uses qiskit_dynamics
must be imported through this package (``calibration_envs.*``) or
``import calibration_envs`` must run first.
"""

from __future__ import annotations

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_platform_name", "cpu")

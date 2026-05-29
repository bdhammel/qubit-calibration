"""Rabi envelope shape, area, and JAX-traceability."""

from __future__ import annotations

import calibration_envs  # noqa: F401  — must import first to configure JAX
import jax
import jax.numpy as jnp
import pytest
from calibration_envs.rabi.pulses import make_rabi_envelope


def _integrate(env_fn, dur: float, n: int = 2001) -> float:
    ts = jnp.linspace(0.0, dur, n)
    vs = jax.vmap(env_fn)(ts).real
    return float(jnp.trapezoid(vs, ts))


def test_boxcar_area_equals_amp_times_duration() -> None:
    amp = 0.25
    dur = 40e-9  # s
    env = make_rabi_envelope(amp=amp, duration_seconds=dur, ramp_seconds=0.0)
    area = _integrate(env, dur)
    assert area == pytest.approx(amp * dur, rel=1e-6)


def test_ramped_envelope_endpoints_and_plateau() -> None:
    amp = 0.2
    dur = 50e-9
    ramp = 2e-9
    env = make_rabi_envelope(amp=amp, duration_seconds=dur, ramp_seconds=ramp)

    # exactly 0 at the seams t=0 and t=dur
    assert float(env(jnp.asarray(0.0)).real) == pytest.approx(0.0, abs=1e-12)
    assert float(env(jnp.asarray(dur)).real) == pytest.approx(0.0, abs=1e-12)
    # exactly amp at the plateau edges t=ramp and t=dur-ramp
    assert float(env(jnp.asarray(ramp)).real) == pytest.approx(amp, rel=1e-9)
    assert float(env(jnp.asarray(dur - ramp)).real) == pytest.approx(amp, rel=1e-9)
    # equal to amp in the middle of the plateau
    assert float(env(jnp.asarray(dur / 2)).real) == pytest.approx(amp, rel=1e-9)


def test_ramped_envelope_area_is_amp_times_effective_duration() -> None:
    """sin^2 ramps contribute area ``amp*ramp/2`` each (half the rectangular
    area); two ramps + plateau gives total area amp*(dur - ramp)."""
    amp = 0.2
    dur = 50e-9
    ramp = 5e-9
    env = make_rabi_envelope(amp=amp, duration_seconds=dur, ramp_seconds=ramp)
    area = _integrate(env, dur, n=4001)
    expected = amp * (dur - ramp)
    assert area == pytest.approx(expected, rel=1e-3)


def test_envelope_is_jax_jittable() -> None:
    amp = 0.1
    dur = 50e-9
    env = make_rabi_envelope(amp=amp, duration_seconds=dur, ramp_seconds=2e-9)
    jitted = jax.jit(env)
    val = jitted(jnp.asarray(25e-9))
    # plateau value, should be ~ amp
    assert float(val.real) == pytest.approx(amp, rel=1e-9)

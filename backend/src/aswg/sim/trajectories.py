"""Generadores de trayectorias sintéticas (marco ENU, observador en el origen)."""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid

from aswg.adsb.trajectory import Trajectory


def kinematic_track(
    t: np.ndarray,
    p0: tuple[float, float, float],
    speed0: float,
    heading0_deg: float,
    turn_rate_deg_s: float = 0.0,
    accel: float = 0.0,
    climb_rate: float = 0.0,
    t_ref: float | None = None,
) -> np.ndarray:
    """Posición (N, 3) de un avión con velocidad, rumbo y ascenso en evolución.

    heading: 0° = Norte (+y), 90° = Este (+x). Integración por trapecio.
    En `t_ref` (por defecto t[0]) la posición es `p0`, el rumbo `heading0_deg` y la velocidad
    `speed0`; hacia atrás y hacia delante evoluciona con turn_rate/accel. `t_ref` debe estar en [t[0], t[-1]].
    """
    t = np.asarray(t, dtype=float)
    t_ref = float(t[0]) if t_ref is None else float(t_ref)
    if not (t[0] <= t_ref <= t[-1]):
        raise ValueError("t_ref fuera del rango de t")
    tau = t - t_ref
    speed = speed0 + accel * tau
    heading = np.deg2rad(heading0_deg + turn_rate_deg_s * tau)
    cx = cumulative_trapezoid(speed * np.sin(heading), t, initial=0.0)
    cy = cumulative_trapezoid(speed * np.cos(heading), t, initial=0.0)
    x = p0[0] + cx - np.interp(t_ref, t, cx)
    y = p0[1] + cy - np.interp(t_ref, t, cy)
    z = p0[2] + climb_rate * tau
    return np.column_stack([x, y, z])


def straight_pass(
    speed: float,
    altitude: float,
    lateral_offset: float = 0.0,
    t0: float = -120.0,
    t1: float = 120.0,
    rate_hz: float = 1.0,
    pos_noise_m: float = 0.0,
    seed: int = 0,
    t_center: float = 0.0,
) -> Trajectory:
    """Pasada recta hacia el Este. CPA de emisión en `t_center` (t0/t1 son relativos a él)."""
    t = t_center + np.arange(t0, t1 + 1e-9, 1.0 / rate_hz)
    pos = np.column_stack(
        [speed * (t - t_center), np.full_like(t, lateral_offset), np.full_like(t, altitude)]
    )
    if pos_noise_m > 0:
        pos = pos + np.random.default_rng(seed).normal(0.0, pos_noise_m, pos.shape)
    return Trajectory(t, pos)


def maneuvering_pass(
    speed: float,
    altitude: float,
    lateral_offset: float = 0.0,
    turn_rate_deg_s: float = 0.1,
    accel: float = 0.05,
    t0: float = -120.0,
    t1: float = 120.0,
    rate_hz: float = 1.0,
    pos_noise_m: float = 0.0,
    seed: int = 0,
    t_center: float = 0.0,
) -> Trajectory:
    """Pasada con viraje y aceleración constantes, centrada en `t_center`.

    En t_center el avión está sobre (0, lateral_offset, altitude) rumbo Este a `speed`.
    Con viraje, el CPA real se desplaza algo de t_center (ver `true_cpa`).
    """
    t = t_center + np.arange(t0, t1 + 1e-9, 1.0 / rate_hz)
    pos = kinematic_track(
        t, (0.0, lateral_offset, altitude), speed, 90.0, turn_rate_deg_s, accel, t_ref=t_center
    )
    if pos_noise_m > 0:
        pos = pos + np.random.default_rng(seed).normal(0.0, pos_noise_m, pos.shape)
    return Trajectory(t, pos)


def true_cpa(traj: Trajectory, observer: np.ndarray, c: float = 343.0) -> dict[str, float]:
    """CPA verdadero numérico: distancia mínima, instante de emisión, instante oído y velocidad."""
    te = np.arange(traj.t_min, traj.t_max, 0.01)
    r = np.linalg.norm(traj.position(te) - np.asarray(observer, float), axis=1)
    i = int(np.argmin(r))
    return {
        "d_cpa": float(r[i]),
        "t_emit": float(te[i]),
        "t_cpa": float(te[i] + r[i] / c),
        "speed": float(np.linalg.norm(traj.velocity(te[i : i + 1])[0])),
    }

"""Modelo directo de la curva Doppler para un observador estático.

Punto crítico (ver docs/reference/ejemplo_metodologia.txt): la frecuencia oída en t_obs
depende de la velocidad radial en el instante de EMISIÓN, no en t_obs. Resolvemos
t_e + |p(t_e) - o| / c = t_obs por iteración de punto fijo (converge rápido: v/c < ~0.3).
"""
from __future__ import annotations

import numpy as np

from aswg.adsb.trajectory import Trajectory
from aswg.constants import SPEED_OF_SOUND


def emission_times(
    t_obs: np.ndarray,
    traj: Trajectory,
    observer: np.ndarray,
    c: float = SPEED_OF_SOUND,
    iters: int = 6,
    wind: np.ndarray | None = None,
    lapse: float = 0.0,
) -> np.ndarray:
    """Tiempo de emisión (retardado) para cada instante de recepción t_obs.

`lapse` (m/s por m de altura sobre el observador; 0 = sonido homogéneo): la velocidad del sonido baja con la altura; el retardo usa la
    velocidad MEDIA del trayecto, c − lapse·h/2, con h la altura de la fuente sobre el observador (D-039).

    `wind` (3,) opcional: viento uniforme en m/s (ENU). A primer orden el sonido viaja a c_eff = c + w·n
    (n = dirección fuente→observador), tanto en el retardo como en el Doppler (D-023). El modelo de
    búsqueda NO lo usa; sirve para sintetizar audio con viento y medir la sensibilidad.
    """
    t_obs = np.asarray(t_obs, dtype=float)
    t_e = t_obs.copy()
    w = None if wind is None else np.asarray(wind, dtype=float)
    for _ in range(iters):
        d = traj.position(t_e) - observer
        r = np.linalg.norm(d, axis=1)
        c_path = c if not lapse else c - lapse * np.clip(d[:, 2], 0.0, None) / 2.0
        c_eff = c_path if w is None else c_path + (-d / r[:, None]) @ w
        t_e = t_obs - r / c_eff
    return t_e


def doppler_curve(
    t_obs: np.ndarray,
    traj: Trajectory,
    observer: np.ndarray,
    f0: float,
    c: float = SPEED_OF_SOUND,
    iters: int = 6,
    lapse: float = 0.0,
) -> np.ndarray:
    """Frecuencia oída f(t_obs) con tiempo de emisión retardado (modelo correcto). Con `lapse`, el Doppler usa la velocidad del sonido a la
    altura de la fuente (c − lapse·h): por teoría de rayos dτ/dt_e = v·u / c_fuente."""
    observer = np.asarray(observer, dtype=float)
    t_e = emission_times(t_obs, traj, observer, c, iters, lapse=lapse)
    d = traj.position(t_e) - observer
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    v_r = np.einsum("ij,ij->i", traj.velocity(t_e), u)  # > 0: el avión se aleja
    c_src = c if not lapse else c - lapse * np.clip(d[:, 2], 0.0, None)
    return f0 / (1.0 + v_r / c_src)


def doppler_curve_naive(
    t_obs: np.ndarray,
    traj: Trajectory,
    observer: np.ndarray,
    f0: float,
    c: float = SPEED_OF_SOUND,
) -> np.ndarray:
    """Modelo INCORRECTO (velocidad radial en t_obs). Solo para tests/comparación."""
    observer = np.asarray(observer, dtype=float)
    d = traj.position(t_obs) - observer
    u = d / np.linalg.norm(d, axis=1, keepdims=True)
    v_r = np.einsum("ij,ij->i", traj.velocity(t_obs), u)
    return f0 / (1.0 + v_r / c)

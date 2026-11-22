"""Suavizado Kalman-RTS de trazas ADS-B (modelo de jerk blanco, 3 ejes independientes).

Interpolar pasando EXACTAMENTE por posiciones ruidosas mete quiebros en la velocidad (error de ~Δp/h
entre muestras), y esa velocidad es justo lo que mide el Doppler. Aquí se estima posición y velocidad
coherentes combinando posición medida (σ_pos) y, si existe, velocidad medida gs/track/vrate (σ_vel).
"""
from __future__ import annotations

import numpy as np


def rts_smooth(
    t: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray | None = None,
    sigma_pos: float = 5.0,
    sigma_vel: float = 1.0,
    jerk: float = 0.1,
    robust: bool = True,
    huber_k: float = 2.5,
    passes: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (pos_suave, vel_suave) en las muestras. `jerk` = σ del jerk (m/s³): cuánto puede
    cambiar la aceleración (maniobras); mayor = sigue más a los datos, menor = más suave.

    Con `robust` (por defecto) se reponderan las medidas atípicas (Huber, IRLS): tras cada pasada se
    infla la varianza de las muestras cuyo residuo supera `huber_k`·σ. En ADS-B real el error de posición
    tiene colas pesadas (p50 4 m, p99 23 m): sin esto un atípico arrastra la velocidad vecina.
    """
    t = np.asarray(t, float)
    pos = np.asarray(pos, float)
    n = t.size
    sp = np.full(n, float(sigma_pos))
    sv = np.full(n, float(sigma_vel))
    ps, vs = _rts_core(t, pos, vel, sp, sv, jerk)
    if robust:
        for _ in range(max(passes - 1, 0)):
            rp = np.linalg.norm(pos - ps, axis=1) / (sigma_pos * np.sqrt(3.0))
            sp = sigma_pos * np.sqrt(np.maximum(1.0, rp / huber_k))
            if vel is not None:
                v = np.asarray(vel, float)
                rv = np.linalg.norm(np.where(np.isfinite(v), v - vs, 0.0), axis=1) / (sigma_vel * np.sqrt(3.0))
                sv = sigma_vel * np.sqrt(np.maximum(1.0, rv / huber_k))
            ps, vs = _rts_core(t, pos, vel, sp, sv, jerk)
    return ps, vs


def _rts_core(
    t: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray | None,
    sigma_pos: np.ndarray,
    sigma_vel: np.ndarray,
    jerk: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Kalman + RTS con σ de medida por muestra (arrays de longitud n)."""
    t = np.asarray(t, float)
    pos = np.asarray(pos, float)
    n = t.size
    has_v = np.zeros(n, bool) if vel is None else np.isfinite(np.asarray(vel, float)).all(axis=1)
    v = None if vel is None else np.asarray(vel, float)
    q = jerk**2
    eye = np.eye(3)

    x_f = np.zeros((n, 3, 3))  # [muestra, eje, estado (p, v, a)]
    p_f = np.zeros((n, 3, 3))
    x_p = np.zeros((n, 3, 3))
    p_p = np.zeros((n, 3, 3))
    fs = np.zeros((n, 3, 3))

    x = np.zeros((3, 3))
    x[:, 0] = pos[0]
    if has_v[0]:
        x[:, 1] = v[0]
    else:
        x[:, 1] = (pos[1] - pos[0]) / max(t[1] - t[0], 1e-6)
    p = np.diag([sigma_pos[0] ** 2, (sigma_vel[0] if has_v[0] else 30.0) ** 2, 1.0])

    for k in range(n):
        if k > 0:
            dt = t[k] - t[k - 1]
            f = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
            qm = q * np.array(
                [[dt**5 / 20, dt**4 / 8, dt**3 / 6], [dt**4 / 8, dt**3 / 3, dt**2 / 2], [dt**3 / 6, dt**2 / 2, dt]]
            )
            x = x @ f.T
            p = f @ p @ f.T + qm
            fs[k] = f
            x_p[k], p_p[k] = x, p
        if has_v[k]:
            h = np.array([[1.0, 0, 0], [0, 1.0, 0]])
            r = np.diag([sigma_pos[k] ** 2, sigma_vel[k] ** 2])
            z = np.stack([pos[k], v[k]], axis=1)  # (eje, 2)
        else:
            h = np.array([[1.0, 0, 0]])
            r = np.array([[sigma_pos[k] ** 2]])
            z = pos[k][:, None]
        s = h @ p @ h.T + r
        kg = p @ h.T @ np.linalg.inv(s)
        x = x + (z - x @ h.T) @ kg.T
        p = (eye - kg @ h) @ p
        x_f[k], p_f[k] = x, p
        if k == 0:
            x_p[0], p_p[0] = x_f[0], p_f[0]

    x_s = x_f.copy()
    for k in range(n - 2, -1, -1):
        c = p_f[k] @ fs[k + 1].T @ np.linalg.inv(p_p[k + 1])
        x_s[k] = x_f[k] + (x_s[k + 1] - x_p[k + 1]) @ c.T
    return x_s[:, :, 0], x_s[:, :, 1]

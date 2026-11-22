"""CPA (punto de máximo acercamiento) de un vuelo respecto a muchos observadores, vectorizado."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aswg.adsb.trajectory import Trajectory
from aswg.constants import SPEED_OF_SOUND


@dataclass
class CpaPoints:
    d_cpa: np.ndarray  # (G,) distancia oblicua mínima (m)
    t_emit: np.ndarray  # (G,) instante de emisión del CPA (base de tiempo de la trayectoria)
    t_cpa: np.ndarray  # (G,) instante en que el observador OYE el CPA = t_emit + d_cpa / c
    speed: np.ndarray  # (G,) módulo de la velocidad 3D en el CPA (m/s)
    valid: np.ndarray  # (G,) bool: CPA interior a la trayectoria (no en un extremo)


def cpa_points(
    traj: Trajectory,
    observers: np.ndarray,
    c: float = SPEED_OF_SOUND,
    dt: float = 0.5,
    chunk: int = 1500,
    t_hint: float | None = None,
    t_half: float = 120.0,
) -> CpaPoints:
    """Muestrea la trayectoria cada `dt` s y refina el mínimo con parábola sobre d².

    Con `t_hint` (instante OÍDO aproximado del CPA) solo se muestrea [t_hint − t_half, t_hint + t_half]: mucho
    más barato al refinar cerca de un CPA ya conocido; si el mínimo cae en el borde de la ventana, `valid` es False.
    """
    obs = np.atleast_2d(np.asarray(observers, dtype=float))
    lo, hi = traj.t_min, traj.t_max
    if t_hint is not None:
        lo, hi = max(lo, t_hint - t_half), min(hi, t_hint + t_half)
    ts = np.arange(lo, hi + 1e-9, dt)
    if ts.size < 3:
        if t_hint is not None:
            n0 = obs.shape[0]
            return CpaPoints(np.full(n0, np.inf), np.zeros(n0), np.zeros(n0), np.zeros(n0), np.zeros(n0, dtype=bool))
        raise ValueError("trayectoria demasiado corta")
    pos = traj.position(ts)
    p0 = pos.mean(axis=0)  # centrar: evita cancelación numérica en d²
    pos = pos - p0
    o = obs - p0
    p2 = np.einsum("ij,ij->i", pos, pos)
    n, m = o.shape[0], ts.size
    d_cpa, t_emit, valid = np.empty(n), np.empty(n), np.empty(n, dtype=bool)
    for s in range(0, n, chunk):
        oc = o[s : s + chunk]
        d2 = np.einsum("ij,ij->i", oc, oc)[:, None] - 2.0 * (oc @ pos.T) + p2[None, :]
        k = d2.argmin(axis=1)
        ok = (k >= 1) & (k <= m - 2)
        kk = np.clip(k, 1, m - 2)
        rows = np.arange(oc.shape[0])
        a, b, cc = d2[rows, kk - 1], d2[rows, kk], d2[rows, kk + 1]
        den = a - 2.0 * b + cc
        safe = den > 1e-9
        den_s = np.where(safe, den, 1.0)
        delta = np.clip(np.where(safe, 0.5 * (a - cc) / den_s, 0.0), -1.0, 1.0)
        dmin2 = np.where(safe, b - (cc - a) ** 2 / (8.0 * den_s), b)
        sl = slice(s, s + oc.shape[0])
        d_cpa[sl] = np.sqrt(np.maximum(dmin2, 0.0))
        t_emit[sl] = ts[kk] + delta * dt
        valid[sl] = ok
    t_emit_c = np.clip(t_emit, traj.t_min, traj.t_max)
    speed = np.linalg.norm(traj.velocity(t_emit_c), axis=1)
    return CpaPoints(d_cpa, t_emit, t_emit + d_cpa / c, speed, valid)

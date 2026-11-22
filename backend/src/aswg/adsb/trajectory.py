"""Trayectoria de un vuelo interpolada a partir de muestras ADS-B (~1 Hz)."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline


class Trajectory:
    """Posición y velocidad continuas de un avión en un marco ENU local (metros).

    t   : (N,) segundos, estrictamente creciente (p. ej. UTC epoch o relativo).
    pos : (N, 3) posición ENU en metros. La altura debe estar en la MISMA referencia
          que el DEM usado (ver docs/DECISIONS.md, D-004: elipsoide vs geoide).
    """

    def __init__(self, t: np.ndarray, pos: np.ndarray, vel: np.ndarray | None = None) -> None:
        """`vel` (N, 3) opcional: velocidades medidas (ADS-B gs/track/vrate). Si se da, la
        interpolación es Hermite cúbica (usa posición Y velocidad en cada muestra), mucho menos
        sensible al ruido de posición con muestreo disperso. Filas con NaN se rellenan por diferencias finitas.
        """
        t = np.asarray(t, dtype=float)
        pos = np.asarray(pos, dtype=float)
        if t.ndim != 1 or pos.shape != (t.size, 3):
            raise ValueError("t debe ser (N,) y pos (N, 3)")
        if t.size < 4 or np.any(np.diff(t) <= 0):
            raise ValueError("se necesitan >= 4 muestras con t estrictamente creciente")
        if vel is None:
            self._spline = CubicSpline(t, pos, axis=0)
        else:
            vel = np.array(vel, dtype=float)
            if vel.shape != pos.shape:
                raise ValueError("vel debe tener la forma de pos")
            bad = ~np.isfinite(vel).all(axis=1)
            if bad.any():
                vel[bad] = np.gradient(pos, t, axis=0)[bad]
            self._spline = CubicHermiteSpline(t, pos, vel)
        self.has_velocity = vel is not None
        self._dspline = self._spline.derivative()
        self.t_min, self.t_max = float(t[0]), float(t[-1])

    def position(self, t: np.ndarray) -> np.ndarray:
        return self._spline(np.asarray(t, dtype=float))

    def velocity(self, t: np.ndarray) -> np.ndarray:
        return self._dspline(np.asarray(t, dtype=float))

    def shifted(self, dt: float) -> "Trajectory":
        """Copia con el tiempo desplazado `dt` s (p. ej. epoch -> tiempo de grabación)."""
        knots = self._spline.x
        return Trajectory(knots + dt, self.position(knots), self.velocity(knots))

    @classmethod
    def smoothed(
        cls,
        t: np.ndarray,
        pos: np.ndarray,
        vel: np.ndarray | None = None,
        sigma_pos: float = 5.0,
        sigma_vel: float = 1.0,
        jerk: float = 0.1,
        robust: bool = True,
    ) -> "Trajectory":
        """Trayectoria Hermite sobre estados suavizados (Kalman-RTS robusto) de posición y velocidad."""
        from aswg.adsb.smoothing import rts_smooth

        ps, vs = rts_smooth(t, pos, vel, sigma_pos, sigma_vel, jerk, robust=robust)
        return cls(t, ps, vs)

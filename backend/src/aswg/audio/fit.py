"""Ajuste paramétrico de una curva Doppler medida (modelo rectilíneo, velocidad constante).

Parámetros: f0 (frecuencia propia, Hz), v (m/s), d_cpa (distancia oblicua mínima, m),
t_cpa (instante en que el observador OYE el CPA, s; es decir CPA retardado).
El avión real no es lineal: usar `FitResult.ranges(inflate=...)` con margen generoso
(ver docs/reference/ejemplo_metodologia.txt: "rango generoso de velocidad").
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from aswg.constants import SPEED_OF_SOUND

PARAMS = ("f0", "v", "d_cpa", "t_cpa")


def linear_doppler(
    t: np.ndarray, f0: float, v: float, d_cpa: float, t_cpa: float, c: float = SPEED_OF_SOUND
) -> np.ndarray:
    """f(t) oída para pasada recta a velocidad constante, forma cerrada con tiempo retardado.

    Con u = t - t_cpa, a = c*u + d y tau = t_e - t_e0 (tiempo de emisión respecto al CPA emitido):
    (c² - v²) tau² - 2 a c tau + (a² - d²) = 0  ->  tau = (a c - sqrt(a² v² + (c² - v²) d²)) / (c² - v²).
    """
    u = np.asarray(t, dtype=float) - t_cpa
    a = c * u + d_cpa
    k = c * c - v * v
    tau = (a * c - np.sqrt(a * a * v * v + k * d_cpa * d_cpa)) / k
    r = np.sqrt(d_cpa * d_cpa + v * v * tau * tau)
    v_r = v * v * tau / r  # > 0: se aleja
    return f0 / (1.0 + v_r / c)


@dataclass
class FitResult:
    params: dict[str, float]
    sigma: dict[str, float]
    rms_hz: float
    n_points: int
    success: bool
    bounds: dict[str, tuple[float, float]]

    def ranges(self, k: float = 3.0, inflate: float = 1.0) -> dict[str, tuple[float, float]]:
        """Intervalo [p - k*inflate*sigma, p + k*inflate*sigma] recortado a los límites del ajuste."""
        out = {}
        for name in PARAMS:
            lo_b, hi_b = self.bounds[name]
            half = k * inflate * self.sigma[name]
            out[name] = (max(lo_b, self.params[name] - half), min(hi_b, self.params[name] + half))
        return out


def fit_doppler(
    t: np.ndarray,
    f: np.ndarray,
    c: float = SPEED_OF_SOUND,
    weights: np.ndarray | None = None,
    f_scale_hz: float = 1.0,
    meas_sigma_hz: float = 0.5,
) -> FitResult:
    """Ajusta (f0, v, d_cpa, t_cpa) a puntos (t, f) con multi-arranque y pérdida robusta.

    `meas_sigma_hz` es un suelo para el error de medida (cuantización del espectrograma y
    errores correlados del ridge): evita sigmas ridículamente pequeños cuando el ajuste es
    casi perfecto. Usar ~ ancho de bin / 2.
    """
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    w = np.ones_like(f) if weights is None else np.asarray(weights, dtype=float)
    ok = np.isfinite(t) & np.isfinite(f) & np.isfinite(w) & (w > 0)
    t, f, w = t[ok], f[ok], w[ok]
    if t.size < 8:
        raise ValueError("se necesitan >= 8 puntos válidos")
    order = np.argsort(t)
    t, f, w = t[order], f[order], w[order]

    f_hi, f_lo = np.percentile(f, 95), np.percentile(f, 5)
    f0_init = 2.0 * f_hi * f_lo / (f_hi + f_lo)  # media armónica: f0 en el límite lejano
    v_init = float(np.clip(c * (f_hi - f_lo) / (f_hi + f_lo), 20.0, 0.9 * c))
    below = np.nonzero(f < f0_init)[0]
    t_init = float(t[below[0]]) if below.size else float(np.median(t))

    bounds = {
        "f0": (0.5 * f_lo, 1.5 * f_hi),
        "v": (10.0, 0.9 * c),
        "d_cpa": (10.0, 20000.0),
        "t_cpa": (float(t.min()) - 30.0, float(t.max()) + 30.0),
    }
    lo = [bounds[p][0] for p in PARAMS]
    hi = [bounds[p][1] for p in PARAMS]

    def residuals(x: np.ndarray) -> np.ndarray:
        return w * (linear_doppler(t, x[0], x[1], x[2], x[3], c) - f)

    best = None
    for vs in (0.8, 1.0, 1.25):
        for d_init in (100.0, 300.0, 1000.0, 3000.0):
            x0 = np.array([f0_init, np.clip(vs * v_init, lo[1] * 1.01, hi[1] * 0.99), d_init, t_init])
            sol = least_squares(
                residuals, x0, bounds=(lo, hi), loss="soft_l1", f_scale=f_scale_hz,
                x_scale=[10.0, 20.0, max(d_init, 100.0), 5.0],
            )
            if best is None or sol.cost < best.cost:
                best = sol

    res = best.fun
    dof = max(t.size - len(PARAMS), 1)
    s2 = max(float(np.sum(res**2) / dof), meas_sigma_hz**2)
    try:
        cov = np.linalg.pinv(best.jac.T @ best.jac) * s2
        sig = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    except np.linalg.LinAlgError:
        sig = np.full(len(PARAMS), np.inf)
    r_raw = linear_doppler(t, best.x[0], best.x[1], best.x[2], best.x[3], c) - f  # Hz, sin ponderar
    return FitResult(
        params=dict(zip(PARAMS, map(float, best.x))),
        sigma=dict(zip(PARAMS, map(float, sig))),
        rms_hz=float(np.sqrt(np.sum(w * r_raw**2) / np.sum(w))),  # rms en Hz ponderado por w (antes salía en unidades ponderadas)
        n_points=int(t.size),
        success=bool(best.success),
        bounds=bounds,
    )

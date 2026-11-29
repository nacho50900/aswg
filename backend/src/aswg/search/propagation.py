"""Propagación en una atmósfera estratificada con viento (D-042): retardo y factor Doppler por (fuente, observador).

Aproximación de rayo casi recto con velocidad efectiva c_eff = c(h) + w(h)·n (n: de la fuente al observador; solo viento horizontal):
  * RETARDO: τ = r · media_k(1 / c_eff(h_k)) sobre K puntos de la cuerda: el sonido va más rápido a medida que baja (aire más cálido),
    y la componente del viento a lo largo del camino cambia con la altura. Exacto al segundo orden en la curvatura del rayo.
  * DOPPLER (teoría de rayos, ω conservada a lo largo del rayo en un medio estacionario): g = 1/(1 + v·u_rayo/c_eff,fuente + (w·v_perp)/c_eff,fuente²),
    con la velocidad del sonido y el viento en la FUENTE y la dirección del rayo EN LA FUENTE: el rayo se curva hacia donde c_eff es menor, así que
    sale más inclinado que la cuerda en δ = (dc_eff/dz)·r/(2·c) (≈ 1.6° para 679 m de altura y 4.8 km de distancia con 6.5 K/km).
Sin gradiente ni viento reduce a g = 1/(1 + v_r/c) y τ = r/c. Validado frente a un trazador de rayos independiente en tests/test_auto.py.
"""
from __future__ import annotations

import numpy as np

from aswg.atmosphere import AtmosphereProfile

_ZHAT = np.array([0.0, 0.0, 1.0])


def stratified_terms(P: np.ndarray, V: np.ndarray, xo: np.ndarray, atmos: AtmosphereProfile, k_quad: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """(τ, g) para fuentes en P (..., 3) con velocidad V (..., 3) y observador xo (..., 3) (broadcast). Alturas sobre el observador."""
    d = P - xo
    r = np.linalg.norm(d, axis=-1)
    u = d / r[..., None]  # observador → fuente
    s = (np.arange(k_quad) + 0.5) / k_quad
    hk = s * d[..., 2:3]
    ck = atmos.c_at(hk)
    uk, vk = atmos.wind_at(hk)
    ceff_k = ck - (uk * u[..., 0:1] + vk * u[..., 1:2])
    tau = r * np.mean(1.0 / ceff_k, axis=-1)

    hs = d[..., 2]
    cs = atmos.c_at(hs)
    us, vs = atmos.wind_at(hs)
    n = -u
    if atmos.refraction:
        hm, dh = 0.5 * hs, 50.0

        def ceff(hh: np.ndarray) -> np.ndarray:
            uu, vv = atmos.wind_at(hh)
            return atmos.c_at(hh) - (uu * u[..., 0] + vv * u[..., 1])

        gz = (ceff(hm + dh) - ceff(hm - dh)) / (2.0 * dh)
        corr = (gz * r / (2.0 * ceff(hm)))[..., None] * (_ZHAT - n[..., 2:3] * n)
        nsrc = n + corr
        nsrc = nsrc / np.linalg.norm(nsrc, axis=-1, keepdims=True)
    else:
        nsrc = n
    usrc = -nsrc
    ces = cs + us * nsrc[..., 0] + vs * nsrc[..., 1]
    vr = np.einsum("...k,...k->...", V, usrc)
    vperp = V - vr[..., None] * usrc
    g = 1.0 / (1.0 + vr / ces + (us * vperp[..., 0] + vs * vperp[..., 1]) / ces**2)
    return tau, g


def stratified_g(traj, t_abs: np.ndarray, xs: np.ndarray, atmos: AtmosphereProfile, iters: int = 8, k_quad: int = 6) -> np.ndarray:
    """Factor Doppler g(t) con retardo estratificado; `t_abs` (m, p) y `xs` (m, 3), o `t_abs` (n,) y `xs` (3,). NaN fuera de la cobertura ADS-B."""
    scalar = t_abs.ndim == 1
    t2 = t_abs[None, :] if scalar else t_abs
    x2 = np.asarray(xs, dtype=float)[None, :] if scalar else np.asarray(xs, dtype=float)
    m, p = t2.shape
    xb = np.broadcast_to(x2[:, None, :], (m, p, 3))
    te = t2.copy()
    for _ in range(iters):
        tau, _ = stratified_terms(traj.position(te.ravel()).reshape(m, p, 3), np.zeros((m, p, 3)), xb, atmos, k_quad)
        te = t2 - tau
    cov = (te >= traj.t_min) & (te <= traj.t_max)
    tc = np.where(cov, te, traj.t_min)
    P = traj.position(tc.ravel()).reshape(m, p, 3)
    V = traj.velocity(tc.ravel()).reshape(m, p, 3)
    _, g = stratified_terms(P, V, xb, atmos, k_quad)
    g = np.where(cov, g, np.nan)
    return g[0] if scalar else g

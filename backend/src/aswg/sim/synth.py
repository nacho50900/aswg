"""Síntesis de audio de hélice con efecto Doppler exacto (tiempo de emisión)."""
from __future__ import annotations

import numpy as np

from aswg.adsb.trajectory import Trajectory
from aswg.constants import SPEED_OF_SOUND
from aswg.search.doppler_model import emission_times


def _render(
    traj: Trajectory,
    observer: np.ndarray,
    t: np.ndarray,
    f0: float,
    n_harmonics: int,
    harmonic_decay: float,
    ref_distance: float,
    c: float,
    sr: int,
    wind: np.ndarray | None = None,
) -> np.ndarray:
    """Señal sin ruido en los instantes de recepción `t` (contiguos y uniformes)."""
    t_grid = np.arange(t[0], t[-1] + 0.005, 0.005)  # rejilla gruesa a 200 Hz
    te_grid = emission_times(t_grid, traj, observer, c, iters=12, wind=wind)
    if te_grid.min() < traj.t_min or te_grid.max() > traj.t_max:
        raise ValueError("la trayectoria no cubre el intervalo de emisión necesario")
    r_grid = np.linalg.norm(traj.position(te_grid) - observer, axis=1)
    te = np.interp(t, t_grid, te_grid)
    r = np.interp(t, t_grid, r_grid)
    y = np.zeros_like(t)
    for k in range(1, n_harmonics + 1):
        if k * f0 * 1.4 >= sr / 2:  # margen por Doppler hacia arriba
            break
        y += harmonic_decay ** (k - 1) * np.sin(2.0 * np.pi * k * f0 * te)
    return y * (ref_distance / r)


def _add_noise(y: np.ndarray, snr_db: float | None, seed: int) -> np.ndarray:
    if snr_db is None:
        return y
    active = y != 0.0
    p_sig = np.mean(y[active] ** 2) if active.any() else 1.0
    noise = np.random.default_rng(seed).normal(0.0, np.sqrt(p_sig / 10 ** (snr_db / 10)), y.size)
    return y + noise


def synthesize(
    traj: Trajectory,
    observer: np.ndarray,
    t_start: float,
    t_end: float,
    sr: int = 2000,
    f0: float = 130.0,
    n_harmonics: int = 4,
    harmonic_decay: float = 0.6,
    ref_distance: float = 500.0,
    snr_db: float | None = 10.0,
    c: float = SPEED_OF_SOUND,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (t_obs, señal). Señal = Σ_k A_k/r · sin(2π k f0 t_e(t_obs)).

    Usar la fase de emisión `f0·t_e` es la definición física del Doppler: no depende de la
    fórmula de `doppler_curve`, así que sirve como verificación independiente.
    Ruido blanco gaussiano con SNR `snr_db` (None = sin ruido).
    """
    observer = np.asarray(observer, dtype=float)
    t = np.arange(t_start, t_end, 1.0 / sr)
    y = _render(traj, observer, t, f0, n_harmonics, harmonic_decay, ref_distance, c, sr)
    return t, _add_noise(y, snr_db, seed)


def synthesize_scene(
    events: list[tuple[Trajectory, float]],
    observer: np.ndarray,
    t_start: float,
    t_end: float,
    sr: int = 2000,
    n_harmonics: int = 4,
    harmonic_decay: float = 0.6,
    ref_distance: float = 500.0,
    snr_db: float | None = 10.0,
    fade_s: float = 1.0,
    c: float = SPEED_OF_SOUND,
    seed: int = 0,
    wind: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Varios sobrevuelos en la misma grabación, con silencio (solo ruido) entre ellos.

    `events` = [(trayectoria, f0_hz), ...]. Cada uno suena solo mientras su trayectoria
    cubre la emisión (con fundido de `fade_s` en los bordes para evitar clics).
    """
    observer = np.asarray(observer, dtype=float)
    t = np.arange(t_start, t_end, 1.0 / sr)
    y = np.zeros_like(t)
    for traj, f0 in events:
        a = traj.t_min + np.linalg.norm(traj.position(np.array([traj.t_min]))[0] - observer) / c
        b = traj.t_max + np.linalg.norm(traj.position(np.array([traj.t_max]))[0] - observer) / c
        m = 0.05 if wind is None else 10.0  # con viento c_eff ≠ c desplaza el borde audible hasta varios s (r hasta 50 km)
        idx = np.nonzero((t >= a + m) & (t <= b - m))[0]
        if idx.size == 0:
            continue
        ts = t[idx]
        seg = _render(traj, observer, ts, f0, n_harmonics, harmonic_decay, ref_distance, c, sr, wind)
        ramp = np.clip(np.minimum(ts - ts[0], ts[-1] - ts) / fade_s, 0.0, 1.0)
        y[idx] += seg * ramp
    return t, _add_noise(y, snr_db, seed)

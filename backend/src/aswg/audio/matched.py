"""Filtro adaptado: suma de brillo del espectrograma a lo largo de curvas Doppler (con armónicos).

Es la idea que usa el autor del vídeo de referencia para puntuar candidatos («sumar los valores de brillo que cubre
cada curva»), y aquí también sirve para detectar eventos tenues que el ridge por Viterbi no ve con SNR muy bajo.
`whiten` aplana líneas estacionarias y quita los clics de banda ancha; `scan_event` desliza una curva modelada
g(τ) por el tiempo y, para cada f0 candidata, suma el brillo de la fundamental y sus armónicos.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import spectrogram


def whitened_spectrogram(
    y: np.ndarray, sr: int, window_s: float = 2.0, hop_s: float = 0.4, fmin: float = 60.0, fmax: float = 800.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve (f, t, Z) con Z en unidades de desviación robusta, sin líneas estacionarias ni clics."""
    nper = int(window_s * sr)
    f, t, s = spectrogram(y, fs=sr, nperseg=nper, noverlap=nper - int(hop_s * sr), mode="magnitude")
    keep = (f >= fmin) & (f <= fmax)
    f, z = f[keep], 20.0 * np.log10(s[keep] + 1e-9)
    z = z - np.median(z, axis=1, keepdims=True)  # líneas estacionarias (por frecuencia)
    z = z - np.median(z, axis=0, keepdims=True)  # clics/ruido de banda ancha (por columna)
    mad = 1.4826 * np.median(np.abs(z - np.median(z, axis=1, keepdims=True)), axis=1, keepdims=True)
    z = z / np.maximum(mad, 1e-6)
    return f, t, np.clip(z, -3.0, 8.0)


def scan_event(
    z: np.ndarray,
    f_axis: np.ndarray,
    dt: float,
    g: np.ndarray,
    tau: np.ndarray,
    f0_grid: np.ndarray,
    harmonics: tuple[int, ...] = (1, 2, 3),
    weights: tuple[float, ...] = (1.0, 0.8, 0.6),
    core_s: float = 60.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Puntuación en función del instante de recepción del CPA.

    `g` (factor Doppler 1/(1+v_r/c)) muestreado en `tau` (s respecto al CPA oído; cualquier paso ≥ `dt` = salto del
    espectrograma). Devuelve (score[t_idx], f0_mejor[t_idx]), con t_idx = columna donde cae el CPA.
    La curva se pondera con 1 en |τ| ≤ core_s y decae después (las colas débiles aportan poco).
    """
    n_t = z.shape[1]
    shifts = np.rint(np.asarray(tau) / dt).astype(int)  # columnas que se desplaza cada muestra de la curva (admite paso de tau > dt)
    wt = np.clip(1.0 - (np.abs(tau) - core_s) / core_s, 0.2, 1.0)
    bad = ~np.isfinite(g)  # tramos sin cobertura ADS-B: no aportan
    wt = np.where(bad, 0.0, wt)
    g = np.where(bad, 1.0, g)
    cols = np.arange(n_t)[None, :]
    best = np.full(n_t, -np.inf)
    best_f0 = np.zeros(n_t)
    df = f_axis[1] - f_axis[0]
    for f0 in f0_grid:
        acc = np.zeros(n_t)
        for h, w in zip(harmonics, weights):
            fr = h * f0 * g
            idx = np.rint((fr - f_axis[0]) / df).astype(int)
            ok = (idx >= 0) & (idx < len(f_axis)) & ~bad
            if ok.sum() < 0.4 * len(g):
                continue
            rows = z[np.clip(idx, 0, len(f_axis) - 1)[:, None], cols]  # (J, T)
            rows = np.where(ok[:, None], rows, 0.0) * (w * wt)[:, None]
            for j in np.nonzero(ok)[0]:  # el CPA en columna c lee la columna c + shifts[j]
                sh = int(shifts[j])
                if sh >= 0:
                    acc[: n_t - sh] += rows[j, sh:]
                else:
                    acc[-sh:] += rows[j, : n_t + sh]
        norm = float(max(np.sum(wt), 1e-9) * sum(weights))
        sc = acc / norm
        upd = sc > best
        best[upd] = sc[upd]
        best_f0[upd] = f0
    return best, best_f0


def peak_significance(score: np.ndarray) -> tuple[int, float]:
    """(índice del máximo, z robusto = (máx − mediana)/MAD) de una curva de puntuación."""
    k = int(np.argmax(score))
    med = float(np.median(score))
    mad = float(1.4826 * np.median(np.abs(score - med)))
    return k, (float(score[k]) - med) / max(mad, 1e-9)

"""Extracción de la curva f(t) (ridge) de un espectrograma. v0: argmax por columna."""
from __future__ import annotations

import numpy as np


def extract_ridge(
    freqs: np.ndarray, s_db: np.ndarray, fmin: float, fmax: float
) -> np.ndarray:
    """Frecuencia de máxima energía por columna temporal dentro de [fmin, fmax].

    TODO(v1): Viterbi con penalización de saltos + incertidumbre por frame.
    """
    band = (freqs >= fmin) & (freqs <= fmax)
    idx = np.argmax(s_db[band], axis=0)
    return freqs[band][idx]


def extract_ridge_viterbi(
    freqs: np.ndarray,
    s_db: np.ndarray,
    fmin: float,
    fmax: float,
    jump_penalty_db: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Ridge por programación dinámica: maximiza energía total penalizando saltos de frecuencia.

    Cada columna se normaliza restando su mediana. La penalización es lineal en el salto
    (en bins) con `jump_penalty_db` dB por bin. Devuelve (f_ridge, fuerza) donde `fuerza`
    es la prominencia en dB del ridge sobre la mediana de su columna (útil como peso).
    """
    band = (freqs >= fmin) & (freqs <= fmax)
    fb = freqs[band]
    s = s_db[band] - np.median(s_db[band], axis=0, keepdims=True)  # (nb, T)
    nb, nt = s.shape
    idx = np.arange(nb)
    trans = -jump_penalty_db * np.abs(idx[:, None] - idx[None, :])  # trans[i, j]: i -> j

    score = np.empty((nb, nt))
    back = np.zeros((nb, nt), dtype=int)
    score[:, 0] = s[:, 0]
    for k in range(1, nt):
        cand = score[:, k - 1][:, None] + trans  # (i, j)
        back[:, k] = np.argmax(cand, axis=0)
        score[:, k] = cand[back[:, k], idx] + s[:, k]
    path = np.empty(nt, dtype=int)
    path[-1] = int(np.argmax(score[:, -1]))
    for k in range(nt - 1, 0, -1):
        path[k - 1] = back[path[k], k]
    return fb[path], s[path, np.arange(nt)]

"""Espectrograma de alta resolución en frecuencias bajas (hélices: ~50-400 Hz)."""
from __future__ import annotations

import numpy as np
from scipy.signal import spectrogram


def compute_spectrogram(
    y: np.ndarray,
    sr: int,
    window_s: float = 2.0,
    overlap: float = 0.9,
    fmax: float = 500.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve (freqs, times, S_dB) recortado a [0, fmax] Hz."""
    nperseg = int(window_s * sr)
    noverlap = int(nperseg * overlap)
    f, t, s = spectrogram(y, fs=sr, nperseg=nperseg, noverlap=noverlap, mode="magnitude")
    keep = f <= fmax
    s_db = 20.0 * np.log10(s[keep] + 1e-12)
    return f[keep], t, s_db

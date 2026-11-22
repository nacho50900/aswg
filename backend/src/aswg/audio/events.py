"""Detección de eventos (sobrevuelos) en una grabación y offset entre ellos."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from aswg.audio.fit import FitResult, fit_doppler
from aswg.audio.ridge import extract_ridge_viterbi
from aswg.audio.spectrogram import compute_spectrogram


@dataclass
class Event:
    t0: float  # inicio del segmento (s)
    t1: float  # fin del segmento (s)
    fit: FitResult
    t: np.ndarray | None = None  # tiempos del ridge dentro del segmento
    f: np.ndarray | None = None  # frecuencias del ridge (Hz)
    strength: np.ndarray | None = None  # prominencia del ridge (dB), útil como peso
    fit_full: FitResult | None = None  # ajuste con todo el segmento (si `fit` es el de núcleo)
    t_peak: float | None = None  # instante del máximo de prominencia suavizada (ancla temporal robusta)

    @property
    def t_cpa(self) -> float:
        return self.fit.params["t_cpa"]


def _smooth(x: np.ndarray, w: int) -> np.ndarray:
    """Media móvil de ventana w con bordes replicados (mode='same' rellena con ceros y hunde los extremos)."""
    if w <= 1:
        return np.asarray(x, float)
    pl = w // 2
    return np.convolve(np.pad(np.asarray(x, float), (pl, w - 1 - pl), mode="edge"), np.ones(w) / w, mode="valid")


def _otsu(x: np.ndarray, bins: int = 64) -> tuple[float, float, float]:
    """Umbral de Otsu y medias de las dos clases (baja, alta)."""
    hist, edges = np.histogram(x, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers) / np.maximum(w0, 1)
    m1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1)
    between = w0 * w1 * (m0 - m1) ** 2
    i = int(np.argmax(between[:-1]))
    return float(centers[i]), float(m0[i]), float(m1[i])


def detect_segments(
    t: np.ndarray,
    strength_db: np.ndarray,
    min_class_gap_db: float = 10.0,
    smooth_s: float = 3.0,
    min_dur_s: float = 8.0,
    merge_gap_s: float = 10.0,
    pad_s: float = 3.0,
) -> list[tuple[float, float]]:
    """Segmentos donde la prominencia del ridge es alta.

    Umbral de Otsu sobre la fuerza suavizada (bimodal: ruido vs. avión). No usa la mediana
    porque los eventos pueden ocupar más de la mitad de la grabación. Si las dos clases
    distan menos de `min_class_gap_db`, se considera que no hay eventos.
    """
    dt = float(np.median(np.diff(t)))
    w = max(int(round(smooth_s / dt)), 1)
    sm = _smooth(strength_db, w)
    thr, low, high = _otsu(sm)
    if high - low < min_class_gap_db:
        return []
    # Histéresis: el segmento se extiende mientras sm > umbral bajo y debe contener algún punto > thr.
    thr_lo = low + 0.5 * (thr - low)
    active_lo, active_hi = sm > thr_lo, sm > thr
    edges = np.diff(np.concatenate([[0], active_lo.astype(int), [0]]))
    starts, ends = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0] - 1
    merged: list[list[float]] = []
    for i0, i1 in zip(starts, ends):
        if not active_hi[i0 : i1 + 1].any():
            continue
        s0, s1 = float(t[i0]), float(t[i1])
        if merged and s0 - merged[-1][1] <= merge_gap_s:
            merged[-1][1] = s1
        else:
            merged.append([s0, s1])
    return [
        (max(a - pad_s, float(t[0])), min(b + pad_s, float(t[-1])))
        for a, b in merged
        if b - a >= min_dur_s
    ]


def detect_segments_peaks(
    t: np.ndarray,
    strength_db: np.ndarray,
    smooth_s: float = 5.0,
    min_prominence_db: float = 4.0,
    min_sep_s: float = 60.0,
    frac: float = 0.5,
    pad_s: float = 3.0,
) -> list[tuple[float, float]]:
    """Respaldo cuando no hay silencio entre eventos (aviones lentos/lejanos audibles todo el rato).

    En ese caso la fuerza del ridge no es bimodal y el umbral de Otsu no separa nada. Aquí cada evento es un
    PICO de la fuerza suavizada con prominencia ≥ `min_prominence_db`; su segmento se extiende a cada lado
    mientras la fuerza ≥ pico − frac·prominencia, sin pasar del punto medio hacia el pico vecino.
    """
    dt = float(np.median(np.diff(t)))
    w = max(int(round(smooth_s / dt)), 1)
    sm = _smooth(strength_db, w)
    peaks, props = find_peaks(sm, prominence=min_prominence_db, distance=max(int(min_sep_s / dt), 1))
    out = []
    for k, p in enumerate(peaks):
        level = sm[p] - frac * props["prominences"][k]
        lim_l = (peaks[k - 1] + p) // 2 if k > 0 else 0
        lim_r = (p + peaks[k + 1]) // 2 if k + 1 < len(peaks) else len(sm) - 1
        l, r = p, p
        while l > lim_l and sm[l - 1] >= level:
            l -= 1
        while r < lim_r and sm[r + 1] >= level:
            r += 1
        out.append((max(float(t[l]) - pad_s, float(t[0])), min(float(t[r]) + pad_s, float(t[-1]))))
    return out


def analyze_recording(
    y: np.ndarray,
    sr: int,
    t_start: float = 0.0,
    fmin: float = 60.0,
    fmax: float = 260.0,
    window_s: float = 1.0,
    overlap: float = 0.8,
    core_frac: float = 0.8,
    min_core_points: int = 40,
) -> list[Event]:
    """Espectrograma → ridge Viterbi → segmentos → ajuste Doppler por evento.

    El ajuste rectilíneo usa solo el NÚCLEO del evento (prominencia ≥ core_frac·máx): ahí la pasada es
    casi recta aunque el avión vire en las colas. Medido en simulación con viraje 0.5°/s: error de d_cpa
    22% con el segmento entero frente a 3% con el núcleo; en pasadas rectas 0.7% → 0.3%.
    """
    f, tt, s_db = compute_spectrogram(y, sr, window_s=window_s, overlap=overlap, fmax=fmax + 50.0)
    ridge, strength = extract_ridge_viterbi(f, s_db, fmin, fmax)
    t = t_start + tt
    events = []
    segs = detect_segments(t, strength)
    if len(segs) < 2:  # sin silencio entre eventos: respaldo por picos de prominencia
        alt = detect_segments_peaks(t, strength)
        if len(alt) >= 2:
            segs = alt
    for a, b in segs:
        m = (t >= a) & (t <= b)
        if m.sum() < 8:
            continue
        tm, fm, sm = t[m], ridge[m], strength[m]
        full = fit_doppler(tm, fm, weights=np.clip(sm, 1.0, None))
        fit = full
        if core_frac:
            core = sm >= core_frac * sm.max()
            if core.sum() >= min_core_points:
                fit = fit_doppler(tm[core], fm[core], weights=np.clip(sm[core], 1.0, None))
        wpk = max(int(round(5.0 / float(np.median(np.diff(tm))))), 1)
        t_peak = float(tm[int(np.argmax(_smooth(sm, wpk)))])
        events.append(Event(a, b, fit, tm.copy(), fm.copy(), sm.copy(), full if fit is not full else None, t_peak))
    return events


def event_offsets(events: list[Event]) -> list[float]:
    """Diferencias entre CPAs oídos (retardados) de eventos consecutivos, en segundos."""
    return [b.t_cpa - a.t_cpa for a, b in zip(events, events[1:])]


def select_events(events: list[Event], n: int = 2) -> list[Event]:
    """Los `n` eventos con mayor prominencia máxima, en orden temporal (descarta segmentos espurios)."""
    if len(events) <= n:
        return list(events)
    ranked = sorted(events, key=lambda e: float(np.max(e.strength)) if e.strength is not None else 0.0, reverse=True)
    return sorted(ranked[:n], key=lambda e: e.t_cpa)

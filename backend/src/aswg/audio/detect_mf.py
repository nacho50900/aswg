"""Detección automática de curvas Doppler por filtro adaptado con formas genéricas + ridge confinado.

1. Espectrograma blanqueado (líneas estacionarias y clics fuera).
2. Para una rejilla de formas (v, d) y de f0, suma el brillo a lo largo de la curva Doppler con armónicos
   (`scan_event`); se queda con el máximo por instante → puntuación S(t) y la forma/f0 ganadoras.
3. z robusto de S (mediana/MAD) y supresión de no-máximos → candidatos (t_cpa, f0, v, d, z).
4. Cada candidato se refina: Viterbi confinado a una banda alrededor de la plantilla, en un espectrograma más fino.
Los candidatos se devuelven como `Event` para `event_obs_from_event`/`locate`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import spectrogram

from aswg.audio.events import Event
from aswg.audio.fit import fit_doppler, linear_doppler
from aswg.audio.matched import scan_event, whitened_spectrogram


@dataclass
class McCandidate:
    t_cpa: float  # s (tiempo de la grabación)
    f0: float
    v: float
    d: float
    z: float  # significancia robusta de la puntuación
    score: float
    harmonic: int = 1


def scan_candidates(
    y: np.ndarray,
    sr: int,
    shapes: list[tuple[float, float]] | None = None,
    f0_grid: np.ndarray | None = None,
    harmonics: tuple[int, ...] = (1, 2),
    weights: tuple[float, ...] = (1.0, 0.8),
    window_s: float = 2.0,
    hop_s: float = 0.4,
    tau_max_s: float = 150.0,
    z_min: float = 7.0,
    max_candidates: int = 10,
    min_sep_s: float = 90.0,
) -> tuple[list[McCandidate], np.ndarray, np.ndarray]:
    """Devuelve (candidatos, t, z robusto de S(t))."""
    f, t, z = whitened_spectrogram(y, sr, window_s=window_s, hop_s=hop_s, fmin=50.0, fmax=900.0)
    dt = float(t[1] - t[0])
    shapes = shapes or [(v, d) for v in (60.0, 85.0, 110.0, 140.0) for d in (900.0, 1800.0, 3500.0, 7000.0)]
    f0_grid = f0_grid if f0_grid is not None else np.arange(60.0, 421.0, 2.0)
    tau = np.arange(-tau_max_s, tau_max_s + 1e-9, 2 * dt)
    best = np.full(z.shape[1], -np.inf)
    arg = np.zeros((z.shape[1], 3))
    for v, d in shapes:
        g = linear_doppler(tau, 1.0, float(v), float(d), 0.0)
        sc, f0b = scan_event(z, f, dt, g, tau, f0_grid, harmonics=harmonics, weights=weights)
        up = sc > best
        best[up] = sc[up]
        arg[up] = np.column_stack([np.full(up.sum(), v), np.full(up.sum(), d), f0b[up]])
    med = np.median(best)
    mad = 1.4826 * np.median(np.abs(best - med))
    zr = (best - med) / max(mad, 1e-9)
    cands: list[McCandidate] = []
    work = zr.copy()
    for _ in range(max_candidates):
        k = int(np.argmax(work))
        if work[k] < z_min:
            break
        cands.append(McCandidate(float(t[k]), float(arg[k, 2]), float(arg[k, 0]), float(arg[k, 1]), float(zr[k]), float(best[k])))
        work[np.abs(t - t[k]) < min_sep_s] = -np.inf
    return cands, t, zr


def _viterbi_band(z: np.ndarray, centers: np.ndarray, half: int, penalty: float) -> np.ndarray:
    """Viterbi con banda por columna: z (F, T), centers (T,) = fila central; devuelve la fila elegida por columna."""
    n_f, n_t = z.shape
    w = 2 * half + 1
    off = np.arange(-half, half + 1)
    rows = np.clip(centers[None, :] + off[:, None], 0, n_f - 1)  # (w, T)
    val = z[rows, np.arange(n_t)[None, :]]  # (w, T)
    score = np.empty((w, n_t))
    back = np.zeros((w, n_t), dtype=int)
    score[:, 0] = val[:, 0]
    trans = -penalty * np.abs(off[:, None] - off[None, :])
    for k in range(1, n_t):
        # la banda se desplaza con la plantilla: corregir el salto de centro entre columnas
        shift = int(centers[k] - centers[k - 1])
        prev = rows[:, k - 1][:, None]
        cur = rows[:, k][None, :]
        cost = -penalty * np.abs(cur - prev - shift)
        cand = score[:, k - 1][:, None] + cost
        back[:, k] = np.argmax(cand, axis=0)
        score[:, k] = cand[back[:, k], np.arange(w)] + val[:, k]
    path = np.empty(n_t, dtype=int)
    path[-1] = int(np.argmax(score[:, -1]))
    for k in range(n_t - 1, 0, -1):
        path[k - 1] = back[path[k], k]
    return rows[path, np.arange(n_t)]


def refine_candidate(
    y: np.ndarray, sr: int, c: McCandidate, span_s: float = 150.0, window_s: float = 1.0, hop_s: float = 0.25, penalty: float = 0.8
) -> Event | None:
    """Ridge fino confinado a una banda alrededor de la plantilla del candidato; devuelve un `Event` (o None)."""
    a, b = max(c.t_cpa - span_s, 0.0), min(c.t_cpa + span_s, len(y) / sr)
    seg = y[int(a * sr) : int(b * sr)]
    nper = int(window_s * sr)
    f, t, s = spectrogram(seg, fs=sr, nperseg=nper, noverlap=nper - int(hop_s * sr), mode="magnitude")
    t = t + a
    ls = 20.0 * np.log10(s + 1e-9)
    ls = ls - np.median(ls, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(ls), axis=1, keepdims=True)
    zz = np.clip(ls / np.maximum(mad, 1e-6), -3.0, 12.0)
    zz = zz - np.median(zz, axis=0, keepdims=True)
    tau = t - c.t_cpa
    g = linear_doppler(tau, 1.0, c.v, c.d, 0.0)
    df = f[1] - f[0]
    best = None
    for k in (1, 2, 3):
        tmpl = k * c.f0 * g
        if tmpl.max() > f[-1] - 5 or tmpl.min() < f[0] + 5:
            continue
        idx = np.rint((tmpl - f[0]) / df).astype(int)
        sc = float(zz[np.clip(idx, 0, len(f) - 1), np.arange(len(t))].mean())
        if best is None or sc > best[0]:
            best = (sc, k, tmpl, idx)
    if best is None:
        return None
    _, k, tmpl, idx = best
    half = max(int(round(max(8.0, 0.08 * float(np.mean(tmpl))) / df)), 4)
    rows = _viterbi_band(zz, idx, half, penalty)
    zr = zz[rows, np.arange(len(t))]
    keep = zr > 1.2
    if keep.sum() < 20:
        return None
    tt, ff, st = t[keep], f[rows][keep], zr[keep]
    c.harmonic = k
    fit = fit_doppler(tt, ff, weights=np.clip(st, 1.0, None))
    w5 = max(int(round(5.0 / hop_s)), 1)
    sm = np.convolve(np.pad(zr, (w5 // 2, w5 - 1 - w5 // 2), mode="edge"), np.ones(w5) / w5, mode="valid")
    return Event(float(tt[0]), float(tt[-1]), fit, tt.copy(), ff.copy(), st.copy(), None, float(t[int(np.argmax(sm))]))


def detect_events(y: np.ndarray, sr: int, **kw) -> tuple[list[Event], list[McCandidate]]:
    """Candidatos por filtro adaptado + ridge refinado. Devuelve (eventos en orden temporal, candidatos)."""
    cands, _, _ = scan_candidates(y, sr, **kw)
    evs = []
    kept = []
    for c in cands:
        ev = refine_candidate(y, sr, c)
        if ev is not None:
            evs.append(ev)
            kept.append(c)
    order = np.argsort([e.t_peak for e in evs])
    return [evs[i] for i in order], [kept[i] for i in order]

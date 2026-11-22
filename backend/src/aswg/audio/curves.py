"""Detección AUTOMÁTICA de curvas Doppler en un audio (sin ventanas ni bandas elegidas a mano).

Tubería: espectrograma → blanqueo robusto (líneas estacionarias y clics) → picos estrechos por fotograma →
enlace de picos en trayectorias continuas → filtro de forma Doppler (la frecuencia de un avión que pasa solo
BAJA, de forma monótona) → agrupación de armónicos (se queda con la mejor) → puntuación.
Cada `Curve` trae los puntos (t, f, z) del ridge; `curves_to_events` los convierte en `Event` para la búsqueda.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks, spectrogram

from aswg.audio.events import Event
from aswg.audio.fit import fit_doppler


@dataclass
class Curve:
    t: np.ndarray  # s
    f: np.ndarray  # Hz
    z: np.ndarray  # brillo blanqueado en cada punto (desviaciones robustas)
    score: float
    net_drop_hz: float
    mono_frac: float
    harmonics: list = field(default_factory=list)  # otras curvas absorbidas como armónicos (lista de Curve)


def whitened(y: np.ndarray, sr: int, window_s: float, hop_s: float, fmin: float, fmax: float):
    nper = int(window_s * sr)
    f, t, s = spectrogram(y, fs=sr, nperseg=nper, noverlap=nper - int(hop_s * sr), mode="magnitude")
    keep = (f >= fmin) & (f <= fmax)
    f, z = f[keep], 20.0 * np.log10(s[keep] + 1e-9)
    z = z - np.median(z, axis=1, keepdims=True)  # líneas estacionarias
    mad = 1.4826 * np.median(np.abs(z), axis=1, keepdims=True)
    z = z / np.maximum(mad, 1e-6)
    z = z - np.median(z, axis=0, keepdims=True)  # clics y ruido de banda ancha
    return f, t, np.clip(z, -3.0, 12.0)


def _link(f, t, z, z_thr, gate0, gate_rel, max_gap_s, z_low=None):
    """Enlace voraz de picos en trayectorias; cada pista = lista de (col, fila, z)."""
    hop = float(t[1] - t[0])
    click = (z > 3.0).mean(axis=0) > 0.35  # columnas dominadas por un clic
    max_gap = int(round(max_gap_s / hop))
    active, done = [], []
    for c in range(z.shape[1]):
        if click[c]:
            continue
        idx, _ = find_peaks(z[:, c], height=(z_low if z_low is not None else z_thr), distance=2)
        peaks = [(int(i), float(z[i, c])) for i in idx]
        used = set()
        # asignar por menor distancia a la predicción
        cand = []
        for ai, tr in enumerate(active):
            dtc = c - tr["c"]
            fpred = tr["f"] + tr["slope"] * dtc * hop
            gate = gate0 + gate_rel * tr["f"] + 1.5 * abs(tr["slope"]) * dtc * hop
            for pi, (fi, zi) in enumerate(peaks):
                d = abs(f[fi] - fpred)
                if d <= gate:
                    cand.append((d, ai, pi))
        cand.sort()
        taken_a = set()
        for d, ai, pi in cand:
            if ai in taken_a or pi in used:
                continue
            tr = active[ai]
            fi, zi = peaks[pi]
            dtc = (c - tr["c"]) * hop
            tr["slope"] = 0.7 * tr["slope"] + 0.3 * (f[fi] - tr["f"]) / max(dtc, hop)
            tr["f"], tr["c"] = f[fi], c
            tr["pts"].append((c, fi, zi))
            taken_a.add(ai)
            used.add(pi)
        for pi, (fi, zi) in enumerate(peaks):
            if pi not in used and zi >= z_thr:
                active.append({"c": c, "f": f[fi], "slope": 0.0, "pts": [(c, fi, zi)]})
        still = []
        for tr in active:
            (still if c - tr["c"] <= max_gap else done).append(tr)
        active = still
    return done + active


def _merge(tracks, f, t, hop, max_gap_s=12.0, tol_hz=6.0, tol_rel=0.02):
    """Une fragmentos: el final de uno y el inicio de otro cercanos en tiempo y frecuencia (con su pendiente)."""
    tracks = sorted([x for x in tracks if len(x["pts"]) >= 6], key=lambda x: x["pts"][0][0])
    used = [False] * len(tracks)
    out = []
    for i, a in enumerate(tracks):
        if used[i]:
            continue
        chain = list(a["pts"])
        while True:
            c_end = chain[-1][0]
            f_end = f[chain[-1][1]]
            k = max(3, min(len(chain) // 3, 12))  # pendiente de la cola
            tt = t[[p[0] for p in chain[-k:]]]
            ff = f[[p[1] for p in chain[-k:]]]
            slope = float(np.polyfit(tt, ff, 1)[0]) if len(tt) >= 3 and tt[-1] > tt[0] else 0.0
            best = None
            for j in range(i + 1, len(tracks)):
                if used[j]:
                    continue
                b = tracks[j]
                gap = (b["pts"][0][0] - c_end) * hop
                if gap > max_gap_s:
                    break
                if gap < -1.0:
                    continue
                fb = f[b["pts"][0][1]]
                fpred = f_end + slope * max(gap, 0.0)
                tol = tol_hz + tol_rel * f_end + 1.0 * abs(slope) * max(gap, 0.0)
                if abs(fb - fpred) <= tol and (best is None or abs(fb - fpred) < best[0]):
                    best = (abs(fb - fpred), j)
            if best is None:
                break
            used[best[1]] = True
            chain += [p for p in tracks[best[1]]["pts"] if p[0] > c_end]
        out.append({"pts": chain})
    return out


def _features(pts, f, t):
    cs = np.array([p[0] for p in pts]); fs = f[np.array([p[1] for p in pts])]; zs = np.array([p[2] for p in pts])
    tt = t[cs]
    k = max(3, len(fs) // 6)
    drop = float(np.median(fs[:k]) - np.median(fs[-k:]))
    sm = np.convolve(np.pad(fs, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")
    steps = np.diff(sm)
    mono = float(np.mean(steps <= 0.5)) if len(steps) else 0.0
    return tt, fs, zs, drop, mono


def _detect_single(
    y: np.ndarray,
    sr: int,
    window_s: float = 2.0,
    hop_s: float = 0.5,
    fmin: float = 50.0,
    fmax: float = 900.0,
    z_thr: float = 2.5,
    z_low: float | None = None,  # histéresis desactivada: con z_low<z_thr las pistas se «escapan» siguiendo ruido (probado)
    min_hi: int = 8,
    min_dur_s: float = 25.0,
    min_points: int = 30,
    min_drop_hz: float = 4.0,
    min_drop_frac: float = 0.03,
    min_mono: float = 0.80,
    gate0_hz: float = 1.5,
    gate_rel: float = 0.01,
    max_gap_s: float = 8.0,
) -> list[Curve]:
    """Una sola resolución. Devuelve las curvas con forma Doppler (frecuencia descendente), por puntuación."""
    f, t, z = whitened(y, sr, window_s, hop_s, fmin, fmax)
    curves = []
    hop = float(t[1] - t[0])
    for tr in _merge(_link(f, t, z, z_thr, gate0_hz, gate_rel, max_gap_s, z_low), f, t, hop):
        pts = tr["pts"]
        if len(pts) < min_points:
            continue
        tt, fs, zs, drop, mono = _features(pts, f, t)
        if tt[-1] - tt[0] < min_dur_s or int((zs >= z_thr).sum()) < min_hi:
            continue
        if drop < max(min_drop_hz, min_drop_frac * float(np.mean(fs))) or mono < min_mono:
            continue
        curves.append(Curve(tt, fs, zs, float(zs.mean() * np.sqrt(tt[-1] - tt[0])), drop, mono))
    curves.sort(key=lambda c: -c.score)
    # agrupar armónicos/duplicados: misma forma escalada por una razón simple en el tiempo común
    kept: list[Curve] = []
    for c in curves:
        dup = False
        for k in kept:
            lo, hi = max(c.t[0], k.t[0]), min(c.t[-1], k.t[-1])
            if hi - lo < 0.5 * min(c.t[-1] - c.t[0], k.t[-1] - k.t[0]):
                continue
            tc = np.arange(lo, hi, 1.0)
            if len(tc) < 8:
                continue
            r = np.interp(tc, c.t, c.f) / np.interp(tc, k.t, k.f)
            m = float(np.mean(r))
            near = min((1 / 3, 0.5, 2 / 3, 1.0, 1.5, 2.0, 3.0, 4.0, 0.25), key=lambda q: abs(q - m))
            if np.std(r) / m <= 0.012 and abs(m - near) / near <= 0.02:
                k.harmonics.append(c)
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


def curves_to_events(curves: list[Curve]) -> list[Event]:
    """Convierte curvas en `Event` (con ajuste rectilíneo y ancla de pico) para `event_obs_from_event`."""
    out = []
    for c in sorted(curves, key=lambda c: c.t[0]):
        fit = fit_doppler(c.t, c.f, weights=np.clip(c.z, 1.0, None))
        w = max(int(round(5.0 / float(np.median(np.diff(c.t))))), 1)
        sm = np.convolve(np.pad(c.z, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
        out.append(Event(float(c.t[0]), float(c.t[-1]), fit, c.t.copy(), c.f.copy(), c.z.copy(), None, float(c.t[int(np.argmax(sm))])))
    return out


def _same_curve(a: Curve, b: Curve, tol: float = 0.02) -> bool:
    lo, hi = max(a.t[0], b.t[0]), min(a.t[-1], b.t[-1])
    if hi - lo < 0.5 * min(a.t[-1] - a.t[0], b.t[-1] - b.t[0]):
        return False
    tc = np.arange(lo, hi, 0.5)
    if len(tc) < 8:
        return False
    r = np.interp(tc, a.t, a.f) / np.interp(tc, b.t, b.f)
    return bool(abs(np.mean(r) - 1.0) <= tol and np.std(r) / np.mean(r) <= tol)


def detect_curves(
    y: np.ndarray,
    sr: int,
    windows: tuple[float, ...] = (0.34, 0.7, 1.4, 2.8),
    min_dur_s: float = 15.0,
    **kw,
) -> list[Curve]:
    """Detección multirresolución: cada ventana ve bien un rango de pendientes (las curvas rápidas, de ~8 Hz/s,
    se emborronan con 2 s pero se resuelven con 0.34 s; las lentas y tenues ganan con ventanas largas).
    Se fusionan los duplicados entre resoluciones quedándose con la de mayor puntuación."""
    allc: list[Curve] = []
    for w in windows:
        hop = w / 3.0
        res = _detect_single(
            y, sr, window_s=w, hop_s=hop, min_dur_s=min_dur_s,
            min_points=max(int(0.4 * min_dur_s / hop), 10), gate0_hz=max(1.5, 1.5 / w), **kw
        )
        allc += res
    allc.sort(key=lambda c: -c.score)
    out: list[Curve] = []
    for c in allc:
        for k in out:
            if _same_curve(c, k):
                k.harmonics += c.harmonics
                break
        else:
            out.append(c)
    return out


def curve_steepness(c: Curve, win_s: float = 15.0) -> float:
    """Máxima pendiente relativa |df/dt|/f (1/s) en ventanas de ~win_s. Un avión que pasa tiene v²/(c·d) ≥ ~1e-3 /s;
    una deriva lenta de un zumbido, mucho menos (aunque el solapamiento con aviones lejanos no es nulo)."""
    best = 0.0
    for i in range(len(c.t)):
        m = (c.t >= c.t[i]) & (c.t <= c.t[i] + win_s)
        if m.sum() >= 6:
            best = max(best, abs(float(np.polyfit(c.t[m], c.f[m], 1)[0])) / float(np.mean(c.f[m])))
    return best


def group_events(curves: list[Curve]) -> list[tuple[Curve, float]]:
    """Agrupa curvas que se solapan ≥50% en el tiempo (armónicos y fragmentos del mismo evento).
    Devuelve (curva más empinada del grupo, empinamiento) ordenado de mayor a menor empinamiento."""
    groups: list[list[Curve]] = []
    for c in sorted(curves, key=lambda c: -c.score):
        for g in groups:
            lo, hi = max(c.t[0], g[0].t[0]), min(c.t[-1], g[0].t[-1])
            if hi - lo >= 0.5 * min(c.t[-1] - c.t[0], g[0].t[-1] - g[0].t[0]):
                g.append(c)
                break
        else:
            groups.append([c])
    out = []
    for g in groups:
        steep = [(curve_steepness(c), c) for c in g]
        s, c = max(steep, key=lambda x: x[0])
        out.append((c, s))
    out.sort(key=lambda x: -x[1])
    return out

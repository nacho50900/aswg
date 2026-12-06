"""Preajuste barato: qué eventos detectados forman una pareja coherente con ADS-B (D-036).

Problema: el detector automático devuelve K curvas (p. ej. 26 eventos) y `locate` cuesta ~100 s por pareja, así que
probar las K·(K-1)/2 combinaciones es inviable. Aquí se hace UNA pasada barata para todos los eventos a la vez:

  1. Etapa 1 una sola vez: CPA de cada vuelo en cada celda de la rejilla (D, T, S), como en `locate`.
  2. Por evento, para cada (vuelo, celda) que pasa los filtros de distancia y velocidad: coste de la curva medida
     contra un modelo RECTILÍNEO con los (d_cpa, v, t_cpa oído) que da el ADS-B en esa celda. Es aproximado (el avión
     real no vuela recto, p. ej. el CRJ9 en aproximación) pero vectorizado; solo se usa para descartar y ordenar.
     Se toma el mínimo sobre tres desfases {-σ, 0, +σ} del ancla temporal (cota optimista: no rechaza de más).
  3. Coherencia: dos eventos distintos, explicados por dos vuelos distintos en la MISMA celda, deben implicar el mismo
     desfase grabación→UTC, s = T[vuelo, celda] - t_cpa[evento] (tolerancia como la etapa 2 de `locate`).
  4. Se agregan por (evento_i, evento_j, vuelo_a, vuelo_b) quedándose con la mejor celda y se cuenta el apoyo de
     terceros eventos (mismo desfase y celda; informativo). Se devuelven ordenados por coste. La IDENTIDAD de la pareja
     de vuelos es lo fiable; la celda de la rejilla gruesa no (en simulación la mejor celda de una pareja verdadera
     estaba a 3.6 km del observador). Por eso `refine_hits` pasa las mejores parejas a `locate` con SOLO sus dos
     vuelos y la región completa (~2 s por pareja en simulación, en vez de ~100 s con todo el ADS-B).

Límites: la rejilla gruesa distorsiona el coste de pasadas cercanas (la celda está a ≤ step/√2 del observador), por eso
`max_cost` es permisivo y el orden fino lo decide `locate`; sin silencio entre eventos salvo `cfg.audible_range_m > 0`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

from aswg.adsb.aircraft_types import is_propeller_candidate
from aswg.adsb.flights import FlightTrack
from aswg.audio.fit import linear_doppler
from aswg.search.cpa import cpa_points
from aswg.search.locate import Candidate, EventObs, SearchConfig, locate, make_grid
from aswg.search.locate import _robust_cost_batch as _rcb_raw

_UNCOV = [None]  # uncov_sigma de la última llamada a prescreen (si `SearchConfig` lo define); None = comportamiento por defecto


def _robust_cost_batch(f, g, w, sigma, t=None, drift=0.0):
    """Envoltorio de `locate._robust_cost_batch` que reenvía `cfg.uncov_sigma` cuando existe."""
    if _UNCOV[0] is None:
        return _rcb_raw(f, g, w, sigma, t, drift)
    return _rcb_raw(f, g, w, sigma, t, drift, _UNCOV[0])


@dataclass
class PrescreenConfig:
    max_cost: float = 3.0  # coste soft-L1 máximo (σ = cfg.sigma_hz) para conservar un (evento, vuelo, celda)
    n_points: int = 16  # puntos del ridge usados en el coste barato (repartidos por todo el evento)
    refine_top: int = 2000  # por evento, las mejores hipótesis del paso grueso se afinan en subcelda y desfase fino antes de comparar
    # (con rejilla 1000 m y desfases de 4 s el PC12 real salía con coste 2.0 en su celda verdadera frente a 0.093 exacto)
    refine_offset_frac: float = 0.35  # desplazamientos de subcelda: {-f, 0, +f} · step_m en E y N (9 posiciones)
    refine_shift_s: tuple = (-6.0, -4.5, -3.0, -1.5, 0.0, 1.5, 3.0, 4.5, 6.0)  # desfases finos alrededor del mejor del paso grueso
    delta_step_s: float = 4.0  # barrido de desfase por ancla: {-paso, 0, +paso}; el desfase AJUSTADO de cada hipótesis es el que se compara entre eventos
    model: str = "exact"  # "exact": modelo de `locate` (emisión retardada sobre la trayectoria ADS-B real, en lote por vuelo);
    # "rectilinear": aproximación recta con (d_cpa, v, t_cpa) de la celda (rápida, pero falló con el PC12 y el CRJ9 reales: coste > 3)
    chunk: int = 100_000  # triples (vuelo, celda) por bloque (memoria; con model="exact" se usa chunk // 8)
    top_pairs: int = 50  # parejas devueltas en `hits` (ordenadas por rank_by)
    max_hits: int = 5000  # parejas conservadas en `all_hits`
    min_event_gap_s: float = 30.0  # dos eventos de una pareja deben distar >= esto en t_cpa y no solaparse (≥50% del más corto):
    # si no, son fragmentos/armónicos del MISMO paso y cualquier par de vuelos que pase a la vez los "explica" (visto en simulación)
    rank_by: str = "evidence"  # "evidence": suma de log10 de la fracción de hipótesis (vuelo, celda) del evento que ajustan igual o
    # mejor (rareza del ajuste: los eventos casi planos los explican miles de hipótesis); "cost": media de los costes
    override_ranges: bool = False  # ignora d_range/v_range de los eventos y usa los amplios (los del ajuste rectilíneo excluyeron
    # al PC12 real: d 6111 m)
    refine_frac: float = 0.10  # >0: afinado por búsqueda de patrones (posición continua + desfase) de TODOS los triples en una ronda y, de los
    # mejores `refine_frac`, de `refine_rounds` rondas con radio adaptativo. Sustituye al corte `refine_top`: con la rejilla de 1000 m el coste
    # grueso en la celda más cercana a la verdad (a ~500 m) es 13-28 frente a 0.04-0.17 exacto, y el vuelo plantado quedaba fuera del top
    # `refine_top` (rango grueso 7000-23000 de 40000 en 6 de 9 eventos). 0 = comportamiento anterior (refine_top, rejilla fija).
    refine_rounds: int = 12
    workers: int = 0  # hilos para procesar eventos en paralelo (numpy libera el GIL); 0 = automático (nº de núcleos), 1 = en serie
    refine_r0_frac: float = 0.3  # radio inicial (fracción de step_m) del afinado adaptativo; se reduce a la mitad cuando una ronda no mejora
    refine_ds0_s: float = 2.0  # paso inicial de desfase del afinado adaptativo
    refine_first_points: int = 8  # puntos del ridge de la ronda sobre todos los triples (barata); el resto usa n_points
    items_per_flight: int = 12  # con el afinado continuo, máximo de mínimos locales DISTINTOS que se conservan por (evento, vuelo); 0 = todos
    item_sep_m: float = 600.0  # separación mínima entre dos mínimos locales del mismo vuelo
    pair_dist_pen: float = 0.0  # al elegir, por (i, j, a, b), entre hipótesis de coste casi igual (valles planos), se prefiere la de posiciones más cercanas: coste + pen·d/km
    pair_dist_m: float = 2000.0  # dos hipótesis (eventos distintos) son coherentes si sus posiciones afinadas distan <= esto (con audio real cada evento se ajusta
    # ~1 km hacia un lado por el error del modelo: c, viento, atmósfera) y sus desfases son compatibles; la posición común la fija luego locate con la pareja
    broad_d: tuple = (100.0, 8000.0)
    broad_v: tuple = (15.0, 260.0)
    support_weight: float = 0.0  # orden: coste - support_weight · n_support. 0 = solo informativo: con señuelos coincidentes\n    # (estrés sintético, D-036) un peso 0.1-0.5 empeoraba el rango de la pareja verdadera de ~2 a 10-240


@dataclass
class PairHit:
    ev_i: int  # índices en la lista de eventos de entrada; ev_i es el de t_cpa menor
    ev_j: int
    tr_i: int  # índices en `PrescreenResult.tracks`
    tr_j: int
    icao24s: tuple[str, str]
    x_enu: np.ndarray  # centro de la mejor celda (3,)
    cost: float  # media de los dos costes baratos
    shift_s: float  # t_absoluto ≈ t_grabación + shift_s
    n_support: int  # otros eventos que también encajan en la misma celda y desfase
    t_fit: tuple = (0.0, 0.0)  # t de grabación al que el ajuste sitúa el CPA de cada evento (t_cpa de la hipótesis, no el del detector)
    logp: float = 0.0  # log10(fracción de hipótesis del evento i que ajustan igual o mejor) + lo mismo del evento j (más negativo = más raro)


@dataclass
class PrescreenResult:
    hits: list[PairHit]
    tracks: list[FlightTrack]  # vuelos candidatos (tras el filtro de clase), a los que apuntan tr_i / tr_j
    event_best: np.ndarray  # (K,) mejor coste barato de cada evento (inf = ningún vuelo/celda lo explica)
    stats: dict = field(default_factory=dict)
    all_hits: list = field(default_factory=list)  # todas las parejas agregadas (hasta max_hits), mejor celda por coste; ordénalas a gusto
    items: list = field(default_factory=list)  # por evento: (vuelos, celdas, costes, logp, n_hipótesis) de lo que pasó max_cost
    grid: np.ndarray | None = None


def _stage1(cand: list[FlightTrack], grid: np.ndarray, cfg: SearchConfig, d_max: float):
    """CPA de cada vuelo en las celdas cercanas a su traza (igual que la etapa 1 de `locate`)."""
    ng = grid.shape[0]
    D = np.full((len(cand), ng), np.inf)
    T = np.zeros((len(cand), ng))
    S = np.zeros((len(cand), ng))
    V = np.zeros((len(cand), ng), dtype=bool)
    for k, t in enumerate(cand):
        tt = np.arange(t.trajectory.t_min, t.trajectory.t_max + 1e-9, 5.0)
        xy = t.trajectory.position(tt)[:, :2]
        lo, hi = xy.min(axis=0) - d_max, xy.max(axis=0) + d_max
        sel = np.nonzero((grid[:, 0] >= lo[0]) & (grid[:, 0] <= hi[0]) & (grid[:, 1] >= lo[1]) & (grid[:, 1] <= hi[1]))[0]
        if sel.size == 0:
            continue
        cp = cpa_points(t.trajectory, grid[sel], cfg.c, cfg.cpa_dt_grid_s)
        D[k, sel], T[k, sel], S[k, sel], V[k, sel] = cp.d_cpa, cp.t_cpa, cp.speed, cp.valid
    return D, T, S, V


def _cost_rows(f: np.ndarray, g: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """Coste soft-L1 ponderado de f ≈ f0·g para M modelos a la vez (g: (M, P) sin NaN; f0 óptimo en forma cerrada)."""
    f0 = (w * f * g).sum(1) / np.maximum((w * g * g).sum(1), 1e-12)
    for _ in range(2):
        r = (f[None, :] - f0[:, None] * g) / sigma
        wr = w[None, :] / np.sqrt(1.0 + r * r)
        f0 = (wr * f * g).sum(1) / np.maximum((wr * g * g).sum(1), 1e-12)
    r = (f[None, :] - f0[:, None] * g) / sigma
    return (w[None, :] * 2.0 * (np.sqrt(1.0 + r * r) - 1.0)).sum(1) / w.sum()


def _exact_g_batch(traj, t_abs: np.ndarray, xs: np.ndarray, c: float, iters: int = 6, lapse: float = 0.0, wind: np.ndarray | None = None, atmos=None) -> np.ndarray:
    """Factor Doppler g = 1/(1+v_r/c) con tiempo de emisión para M observadores y P instantes (M, P); NaN fuera de cobertura.
    Mismo modelo que `locate._model_g` (con `lapse` y `wind` opcionales), vectorizado sobre celdas para una misma trayectoria."""
    if atmos is not None:
        from aswg.search.propagation import stratified_g

        return stratified_g(traj, t_abs, xs, atmos, iters=max(iters, 6))
    m, p = t_abs.shape
    te = t_abs.copy()
    w = None if wind is None else np.asarray(wind, dtype=float)
    for _ in range(iters):
        d = traj.position(te.ravel()).reshape(m, p, 3) - xs[:, None, :]
        r = np.linalg.norm(d, axis=2)
        c_path = c if not lapse else c - lapse * np.clip(d[:, :, 2], 0.0, None) / 2.0
        c_eff = c_path if w is None else c_path - (d @ w) / r
        te = t_abs - r / c_eff
    cov = (te >= traj.t_min) & (te <= traj.t_max)
    tc = np.where(cov, te, traj.t_min)
    d = traj.position(tc.ravel()).reshape(m, p, 3) - xs[:, None, :]
    u = d / np.linalg.norm(d, axis=2, keepdims=True)
    vel = traj.velocity(tc.ravel()).reshape(m, p, 3)
    vr = np.einsum("mpk,mpk->mp", vel, u)
    c_src = c if not lapse else c - lapse * np.clip(d[:, :, 2], 0.0, None)
    if w is None:
        g = 1.0 / (1.0 + vr / c_src)
    else:
        c_e = c_src - u @ w
        g = 1.0 / (1.0 + vr / c_e + ((vel - vr[:, :, None] * u) @ w) / c_e**2)
    return np.where(cov, g, np.nan)


def _smooth(ev: EventObs, smooth_s: float = 6.0):
    dt = float(np.median(np.diff(ev.t)))
    w = max(int(round(smooth_s / dt)), 3)
    if ev.t.size < 2 * w:
        return None
    return np.convolve(ev.t, np.ones(w) / w, mode="valid"), np.convolve(ev.f, np.ones(w) / w, mode="valid")


def event_anchors(ev: EventObs, min_sep_s: float = 3.0) -> list[float]:
    """Instantes candidatos del CPA oído dentro del ridge: (1) el de máxima caída, (2) el cruce de la frecuencia media del ridge.
    Ninguno es fiable por separado (a 6 km la pendiente máxima es una meseta: erró 19 s en el PC12 real; el t_cpa del detector,
    24 s), por eso el coste se evalúa con los dos y se queda con el mejor desfase."""
    sm = _smooth(ev)
    if sm is None:
        return [float(ev.t_cpa)]
    ts, fs = sm
    out = [float(ts[int(np.argmin(np.gradient(fs, ts)))])]
    mid = 0.5 * (fs.max() + fs.min())
    k = int(np.argmax(fs <= mid))
    if k > 0:
        out.append(float(ts[k - 1] + (ts[k] - ts[k - 1]) * (fs[k - 1] - mid) / max(fs[k - 1] - fs[k], 1e-9)))
    uniq: list[float] = []
    for a in out:
        if all(abs(a - b) >= min_sep_s for b in uniq):
            uniq.append(a)
    return uniq


def steepest_anchor(ev: EventObs, smooth_s: float = 6.0) -> float:
    return event_anchors(ev)[0]


def with_steepest_anchor(events: list[EventObs], sigma_s: float = 6.0) -> list[EventObs]:
    """Copia de los eventos con t_cpa = primera ancla (máxima pendiente); solo sirve de pista para `locate`."""
    return [replace(e, t_cpa=steepest_anchor(e), t_sigma=min(float(e.t_sigma), sigma_s)) for e in events]



def _pattern_search(cand, ev, ia, X, shift, cost, sel, r0, ds0, n_round, cfg, pc, n_pts, adaptive, blk=20000):
    """Búsqueda de patrones (3x3 posiciones E/N x 3 desfases) sobre los triples `sel`; actualiza X, shift y cost in situ.
    Con `adaptive` el radio y el paso de desfase se reducen a la mitad solo en los triples cuya ronda no mejoró."""
    idx = np.unique(np.linspace(0, ev.t.size - 1, min(n_pts, ev.t.size)).round().astype(int))
    t, f, w = ev.t[idx], ev.f[idx], ev.w[idx]
    sel = sel[np.argsort(ia[sel], kind="stable")]
    if sel.size == 0:
        return
    unit = np.array([[dx, dy, 0.0] for dx in (-1.0, 0.0, 1.0) for dy in (-1.0, 0.0, 1.0)])
    b = np.flatnonzero(np.diff(ia[sel])) + 1
    for lo, hi in zip(np.concatenate([[0], b]), np.concatenate([b, [sel.size]])):
        traj = cand[int(ia[sel[lo]])].trajectory
        for s0 in range(lo, hi, blk):
            sl = sel[s0 : min(s0 + blk, hi)]
            x, sg, c0 = X[sl].copy(), shift[sl].copy(), cost[sl].copy()
            r, ds = np.full(sl.size, float(r0)), np.full(sl.size, float(ds0))
            for _ in range(n_round):
                bx, bs, bc = x.copy(), sg.copy(), c0.copy()
                for u in unit:
                    x2 = x + u[None, :] * r[:, None]
                    for d in (-1.0, 0.0, 1.0):
                        s2 = sg + d * ds
                        g = _exact_g_batch(traj, t[None, :] + s2[:, None], x2, cfg.c, lapse=cfg.lapse_k, wind=cfg.wind_vec, atmos=cfg.atmosphere)
                        c = _robust_cost_batch(f, g, w, cfg.sigma_hz, t, cfg.f0_drift_sigma)[0]
                        better = c < bc
                        bc = np.where(better, c, bc)
                        bx = np.where(better[:, None], x2, bx)
                        bs = np.where(better, s2, bs)
                improved = bc < c0 - 1e-9
                x, sg, c0 = bx, bs, bc
                if adaptive:
                    r = np.where(improved, r, 0.5 * r)
                    ds = np.where(improved, ds, 0.5 * ds)
            X[sl], shift[sl], cost[sl] = x, sg, c0


def _event_items(ev: EventObs, D, T, S, mask, cand, grid, cfg: SearchConfig, pc: PrescreenConfig):
    """(vuelo, celda, coste, logp, n_hipótesis, desfase) de los triples que pasan el filtro geométrico y tienen coste <= max_cost.
    `desfase` = grabación→UTC con el que mejor ajusta cada hipótesis (T - ancla + δ): es lo que se compara entre eventos."""
    ia, ig = np.nonzero(mask)
    if ia.size == 0:
        return ia, ig, np.empty(0), np.empty(0), 0, np.empty(0), np.empty((0, 3))
    idx = np.unique(np.linspace(0, ev.t.size - 1, min(pc.n_points, ev.t.size)).round().astype(int))
    t, f, w = ev.t[idx], ev.f[idx], ev.w[idx]
    anchors = event_anchors(ev) if pc.model == "exact" else [float(ev.t_cpa)]
    deltas = (-pc.delta_step_s, 0.0, pc.delta_step_s)
    order = np.argsort(ia, kind="stable")
    ia, ig = ia[order], ig[order]
    cost = np.full(ia.size, np.inf)
    shift = np.zeros(ia.size)
    if pc.model == "exact":
        bounds = np.flatnonzero(np.diff(ia)) + 1
        blk = max(pc.chunk // 8, 1000)
        for lo, hi in zip(np.concatenate([[0], bounds]), np.concatenate([bounds, [ia.size]])):
            traj = cand[int(ia[lo])].trajectory
            for s0 in range(lo, hi, blk):
                sl = slice(s0, min(s0 + blk, hi))
                cells = ig[sl]
                best = np.full(cells.size, np.inf)
                bshift = np.zeros(cells.size)
                for an in anchors:
                    for dl in deltas:
                        sh = T[ia[sl], cells] - an + dl
                        g = _exact_g_batch(traj, t[None, :] + sh[:, None], grid[cells], cfg.c, lapse=cfg.lapse_k, wind=cfg.wind_vec, atmos=cfg.atmosphere)
                        c = _robust_cost_batch(f, g, w, cfg.sigma_hz, t, cfg.f0_drift_sigma)[0]
                        better = c < best
                        best = np.where(better, c, best)
                        bshift = np.where(better, sh, bshift)
                cost[sl], shift[sl] = best, bshift
        X = grid[ig].copy()
        if pc.refine_frac > 0:
            allidx = np.arange(ia.size)
            _pattern_search(cand, ev, ia, X, shift, cost, allidx, 0.5 * cfg.step_m, pc.delta_step_s, 1, cfg, pc, pc.refine_first_points, False)
            n_top = min(ia.size, max(int(round(pc.refine_frac * ia.size)), 200))
            top = np.argsort(cost, kind="stable")[:n_top]
            _pattern_search(cand, ev, ia, X, shift, cost, top, pc.refine_r0_frac * cfg.step_m, pc.refine_ds0_s, pc.refine_rounds, cfg, pc, pc.n_points, True)
        elif pc.refine_top > 0:
            top = np.argsort(cost, kind="stable")[: pc.refine_top]
            top = top[np.isfinite(cost[top])]
            top = top[np.argsort(ia[top], kind="stable")]
            f_off = pc.refine_offset_frac * cfg.step_m
            offs = np.array([[dx, dy, 0.0] for dx in (-f_off, 0.0, f_off) for dy in (-f_off, 0.0, f_off)])
            new_cost = np.full(ia.size, np.inf)
            new_shift = shift.copy()
            tb = np.flatnonzero(np.diff(ia[top])) + 1
            for lo, hi in zip(np.concatenate([[0], tb]), np.concatenate([tb, [top.size]])):
                sel = top[lo:hi]
                traj = cand[int(ia[sel[0]])].trajectory
                best = np.full(sel.size, np.inf)
                bsh = shift[sel].copy()
                for off in offs:
                    xs = grid[ig[sel]] + off
                    for dsh in pc.refine_shift_s:
                        sh = shift[sel] + dsh
                        g = _exact_g_batch(traj, t[None, :] + sh[:, None], xs, cfg.c, lapse=cfg.lapse_k, wind=cfg.wind_vec, atmos=cfg.atmosphere)
                        c = _robust_cost_batch(f, g, w, cfg.sigma_hz, t, cfg.f0_drift_sigma)[0]
                        better = c < best
                        best = np.where(better, c, best)
                        bsh = np.where(better, sh, bsh)
                new_cost[sel], new_shift[sel] = best, bsh
            cost, shift = new_cost, new_shift  # lo que no entró en el top se descarta (su coste grueso es peor que el de todo el top)
    else:
        for s in range(0, ia.size, pc.chunk):
            sl = slice(s, s + pc.chunk)
            d, v = D[ia[sl], ig[sl]][:, None], S[ia[sl], ig[sl]][:, None]
            best = np.full(d.shape[0], np.inf)
            for dl in deltas:
                g = linear_doppler(t[None, :], 1.0, v, d, ev.t_cpa + dl, cfg.c)
                best = np.minimum(best, _cost_rows(f, g, w, cfg.sigma_hz))
            cost[sl] = best
        shift = T[ia, ig] - ev.t_cpa
        X = grid[ig].copy()
    keep = cost <= pc.max_cost
    n_all = int(mask.sum())
    srt = np.sort(cost[np.isfinite(cost)])
    logp = np.log10((np.searchsorted(srt, cost[keep], side="right") + 1.0) / max(n_all, 1))
    out = (ia[keep], ig[keep], cost[keep], logp, n_all, shift[keep], X[keep])
    return _thin_items(out, pc) if (pc.refine_frac > 0 and pc.items_per_flight > 0) else out


def _thin_items(r, pc):
    """Tras el afinado continuo cientos de hipótesis por vuelo convergen al mismo mínimo (y los eventos casi planos las explican casi todas).
    Se conservan, por vuelo, los `items_per_flight` mejores mínimos separados >= item_sep_m (idempotente)."""
    ia, ig, co, lp, n_all, sh, X = r
    if ia.size == 0:
        return r
    o = np.lexsort((co, ia))
    ia_o, X_o = ia[o], X[o]
    b = np.flatnonzero(np.diff(ia_o)) + 1
    sel = []
    for lo, hi in zip(np.concatenate([[0], b]), np.concatenate([b, [ia_o.size]])):
        rem = np.arange(lo, hi)
        for _ in range(pc.items_per_flight):
            if rem.size == 0:
                break
            k = rem[0]
            sel.append(k)
            d = np.hypot(X_o[rem, 0] - X_o[k, 0], X_o[rem, 1] - X_o[k, 1])
            rem = rem[d > pc.item_sep_m]
    idx = o[np.array(sel, dtype=int)]
    return ia[idx], ig[idx], co[idx], lp[idx], n_all, sh[idx], X[idx]


def _pairs_kd(events, allowed, t_cpa, ev_a, fl_a, ce_a, co_a, lp_a, s_a, X_a, S, T, cfg, pc):
    """Parejas coherentes con posición CONTINUA: hipótesis (evento, vuelo, posición afinada, desfase) de dos eventos distintos con
    vuelos distintos, a <= pair_dist_m una de otra y con desfases compatibles (±tol + d/v). Sustituye a la coincidencia por
    celda (con posiciones afinadas dos eventos sobre la misma posición caen en celdas distintas cerca de las fronteras)."""
    n_ev = len(events)
    dist_tol = pc.pair_dist_m
    base = max(cfg.offset_tol_s, 2.0 * np.hypot(0.5, 0.5))
    iv_a = 1.0 / np.maximum(S[fl_a, ce_a], 1.0)
    by_ev = [np.flatnonzero(ev_a == e) for e in range(n_ev)]
    trees = [cKDTree(X_a[ix, :2]) if ix.size else None for ix in by_ev]
    rows = []
    for e1 in range(n_ev):
        for e2 in range(e1 + 1, n_ev):
            if not allowed[e1, e2] or trees[e1] is None or trees[e2] is None:
                continue
            i, j = (e1, e2) if t_cpa[e1] <= t_cpa[e2] else (e2, e1)
            pr = trees[i].sparse_distance_matrix(trees[j], dist_tol, output_type="ndarray")
            if pr.size == 0:
                continue
            ki, mj, dd = by_ev[i][pr["i"]], by_ev[j][pr["j"]], pr["v"]
            ok = (fl_a[ki] != fl_a[mj]) & (np.abs(s_a[ki] - s_a[mj]) <= base + dd * (iv_a[ki] + iv_a[mj]))
            ki, mj, dd = ki[ok], mj[ok], dd[ok]
            if ki.size == 0:
                continue
            cost = 0.5 * (co_a[ki] + co_a[mj])
            o = np.argsort(cost + pc.pair_dist_pen * dd / 1000.0, kind="stable")
            ki, mj, cost = ki[o], mj[o], cost[o]
            key = fl_a[ki].astype(np.int64) * 1_000_000 + fl_a[mj]
            _, first = np.unique(key, return_index=True)
            for q in first:
                k, m = int(ki[q]), int(mj[q])
                a, b = int(fl_a[k]), int(fl_a[m])
                xm, ym = 0.5 * (X_a[k, 0] + X_a[m, 0]), 0.5 * (X_a[k, 1] + X_a[m, 1])
                logp = float(lp_a[k] + lp_a[m])
                score = logp if pc.rank_by == "evidence" else float(cost[q])
                rows.append((i, j, a, b, int(ce_a[k]), float(cost[q]), 0.5 * (s_a[k] + s_a[m]), 0, score, logp, float(T[a, ce_a[k]] - s_a[k]), float(T[b, ce_a[m]] - s_a[m]), xm, ym))
    # apoyo (informativo): terceros eventos con una hipótesis cerca en posición y desfase, solo para las mejores filas
    if rows and pc.top_pairs > 0:
        order = sorted(range(len(rows)), key=lambda q: rows[q][8])[: max(3 * pc.top_pairs, 300)]
        for q in order:
            i, j, a, b, g, c, sp, _, sc, lg, t1, t2, xm, ym = rows[q]
            sup_r = 1.5 * dist_tol  # la posición de la pareja es la media de dos posiciones afinadas (cada una hasta dist_tol del otro): el apoyo necesita más holgura
            near = (np.hypot(X_a[:, 0] - xm, X_a[:, 1] - ym) <= sup_r) & (np.abs(s_a - sp) <= base + sup_r * iv_a) & (ev_a != i) & (ev_a != j)
            rows[q] = (i, j, a, b, g, c, sp, int(np.unique(ev_a[near]).size), sc, lg, t1, t2, xm, ym)
    return rows


def prescreen(
    events: list[EventObs],
    tracks: list[FlightTrack],
    cfg: SearchConfig | None = None,
    pc: PrescreenConfig | None = None,
    progress=None,
) -> PrescreenResult:
    """Ordena las parejas de eventos por coherencia con ADS-B. `events` puede tener cualquier número (≥ 2) y orden."""
    cfg, pc = cfg or SearchConfig(), pc or PrescreenConfig()
    _UNCOV[0] = getattr(cfg, "uncov_sigma", None)
    t_start = time.time()
    if cfg.candidate_classes is not None:
        cand = [t for t in tracks if t.engine_class in cfg.candidate_classes]
    else:
        cand = [t for t in tracks if is_propeller_candidate(t.engine_class, cfg.include_unknown_types)]
    n_ev = len(events)
    stats: dict = {"n_tracks": len(cand), "n_events": n_ev}
    if n_ev < 2 or len(cand) < 2:
        return PrescreenResult([], cand, np.full(n_ev, np.inf), stats)

    grid = make_grid(cfg.region_half_m, cfg.step_m, cfg.obs_height_m, cfg.region_center_m, cfg.earth_curvature)
    h = cfg.step_m / np.sqrt(2.0)
    D, T, S, V = _stage1(cand, grid, cfg, max(ev.d_range[1] for ev in events) + h)
    stats["n_cells"] = int(grid.shape[0])
    stats["t_stage1_s"] = round(time.time() - t_start, 1)

    # --- coste barato por evento
    ev_l, fl_l, ce_l, co_l, lp_l, sh_l, x_l, kept = [], [], [], [], [], [], [], []
    event_best = np.full(n_ev, np.inf)
    def _one(i):
        ev = events[i]
        d_rng, v_rng = (pc.broad_d, pc.broad_v) if pc.override_ranges else (ev.d_range, ev.v_range)
        mask = V & (D >= d_rng[0] - h) & (D <= d_rng[1] + h) & (S >= v_rng[0]) & (S <= v_rng[1])
        r = _event_items(ev, D, T, S, mask, cand, grid, cfg, pc)
        if progress is not None:  # progress(eventos_terminados, total); si lanza (cancelación) la excepción sube a quien llamó
            with lock:
                done[0] += 1
                k = done[0]
            progress(k, n_ev)
        return r

    done, lock = [0], threading.Lock()
    n_workers = max(1, min(pc.workers or (os.cpu_count() or 1), n_ev))
    stats["workers"] = n_workers
    if n_workers > 1:
        with ThreadPoolExecutor(n_workers) as ex:
            results = list(ex.map(_one, range(n_ev)))
    else:
        results = [_one(i) for i in range(n_ev)]
    for i, (ia, ig, co, lp, n_all, shf, xs_e) in enumerate(results):
        if co.size:
            event_best[i] = float(co.min())
        ev_l.append(np.full(ia.size, i))
        fl_l.append(ia)
        ce_l.append(ig)
        co_l.append(co)
        lp_l.append(lp)
        sh_l.append(shf)
        x_l.append(xs_e)
        kept.append((ia, ig, co, lp, n_all))
    ev_a, fl_a, ce_a, co_a, lp_a, s_a = (np.concatenate(x) if x else np.empty(0) for x in (ev_l, fl_l, ce_l, co_l, lp_l, sh_l))
    X_a = np.concatenate(x_l) if x_l else np.empty((0, 3))
    stats["n_items"] = int(ev_a.size)
    stats["t_costs_s"] = round(time.time() - t_start, 1)
    if ev_a.size < 2:
        return PrescreenResult([], cand, event_best, stats, [], kept, grid)

    t_cpa = np.array([ev.t_cpa for ev in events])
    t_sig = np.array([ev.t_sigma for ev in events])
    allowed = np.ones((n_ev, n_ev), dtype=bool)  # pares de eventos que pueden ser pasos distintos
    for i in range(n_ev):
        for j in range(i + 1, n_ev):
            lo, hi = max(events[i].t.min(), events[j].t.min()), min(events[i].t.max(), events[j].t.max())
            short = min(np.ptp(events[i].t), np.ptp(events[j].t))
            allowed[i, j] = allowed[j, i] = abs(t_cpa[i] - t_cpa[j]) >= pc.min_event_gap_s and (hi - lo) < 0.5 * short
    stats["n_event_pairs_allowed"] = int((allowed.sum() - n_ev) // 2)
    if pc.refine_frac > 0:
        rows = _pairs_kd(events, allowed, t_cpa, ev_a, fl_a, ce_a, co_a, lp_a, s_a, X_a, S, T, cfg, pc)
    else:
        sg_a = np.full(ev_a.size, 0.5 * pc.delta_step_s if pc.model == "exact" else 0.0) + (0.0 if pc.model == "exact" else t_sig[ev_a])  # incertidumbre del desfase ajustado
        iv_a = 1.0 / np.maximum(S[fl_a, ce_a], 1.0)
        order = np.lexsort((s_a, ce_a))
        ev_s, fl_s, ce_s, co_s, s_s, sg_s, iv_s, lp_s = (x[order] for x in (ev_a, fl_a, ce_a, co_a, s_a, sg_a, iv_a, lp_a))
        bounds = np.flatnonzero(np.diff(ce_s)) + 1
        starts, ends = np.concatenate([[0], bounds]), np.concatenate([bounds, [ce_s.size]])
        tol_max = max(cfg.offset_tol_s, 2.0 * np.hypot(sg_s.max(), sg_s.max())) + 2.0 * h * iv_s.max()

        # --- parejas coherentes dentro de cada celda
        rows = []  # (i, j, a, b, celda, coste, desfase, apoyo, puntuación)
        use_silence = cfg.audible_range_m > 0.0
        for lo, hi in zip(starts, ends):
            if hi - lo < 2 or ev_s[lo:hi].min() == ev_s[lo:hi].max():
                continue
            e, fl, s, sg, iv, co, lp = ev_s[lo:hi], fl_s[lo:hi], s_s[lo:hi], sg_s[lo:hi], iv_s[lo:hi], co_s[lo:hi], lp_s[lo:hi]
            g = int(ce_s[lo])
            up = np.searchsorted(s, s + tol_max, side="right")
            for k in range(hi - lo):
                m = slice(k + 1, up[k])
                if m.start >= m.stop:
                    continue
                ok = (e[m] != e[k]) & (fl[m] != fl[k]) & allowed[e[k], e[m]]
                if not ok.any():
                    continue
                tol = np.maximum(cfg.offset_tol_s, 2.0 * np.hypot(sg[k], sg[m])) + h * (iv[k] + iv[m])
                ok &= np.abs(s[m] - s[k]) <= tol
                for mm in np.flatnonzero(ok) + k + 1:
                    (i, a), (j, b) = ((e[k], fl[k]), (e[mm], fl[mm]))
                    if t_cpa[i] > t_cpa[j]:
                        (i, a), (j, b) = (j, b), (i, a)
                    if use_silence:
                        quiet = V[:, g] & (D[:, g] < cfg.audible_range_m - h)
                        quiet &= (T[:, g] > T[a, g] + cfg.silence_guard_s) & (T[:, g] < T[b, g] - cfg.silence_guard_s)
                        quiet[[a, b]] = False
                        if quiet.any():
                            continue
                    s_pair = 0.5 * (s[k] + s[mm])
                    near = np.abs(s - s_pair) <= cfg.offset_tol_s + 2.0 * sg + h * (iv + 0.5 * (iv[k] + iv[mm]))
                    sup = len(set(e[near].tolist()) - {int(e[k]), int(e[mm])})  # terceros eventos coherentes (celda y desfase)
                    cost = 0.5 * (co[k] + co[mm])
                    logp = float(lp[k] + lp[mm])
                    score = logp if pc.rank_by == "evidence" else cost - pc.support_weight * sup
                    tf = {int(e[k]): float(T[fl[k], g] - s[k]), int(e[mm]): float(T[fl[mm], g] - s[mm])}
                    rows.append((i, j, a, b, g, cost, s_pair, sup, score, logp, tf[int(i)], tf[int(j)], grid[g, 0], grid[g, 1]))
    stats["n_pair_rows"] = len(rows)
    stats["t_pairs_s"] = round(time.time() - t_start, 1)
    if not rows:
        return PrescreenResult([], cand, event_best, stats, [], kept, grid)

    # --- mejor celda por (i, j, a, b): la de menor coste (la celda gruesa es poco fiable de todos modos)
    R = np.array(rows)
    R = R[np.argsort(R[:, 5], kind="stable")]
    _, first = np.unique(R[:, :4], axis=0, return_index=True)
    R = R[np.sort(first)][: pc.max_hits]
    all_hits = [
        PairHit(int(i), int(j), int(a), int(b), (cand[int(a)].icao24, cand[int(b)].icao24), np.array([xm, ym, grid[int(g), 2]]), float(c), float(sh), int(sup), (float(t1), float(t2)), float(lg))
        for i, j, a, b, g, c, sh, sup, _, lg, t1, t2, xm, ym in R
    ]
    key = (lambda x: x.logp) if pc.rank_by == "evidence" else (lambda x: x.cost - pc.support_weight * x.n_support)
    hits = sorted(all_hits, key=key)[: pc.top_pairs]
    stats["t_total_s"] = round(time.time() - t_start, 1)
    return PrescreenResult(hits, cand, event_best, stats, all_hits, kept, grid)


def refine_hits(
    result: PrescreenResult,
    events: list[EventObs],
    cfg: SearchConfig | None = None,
    top: int = 10,
) -> list[tuple[PairHit, Candidate | None]]:
    """Pasa las `top` mejores parejas a `locate` con SOLO sus dos vuelos y la región completa de `cfg`.

    No se restringe a la celda del preajuste (poco fiable, ver cabecera): con dos vuelos `locate` cuesta ~2 s.
    Devuelve (hit, mejor Candidate o None) ordenado por el coste de `locate` (los None, al final)."""
    cfg = cfg or SearchConfig()
    sub = replace(cfg, candidate_classes=("piston", "turboprop", "unknown", "jet"))  # los dos vuelos ya están elegidos
    out: list[tuple[PairHit, Candidate | None]] = []
    for hit in result.hits[:top]:
        evs = [replace(events[hit.ev_i], t_cpa=hit.t_fit[0], t_sigma=4.0), replace(events[hit.ev_j], t_cpa=hit.t_fit[1], t_sigma=4.0)]
        cands = locate(evs, [result.tracks[hit.tr_i], result.tracks[hit.tr_j]], sub)
        out.append((hit, cands[0] if cands else None))
    out.sort(key=lambda hc: np.inf if hc[1] is None else hc[1].cost)
    return out


def support_events(
    events: list[EventObs],
    tracks: list[FlightTrack],
    x_enu: np.ndarray,
    shift_s: float,
    exclude: set[int],
    cfg: SearchConfig,
    max_shift_s: float = 8.0,
    step_s: float = 2.0,
    n_points: int = 24,
    keep: int = 3,
) -> dict[int, list[tuple[float, int, float]]]:
    """Eventos de APOYO: con la ubicación y el desfase de una solución, qué vuelos explican cada otro evento.

    Un tercer paso coherente (misma ubicación, mismo desfase UTC) ata la dirección que dos eventos dejan casi libre.
    Devuelve {evento: [(coste, índice de pista en `tracks`, δ s), ...]} con los `keep` mejores vuelos por evento."""
    x = np.asarray(x_enu, dtype=float)
    deltas = np.arange(-max_shift_s, max_shift_s + 1e-9, step_s)
    xs = np.tile(x, (deltas.size, 1))
    out: dict[int, list[tuple[float, int, float]]] = {}
    for e, ev in enumerate(events):
        if e in exclude:
            continue
        idx = np.unique(np.linspace(0, ev.t.size - 1, min(n_points, ev.t.size)).round().astype(int))
        t, f, w = ev.t[idx], ev.f[idx], ev.w[idx]
        res = []
        for k, tr in enumerate(tracks):
            tj = tr.trajectory
            t_abs = t[None, :] + shift_s + deltas[:, None]
            if t_abs.max() + 5.0 < tj.t_min or t_abs.min() - 80.0 > tj.t_max:
                continue
            c = _robust_cost_batch(f, _exact_g_batch(tj, t_abs, xs, cfg.c, lapse=cfg.lapse_k, wind=cfg.wind_vec, atmos=cfg.atmosphere), w, cfg.sigma_hz, t, cfg.f0_drift_sigma)[0]
            j = int(np.argmin(c))
            if np.isfinite(c[j]):
                res.append((float(c[j]), k, float(deltas[j])))
        res.sort()
        out[e] = res[:keep]
    return out


def uncertainty_region(
    events: list[EventObs],
    tracks: list[FlightTrack],
    x_enu: np.ndarray,
    shift_s: float,
    cfg: SearchConfig,
    half_m: float = 3000.0,
    step_m: float = 500.0,
    max_shift_s: float = 6.0,
    step_s: float = 0.5,
    n_points: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Coste medio (modelo exacto, mejor desfase común ±max_shift_s) de la pareja en una malla alrededor de `x_enu`.

    Devuelve (desplazamientos 1-D en m, matriz [fila = N creciente, columna = E creciente]). Sirve para dar una REGIÓN plausible
    (celdas con coste <= mínimo + margen) en vez de un punto cuando dos eventos dejan una dirección casi libre."""
    x = np.asarray(x_enu, dtype=float)
    offs = np.arange(-half_m, half_m + 1e-9, step_m)
    ee, nn = np.meshgrid(offs, offs)
    xs = np.stack([x[0] + ee.ravel(), x[1] + nn.ravel(), np.full(ee.size, x[2])], axis=1)
    prep = []
    for ev in events:
        idx = np.unique(np.linspace(0, ev.t.size - 1, min(n_points, ev.t.size)).round().astype(int))
        prep.append((ev.t[idx], ev.f[idx], ev.w[idx]))
    best = np.full(ee.size, np.inf)
    for dl in np.arange(-max_shift_s, max_shift_s + 1e-9, step_s):
        cs = []
        for (t, f, w), tr in zip(prep, tracks):
            t_abs = np.broadcast_to(t[None, :] + shift_s + dl, (xs.shape[0], t.size)).copy()
            cs.append(_robust_cost_batch(f, _exact_g_batch(tr.trajectory, t_abs, xs, cfg.c, lapse=cfg.lapse_k, wind=cfg.wind_vec, atmos=cfg.atmosphere), w, cfg.sigma_hz, t, cfg.f0_drift_sigma)[0])
        best = np.minimum(best, np.mean(cs, axis=0))
    return offs, best.reshape(offs.size, offs.size)


def mf_landscape(
    y: np.ndarray,
    sr: int,
    events: list[EventObs],
    tracks: list[FlightTrack],
    f0s: tuple[float, ...],
    x0: np.ndarray,
    shift_s: float,
    cfg: SearchConfig,
    half_m: float = 3000.0,
    step_m: float = 500.0,
    max_shift_s: float = 6.0,
    step_s: float = 1.0,
    f0_scales: tuple = (0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03),
    pad_s: float = 60.0,
    window_s: float = 0.7,
) -> dict:
    """Evidencia DIRECTA del espectrograma: media del espectrograma blanqueado a lo largo de la curva Doppler que predice cada
    ubicación (vuelo ADS-B + celda + desfase + f0), sin extraer ridges. Usa también las colas débiles que el detector no recorta.

    `events` solo aporta el intervalo de tiempo (ridge ± pad_s); `f0s` son las frecuencias base ajustadas (una por evento).
    Devuelve {offs, total [N, E], per_event [lista de [N, E]], shift_best [N, E]}; mayor = mejor (unidades de z blanqueado)."""
    from scipy.ndimage import map_coordinates

    from aswg.audio.curves import whitened

    fmax = 1.25 * max(float(e.f.max()) for e in events) + 10.0
    f, tt, z = whitened(y, sr, window_s, window_s / 3.0, 20.0, fmax)
    df, dt_ = float(f[1] - f[0]), float(tt[1] - tt[0])
    offs = np.arange(-half_m, half_m + 1e-9, step_m)
    ee, nn = np.meshgrid(offs, offs)
    x0 = np.asarray(x0, dtype=float)
    xs = np.stack([x0[0] + ee.ravel(), x0[1] + nn.ravel(), np.full(ee.size, x0[2])], axis=1)
    dels = np.arange(-max_shift_s, max_shift_s + 1e-9, step_s)
    per = []
    for ev, tr, f0 in zip(events, tracks, f0s):
        t_rec = np.arange(ev.t[0] - pad_s, ev.t[-1] + pad_s, dt_)
        t_rec = t_rec[(t_rec >= tt[0]) & (t_rec <= tt[-1])]
        ti = (t_rec - tt[0]) / dt_
        res = np.full((dels.size, xs.shape[0]), -np.inf)
        for di, dl in enumerate(dels):
            t_abs = np.broadcast_to(t_rec[None, :] + shift_s + dl, (xs.shape[0], t_rec.size)).copy()
            g = _exact_g_batch(tr.trajectory, t_abs, xs, cfg.c, lapse=cfg.lapse_k, wind=cfg.wind_vec, atmos=cfg.atmosphere)
            best = np.full(xs.shape[0], -np.inf)
            for sc in f0_scales:
                fp = f0 * sc * g
                ok = np.isfinite(fp) & (fp >= f[0]) & (fp <= f[-1])
                fi = np.where(ok, (np.where(ok, fp, f[0]) - f[0]) / df, 0.0)
                vals = map_coordinates(z, [fi.ravel(), np.broadcast_to(ti, fp.shape).ravel()], order=1, mode="nearest").reshape(fp.shape)
                best = np.maximum(best, np.where(ok, vals, 0.0).mean(axis=1))
            res[di] = best
        per.append(res)
    tot_d = per[0] + per[1] if len(per) == 2 else sum(per)
    k = np.argmax(tot_d, axis=0)
    n = offs.size
    return {
        "offs": offs,
        "total": tot_d.max(axis=0).reshape(n, n),
        "per_event": [r[k, np.arange(r.shape[1])].reshape(n, n) for r in per],
        "shift_best": dels[k].reshape(n, n),
    }

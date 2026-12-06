"""Búsqueda de la ubicación: filtros por etapas + scoring con trayectorias ADS-B reales.

Etapas (de barato a caro), ver docs/ARCHITECTURE.md y docs/reference/ejemplo_metodologia.txt:
  1. CPA de cada vuelo hélice sobre una rejilla gruesa; filtro de distancia oblicua y velocidad
     (rangos del ajuste lineal con margen: D-007).
  2. Pares (vuelo A para evento 1, vuelo B para evento 2) cuyo desfase de CPAs OÍDOS (retardados)
     coincide con el medido (±offset_tol_s).
  3. Filtro de silencio: ningún otro vuelo hélice audible entre los dos eventos.
  4. Scoring grueso con la curva modelada (tiempo de emisión) contra el ridge medido; el evento 2
     queda BLOQUEADO al desfase del evento 1 (solo se barre un δ común pequeño).
  5. Refinado local a ~100 m de los mejores pares y ranking final.
N >= 2 eventos (un tercer evento con otro rumbo rompe la ambigüedad de dos trazas casi paralelas);
desfase relativo entre eventos (la hora absoluta de la grabación es desconocida).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from aswg.adsb.aircraft_types import is_propeller_candidate
from aswg.adsb.flights import FlightTrack
from aswg.adsb.trajectory import Trajectory
from aswg.audio.events import Event
from aswg.constants import SPEED_OF_SOUND
from aswg.search.cpa import cpa_points
from aswg.search.doppler_model import emission_times


@dataclass
class EventObs:
    """Medidas de un evento, en tiempo de grabación."""

    t_cpa: float
    d_range: tuple[float, float]
    v_range: tuple[float, float]
    t: np.ndarray  # tiempos del ridge
    f: np.ndarray  # frecuencias del ridge (Hz)
    w: np.ndarray  # pesos (0..1)
    f0: float  # f0 del ajuste lineal (solo informativo)
    rms_hz: float = 0.0  # rms del ajuste rectilíneo (alto = pasada no rectilínea o ridge malo)
    t_sigma: float = 0.5  # incertidumbre (s) de t_cpa como ancla temporal: 1.5 si ajuste y pico concuerdan, 6–12 si no
    ranges_trusted: bool = True  # False: d_range/v_range son los rangos amplios por defecto, no del ajuste


def event_obs_from_event(
    ev: Event,
    margin_d: float = 0.25,
    margin_v: float = 0.2,
    inflate: float = 2.0,
    min_points: int = 8,
    trust_rms_hz: float = 0.7,
    broad_d: tuple[float, float] = (100.0, 6000.0),
    broad_v: tuple[float, float] = (20.0, 200.0),
) -> EventObs:
    """Medidas de un evento para la búsqueda, con la confianza del ajuste rectilíneo.

    Con tráfico real (probado) el ajuste falla si el avión maniobra o está lejos y lento: d_cpa y v quedan
    degeneradas y t_cpa puede errar decenas de segundos. Por eso:
      * rangos de d_cpa/v del ajuste solo si rms ≤ trust_rms_hz y núcleo y segmento completo concuerdan;
        si no, rangos amplios (`broad_*`) y el scoring decide;
      * ancla temporal: t_cpa del ajuste si es plausible y rms ≤ 1.5 Hz; si no, el pico de amplitud; σ de 1.5 a 12 s
        según concuerden. El scoring busca el desfase común en ±3σ (máx. `max_shift_window_s`).
    """
    if ev.t is None or ev.f is None or ev.strength is None:
        raise ValueError("el Event no trae puntos de ridge (usar analyze_recording)")
    rms = float(ev.fit.rms_hz)
    agree = True
    if ev.fit_full is not None:
        pc, pf = ev.fit.params, ev.fit_full.params
        agree = abs(pc["d_cpa"] / pf["d_cpa"] - 1) < 0.35 and abs(pc["v"] / pf["v"] - 1) < 0.25
    trusted = rms <= trust_rms_hz and agree
    if trusted:
        r = ev.fit.ranges(k=3.0, inflate=inflate)
        # Un rms algo alto indica pasada curva/acelerada (sesgo de d_cpa y v, D-007): más margen
        extra = float(np.clip((rms - 1.0) / 3.0, 0.0, 1.0)) * 0.3
        md, mv = margin_d + extra, margin_v + 0.5 * extra
        d_rng = (r["d_cpa"][0] * (1 - md), r["d_cpa"][1] * (1 + md))
        v_rng = (r["v"][0] * (1 - mv), r["v"][1] * (1 + mv))
    else:
        d_rng, v_rng = broad_d, broad_v
    # Ancla temporal calibrada con 28 eventos de tráfico real (error de t_cpa del ajuste: mediana 1.3 s, p90 8.6 s,
    # máx 58 s; del pico de amplitud: mediana 1.0 s, p90 7.3 s, máx 15.7 s). Un rms bajo NO basta: hubo ajustes
    # con rms 0.36 Hz y 6 s de error, y uno degenerado (d 6470 m, v 147 m/s) con rms 0.57 Hz y 39 s de error.
    # Se usa el ajuste solo si es físicamente plausible (v 20–140 m/s, d 50–5000 m) y rms ≤ 1.5 Hz; si ajuste y
    # pico coinciden (≤2 s) la incertidumbre es pequeña, si no es grande, y si discrepan >12 s manda el pico.
    p_fit = ev.fit.params
    plausible = 20.0 <= p_fit["v"] <= 140.0 and 50.0 <= p_fit["d_cpa"] <= 5000.0
    t_pk = ev.t_peak if ev.t_peak is not None else ev.t_cpa
    gap = abs(ev.t_cpa - t_pk)
    if plausible and rms <= 0.7:
        t_ref, t_sig = ev.t_cpa, (1.5 if gap <= 2.0 else 6.0)
    elif plausible and rms <= 1.5:
        t_ref, t_sig = (ev.t_cpa, 6.0) if gap <= 12.0 else (t_pk, 12.0)
    else:
        t_ref, t_sig = t_pk, 12.0
    w = np.clip(ev.strength - 0.4 * ev.strength.max(), 0.0, None)
    keep = w > 0
    if keep.sum() < min_points:
        keep, w = np.ones_like(keep), np.ones_like(w)
    return EventObs(
        t_ref, d_rng, v_rng, ev.t[keep], ev.f[keep], w[keep] / w[keep].max(), ev.fit.params["f0"], rms, t_sig, trusted
    )


@dataclass
class SearchConfig:
    region_half_m: float = 15000.0  # la región es [-h, h]² alrededor de region_center_m
    region_center_m: tuple[float, float] = (0.0, 0.0)  # centro (E, N) de la rejilla en el ENU del origen
    step_m: float = 500.0
    refine_step_m: float = 100.0
    obs_height_m: float = 0.0  # altura del observador en ENU (DEM + micro); ver D-004
    offset_tol_s: float = 3.0
    audible_range_m: float = 3000.0
    silence_guard_s: float = 10.0
    include_unknown_types: bool = True
    candidate_classes: tuple[str, ...] | None = None  # p. ej. ('piston','turboprop','unknown','jet'); None = hélice (+ desconocidos si include_unknown_types)
    top_pairs: int = 8
    coarse_keep: int = 3  # celdas gruesas distintas por combinación que se refinan (la mejor celda gruesa puede no ser la del valle)
    deltas_s: tuple[float, ...] = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)  # obsoleto: ver max_shift_window_s
    max_shift_window_s: float = 30.0  # ventana máxima (±) del desfase común grabación→UTC alrededor del ancla del evento 1
    delta_step_s: float = 0.25
    sigma_hz: float = 2.0
    compute_region: bool = True  # región de incertidumbre (valle de coste) para los mejores pares
    uncertainty_half_m: float = 3000.0
    uncertainty_step_m: float = 150.0
    uncertainty_pairs: int = 3
    region_chi2: float = 6.0  # Δχ² (~95% con 2 parámetros) ...
    region_corr: float = 5.0  # ... inflado por correlación entre frames solapados (1 s / 0.2 s)
    region_margin_m: float = 300.0  # margen por errores sistemáticos (interpolación ADS-B, altura, viento): HEURÍSTICO, sin calibrar con datos reales
    earth_curvature: bool = True  # el suelo cae ~d²/2R bajo el plano tangente (70 m a 30 km); False solo para simulaciones planas
    c: float = SPEED_OF_SOUND
    atmosphere: object | None = None  # AtmosphereProfile (viento y temperatura por altura, D-042); si está, sustituye a c, wind y lapse_k en el modelo
    wind: tuple = (0.0, 0.0, 0.0)  # viento uniforme (E, N, U) en m/s; (0,0,0) = sin viento (D-040)
    uncov_sigma: float = 25.0  # residuo (en σ) que se asigna a cada punto de la curva que el vuelo no cubre; 25 = casi descartar, ~2-3 = tolerar curvas con un tramo ajeno (fusionadas con otra ridge)
    f0_drift_sigma: float = 0.0  # >0: f0 con pendiente lineal a ~ N(0, σ²) (fracción por 10 s; régimen del motor, D-043); 0 = f0 constante
    lapse_k: float = 0.0  # gradiente de la velocidad del sonido con la altura (m/s por m); 0 = homogéneo; SOUND_LAPSE_PER_M ≈ 0.0039 (D-039)
    cpa_dt_s: float = 0.5
    cpa_dt_grid_s: float = 2.0  # muestreo del CPA en la etapa 1 (rejilla completa); el refinado usa cpa_dt_s

    @property
    def wind_vec(self) -> np.ndarray | None:
        w = np.asarray(self.wind, dtype=float)
        return w if np.any(w != 0.0) else None


@dataclass
class Region:
    """Conjunto de ubicaciones cuyo coste es compatible con el mínimo (no un punto: un valle).

    Con dos trazas casi paralelas el valle es largo (la posición a lo largo de ellas casi no se mide).
    """

    points: np.ndarray  # (K, 3) celdas dentro del umbral
    threshold: float
    centroid: np.ndarray  # (3,)
    extent_major_m: float
    extent_minor_m: float
    azimuth_deg: float  # eje mayor respecto al norte, 0-180
    truncated: bool  # el conjunto toca el borde de la ventana: puede ser aún mayor
    margin_m: float = 0.0  # margen de modelo que se suma alrededor del valle

    def contains(self, x: np.ndarray, tol_m: float | None = None) -> bool:
        """¿x está en el valle (+ margen de modelo, o `tol_m` si se da)?"""
        tol = self.margin_m if tol_m is None else tol_m
        return bool(np.min(np.linalg.norm(self.points[:, :2] - np.asarray(x, float)[:2], axis=1)) <= tol)


@dataclass
class Candidate:
    icao24s: tuple[str, ...]  # un vuelo por evento, en orden temporal
    x_enu: np.ndarray
    cost: float
    rms_hz: tuple[float, ...]
    f0_hz: tuple[float, ...]
    delta_s: float
    shift_s: float  # t_absoluto = t_grabación + shift_s + delta_s
    heard_cpa: tuple[float, ...]
    coarse_cost: float = float("nan")
    stats: dict = field(default_factory=dict)
    region: Region | None = None
    track_idx: tuple[int, ...] = ()  # índices en la lista de vuelos candidatos (un mismo icao24 puede tener varios tramos)


def _model_g(traj: Trajectory, t_abs: np.ndarray, x: np.ndarray, c: float, lapse: float = 0.0, wind: np.ndarray | None = None, atmos=None) -> np.ndarray:
    """Factor Doppler g(t) = 1/(1+v_r/c) con tiempo de emisión; NaN fuera de cobertura ADS-B.

    `lapse` > 0: c − lapse·h (D-039, descartado con datos reales, D-040). `wind` (3,) m/s en ENU, uniforme (D-040): el sonido viaja sobre el suelo a
    c_eff = c − w·u (u: observador→fuente), y de t = t_e + r/c_eff sale g = 1/(1 + v_r/c_eff + (w·v_perp)/c_eff²), la derivada exacta del retardo.
    `atmos` (AtmosphereProfile, D-042): atmósfera estratificada con viento por altura y refracción; sustituye a c, lapse y wind."""
    if atmos is not None:
        from aswg.search.propagation import stratified_g

        return stratified_g(traj, t_abs, np.asarray(x, dtype=float), atmos)
    te = emission_times(t_abs, traj, x, c, iters=8, lapse=lapse, wind=wind)
    cov = (te >= traj.t_min) & (te <= traj.t_max)
    g = np.full(t_abs.shape, np.nan)
    if cov.any():
        tc = te[cov]
        d = traj.position(tc) - x
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        vel = traj.velocity(tc)
        vr = np.einsum("ij,ij->i", vel, u)
        c_src = c if not lapse else c - lapse * np.clip(d[:, 2], 0.0, None)
        if wind is None:
            g[cov] = 1.0 / (1.0 + vr / c_src)
        else:
            w = np.asarray(wind, dtype=float)
            c_eff = c_src - u @ w
            g[cov] = 1.0 / (1.0 + vr / c_eff + ((vel - vr[:, None] * u) @ w) / c_eff**2)
    return g


def _robust_cost(f: np.ndarray, g: np.ndarray, w: np.ndarray, sigma: float) -> tuple[float, float, float]:
    """(coste, rms Hz, f0*) con f0 óptimo en forma cerrada (modelo f = f0·g) y pérdida soft-L1."""
    ok = np.isfinite(g)
    if ok.sum() < 5:
        return float("inf"), float("nan"), float("nan")
    fo, go, wo = f[ok], g[ok], w[ok]
    f0 = float(np.sum(wo * fo * go) / np.sum(wo * go * go))
    for _ in range(3):
        r = (fo - f0 * go) / sigma
        wr = wo / np.sqrt(1.0 + r * r)
        f0 = float(np.sum(wr * fo * go) / np.sum(wr * go * go))
    r = (fo - f0 * go) / sigma
    rho_ok = 2.0 * (np.sqrt(1.0 + r * r) - 1.0)
    rho_bad = 2.0 * (np.sqrt(1.0 + 25.0**2) - 1.0)  # puntos sin cobertura ADS-B: castigo fuerte
    cost = (np.sum(wo * rho_ok) + np.sum(w[~ok]) * rho_bad) / np.sum(w)
    rms = float(np.sqrt(np.sum(wo * (fo - f0 * go) ** 2) / np.sum(wo)))
    return float(cost), rms, f0


def _robust_cost_batch(
    f: np.ndarray, g: np.ndarray, w: np.ndarray, sigma: float, t: np.ndarray | None = None, drift_sigma: float = 0.0, uncov_sigma: float = 25.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Como `_robust_cost` pero para m desfases a la vez: g es (m, n) con NaN. Devuelve (coste, rms, f0*) de tamaño m.

    Con `drift_sigma` > 0 y los tiempos `t` del evento, f0 puede variar linealmente (régimen del motor, D-043):
    f = f0·(1 + a·(t − t_med)/10 s)·g con a ~ N(0, drift_sigma²) (fracción por 10 s). Es lineal en (β0, β1 = f0·a): se resuelve en
    forma cerrada (2×2 por fila) con IRLS soft-L1 y una penalización (β1/(f0·σ_a))² que evita que la pendiente absorba la geometría.
    """
    ok = np.isfinite(g)
    gz = np.where(ok, g, 0.0)
    wm = w[None, :] * ok
    eps = 1e-12
    f0 = (wm * f[None, :] * gz).sum(1) / np.maximum((wm * gz * gz).sum(1), eps)
    for _ in range(2):
        r = (f[None, :] - f0[:, None] * gz) / sigma
        wr = wm / np.sqrt(1.0 + r * r)
        f0 = (wr * f[None, :] * gz).sum(1) / np.maximum((wr * gz * gz).sum(1), eps)
    pen = 0.0
    model = f0[:, None] * gz
    if drift_sigma > 0.0 and t is not None:
        tau = (t - np.sum(w * t) / np.sum(w)) / 10.0
        h = gz * tau[None, :]
        lam = (sigma / (np.maximum(f0, 1.0) * drift_sigma)) ** 2
        wr = wm / np.sqrt(1.0 + ((f[None, :] - model) / sigma) ** 2)
        for _ in range(3):
            sgg, sgh, shh = (wr * gz * gz).sum(1), (wr * gz * h).sum(1), (wr * h * h).sum(1) + lam
            sfg, sfh = (wr * f[None, :] * gz).sum(1), (wr * f[None, :] * h).sum(1)
            det = np.maximum(sgg * shh - sgh * sgh, eps)
            b0, b1 = (sfg * shh - sfh * sgh) / det, (sgg * sfh - sgh * sfg) / det
            model = b0[:, None] * gz + b1[:, None] * h
            wr = wm / np.sqrt(1.0 + ((f[None, :] - model) / sigma) ** 2)
        f0 = b0
        pen = (b1 / (np.maximum(b0, 1.0) * drift_sigma)) ** 2
    r = (f[None, :] - model) / sigma
    rho_bad = 2.0 * (np.sqrt(1.0 + uncov_sigma**2) - 1.0)  # puntos de la curva fuera de la cobertura del vuelo (D-043: ajustable)
    cost = ((wm * 2.0 * (np.sqrt(1.0 + r * r) - 1.0)).sum(1) + (w[None, :] * ~ok).sum(1) * rho_bad + pen) / w.sum()
    rms = np.sqrt((wm * (f[None, :] - model) ** 2).sum(1) / np.maximum(wm.sum(1), eps))
    cost = np.where(ok.sum(1) >= 5, cost, np.inf)
    return cost, rms, f0


def score_tuple(
    tracks: list[FlightTrack],
    x: np.ndarray,
    events: list[EventObs],
    cfg: SearchConfig,
    s_center: float | None = None,
    s_half: float = 3.0,
    hints: tuple[float, ...] | None = None,
) -> Candidate | None:
    """Coste de que el evento i sea el vuelo tracks[i], para un observador en `x`.

    Hay UN desfase desconocido s entre el reloj de la grabación y UTC, común a todos los eventos. Sin
    `s_center` se busca alrededor de la alineación por el CPA del evento 1 (±3σ de su t_sigma, máx.
    `max_shift_window_s`), de grueso (0.5 s) a fino (0.125 s). Con `s_center` (desfase absoluto ya hallado para
    esta combinación, p. ej. en la etapa gruesa) solo se busca en ±`s_half`: en ubicaciones vecinas el desfase
    verdadero es el mismo. OJO: mover al observador Δx a lo largo de la traza exige cambiar s en Δx/v; una
    ventana demasiado estrecha recorta artificialmente el valle de incertidumbre (visto en un test). Los puntos del ridge traen su
    tiempo de grabación, así que NO se usan los t_cpa medidos de los demás eventos. La curva modelada se
    calcula una vez en una rejilla fina y se interpola para cada desfase.
    """
    n = len(events)
    cps = [
        cpa_points(t.trajectory, x, cfg.c, cfg.cpa_dt_s, t_hint=None if hints is None else hints[i])
        for i, t in enumerate(tracks)
    ]
    if not all(cp.valid[0] for cp in cps):
        return None
    shift = float(cps[0].t_cpa[0] - events[0].t_cpa)
    if s_center is None:
        half_w = float(np.clip(3.0 * events[0].t_sigma, 1.5, cfg.max_shift_window_s))
        lo, hi, step = -half_w, half_w, (0.5 if half_w > 3.0 else cfg.delta_step_s)
    else:
        lo, hi = s_center - shift - s_half, s_center - shift + s_half
        step = 0.5 if s_half > 3.0 else cfg.delta_step_s
    ti = [ev.t + shift for ev in events]
    t_lo = min(t.min() for t in ti) + lo - 0.5
    t_hi = max(t.max() for t in ti) + hi + 0.5
    grids = []
    for i in range(n):
        gt = np.arange(ti[i].min() + lo - 0.5, ti[i].max() + hi + 0.5, 0.2)
        grids.append((gt, _model_g(tracks[i].trajectory, gt, x, cfg.c, cfg.lapse_k, cfg.wind_vec, cfg.atmosphere)))

    def evaluate(deltas: np.ndarray):
        costs, rms, f0s = [], [], []
        for i in range(n):
            gt, gg = grids[i]
            g = np.interp(ti[i][None, :] + deltas[:, None], gt, gg)
            c_i, r_i, f_i = _robust_cost_batch(events[i].f, g, events[i].w, cfg.sigma_hz, events[i].t, cfg.f0_drift_sigma, cfg.uncov_sigma)
            costs.append(c_i)
            rms.append(r_i)
            f0s.append(f_i)
        return np.mean(costs, axis=0), rms, f0s

    deltas = np.arange(lo, hi + 1e-9, step)
    total, rms, f0s = evaluate(deltas)
    jb = int(np.argmin(total))
    if not np.isfinite(total[jb]):
        return None
    if step > cfg.delta_step_s:  # afinado alrededor del mejor desfase grueso
        fine = np.arange(deltas[jb] - step, deltas[jb] + step + 1e-9, 0.125)
        total, rms, f0s = evaluate(fine)
        deltas, jb = fine, int(np.argmin(total))
    return Candidate(
        icao24s=tuple(t.icao24 for t in tracks),
        x_enu=np.asarray(x, float).copy(),
        cost=float(total[jb]),
        rms_hz=tuple(float(r[jb]) for r in rms),
        f0_hz=tuple(float(f[jb]) for f in f0s),
        delta_s=float(deltas[jb]),
        shift_s=shift,
        heard_cpa=tuple(float(cp.t_cpa[0]) for cp in cps),
    )


def score_pair(
    tr_a: FlightTrack, tr_b: FlightTrack, x: np.ndarray, events: list[EventObs], cfg: SearchConfig
) -> Candidate | None:
    return score_tuple([tr_a, tr_b], x, events, cfg)


EARTH_R = 6371000.0


def make_grid(
    half_m: float,
    step_m: float,
    height_m: float,
    center: tuple[float, float] = (0.0, 0.0),
    curvature: bool = False,
) -> np.ndarray:
    """Rejilla de observadores en ENU. `height_m` = altura sobre el suelo local del observador
    (relativa al elipsoide en el origen); con `curvature` el suelo cae -(e²+n²)/2R respecto al plano."""
    ax = np.arange(-half_m, half_m + 1e-9, step_m)
    e, n = np.meshgrid(ax + center[0], ax + center[1])
    e, n = e.ravel(), n.ravel()
    z = np.full(e.size, height_m)
    if curvature:
        z = z - (e**2 + n**2) / (2.0 * EARTH_R)
    return np.column_stack([e, n, z])


def _region(
    c0: Candidate, tracks: list[FlightTrack], events: list[EventObs], cfg: SearchConfig
) -> Region | None:
    grid = make_grid(
        cfg.uncertainty_half_m, cfg.uncertainty_step_m, cfg.obs_height_m, (c0.x_enu[0], c0.x_enu[1]), cfg.earth_curvature
    )
    cps = [cpa_points(t.trajectory, grid, cfg.c, cfg.cpa_dt_s) for t in tracks]
    h = cfg.uncertainty_step_m / np.sqrt(2.0)
    pre = np.logical_and.reduce([cp.valid for cp in cps])
    for k in range(1, len(events)):  # poda barata antes de puntuar
        off = events[k].t_cpa - events[0].t_cpa
        tol = max(cfg.offset_tol_s, 2.0 * np.hypot(events[0].t_sigma, events[k].t_sigma)) + h * (
            1.0 / np.maximum(cps[0].speed, 1.0) + 1.0 / np.maximum(cps[k].speed, 1.0)
        )
        pre &= np.abs((cps[k].t_cpa - cps[0].t_cpa) - off) <= tol
    idx = np.nonzero(pre)[0]
    costs = np.full(idx.size, np.inf)
    for k, g in enumerate(idx):
        c = score_tuple(tracks, grid[g], events, cfg, s_center=c0.shift_s + c0.delta_s, s_half=cfg.max_shift_window_s, hints=c0.heard_cpa)
        if c is not None:
            costs[k] = c.cost
    if not np.isfinite(costs).any():
        return None
    kmin = int(np.argmin(costs))
    if costs[kmin] < c0.cost:  # el barrido ancho encontró un mínimo mejor que el del refinado local
        c1 = score_tuple(
            tracks, grid[idx[kmin]], events, cfg, s_center=c0.shift_s + c0.delta_s, s_half=cfg.max_shift_window_s, hints=c0.heard_cpa
        )
        if c1 is not None:
            for fld in ("x_enu", "cost", "rms_hz", "f0_hz", "delta_s", "shift_s", "heard_cpa"):
                setattr(c0, fld, getattr(c1, fld))
    thr = float(costs.min() + cfg.region_chi2 * cfg.region_corr / sum(ev.w.sum() for ev in events))
    pts = grid[idx[costs <= thr]]
    xy = pts[:, :2]
    cen = xy.mean(axis=0)
    if len(xy) >= 3:
        w, v = np.linalg.eigh(np.cov((xy - cen).T) + 1e-9 * np.eye(2))
        major = v[:, 1]
    else:
        major = np.array([1.0, 0.0])
    minor = np.array([-major[1], major[0]])
    proj_a, proj_b = (xy - cen) @ major, (xy - cen) @ minor
    step = cfg.uncertainty_step_m
    half = cfg.uncertainty_half_m
    edge = np.any(np.abs(xy - np.array([c0.x_enu[0], c0.x_enu[1]])) >= half - 1e-6)
    return Region(
        points=pts,
        threshold=thr,
        centroid=np.array([cen[0], cen[1], pts[:, 2].mean()]),
        extent_major_m=float(np.ptp(proj_a) + step),
        extent_minor_m=float(np.ptp(proj_b) + step),
        azimuth_deg=float(np.degrees(np.arctan2(major[0], major[1])) % 180.0),
        truncated=bool(edge),
        margin_m=cfg.region_margin_m,
    )


def locate(
    events: list[EventObs],
    tracks: list[FlightTrack],
    cfg: SearchConfig | None = None,
    stats_out: dict | None = None,
) -> list[Candidate]:
    """Devuelve candidatos ordenados por coste (menor = mejor), uno por combinación de vuelos.

    `events` en orden temporal (>= 2). `stats_out`, si se pasa, se rellena con contadores por etapa
    (útil si no hay candidatos).
    """
    cfg = cfg or SearchConfig()
    n_ev = len(events)
    if n_ev < 2:
        raise ValueError("se necesitan al menos 2 eventos")
    if cfg.candidate_classes is not None:
        cand = [t for t in tracks if t.engine_class in cfg.candidate_classes]
    else:
        cand = [t for t in tracks if is_propeller_candidate(t.engine_class, cfg.include_unknown_types)]
    if len(cand) < n_ev:
        return []
    grid = make_grid(cfg.region_half_m, cfg.step_m, cfg.obs_height_m, cfg.region_center_m, cfg.earth_curvature)
    offs = [ev.t_cpa - events[0].t_cpa for ev in events]

    # Etapa 1: CPA de cada vuelo en las celdas cercanas a su traza (se reutiliza para silencio).
    # Solo importan celdas a menos de d_max de la caja envolvente de la traza; el resto queda inválido.
    h = cfg.step_m / np.sqrt(2.0)
    d_max = max(ev.d_range[1] for ev in events) + h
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
    # Tolerancias por discretización: el observador verdadero está a <= step/√2 de su celda.
    # Eso mueve d_cpa hasta h metros y el CPA a lo largo de la traza hasta h/v segundos.
    masks = [
        V & (D >= ev.d_range[0] - h) & (D <= ev.d_range[1] + h) & (S >= ev.v_range[0]) & (S <= ev.v_range[1])
        for ev in events
    ]
    stats = stats_out if stats_out is not None else {}
    stats.update(n_prop_tracks=len(cand), n_cells=int(grid.shape[0]), n_events=n_ev)
    stats["warnings"] = [
        f"evento {i + 1}: ajuste rectilíneo con rms {ev.rms_hz:.1f} Hz (pasada no rectilínea o ridge dudoso)"
        for i, ev in enumerate(events)
        if ev.rms_hz > 1.5
    ]
    stats["stage1"] = tuple(int(m.sum()) for m in masks)

    # Etapa 2: combinaciones (un vuelo por evento) con desfases de CPAs oídos compatibles
    # Etapa 3: silencio entre el primer y el último evento
    survivors: list[tuple[tuple[int, ...], int]] = []
    n_combos = n_silent_rejected = 0
    inv_s = 1.0 / np.maximum(S, 1.0)
    for ia in np.nonzero(masks[0].any(axis=1))[0]:
        compat = []
        cells_ok = masks[0][ia].copy()
        for k in range(1, n_ev):
            tol = max(cfg.offset_tol_s, 2.0 * np.hypot(events[0].t_sigma, events[k].t_sigma)) + h * (inv_s[ia][None, :] + inv_s)
            ck = masks[k] & (np.abs((T - T[ia][None, :]) - offs[k]) <= tol)
            ck[ia] = False
            compat.append(ck)
            cells_ok &= ck.any(axis=0)
        for g in np.nonzero(cells_ok)[0]:
            for combo in product(*[np.nonzero(ck[:, g])[0] for ck in compat]):
                chosen = (int(ia), *map(int, combo))
                if len(set(chosen)) < n_ev:
                    continue
                n_combos += 1
                quiet = V[:, g] & (D[:, g] < cfg.audible_range_m - h)  # solo si claramente audible
                quiet &= (T[:, g] > T[chosen[0], g] + cfg.silence_guard_s) & (T[:, g] < T[chosen[-1], g] - cfg.silence_guard_s)
                quiet[list(chosen)] = False
                if quiet.any():
                    n_silent_rejected += 1
                    continue
                survivors.append((chosen, int(g)))
    stats.update(stage2_cells=n_combos, stage3_rejected=n_silent_rejected, stage3_cells=len(survivors))

    # Etapa 4: scoring grueso; varias celdas distintas por combinación, luego top_pairs combinaciones
    cells: dict[tuple[int, ...], list[Candidate]] = {}
    for chosen, g in survivors:
        c = score_tuple([cand[i] for i in chosen], grid[g], events, cfg)
        if c is not None:
            c.coarse_cost = c.cost
            cells.setdefault(chosen, []).append(c)
    picked: dict[tuple[int, ...], list[Candidate]] = {}
    for chosen, lst in cells.items():
        keep: list[Candidate] = []
        for c in sorted(lst, key=lambda c: c.cost):
            if all(np.linalg.norm(c.x_enu[:2] - k.x_enu[:2]) >= 2.0 * cfg.step_m for k in keep):
                keep.append(c)
            if len(keep) >= cfg.coarse_keep:
                break
        picked[chosen] = keep
    top = sorted(picked.items(), key=lambda kv: kv[1][0].cost)[: cfg.top_pairs]
    stats["pairs_scored"] = len(cells)

    # Etapa 5: refinado local alrededor de cada celda gruesa elegida
    out: list[Candidate] = []
    half = 0.75 * cfg.step_m
    for chosen, keep in top:
        trs = [cand[i] for i in chosen]
        best = keep[0]
        for c0 in keep:
            fine = make_grid(half, cfg.refine_step_m, cfg.obs_height_m, (c0.x_enu[0], c0.x_enu[1]), curvature=cfg.earth_curvature)
            for x in fine:
                c = score_tuple(trs, x, events, cfg, s_center=c0.shift_s + c0.delta_s, s_half=8.0, hints=c0.heard_cpa)
                if c is not None and c.cost < best.cost:
                    c.coarse_cost = c0.coarse_cost
                    best = c
        best.track_idx = chosen
        out.append(best)
    out.sort(key=lambda c: c.cost)
    for c in out:
        c.stats = stats
    if cfg.compute_region:
        for c in out[: cfg.uncertainty_pairs]:
            c.region = _region(c, [cand[i] for i in c.track_idx], events, cfg)
        out.sort(key=lambda c: c.cost)  # _region puede haber movido el mínimo
    return out

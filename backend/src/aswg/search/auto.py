"""Localización AUTOMÁTICA de una grabación: audio + ADS-B → pareja de vuelos + ubicación (D-036/D-037).

Sin ventanas de tiempo ni bandas manuales:
  1. `detect_curves` (multirresolución) → grupos de curvas solapadas → un evento por grupo (la más empinada y la de mayor
     puntuación) → `EventObs`. Se descartan los casi planos (caída < `min_drop_hz`).
  2. `prescreen`: una pasada para todos los eventos (coste exacto sobre la trayectoria ADS-B, afinado local, coherencia de
     celda y desfase) → parejas candidatas con (coste, log10p).
  3. `refine_hits`: `locate` con solo los dos vuelos de cada candidata; decisión final por `log10p + k·coste`.
  4. Evidencia directa del espectrograma (`mf_landscape`) alrededor de la solución: pico, región y estimación final.

Límites medidos (ver docs/AUTO_PIPELINE.md): validado con UNA grabación real (pareja #1, ubicación a ~0.6-1 km, cima de
evidencia plana ~±1 km en una dirección) y con simulaciones (decisión final #1 en 5 de 6 intentos, error 10-118 m cuando acierta).
No es un intervalo de confianza: la región es orientativa.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from aswg.adsb.flights import FlightTrack
from aswg.atmosphere import AtmosphereProfile
from aswg.audio.curves import Curve, curve_steepness, curves_to_events, detect_curves
from aswg.audio.events import Event
from aswg.search.locate import Candidate, EventObs, SearchConfig, event_obs_from_event
from aswg.search.prescreen import PairHit, PrescreenConfig, mf_landscape, prescreen, refine_hits

ALL_CLASSES = ("piston", "turboprop", "unknown", "jet")


@dataclass
class AutoConfig:
    min_drop_hz: float = 15.0  # los eventos casi planos los explica cualquier vuelo (visto con audio real)
    rep: str = "both"  # representante de cada grupo de curvas: "steep" (más empinada), "score" (mayor puntuación) o "both"
    k: float = 2.0  # peso del coste en la puntuación final log10p + k·coste (la decisión final fue insensible a k de 0 a 16)
    n_refine: int = 15  # parejas que se pasan a locate
    top_pairs: int = 60
    detect: dict = field(default_factory=lambda: {"min_dur_s": 12.0, "z_low": 2.5, "min_hi": 8})
    evidence: bool = True  # evidencia directa del espectrograma (≈ +10-60 s)
    evidence_half_m: float = 3000.0
    evidence_step_m: float = 500.0
    fine_step_m: float = 250.0
    region_margin: float = 0.2  # celdas a <= margen del pico de evidencia (heurístico: un solo caso real)
    weather: Callable[[float], AtmosphereProfile] | None = None  # instante UTC (epoch) → perfil de atmósfera (D-042); None = sonido homogéneo


@dataclass
class RankedPair:
    hit: PairHit
    cand: Candidate | None
    score: float  # log10p + k·coste de locate (menor = mejor)


@dataclass
class AutoResult:
    events: list[Event]
    obs: list[EventObs]
    ranked: list[RankedPair]
    x_locate: np.ndarray | None  # ENU de la mejor pareja según locate
    x_evidence: np.ndarray | None  # ENU del pico de evidencia (paso fino)
    evidence: dict | None  # offs, total, pico, celdas cercanas al pico (ENU)
    stats: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    atmosphere: AtmosphereProfile | None = None  # perfil usado en la solución principal (si hubo meteorología)
    alt: dict | None = None  # solución con sonido homogéneo cuando la principal usa meteorología: {x_locate, x_evidence}


def _group_curves(curves: list[Curve]) -> list[list[Curve]]:
    """Grupos de curvas solapadas (≥ 50 % del tramo más corto) con la de mayor puntuación como cabeza."""
    groups: list[list[Curve]] = []
    for c in sorted(curves, key=lambda c: -c.score):
        for g in groups:
            lo, hi = max(c.t[0], g[0].t[0]), min(c.t[-1], g[0].t[-1])
            if hi - lo >= 0.5 * min(c.t[-1] - c.t[0], g[0].t[-1] - g[0].t[0]):
                g.append(c)
                break
        else:
            groups.append([c])
    return groups


def curves_to_event_list(curves: list[Curve], ac: AutoConfig) -> tuple[list[Event], int]:
    """Curvas → eventos (ordenados por tiempo). Devuelve (eventos, nº de grupos)."""
    groups = _group_curves(curves)
    reps: list[Curve] = []
    for g in groups:
        steep = max(g, key=curve_steepness)
        for c in {"steep": [steep], "score": [g[0]], "both": [steep] if steep is g[0] else [steep, g[0]]}[ac.rep]:
            if float(np.mean(c.f[:3]) - np.mean(c.f[-3:])) >= ac.min_drop_hz:
                reps.append(c)
    return curves_to_events(reps), len(groups)


def auto_locate(
    y: np.ndarray,
    sr: int,
    tracks: list[FlightTrack],
    cfg: SearchConfig,
    ac: AutoConfig | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> AutoResult:
    """Pipeline completo. `tracks` debe estar ya recortado a la ventana horaria plausible de la grabación (si no, es más lento y
    admite más coincidencias). `progress(etapa, fracción)` se llama en cada etapa."""
    ac = ac or AutoConfig()
    cfg = replace(cfg, candidate_classes=ALL_CLASSES, audible_range_m=0.0)
    emit = progress or (lambda stage, frac: None)
    t0 = time.time()
    stats: dict = {"n_tracks": len(tracks)}
    warnings: list[str] = []

    emit("Detectando curvas Doppler", 0.02)
    curves = detect_curves(y, sr, **ac.detect)
    events, n_groups = curves_to_event_list(curves, ac)
    stats.update(n_curves=len(curves), n_groups=n_groups, n_events=len(events), t_detect_s=round(time.time() - t0, 1))
    obs = [event_obs_from_event(e) for e in events]
    if len(obs) < 2:
        warnings.append(f"se detectaron {len(obs)} eventos útiles (caída ≥ {ac.min_drop_hz:.0f} Hz); hacen falta al menos 2")
        return AutoResult(events, obs, [], None, None, None, stats, warnings)
    if len(tracks) < 2:
        warnings.append("hay menos de 2 vuelos en la ventana de ADS-B")
        return AutoResult(events, obs, [], None, None, None, stats, warnings)
    if len(tracks) > 500:
        warnings.append(f"{len(tracks)} vuelos candidatos: restringe la ventana horaria para acelerar y reducir falsas coincidencias")

    emit("Buscando parejas coherentes con ADS-B", 0.15)
    res = prescreen(obs, tracks, cfg, PrescreenConfig(top_pairs=ac.top_pairs, override_ranges=True),
                    progress=lambda k, n: emit(f"Buscando parejas coherentes con ADS-B ({k}/{n} eventos)", 0.15 + 0.40 * k / n))
    stats.update(res.stats)
    hs = res.all_hits
    if not hs:
        warnings.append("ninguna pareja de eventos es coherente con el ADS-B de la ventana")
        return AutoResult(events, obs, [], None, None, None, stats, warnings)

    def comb(h: PairHit) -> float:
        return h.logp + ac.k * h.cost

    union: list[PairHit] = []
    seen: set = set()
    by_comb = sorted(hs, key=comb)
    for h in by_comb[:8] + sorted(hs, key=lambda h: h.cost)[:4] + sorted(hs, key=lambda h: h.logp)[:4] + by_comb[8:ac.n_refine]:
        key = (h.ev_i, h.ev_j, h.tr_i, h.tr_j)
        if key not in seen and len(union) < ac.n_refine:
            seen.add(key)
            union.append(h)
    res.hits = union

    emit("Refinando parejas con locate", 0.55)
    refined = refine_hits(res, obs, cfg, top=len(union))
    ranked = sorted(
        (RankedPair(h, c, np.inf if c is None else float(h.logp + ac.k * c.cost)) for h, c in refined),
        key=lambda r: r.score,
    )
    ranked = [r for r in ranked if r.cand is not None]
    stats["t_pairs_s"] = round(time.time() - t0, 1)
    if not ranked:
        warnings.append("locate no devolvió candidatos para ninguna pareja")
        return AutoResult(events, obs, [], None, None, None, stats, warnings)
    best = ranked[0]
    x_loc = np.asarray(best.cand.x_enu, dtype=float)
    shift_abs = float(best.cand.shift_s + best.cand.delta_s)
    # la misma pareja de vuelos con otro representante del mismo evento es la MISMA hipótesis: no cuenta como rival
    rival = next((r for r in ranked[1:] if set(r.cand.icao24s) != set(best.cand.icao24s)), None)
    if rival is not None and rival.score - best.score < 0.3:
        warnings.append(f"otra pareja ({', '.join(rival.cand.icao24s)}) queda muy cerca en puntuación ({rival.score:.2f} frente a {best.score:.2f}): decisión poco clara")

    h = best.hit
    pair_obs, pair_tr = [obs[h.ev_i], obs[h.ev_j]], [res.tracks[h.tr_i], res.tracks[h.tr_j]]

    def evidence_for(cfg_use: SearchConfig, cand: Candidate, x0: np.ndarray, shift: float):
        mf = mf_landscape(y, sr, pair_obs, pair_tr, tuple(cand.f0_hz), x0, shift, cfg_use, half_m=ac.evidence_half_m, step_m=ac.evidence_step_m)
        tot, offs = mf["total"], mf["offs"]
        iy, ix = np.unravel_index(np.argmax(tot), tot.shape)
        x_pk = np.array([x0[0] + offs[ix], x0[1] + offs[iy], x0[2]])
        mf2 = mf_landscape(y, sr, pair_obs, pair_tr, tuple(cand.f0_hz), x_pk, shift, cfg_use, half_m=ac.evidence_step_m * 2.0, step_m=ac.fine_step_m)
        jy, jx = np.unravel_index(np.argmax(mf2["total"]), mf2["total"].shape)
        x_fine = np.array([x_pk[0] + mf2["offs"][jx], x_pk[1] + mf2["offs"][jy], x_pk[2]])
        near = tot >= tot[iy, ix] - ac.region_margin
        ny, nx = np.nonzero(near)
        ev = {
            "peak": float(tot[iy, ix]), "at_locate": float(tot[offs.size // 2, offs.size // 2]),
            "points": np.stack([x0[0] + offs[nx], x0[1] + offs[ny], np.full(nx.size, x0[2])], axis=1), "step_m": ac.evidence_step_m,
            "truncated": bool(near[0, :].any() or near[-1, :].any() or near[:, 0].any() or near[:, -1].any()), "margin": ac.region_margin,
        }
        return x_fine, ev

    x_ev, evidence = None, None
    if ac.evidence:
        emit("Evidencia directa del espectrograma", 0.8)
        x_ev, evidence = evidence_for(cfg, best.cand, x_loc, shift_abs)

    atmosphere, alt = None, None
    if ac.weather is not None:
        emit("Meteorología: viento y temperatura por altura", 0.88)
        try:
            t_utc = float(np.mean(best.cand.heard_cpa))
            atmosphere = ac.weather(t_utc)
            res.hits = [best.hit]
            cand_a = refine_hits(res, obs, replace(cfg, atmosphere=atmosphere), top=1)[0][1]
            if cand_a is None:
                raise RuntimeError("locate no devolvió candidato con la atmósfera")
            alt = {"x_locate": x_loc, "x_evidence": x_ev, "cost": float(best.cand.cost)}
            best = RankedPair(best.hit, cand_a, float(best.hit.logp + ac.k * cand_a.cost))
            ranked[0] = best
            x_loc = np.asarray(cand_a.x_enu, dtype=float)
            shift_abs = float(cand_a.shift_s + cand_a.delta_s)
            if ac.evidence:
                emit("Evidencia con la atmósfera", 0.93)
                x_ev, evidence = evidence_for(replace(cfg, atmosphere=atmosphere), cand_a, x_loc, shift_abs)
            stats["weather"] = {"source": atmosphere.source, "cost_homogeneous": alt["cost"], "cost_atmosphere": float(cand_a.cost)}
        except Exception as e:  # noqa: BLE001
            atmosphere, alt = None, None
            warnings.append(f"meteorología no disponible ({type(e).__name__}: {e}); se usa sonido homogéneo")
    if evidence is not None and evidence["truncated"]:
        warnings.append("la región de evidencia toca el borde de la malla: puede ser mayor")
    stats["t_total_s"] = round(time.time() - t0, 1)
    emit("Terminado", 1.0)
    return AutoResult(events, obs, ranked, x_loc, x_ev, evidence, stats, warnings, atmosphere, alt)


def region_shape(points: np.ndarray, step_m: float) -> tuple[np.ndarray, float, float, float]:
    """(centroide, semieje mayor total en m, menor en m, azimut 0-180° respecto al norte) de un conjunto de celdas ENU.
    La extensión suma el tamaño de una celda para que una sola celda no dé 0."""
    p = points[:, :2]
    c = p.mean(axis=0)
    if len(p) < 2:
        return np.array([c[0], c[1], points[0, 2]]), step_m, step_m, 0.0
    _, v = np.linalg.eigh(np.cov((p - c).T))  # columnas ordenadas de menor a mayor varianza
    major_axis = v[:, 1]  # (E, N) del eje mayor
    proj = (p - c) @ np.stack([major_axis, v[:, 0]], axis=1)
    ext = np.ptp(proj, axis=0) + step_m
    az = float(np.degrees(np.arctan2(major_axis[0], major_axis[1])) % 180.0)
    return np.array([c[0], c[1], points[:, 2].mean()]), float(ext[0]), float(ext[1]), az

"""Selección AUTOMÁTICA de la pareja de eventos por coherencia con ADS-B (D-036) sobre el audio real.

Autosuficiente y multiplataforma: cada paso intermedio se guarda en --cache y se reutiliza.
  1. Audio → WAV mono a 2 kHz (ffmpeg, si --audio no es ya un .wav).
  2. WAV → curvas Doppler (`detect_curves`, la parte lenta; se cachea en curves.pkl).
  3. ADS-B → pistas (`build_tracks`) de una caja alrededor de --origin (se cachea en tracks_<día>.pkl).
     Necesita el CSV canónico del día (scripts/adsblol_fetch.py lo genera) o, si ya tienes tracks_<día>.pkl, nada más.
  4. group_events → curves_to_events → prescreen → refine_hits (locate con solo los dos vuelos de cada pareja).
Con --truth a38237,a1dfeb imprime el rango de la pareja conocida en el preajuste y en `locate`.

Ejemplo (desde la carpeta aswg/ del repo):
  python scripts/real_audio/auto_pairs.py --truth a38237,a1dfeb
"""
import argparse
import datetime as dt
import pathlib
import pickle
import shutil
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))

import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--audio", default=str(ROOT / "backend" / "data" / "Unknown location sound.webm"))
ap.add_argument("--cache", default=str(ROOT / "scripts" / "real_audio" / "_cache"))
ap.add_argument("--day", default="2026-09-08")
ap.add_argument("--window", nargs=2, default=["20:15", "21:05"], help="ventana horaria UTC HH:MM HH:MM")
ap.add_argument("--adsb-csv", default=None, help="por defecto backend/data/processed/adsb_<día>.csv.gz")
ap.add_argument("--types", default=str(ROOT / "backend" / "data" / "raw" / "icao_types.json"))
ap.add_argument("--origin", nargs=2, type=float, default=[40.87640272275212, -73.52621126294873], help="LAT LON")
ap.add_argument("--box", nargs=2, type=float, default=[0.30, 0.40], help="semicaja ±LAT ±LON (grados) de pistas")
ap.add_argument("--center", nargs=2, type=float, default=[6000.0, -4500.0], help="centro (E N) de la región en m")
ap.add_argument("--half", type=float, default=15000.0)
ap.add_argument("--step", type=float, default=500.0)
ap.add_argument("--max-cost", type=float, default=3.0)
ap.add_argument("--top-pairs", type=int, default=60)
ap.add_argument("--refine", type=int, default=15, help="parejas que se pasan a locate")
ap.add_argument("--truth", default=None, help="icao24 de la pareja conocida, separados por coma")
ap.add_argument("--rep", choices=["steep", "score", "both"], default="both",
                help="curva que representa a cada grupo de curvas solapadas: la más empinada (group_events), la de mayor puntuación, o ambas")
ap.add_argument("--min-drop-hz", type=float, default=15.0, help="descarta eventos cuya caída neta sea menor (los casi planos los explica cualquier vuelo)")
ap.add_argument("--truth-rec", nargs="*", type=float, default=[1282.0, 2156.1], help="t_cpa (s de grabación) de cada vuelo de --truth, en orden (D-034)")
ap.add_argument("--obs-enu", nargs=2, type=float, default=[0.0, 0.0], help="posición verdadera E N (m) respecto a --origin, para el diagnóstico")
ap.add_argument("--trust-ranges", action="store_true", help="usa los rangos d/v del ajuste rectilíneo de cada evento (por defecto se ignoran: excluyeron al PC12)")
ap.add_argument("--model", choices=["exact", "rectilinear"], default="exact", help="coste del preajuste (el rectilíneo falló con el PC12 y el CRJ9 reales)")
ap.add_argument("--refine-top", type=int, default=2000, help="hipótesis por evento que se afinan en subcelda y desfase fino (0 = sin afinar)")
ap.add_argument("--k", type=float, default=2.0, help="peso del coste en la puntuación combinada: log10p + k·coste (menor = mejor)")
ap.add_argument("--final-step", type=float, default=100.0, help="paso (m) de la pasada final de locate sobre la mejor pareja (0 = sin pasada final)")
ap.add_argument("--landscape", action="store_true", help="con --truth: coste de cada evento de la pareja conocida en una malla alrededor de la posición verdadera (diagnóstico de precisión)")
ap.add_argument("--no-support", action="store_true", help="no busca eventos de apoyo ni reajusta con ellos")
ap.add_argument("--support-cost", type=float, default=0.35, help="coste máximo para aceptar un evento de apoyo")
ap.add_argument("--support-shift", type=float, default=4.0, help="|δ| máximo (s) de un evento de apoyo: coherencia temporal con el desfase de la pareja")
ap.add_argument("--support-min-drop", type=float, default=30.0, help="caída mínima (Hz) de un evento de apoyo: los casi planos los explica cualquier vuelo")
ap.add_argument("--region-margin", type=float, default=0.30, help="margen de coste sobre el mínimo para la región plausible (heurístico: calibrado con UN caso real, donde la posición verdadera estaba +0.25 sobre el mínimo)")
ap.add_argument("--f0-drift", type=float, default=0.006, help="σ de la pendiente lineal de f0 (fracción por 10 s; régimen del motor, D-043). 0 = f0 constante")
ap.add_argument("--uncov-sigma", type=float, default=25.0, help="residuo (σ) por punto de curva fuera de la cobertura del vuelo; 25 = casi descartar, 2-3 = tolerar curvas con un tramo ajeno")
ap.add_argument("--no-drift-prescreen", action="store_true", help="no hace el segundo preajuste con pendiente de f0 (por defecto se hacen dos —sin y con pendiente— y se refina la unión de candidatas)")
ap.add_argument("--atmosphere", action="store_true", help="usa la atmósfera estratificada (c y viento por altura, Open-Meteo a mitad de ventana) en refinado, locate y pasada final; el preajuste sigue homogéneo (rápido)")
ap.add_argument("--no-mf", action="store_true", help="omite el paisaje de evidencia directa del espectrograma")
ap.add_argument("--c", type=float, default=343.0, help="velocidad del sonido (m/s) del modelo; 331.3 + 0.606·T(°C); a altura el aire es más frío que en el suelo")
ap.add_argument("--altitude-correction", action="store_true", help="DESCARTADA con datos reales (D-040: empeora, el PC12 a 5.5 km pide c≈338 y el modelo daba 321); solo para experimentos")
ap.add_argument("--wind", nargs=2, type=float, default=[0.0, 0.0], metavar=("E", "N"), help="viento uniforme (m/s hacia el este, hacia el norte) del modelo (D-040)")
ap.add_argument("--wind-sweep", action="store_true", help="con --truth: barre el viento (±16 m/s) y muestra el coste de la pareja en la posición verdadera y el error de locate con los mejores vientos")
ap.add_argument("--wind-fit", action="store_true", help="SIN verdad: locate con posición libre para cada viento (±16 m/s, paso 4): coste y, si hay --obs-enu y la #1 es la pareja conocida, error; ¿el viento de menor coste da menos error?")
ap.add_argument("--weather", action="store_true", help="descarga de Open-Meteo el viento y la temperatura por altura del día y la hora del paso y compara por ingrediente (T, viento, refracción) con la solución homogénea (D-042)")
ap.add_argument("--insecure", action="store_true", help="con --weather: NO verifica los certificados TLS de la descarga (solo si falla con CERTIFICATE_VERIFY_FAILED)")
ap.add_argument("--weather-json", default=None, help="en vez de descargar, usa una respuesta guardada de Open-Meteo (p. ej. scripts/real_audio/_cache/atmosphere/*.json)")
ap.add_argument("--c-sweep", action="store_true", help="barre la velocidad del sonido (334-346 m/s) para la pareja #1: coste, rms por evento, posición y, con --truth, el coste en la posición verdadera")
ap.add_argument("--rebuild", action="store_true", help="ignora la caché de curvas y pistas")
args = ap.parse_args()

cache = pathlib.Path(args.cache)
cache.mkdir(parents=True, exist_ok=True)
t_all = time.time()

# ---- 1-2. curvas
curves_pkl = cache / "curves.pkl"
if curves_pkl.exists() and not args.rebuild:
    curves = pickle.load(open(curves_pkl, "rb"))
    print(f"curvas en caché: {len(curves)} ({curves_pkl})", flush=True)
else:
    from scipy.io import wavfile

    from aswg.audio.curves import detect_curves

    audio = pathlib.Path(args.audio)
    if not audio.exists():
        sys.exit(f"no encuentro el audio: {audio} (usa --audio)")
    wav = audio
    if audio.suffix.lower() != ".wav":
        wav = cache / "audio_2k.wav"
        if not wav.exists() or args.rebuild:
            if shutil.which("ffmpeg") is None:
                sys.exit("falta ffmpeg en el PATH para convertir el audio; o pasa --audio con un WAV mono a 2 kHz")
            subprocess.run(["ffmpeg", "-y", "-i", str(audio), "-ac", "1", "-ar", "2000", str(wav)], check=True)
    sr, y = wavfile.read(str(wav))
    y = y.astype(float) / 32768.0 if y.dtype.kind == "i" else y.astype(float)
    if y.ndim > 1:
        y = y.mean(axis=1)
    print(f"detect_curves sobre {y.size / sr:.0f} s de audio a {sr} Hz (tarda varios minutos)...", flush=True)
    t0 = time.time()
    curves = detect_curves(y, sr, min_dur_s=12.0, z_low=2.5, min_hi=8)
    print(f"  {len(curves)} curvas en {time.time() - t0:.0f} s", flush=True)
    pickle.dump(curves, open(curves_pkl, "wb"))

# ---- 3. pistas ADS-B
tracks_pkl = cache / f"tracks_{args.day}.pkl"
if tracks_pkl.exists() and not args.rebuild:
    origin, tracks = pickle.load(open(tracks_pkl, "rb"))
    print(f"pistas en caché: {len(tracks)} ({tracks_pkl})", flush=True)
else:
    from aswg.adsb.aircraft_types import load_type_table
    from aswg.adsb.flights import build_tracks
    from aswg.adsb.loader import AdsbTable, load_csv

    csv = pathlib.Path(args.adsb_csv or ROOT / "backend" / "data" / "processed" / f"adsb_{args.day}.csv.gz")
    if not csv.exists():
        sys.exit(f"no encuentro el ADS-B del día: {csv}\n(usa --adsb-csv, o genera el CSV con scripts/adsblol_fetch.py --date {args.day})")
    tab = load_csv(str(csv))
    lat0, lon0 = args.origin
    m = (np.abs(tab.lat - lat0) < args.box[0]) & (np.abs(tab.lon - lon0) < args.box[1])
    sub = AdsbTable(*(getattr(tab, k)[m] for k in ("icao24", "t", "lat", "lon", "alt_m", "alt_is_baro", "type_code", "gs_ms", "track_deg", "vrate_ms")))
    origin = (lat0, lon0, 0.0)
    types = load_type_table(args.types) if pathlib.Path(args.types).exists() else None
    tracks = build_tracks(sub, origin, type_table=types, max_gap_s=60.0, min_points=6)
    print(f"{len(tab)} muestras → {len(sub)} en la caja → {len(tracks)} pistas", flush=True)
    pickle.dump((origin, tracks), open(tracks_pkl, "wb"))

# ---- 4. eventos, preajuste, refinado
from aswg.audio.curves import curves_to_events  # noqa: E402
from aswg.geo.enu import enu_to_geodetic  # noqa: E402
from dataclasses import replace  # noqa: E402

from aswg.search.locate import SearchConfig, event_obs_from_event  # noqa: E402
from aswg.constants import SOUND_LAPSE_PER_M  # noqa: E402
from aswg.search.cpa import cpa_points  # noqa: E402
from aswg.search.locate import locate  # noqa: E402
from aswg.search.prescreen import PrescreenConfig, prescreen, mf_landscape, refine_hits, support_events, uncertainty_region  # noqa: E402

from aswg.audio.curves import curve_steepness  # noqa: E402
from aswg.audio.events import Event  # noqa: E402,F401


def make_groups(curves):
    """Mismo criterio que group_events (solape >= 50% con la curva de mayor puntuación del grupo), devolviendo todos los miembros."""
    groups = []
    for c in sorted(curves, key=lambda c: -c.score):
        for g in groups:
            lo, hi = max(c.t[0], g[0].t[0]), min(c.t[-1], g[0].t[-1])
            if hi - lo >= 0.5 * min(c.t[-1] - c.t[0], g[0].t[-1] - g[0].t[0]):
                g.append(c)
                break
        else:
            groups.append([c])
    return groups


groups = make_groups(curves)
reps, labels = [], []
for gi, g in enumerate(groups):
    steep = max(g, key=curve_steepness)
    cand = {"steep": [steep], "score": [g[0]], "both": [steep] if steep is g[0] else [steep, g[0]]}[args.rep]
    for c in cand:
        drop = float(np.mean(c.f[:3]) - np.mean(c.f[-3:]))
        if drop >= args.min_drop_hz:
            reps.append(c)
            labels.append((gi, "empinada" if c is steep else "mayor puntuación"))
evs = curves_to_events(reps)  # ordena por t[0]
order = sorted(range(len(reps)), key=lambda k: reps[k].t[0])
labels = [labels[k] for k in order]
obs = [event_obs_from_event(e) for e in evs]
print(f"{len(curves)} curvas → {len(groups)} grupos → {len(obs)} eventos (rep={args.rep}, caída ≥ {args.min_drop_hz:.0f} Hz)", flush=True)


def ts(hhmm: str) -> float:
    return dt.datetime.strptime(f"{args.day} {hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp()


fmt = lambda x: dt.datetime.fromtimestamp(x, dt.timezone.utc).strftime("%H:%M:%S")  # noqa: E731

classes = ("piston", "turboprop", "unknown", "jet")
tracks = [q for q in tracks if q.t1 >= ts(args.window[0]) and q.t0 <= ts(args.window[1]) and q.engine_class in classes]
print(f"{len(tracks)} pistas en la ventana {args.window[0]}–{args.window[1]} UTC", flush=True)

cfg = SearchConfig(
    region_half_m=args.half, region_center_m=tuple(args.center), step_m=args.step,
    audible_range_m=0.0, candidate_classes=classes, uncertainty_pairs=2, uncov_sigma=args.uncov_sigma, c=args.c, lapse_k=SOUND_LAPSE_PER_M if args.altitude_correction else 0.0, wind=(args.wind[0], args.wind[1], 0.0),
)

truth = set(args.truth.split(",")) if args.truth else None
truth_q: dict = {}
truth_ev: dict = {}
if truth:
    from aswg.search.cpa import cpa_points
    from aswg.search.locate import _model_g, _robust_cost

    xo = np.array([args.obs_enu[0], args.obs_enu[1], cfg.obs_height_m])
    tl = args.truth.split(",")
    print("\n=== DIAGNÓSTICO con la verdad conocida (modelo EXACTO, vuelo verdadero en la ubicación verdadera) ===")
    for k, icao in enumerate(tl):
        if k >= len(args.truth_rec):
            break
        pieces = [q for q in tracks if q.icao24 == icao]
        best = None
        for q in pieces:
            try:
                cp = cpa_points(q.trajectory, xo[None, :], cfg.c, cfg.cpa_dt_grid_s)
            except Exception:
                continue
            if cp.valid[0] and (best is None or cp.d_cpa[0] < best[1]):
                best = (q, float(cp.d_cpa[0]), float(cp.t_cpa[0]), float(cp.speed[0]))
        if best is None:
            print(f"  {icao}: sin pista que pase por la ubicación verdadera (¿ventana/caja?)")
            continue
        q, d, tcpa, v = best
        truth_q[icao] = q
        shift = tcpa - args.truth_rec[k]
        alt_ = float(q.trajectory.position(np.array([tcpa - d / cfg.c]))[0, 2] - xo[2])  # altura sobre el observador cuando emitió el CPA
        print(f"  vuelo {icao} ({q.type_code or '?'}, {q.engine_class}): d_cpa {d:.0f} m, v {v:.1f} m/s, altura {alt_:.0f} m (c a esa altura con gradiente estándar: {cfg.c - SOUND_LAPSE_PER_M * alt_:.1f} m/s), CPA {fmt(tcpa)} UTC → debe sonar hacia t = {args.truth_rec[k]:.0f} s (desfase {shift:.0f} s)")
        for ci, c in enumerate(curves):
            if c.t[-1] < args.truth_rec[k] - 100 or c.t[0] > args.truth_rec[k] + 100:
                continue
            sweep = [(_robust_cost(c.f, _model_g(q.trajectory, c.t + shift + dd, xo, cfg.c, cfg.lapse_k, cfg.wind_vec), np.clip(c.z, 1.0, None), cfg.sigma_hz), dd) for dd in np.arange(-20, 20.1, 1.0)]
            (cost, rms, _), dd = min(sweep, key=lambda x: x[0][0])
            gi = next(i for i, g in enumerate(groups) if any(c is m for m in g))
            ev_idx = [i for i, r in enumerate([reps[o] for o in order]) if r is c]
            if ev_idx and (icao not in truth_ev or cost < truth_ev[icao][1]):
                truth_ev[icao] = (ev_idx[0], cost, shift)
            print(f"    curva {ci:2d} score {c.score:5.1f} t {c.t[0]:6.0f}-{c.t[-1]:6.0f} f {c.f[0]:4.0f}→{c.f[-1]:4.0f} Hz | grupo {gi}{' -> es evento ev%02d' % ev_idx[0] if ev_idx else ' (NO es evento)'} | coste exacto {cost:6.3f} rms {rms:5.1f} Hz (desfase {dd:+.0f} s)")

t0 = time.time()
res = prescreen(obs, tracks, cfg, PrescreenConfig(max_cost=args.max_cost, top_pairs=args.top_pairs, override_ranges=not args.trust_ranges, model=args.model, refine_top=args.refine_top))
res_b = None
if args.f0_drift > 0 and not args.no_drift_prescreen:  # D-043: segundo preajuste con pendiente de f0; sus mejores parejas se suman a las candidatas
    t_b = time.time()
    res_b = prescreen(obs, tracks, replace(cfg, f0_drift_sigma=args.f0_drift), PrescreenConfig(max_cost=args.max_cost, top_pairs=args.top_pairs, override_ranges=not args.trust_ranges, model=args.model, refine_top=args.refine_top))
    print(f"prescreen con pendiente de f0: {time.time() - t_b:.0f} s", flush=True)
cfg = replace(cfg, f0_drift_sigma=args.f0_drift)  # refinado, locate y pasada final con pendiente de f0

if args.atmosphere:  # D-043: tras el preajuste (homogéneo, barato) el resto usa c y viento por altura
    try:
        from aswg.atmosphere import fetch_profile, profile_from_openmeteo

        t_mid = 0.5 * (ts(args.window[0]) + ts(args.window[1]))
        if args.weather_json:
            import json as _j0

            prof0 = profile_from_openmeteo(_j0.load(open(args.weather_json)), t_mid, source="open-meteo/archivo")
        else:
            prof0 = fetch_profile(origin[0], origin[1], t_mid, cache_dir=pathlib.Path(args.cache) / "atmosphere", insecure=True if args.insecure else None)
        cfg = replace(cfg, atmosphere=prof0)
        print(f"atmósfera estratificada activa (refinado en adelante): {prof0.source}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"(sin atmósfera estratificada: {type(e).__name__}: {e}); sigo con el modelo homogéneo", flush=True)
print(f"prescreen {time.time() - t0:.0f} s | {res.stats}", flush=True)

print("\nMejor coste barato por evento (inf = ningún vuelo lo explica):")
for i, (e, b) in enumerate(zip(obs, res.event_best)):
    print(f"  ev{i:02d} t_cpa {e.t_cpa:7.1f} s  dur {np.ptp(e.t):4.0f} s  f {e.f[0]:5.0f}→{e.f[-1]:5.0f} Hz  mejor coste {b:6.3f}  rangos fiables: {e.ranges_trusted}")

def order_by(hits, how):
    return sorted(hits, key=(lambda x: x.logp) if how == "evidence" else (lambda x: x.cost))


if truth and res.items:
    print("\n=== CALIBRACIÓN del modelo barato con la verdad (celda de rejilla más cercana al observador) ===")
    g0 = int(np.argmin(np.hypot(res.grid[:, 0] - args.obs_enu[0], res.grid[:, 1] - args.obs_enu[1])))
    near_cells = np.nonzero(np.hypot(res.grid[:, 0] - res.grid[g0, 0], res.grid[:, 1] - res.grid[g0, 1]) <= 1.5 * args.step)[0]
    for icao, q in truth_q.items():
        if q not in res.tracks:
            print(f"  {icao}: filtrado por clase/ventana, no entra en la búsqueda")
            continue
        fi = res.tracks.index(q)
        k = [kk for kk, icao_ in enumerate(args.truth.split(",")) if icao_ == icao][0]
        for e, ev in enumerate(obs):
            if ev.t[-1] < args.truth_rec[k] - 60 or ev.t[0] > args.truth_rec[k] + 60:
                continue
            ia, ig, co, lp, n_all = res.items[e]
            sel = (ia == fi) & np.isin(ig, near_cells)
            best_all = int(np.argmin(co)) if co.size else None
            line = f"  ev{e:02d} ({ev.f[0]:.0f}→{ev.f[-1]:.0f} Hz, {np.ptp(ev.t):.0f} s, {n_all} hipótesis) vs {icao}: "
            if sel.any():
                kk = int(np.argmin(np.where(sel, co, np.inf)))
                line += f"coste barato {co[kk]:.3f}, log10 fracción {lp[kk]:.2f}, {int((co < co[kk]).sum())} hipótesis mejores"
            else:
                line += "NINGUNA hipótesis con ese vuelo en la celda verdadera (filtros geométricos o coste > max_cost)"
            if best_all is not None:
                line += f" | mejor del evento: {res.tracks[ia[best_all]].icao24} coste {co[best_all]:.3f} a {np.hypot(*(res.grid[ig[best_all], :2] - np.array(args.obs_enu))):.0f} m"
            print(line)

comb = lambda h: h.logp + args.k * h.cost  # noqa: E731
print("\nTop parejas por COSTE, por EVIDENCIA (rareza del ajuste) y COMBINADA (log10p + k·coste):")
by_cost, by_ev, by_comb = order_by(res.all_hits, "cost"), order_by(res.all_hits, "evidence"), sorted(res.all_hits, key=comb)
for how, lst in (("coste", by_cost), ("evidencia", by_ev), ("combinada", by_comb)):
    print(f"  -- por {how}")
    for r, h in enumerate(lst[:8]):
        mark = "  <== pareja conocida" if truth and set(h.icao24s) == truth else ""
        print(f"    #{r + 1:2d} ev({h.ev_i},{h.ev_j}) {h.icao24s} coste {h.cost:.3f} log10p {h.logp:.1f} comb {comb(h):.2f} apoyo {h.n_support}{mark}")
if truth:
    for how, lst in (("coste", by_cost), ("evidencia", by_ev), ("combinada", by_comb)):
        rk = [r + 1 for r, h in enumerate(lst) if set(h.icao24s) == truth]
        print(f"Rango de la pareja conocida por {how}: {rk or f'no está en las {len(lst)} parejas'}")

union, seen = [], set()
for h in by_comb[:8] + by_cost[:4] + by_ev[:4] + by_comb[8:args.refine]:
    k_ = (h.ev_i, h.ev_j, h.tr_i, h.tr_j)
    if k_ not in seen and len(union) < args.refine:
        seen.add(k_)
        union.append(h)
if res_b is not None:
    from dataclasses import replace as _dr

    key_ = lambda h: (h.ev_i, h.ev_j, h.tr_i, h.tr_j)  # noqa: E731
    lb = {key_(h): h.logp for h in res_b.all_hits}
    for h in sorted(res_b.all_hits, key=comb)[: max(3, args.refine // 3)]:
        if key_(h) not in seen:
            seen.add(key_(h))
            union.append(h)
    union = [_dr(h, logp=min(h.logp, lb.get(key_(h), h.logp))) for h in union]  # evidencia: la mejor de los dos preajustes
    print(f"candidatas: {len(union)} (preajuste sin pendiente + {len(union) - min(args.refine, len(by_comb))} de la rama con pendiente)", flush=True)
res.hits = union
t0 = time.time()
ref = refine_hits(res, obs, cfg, top=len(union))
ref = sorted(ref, key=lambda hc: np.inf if hc[1] is None else hc[0].logp + args.k * hc[1].cost)  # decisión final: log10p + k·coste de locate
print(f"\nrefine ({len(union)} parejas) {time.time() - t0:.0f} s. Resultado final (ordenado por log10p + k·coste de locate):")
for r, (h, c) in enumerate(ref[:10]):
    if c is None:
        print(f"  #{r + 1} ev({h.ev_i},{h.ev_j}) {h.icao24s}: sin candidato")
        continue
    la, lo, _ = enu_to_geodetic(c.x_enu[None, :], origin)
    mark = "  <== pareja conocida" if truth and set(c.icao24s) == truth else ""
    print(f"  #{r + 1} ev({h.ev_i},{h.ev_j}) {c.icao24s} locate {c.cost:.3f} log10p {h.logp:.1f} final {h.logp + args.k * c.cost:.2f} ({la[0]:.5f}, {lo[0]:.5f}) CPAs {[fmt(x) for x in c.heard_cpa]} UTC{mark}")
if truth:
    kr = [r + 1 for r, (h, c) in enumerate(ref) if c is not None and set(c.icao24s) == truth]
    print(f"\nRango de la pareja conocida tras locate (puntuación final): {kr or 'no aparece'}")
if args.final_step > 0 and ref and ref[0][1] is not None:
    h, c = ref[0]
    cfg_f = replace(cfg, region_center_m=(float(c.x_enu[0]), float(c.x_enu[1])), region_half_m=3.0 * args.step, step_m=args.final_step)
    res.hits = [h]
    fin = refine_hits(res, obs, cfg_f, top=1)[0][1]
    if fin is not None:
        la, lo, _ = enu_to_geodetic(fin.x_enu[None, :], origin)
        err = float(np.hypot(fin.x_enu[0] - args.obs_enu[0], fin.x_enu[1] - args.obs_enu[1]))
        print(f"\nPasada final de locate (paso {args.final_step:.0f} m, ±{3 * args.step:.0f} m) sobre la #1 {fin.icao24s}: coste {fin.cost:.3f} → ({la[0]:.5f}, {lo[0]:.5f})")
        if truth and set(fin.icao24s) == truth:
            print(f"  error respecto a la posición verdadera (--obs-enu): {err:.0f} m")
if not args.no_support and ref and ref[0][1] is not None:
    h, c = ref[0]
    shift_abs = float(c.shift_s + c.delta_s)
    print(f"\n=== EVENTOS DE APOYO en la ubicación de la #1 (desfase {shift_abs:.0f} s): ¿qué otros eventos encajan allí? ===")
    sup = support_events(obs, res.tracks, c.x_enu, shift_abs, {h.ev_i, h.ev_j}, cfg)
    cand_acc = []
    for e, lst in sorted(sup.items()):
        if not lst or lst[0][0] > 1.0:
            continue
        line = "  ".join(f"{res.tracks[k].icao24} coste {cst:.3f} (δ {dl:+.0f} s)" for cst, k, dl in lst[:2])
        drop_e = float(obs[e].f[:3].mean() - obs[e].f[-3:].mean())
        ok = (lst[0][0] <= args.support_cost and (len(lst) < 2 or lst[1][0] >= 1.5 * lst[0][0])
              and abs(lst[0][2]) <= args.support_shift and drop_e >= args.support_min_drop)
        print(f"  ev{e:02d} t_cpa {obs[e].t_cpa:6.0f} s {obs[e].f[0]:.0f}→{obs[e].f[-1]:.0f} Hz: {line}{'   (candidato)' if ok else ''}")
        if ok:
            cand_acc.append((lst[0][0], e, lst[0][1], lst[0][2]))
    # un solo evento por vuelo (distinto de los de la pareja) y sin solapar con los ya elegidos: fragmentos del mismo paso no cuentan dos veces
    used_icao = {res.tracks[h.tr_i].icao24, res.tracks[h.tr_j].icao24}
    used_ev = [h.ev_i, h.ev_j]
    accepted = []
    for cst, e, k, dl in sorted(cand_acc):
        icao_k = res.tracks[k].icao24
        clash = icao_k in used_icao or any(
            abs(obs[e].t_cpa - obs[u].t_cpa) < 30.0
            or (min(obs[e].t[-1], obs[u].t[-1]) - max(obs[e].t[0], obs[u].t[0])) >= 0.5 * min(np.ptp(obs[e].t), np.ptp(obs[u].t))
            for u in used_ev
        )
        if not clash:
            accepted.append((e, k, dl))
            used_icao.add(icao_k)
            used_ev.append(e)
            print(f"  -> se usa ev{e:02d} con {icao_k} (coste {cst:.3f})")
    if accepted:
        chosen = [(h.ev_i, h.tr_i, None), (h.ev_j, h.tr_j, None)] + accepted[:3]
        evs_j, trs_j = [], []
        for e, k, dl in sorted(chosen, key=lambda z: obs[z[0]].t_cpa):
            cp = cpa_points(res.tracks[k].trajectory, np.asarray(c.x_enu)[None, :], cfg.c, cfg.cpa_dt_grid_s)
            evs_j.append(replace(obs[e], t_cpa=float(cp.t_cpa[0]) - shift_abs - (dl or 0.0), t_sigma=4.0))
            trs_j.append(res.tracks[k])
        cfg_j = replace(cfg, region_center_m=(float(c.x_enu[0]), float(c.x_enu[1])), region_half_m=3.0 * args.step, step_m=250.0,
                        candidate_classes=("piston", "turboprop", "unknown", "jet"))
        t0 = time.time()
        joint = locate(evs_j, trs_j, cfg_j)
        if joint:
            j = joint[0]
            la, lo, _ = enu_to_geodetic(j.x_enu[None, :], origin)
            err = float(np.hypot(j.x_enu[0] - args.obs_enu[0], j.x_enu[1] - args.obs_enu[1]))
            print(f"  Ajuste conjunto con {len(evs_j)} eventos ({', '.join(j.icao24s)}): coste {j.cost:.3f} → ({la[0]:.5f}, {lo[0]:.5f}) en {time.time() - t0:.0f} s"
                  + (f" | error respecto a --obs-enu: {err:.0f} m (la pareja sola: {np.hypot(c.x_enu[0] - args.obs_enu[0], c.x_enu[1] - args.obs_enu[1]):.0f} m)" if truth else ""))
        else:
            print("  El ajuste conjunto no devolvió candidatos.")
    else:
        print("  Ningún evento de apoyo válido (distinto vuelo, sin solapar) cumple el criterio.")

if ref and ref[0][1] is not None:
    h, c = ref[0]
    shift_abs = float(c.shift_s + c.delta_s)
    offs, grid_c = uncertainty_region([obs[h.ev_i], obs[h.ev_j]], [res.tracks[h.tr_i], res.tracks[h.tr_j]], c.x_enu, shift_abs, cfg,
                                      half_m=3000.0, step_m=500.0)
    cmin = float(grid_c.min())
    inside = grid_c <= cmin + args.region_margin
    iy, ix = np.unravel_index(np.argmin(grid_c), grid_c.shape)
    ys, xs_ = np.nonzero(inside)
    print(f"\n=== REGIÓN PLAUSIBLE de la #1 (coste ≤ mínimo {cmin:.3f} + {args.region_margin:.2f}; malla ±3 km, paso 500 m; heurístico, sin calibrar) ===")
    print(f"  {inside.sum()} celdas de {inside.size} | extensión E-O {np.ptp(offs[xs_]) + 500:.0f} m, N-S {np.ptp(offs[ys]) + 500:.0f} m"
          f" | centroide ΔE {offs[xs_].mean():+.0f} m, ΔN {offs[ys].mean():+.0f} m respecto a la solución")
    tx = ty = None
    if truth and set(c.icao24s) == truth:
        tx, ty = args.obs_enu[0] - c.x_enu[0], args.obs_enu[1] - c.x_enu[1]
    for r in range(offs.size - 1, -1, -1):
        row = ""
        for q in range(offs.size):
            ch = "*" if (r, q) == (iy, ix) else ("#" if inside[r, q] else ".")
            if tx is not None and abs(offs[q] - tx) <= 250 and abs(offs[r] - ty) <= 250:
                ch = "T" if ch != "*" else "X"
            row += ch + " "
        print(f"   N{offs[r]:+5.0f}  {row}")
    print("   (E de -3000 a +3000 m; * = mínimo; # = región; T = posición verdadera; X = coinciden)")
    if tx is not None:
        qi, ri = int(np.argmin(np.abs(offs - tx))), int(np.argmin(np.abs(offs - ty)))
        if abs(tx) <= 3000 and abs(ty) <= 3000:
            print(f"  posición verdadera: {'DENTRO' if inside[ri, qi] else 'FUERA'} de la región (coste ahí {grid_c[ri, qi]:.3f})")
        else:
            print("  posición verdadera fuera de la malla")

if not args.no_mf and ref and ref[0][1] is not None:
    wav_path = pathlib.Path(args.cache) / "audio_2k.wav"
    if not wav_path.exists() and pathlib.Path(args.audio).suffix.lower() == ".wav":
        wav_path = pathlib.Path(args.audio)
    if wav_path.exists():
        from scipy.io import wavfile

        h, c = ref[0]
        sr_, y_ = wavfile.read(str(wav_path))
        y_ = y_.astype(float) / 32768.0 if y_.dtype.kind == "i" else y_.astype(float)
        if y_.ndim > 1:
            y_ = y_.mean(axis=1)
        t0 = time.time()
        shift_abs = float(c.shift_s + c.delta_s)
        mf = mf_landscape(y_, sr_, [obs[h.ev_i], obs[h.ev_j]], [res.tracks[h.tr_i], res.tracks[h.tr_j]], tuple(c.f0_hz), c.x_enu, shift_abs, cfg,
                          half_m=3000.0, step_m=500.0)
        offs_m, tot = mf["offs"], mf["total"]
        iy, ix = np.unravel_index(np.argmax(tot), tot.shape)
        print(f"\n=== EVIDENCIA DIRECTA DEL ESPECTROGRAMA (media de z blanqueado a lo largo de la curva predicha; mayor = mejor; {time.time() - t0:.0f} s) ===")
        print(f"  pico {tot[iy, ix]:.2f} en ΔE {offs_m[ix]:+.0f} m, ΔN {offs_m[iy]:+.0f} m respecto a la solución de locate; en la solución: {tot[offs_m.size // 2, offs_m.size // 2]:.2f}")
        near = tot >= tot[iy, ix] - 0.15
        print(f"  celdas a ≤ 0.15 del pico: {near.sum()} | extensión E-O {np.ptp(offs_m[np.nonzero(near)[1]]) + 500:.0f} m, N-S {np.ptp(offs_m[np.nonzero(near)[0]]) + 500:.0f} m")
        tx_ = ty_ = None
        if truth and set(c.icao24s) == truth:
            tx_, ty_ = args.obs_enu[0] - c.x_enu[0], args.obs_enu[1] - c.x_enu[1]
            if abs(tx_) <= 3000 and abs(ty_) <= 3000:
                qi, ri = int(np.argmin(np.abs(offs_m - tx_))), int(np.argmin(np.abs(offs_m - ty_)))
                print(f"  posición verdadera (celda más cercana): evidencia {tot[ri, qi]:.2f} ({tot[iy, ix] - tot[ri, qi]:+.2f} bajo el pico)")
        print("  mapa (×10; filas N de +3000 a -3000 m, columnas E de -3000 a +3000 m):")
        for r in range(offs_m.size - 1, -1, -1):
            row = ""
            for q in range(offs_m.size):
                mark = " "
                if tx_ is not None and abs(offs_m[q] - tx_) <= 250 and abs(offs_m[r] - ty_) <= 250:
                    mark = "T"
                if (r, q) == (iy, ix):
                    mark = "*" if mark == " " else "X"
                row += f"{tot[r, q] * 10:5.0f}{mark}"
            print(f"   N{offs_m[r]:+5.0f} {row}")
        print("  (T = posición verdadera, * = pico, X = coinciden)")
        # pasada fina del pico (paso 250 m, ±1 km) y estimación final con las dos posiciones lado a lado
        x_pk = np.array([c.x_enu[0] + offs_m[ix], c.x_enu[1] + offs_m[iy], c.x_enu[2]])
        mf2 = mf_landscape(y_, sr_, [obs[h.ev_i], obs[h.ev_j]], [res.tracks[h.tr_i], res.tracks[h.tr_j]], tuple(c.f0_hz), x_pk, shift_abs, cfg,
                           half_m=1000.0, step_m=250.0)
        jy, jx = np.unravel_index(np.argmax(mf2["total"]), mf2["total"].shape)
        x_fin = np.array([x_pk[0] + mf2["offs"][jx], x_pk[1] + mf2["offs"][jy], x_pk[2]])
        la_l, lo_l, _ = enu_to_geodetic(np.asarray(c.x_enu)[None, :], origin)
        la_f, lo_f, _ = enu_to_geodetic(x_fin[None, :], origin)
        print("\n=== ESTIMACIÓN FINAL ===")
        print(f"  locate (coste de ridges):        ({la_l[0]:.5f}, {lo_l[0]:.5f})")
        print(f"  pico de evidencia (paso 250 m):  ({la_f[0]:.5f}, {lo_f[0]:.5f})  a {np.hypot(*(x_fin[:2] - np.asarray(c.x_enu)[:2])):.0f} m de la anterior")
        print("  incertidumbre orientativa: ~±1 km en la dirección en que la cima es plana (ver mapa), no es un intervalo de confianza")
        if truth and set(c.icao24s) == truth:
            print(f"  error respecto a --obs-enu: locate {np.hypot(*(np.asarray(c.x_enu)[:2] - np.array(args.obs_enu))):.0f} m | pico de evidencia {np.hypot(*(x_fin[:2] - np.array(args.obs_enu))):.0f} m")
    else:
        print("\n(Sin WAV en caché: omito la evidencia directa del espectrograma; pasa --audio con un .wav o ejecuta sin --rebuild tras generar audio_2k.wav)")

if (args.weather or args.weather_json) and ref and ref[0][1] is not None:
    import json as _json

    from scipy.io import wavfile as _wf

    from aswg.atmosphere import fetch_profile, profile_from_openmeteo
    from aswg.search.locate import _model_g, _robust_cost

    h, c0 = ref[0]
    t_utc = float(np.mean(c0.heard_cpa))
    try:
        if args.weather_json:
            prof = profile_from_openmeteo(_json.load(open(args.weather_json)), t_utc, source="open-meteo/archivo")
        else:
            prof = fetch_profile(origin[0], origin[1], t_utc, cache_dir=pathlib.Path(args.cache) / "atmosphere", insecure=True if args.insecure else None)
    except Exception as e:  # noqa: BLE001
        prof = None
        print(f"\n(No se pudo obtener la atmósfera: {type(e).__name__}: {e})")
    if prof is not None:
        print("\n=== METEOROLOGÍA (propagación estratificada con refracción, D-042) ===")
        print(prof.summary())
        wav_path = pathlib.Path(args.cache) / "audio_2k.wav"
        if not wav_path.exists() and pathlib.Path(args.audio).suffix.lower() == ".wav":
            wav_path = pathlib.Path(args.audio)
        y_w = sr_w = None
        if wav_path.exists():
            sr_w, y_w = _wf.read(str(wav_path))
            y_w = y_w.astype(float) / 32768.0 if y_w.dtype.kind == "i" else y_w.astype(float)
            y_w = y_w.mean(axis=1) if y_w.ndim > 1 else y_w
        variants = [(f"homogénea (c = {args.c:.0f})", None), ("perfil de temperatura (sin viento)", prof.without_wind()), ("solo viento (c del suelo)", prof.isothermal()),
                    ("T + viento, rayos rectos", prof.straight_rays()), ("completa (T + viento + refracción)", prof)]
        known_ = bool(truth) and set(c0.icao24s) == truth
        print("  variante                              coste locate   rms (Hz)       error locate | error pico evidencia | en la posición verdadera: rms (Hz), coste medio")
        for name, atm in variants:
            cfg_v = replace(cfg, atmosphere=atm)
            res.hits = [h]
            o = refine_hits(res, obs, cfg_v, top=1)[0][1]
            if o is None:
                print(f"  {name:<36} sin candidato")
                continue
            el = f"{np.hypot(o.x_enu[0] - args.obs_enu[0], o.x_enu[1] - args.obs_enu[1]):6.0f} m" if known_ else "     —"
            ee = "          —"
            if y_w is not None:
                xl = np.asarray(o.x_enu, dtype=float)
                sh = float(o.shift_s + o.delta_s)
                po, pt = [obs[h.ev_i], obs[h.ev_j]], [res.tracks[h.tr_i], res.tracks[h.tr_j]]
                m1 = mf_landscape(y_w, sr_w, po, pt, tuple(o.f0_hz), xl, sh, cfg_v, half_m=3000.0, step_m=500.0)
                iy, ix = np.unravel_index(np.argmax(m1["total"]), m1["total"].shape)
                xp = np.array([xl[0] + m1["offs"][ix], xl[1] + m1["offs"][iy], xl[2]])
                m2 = mf_landscape(y_w, sr_w, po, pt, tuple(o.f0_hz), xp, sh, cfg_v, half_m=1000.0, step_m=250.0)
                jy, jx = np.unravel_index(np.argmax(m2["total"]), m2["total"].shape)
                xf = np.array([xp[0] + m2["offs"][jx], xp[1] + m2["offs"][jy], xp[2]])
                ee = f"{np.hypot(xf[0] - args.obs_enu[0], xf[1] - args.obs_enu[1]):9.0f} m" if known_ else "          —"
            tru_ = ""
            if truth and len(truth_ev) == 2:
                names_t = list(truth_ev)
                s0_t = float(np.mean([truth_ev[n][2] for n in names_t]))
                xo_t = np.array([args.obs_enu[0], args.obs_enu[1], cfg.obs_height_m])
                cc, rr = [], []
                for n in names_t:
                    e = obs[truth_ev[n][0]]
                    b_ = min((_robust_cost(e.f, _model_g(truth_q[n].trajectory, e.t + s0_t + dl, xo_t, cfg.c, 0.0, None, atm), e.w, cfg.sigma_hz) for dl in np.arange(-8.0, 8.1, 1.0)), key=lambda z: z[0])
                    cc.append(b_[0]); rr.append(b_[1])
                tru_ = f" | {rr[0]:5.2f}, {rr[1]:5.2f}  coste {np.mean(cc):.3f}"
            print(f"  {name:<36} {o.cost:9.3f}    {', '.join(f'{r_:.2f}' for r_ in o.rms_hz):<12} {el} | {ee} |{tru_}")
        print("  (lo que importa: la variante que baje el coste y el error respecto a la homogénea; si ninguna ayuda, la meteorología no explica el desajuste)")

if args.wind_fit and ref and ref[0][1] is not None:
    h, c0 = ref[0]
    ws = np.arange(-16.0, 16.1, 4.0)
    cost_t = np.full((ws.size, ws.size), np.nan)
    err_t = np.full((ws.size, ws.size), np.nan)
    known = bool(truth) and set(c0.icao24s) == truth
    print("\n=== AJUSTE DE VIENTO CON POSICIÓN LIBRE (locate con los dos vuelos de la #1 para cada viento; no usa la verdad para elegir) ===")
    t0w = time.time()
    for iy, wn in enumerate(ws):
        for ix, we in enumerate(ws):
            res.hits = [h]
            o = refine_hits(res, obs, replace(cfg, wind=(float(we), float(wn), 0.0)), top=1)[0][1]
            if o is not None:
                cost_t[iy, ix] = o.cost
                err_t[iy, ix] = np.hypot(o.x_enu[0] - args.obs_enu[0], o.x_enu[1] - args.obs_enu[1])
    print(f"  ({time.time() - t0w:.0f} s) coste de locate ×1000 (filas: viento N de +16 a -16 m/s; columnas: viento E de -16 a +16 m/s):")
    for iy in range(ws.size - 1, -1, -1):
        print("   N" + f"{ws[iy]:+4.0f}  " + " ".join(f"{cost_t[iy, ix] * 1000:5.0f}" for ix in range(ws.size)))
    if known:
        print("  error de posición (m) respecto a --obs-enu (misma disposición):")
        for iy in range(ws.size - 1, -1, -1):
            print("   N" + f"{ws[iy]:+4.0f}  " + " ".join(f"{err_t[iy, ix]:5.0f}" for ix in range(ws.size)))
    flat = np.argsort(np.where(np.isnan(cost_t), np.inf, cost_t), axis=None)[:5]
    print("  los 5 vientos de menor coste de locate:")
    for k_ in flat:
        iy, ix = np.unravel_index(k_, cost_t.shape)
        print(f"    ({ws[ix]:+4.0f}, {ws[iy]:+4.0f}) coste {cost_t[iy, ix]:.3f}" + (f", error {err_t[iy, ix]:.0f} m" if known else ""))
    z = ws.size // 2
    print(f"  sin viento: coste {cost_t[z, z]:.3f}" + (f", error {err_t[z, z]:.0f} m" if known else ""))
    if known:
        top5 = [np.unravel_index(k_, cost_t.shape) for k_ in flat]
        print(f"  error medio de esos 5 vientos: {np.mean([err_t[a, b] for a, b in top5]):.0f} m (sin viento {err_t[z, z]:.0f} m)")
    print("  (si el viento de menor coste da un error claramente menor que sin viento y los 5 mejores están agrupados, el viento puede estimarse sin la verdad)")

if args.wind_sweep and truth and len(truth_ev) == 2 and ref and ref[0][1] is not None:
    from aswg.search.locate import _model_g, _robust_cost

    h, c0 = ref[0]
    names_ = list(truth_ev)
    s0_ = float(np.mean([truth_ev[n][2] for n in names_]))
    xo_ = np.array([args.obs_enu[0], args.obs_enu[1], cfg.obs_height_m])
    ws = np.arange(-16.0, 16.1, 4.0)
    dels_ = np.arange(-8.0, 8.1, 1.0)
    tab = np.zeros((ws.size, ws.size))
    rms_ = np.zeros((ws.size, ws.size, 2))
    print("\n=== BARRIDO DE VIENTO (modelo exacto, vuelos verdaderos en la posición verdadera, mejor desfase común ±8 s) ===")
    for iy, wn in enumerate(ws):
        for ix, we in enumerate(ws):
            wv = np.array([we, wn, 0.0]) if (we or wn) else None
            cs = np.zeros(2); rs = np.zeros(2)
            best_m = (np.inf, None, None)
            for dl in dels_:
                cc, rr = [], []
                for n in names_:
                    e = obs[truth_ev[n][0]]
                    r_ = _robust_cost(e.f, _model_g(truth_q[n].trajectory, e.t + s0_ + dl, xo_, cfg.c, cfg.lapse_k, wv), e.w, cfg.sigma_hz)
                    cc.append(r_[0]); rr.append(r_[1])
                if np.mean(cc) < best_m[0]:
                    best_m = (float(np.mean(cc)), cc, rr)
            tab[iy, ix] = best_m[0]
            rms_[iy, ix] = best_m[2]
    print(f"  coste medio ×100 (filas: viento N de +16 a -16 m/s; columnas: viento E de -16 a +16 m/s; sin viento = {tab[ws.size // 2, ws.size // 2] * 100:.0f}):")
    for iy in range(ws.size - 1, -1, -1):
        print("   N" + f"{ws[iy]:+4.0f}  " + " ".join(f"{min(tab[iy, ix] * 100, 9999):5.0f}" for ix in range(ws.size)))
    order_ = np.dstack(np.unravel_index(np.argsort(tab, axis=None), tab.shape))[0][:4]
    print("  mejores vientos (E, N en m/s → coste medio, rms por evento en Hz):")
    for iy, ix in order_:
        print(f"    ({ws[ix]:+4.0f}, {ws[iy]:+4.0f})  coste {tab[iy, ix]:.3f}  rms {rms_[iy, ix, 0]:.2f}, {rms_[iy, ix, 1]:.2f}")
    print("  locate con la pareja #1 y cada viento (error respecto a la posición verdadera):")
    for we, wn in [(0.0, 0.0)] + [(float(ws[ix]), float(ws[iy])) for iy, ix in order_[:3]]:
        res.hits = [h]
        o = refine_hits(res, obs, replace(cfg, wind=(we, wn, 0.0)), top=1)[0][1]
        if o is not None:
            print(f"    viento ({we:+4.0f}, {wn:+4.0f}): coste locate {o.cost:.3f}, rms {', '.join(f'{r_:.2f}' for r_ in o.rms_hz)}, error {np.hypot(o.x_enu[0] - args.obs_enu[0], o.x_enu[1] - args.obs_enu[1]):.0f} m")
    print("  (el viento es un parámetro de molestia: si solo mejora con valores inverosímiles o el error de locate no baja, el viento NO explica el desajuste)")

if args.c_sweep and ref and ref[0][1] is not None:
    h, c0 = ref[0]
    print("\n=== BARRIDO DE LA VELOCIDAD DEL SONIDO (pareja #1; locate con los dos vuelos por cada c) ===")
    if truth and len(truth_ev) == 2:
        from aswg.search.locate import _model_g, _robust_cost
        names_ = list(truth_ev)
        s0_ = float(np.mean([truth_ev[n][2] for n in names_]))
        xo_ = np.array([args.obs_enu[0], args.obs_enu[1], cfg.obs_height_m])
    print("     c    coste locate  rms por evento (Hz)        error de posición   | en la posición verdadera: rms por evento (Hz) y coste medio")
    for cv in np.arange(334.0, 346.1, 1.0):
        res.hits = [h]
        o = refine_hits(res, obs, replace(cfg, c=float(cv)), top=1)[0][1]
        if o is None:
            continue
        err_ = f"{np.hypot(o.x_enu[0] - args.obs_enu[0], o.x_enu[1] - args.obs_enu[1]):7.0f} m" if truth and set(o.icao24s) == truth else "      —"
        tru_ = ""
        if truth and len(truth_ev) == 2:
            rr, cc = [], []
            for n in names_:
                e = obs[truth_ev[n][0]]
                best_ = min((_robust_cost(e.f, _model_g(truth_q[n].trajectory, e.t + s0_ + dl, xo_, float(cv), cfg.lapse_k, cfg.wind_vec), e.w, cfg.sigma_hz) for dl in np.arange(-12.0, 12.1, 0.5)), key=lambda z: z[0])
                cc.append(best_[0]); rr.append(best_[1])
            tru_ = f" | {', '.join(f'{r_:5.2f}' for r_ in rr)}  coste medio {np.mean(cc):.3f}"
        print(f"  {cv:5.0f}   {o.cost:8.3f}     {', '.join(f'{r_:5.2f}' for r_ in o.rms_hz):<22}  {err_}{tru_}")
    print("  (si el coste o el rms bajan claramente para c ≠ 343, el desajuste del modelo es reducible: usa --c o fit_sound_speed)")

if args.landscape and truth and len(truth_ev) == 2:
    from aswg.search.locate import _model_g, _robust_cost

    print("\n=== PAISAJE DE COSTE alrededor de la posición verdadera (modelo exacto; por celda, mejor desfase común ±12 s) ===")
    names = list(truth_ev)
    s0 = float(np.mean([truth_ev[n][2] for n in names]))
    offs = np.arange(-4000.0, 4000.1, 1000.0)
    deltas = np.arange(-12.0, 12.1, 2.0)
    tot = np.zeros((offs.size, offs.size)); per = [np.zeros_like(tot) for _ in names]
    for iy, dn in enumerate(offs):
        for ix, de in enumerate(offs):
            xo2 = np.array([args.obs_enu[0] + de, args.obs_enu[1] + dn, cfg.obs_height_m])
            best = (np.inf, None)
            for dl in deltas:
                cs = []
                for n in names:
                    e = obs[truth_ev[n][0]]
                    g = _model_g(truth_q[n].trajectory, e.t + s0 + dl, xo2, cfg.c, cfg.lapse_k, cfg.wind_vec)
                    cs.append(_robust_cost(e.f, g, e.w, cfg.sigma_hz)[0])
                if np.mean(cs) < best[0]:
                    best = (float(np.mean(cs)), cs)
            tot[iy, ix] = best[0]
            for k_, c_ in enumerate(best[1]):
                per[k_][iy, ix] = c_
    def show(title, m):
        print(f"  {title} (filas: N de +4 km a -4 km; columnas: E de -4 km a +4 km; coste×100)")
        for iy in range(offs.size - 1, -1, -1):
            print("   " + " ".join(f"{min(m[iy, ix] * 100, 9999):5.0f}" for ix in range(offs.size)))
    show("MEDIA de los dos eventos", tot)
    for k_, n in enumerate(names):
        show(f"{n} (ev{truth_ev[n][0]:02d})", per[k_])
    iy, ix = np.unravel_index(np.argmin(tot), tot.shape)
    print(f"  mínimo de la media en E {offs[ix]:+.0f} m, N {offs[iy]:+.0f} m respecto a la posición verdadera (coste {tot[iy, ix]:.3f}; en el centro {tot[offs.size // 2, offs.size // 2]:.3f})")
print(f"\ntotal {time.time() - t_all:.0f} s")

"""Validación Monte Carlo del preajuste (D-036) SIN otra grabación: vuelos REALES de tu ADS-B plantados en audio sintético.

Por intento: elige un punto de escucha al azar, dos vuelos reales del día que pasan a 1.5-7 km (con ≥ 400 s entre ambos),
sintetiza su sonido (Doppler exacto sobre la trayectoria ADS-B) con ruido, añade pasadas FICTICIAS que no están en el ADS-B
(aviones/helicópteros sin transpondedor: distractores) y ejecuta detect_curves → eventos → prescreen → locate.
Informa del rango de la pareja plantada y, sobre todo, cuántas veces queda #1 para distintos pesos k de la puntuación combinada
log10p + k·coste (la forma de ver si k = 4 era sobreajuste a un caso).

Usa las pistas en caché de auto_pairs.py (scripts/real_audio/_cache/tracks_<día>.pkl).
Ejemplo:  python scripts/real_audio/validate_synthetic.py --trials 6 --step 1000
"""
import argparse
import datetime as dt
import pathlib
import pickle
import sys
import time
from dataclasses import replace

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))

import numpy as np  # noqa: E402

from aswg.adsb.trajectory import Trajectory  # noqa: E402
from aswg.audio.curves import curve_steepness, curves_to_events, detect_curves  # noqa: E402
from aswg.search.cpa import cpa_points  # noqa: E402
from aswg.search.locate import SearchConfig, event_obs_from_event  # noqa: E402
from aswg.search.prescreen import PrescreenConfig, prescreen, refine_hits  # noqa: E402
from aswg.sim.synth import synthesize_scene  # noqa: E402
from aswg.sim.trajectories import straight_pass  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(ROOT / "scripts" / "real_audio" / "_cache"))
ap.add_argument("--day", default="2026-09-08")
ap.add_argument("--window", nargs=2, default=["20:15", "21:05"])
ap.add_argument("--center", nargs=2, type=float, default=[6000.0, -4500.0])
ap.add_argument("--half", type=float, default=15000.0)
ap.add_argument("--step", type=float, default=1000.0)
ap.add_argument("--trials", type=int, default=6)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--snr", type=float, default=3.0, help="SNR (dB) respecto a la potencia de la señal activa")
ap.add_argument("--decoys", type=int, default=5, help="pasadas ficticias (sin ADS-B) por intento")
ap.add_argument("--refine", type=int, default=15)
ap.add_argument("--ks", nargs="*", type=float, default=[0.0, 1.0, 2.0, 4.0, 8.0, 16.0])
args = ap.parse_args()

origin, tracks = pickle.load(open(pathlib.Path(args.cache) / f"tracks_{args.day}.pkl", "rb"))
ts = lambda hhmm: dt.datetime.strptime(f"{args.day} {hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp()  # noqa: E731
t_w0, t_w1 = ts(args.window[0]), ts(args.window[1])
classes = ("piston", "turboprop", "unknown", "jet")
tracks = [q for q in tracks if q.t1 >= t_w0 and q.t0 <= t_w1 and q.engine_class in classes]
rec_len = t_w1 - t_w0
SR = 2000
cfg = SearchConfig(region_half_m=args.half, region_center_m=tuple(args.center), step_m=args.step,
                   audible_range_m=0.0, candidate_classes=classes, uncertainty_pairs=2)
rng = np.random.default_rng(args.seed)
print(f"{len(tracks)} pistas, grabación sintética de {rec_len / 60:.0f} min, {args.trials} intentos", flush=True)


def pick_scene():
    for _ in range(400):
        obs = np.array([args.center[0] + rng.uniform(-8000, 8000), args.center[1] + rng.uniform(-8000, 8000), cfg.obs_height_m])
        good = []
        for q in tracks:
            try:
                cp = cpa_points(q.trajectory, obs[None, :], cfg.c, cfg.cpa_dt_grid_s)
            except Exception:
                continue
            tc = float(cp.t_cpa[0])
            if (cp.valid[0] and 1500 <= cp.d_cpa[0] <= 7000 and 40 <= cp.speed[0] <= 220 and t_w0 + 250 <= tc <= t_w1 - 250
                    and q.trajectory.t_min <= tc - 150 and q.trajectory.t_max >= tc + 150):
                good.append((q, tc))
        rng.shuffle(good)
        for i, (qa, ta) in enumerate(good):
            for qb, tb in good[i + 1:]:
                if abs(ta - tb) >= 400 and qa.icao24 != qb.icao24:
                    return obs, sorted([(ta, qa), (tb, qb)], key=lambda x: x[0])
    raise SystemExit("no encuentro escenas válidas (¿ventana demasiado corta?)")


results = []
for trial in range(args.trials):
    t_trial = time.time()
    obs, pair = pick_scene()
    f0s = rng.uniform(100, 250, 2)
    events = []
    for (tc, q), f0 in zip(pair, f0s):  # recorte ±150 s alrededor del CPA (con velocidades), en tiempo de grabación
        tt = np.linspace(tc - 170.0, tc + 170.0, 341)
        events.append((Trajectory(tt - t_w0, q.trajectory.position(tt), q.trajectory.velocity(tt)), float(f0)))
    taken = [tc - t_w0 for tc, _ in pair]
    n_dec = 0
    while n_dec < args.decoys:
        tcen = rng.uniform(150, rec_len - 150)
        if min(abs(tcen - x) for x in taken) < 200:
            continue
        sp = straight_pass(rng.uniform(40, 140), rng.uniform(200, 1500), rng.uniform(500, 5000) * rng.choice([-1, 1]), t0=-150, t1=150, t_center=tcen)
        tt = np.linspace(sp.t_min, sp.t_max, 301)
        events.append((Trajectory(tt, sp.position(tt) + np.array([obs[0], obs[1], 0.0])), float(rng.uniform(100, 300))))
        taken.append(tcen)
        n_dec += 1
    _, y = synthesize_scene(events, obs, 0.0, rec_len, sr=SR, snr_db=args.snr, seed=int(rng.integers(1 << 30)), wind=np.zeros(3))
    curves = detect_curves(y, SR, min_dur_s=12.0, z_low=2.5, min_hi=8)

    # --- eventos como en auto_pairs.py
    groups = []
    for c in sorted(curves, key=lambda c: -c.score):
        for g in groups:
            lo, hi = max(c.t[0], g[0].t[0]), min(c.t[-1], g[0].t[-1])
            if hi - lo >= 0.5 * min(c.t[-1] - c.t[0], g[0].t[-1] - g[0].t[0]):
                g.append(c)
                break
        else:
            groups.append([c])
    reps = []
    for g in groups:
        steep = max(g, key=curve_steepness)
        for c in ([steep] if steep is g[0] else [steep, g[0]]):
            if float(np.mean(c.f[:3]) - np.mean(c.f[-3:])) >= 15.0:
                reps.append(c)
    obs_ev = [event_obs_from_event(e) for e in curves_to_events(reps)]
    truth = {pair[0][1].icao24, pair[1][1].icao24}
    cover = [any(e.t[0] - 40 <= tc - t_w0 <= e.t[-1] + 40 for e in obs_ev) for tc, _ in pair]  # ¿algún evento cubre cada CPA plantado?
    row = {"truth": sorted(truth), "d": [], "n_events": len(obs_ev), "cover": cover}
    cands = [t for (_, q) in pair for t in [q]]
    if len(obs_ev) < 2:
        print(f"[{trial}] solo {len(obs_ev)} eventos detectados", flush=True)
        results.append({**row, "detected": False})
        continue
    res = prescreen(obs_ev, tracks, cfg, PrescreenConfig(top_pairs=100))
    hs = res.all_hits

    def rank_of(lst):
        r = [i + 1 for i, h in enumerate(lst) if set(h.icao24s) == truth]
        return min(r) if r else None

    r_cost = rank_of(sorted(hs, key=lambda h: h.cost))
    r_ev = rank_of(sorted(hs, key=lambda h: h.logp))
    r_comb = {k: rank_of(sorted(hs, key=lambda h, k=k: h.logp + k * h.cost)) for k in args.ks}
    # --- refinado con la unión de mejores por coste/evidencia/combinadas(k=4)
    union, seen = [], set()
    for lst in (sorted(hs, key=lambda h: h.logp + 4 * h.cost)[:8], sorted(hs, key=lambda h: h.cost)[:4], sorted(hs, key=lambda h: h.logp)[:4],
                sorted(hs, key=lambda h: h.logp + 4 * h.cost)[8:args.refine]):
        for h in lst:
            kk = (h.ev_i, h.ev_j, h.tr_i, h.tr_j)
            if kk not in seen and len(union) < args.refine:
                seen.add(kk)
                union.append(h)
    res.hits = union
    ref = refine_hits(res, obs_ev, cfg, top=len(union))
    final = {}
    for k in args.ks:
        srt = sorted(ref, key=lambda hc: np.inf if hc[1] is None else hc[0].logp + k * hc[1].cost)
        r = [i + 1 for i, (h, c) in enumerate(srt) if c is not None and set(c.icao24s) == truth]
        final[k] = min(r) if r else None
    best = next(((h, c) for h, c in sorted(ref, key=lambda hc: np.inf if hc[1] is None else hc[0].logp + 4 * hc[1].cost) if c is not None), None)
    err = None
    if best is not None and set(best[1].icao24s) == truth:
        cfg_f = replace(cfg, region_center_m=(float(best[1].x_enu[0]), float(best[1].x_enu[1])), region_half_m=3 * args.step, step_m=100.0)
        res.hits = [best[0]]
        fin = refine_hits(res, obs_ev, cfg_f, top=1)[0][1]
        if fin is not None:
            err = float(np.hypot(fin.x_enu[0] - obs[0], fin.x_enu[1] - obs[1]))
    results.append({**row, "detected": True, "r_cost": r_cost, "r_ev": r_ev, "r_comb": r_comb, "final": final, "err": err})
    print(f"[{trial}] {sorted(truth)} eventos {len(obs_ev)} (cubren CPA plantados: {cover}) | preajuste: coste {r_cost}, evidencia {r_ev}, comb(k=4) {r_comb.get(4.0)} | final por k {dict(final)} | error final {err if err is None else round(err)} m | {time.time() - t_trial:.0f} s", flush=True)

print("\n=== RESUMEN ===")
ok = [r for r in results if r.get("detected")]
print(f"intentos {len(results)}, con ≥ 2 eventos detectados {len(ok)}, con AMBOS vuelos plantados cubiertos por un evento {sum(all(r['cover']) for r in ok)}")
if ok:
    print("preajuste, #1 por coste / evidencia:", sum(r["r_cost"] == 1 for r in ok), "/", sum(r["r_ev"] == 1 for r in ok))
    for k in args.ks:
        top1 = sum(r["r_comb"][k] == 1 for r in ok)
        top5 = sum(r["r_comb"][k] is not None and r["r_comb"][k] <= 5 for r in ok)
        f1 = sum(r["final"][k] == 1 for r in ok)
        print(f"  k={k:5.1f}: preajuste combinada #1 {top1}/{len(ok)}, ≤5 {top5}/{len(ok)} | decisión final #1 {f1}/{len(ok)}")
    errs = [r["err"] for r in ok if r["err"] is not None]
    if errs:
        print(f"error de ubicación tras la pasada final (k=4, cuando la #1 es la pareja correcta): mediana {np.median(errs):.0f} m, máx {max(errs):.0f} m, n={len(errs)}")

"""Monte Carlo de modelos (D-043): ¿ayudan la atmósfera estratificada (c y viento por altura) y la pendiente de f0?

Mismo esquema que validate_synthetic.py (vuelos REALES de tu ADS-B plantados en audio sintético con distractores), pero:
  --world strat : el audio se sintetiza con propagación estratificada (perfil de Open-Meteo / nodos impresos) y los jets plantados
                  llevan una pendiente de f0 (a ~ N(-0.5 %, 0.3 %) por 10 s, régimen del motor en aproximación; hélices: 0).
  --world homog : audio homogéneo (c = 343) y f0 constante: ¿degradan los modelos nuevos cuando NO hay nada que corregir?
Cada intento comparte detección y distractores y evalúa los modelos A (homogéneo, f0 cte) · B (homogéneo + pendiente f0) ·
C (estratificado) · D (estratificado + pendiente) sobre las MISMAS parejas candidatas (preajuste de A y B, refinado de cada modelo).
Informa del rango de la pareja plantada por puntuación logp + k·coste (k=2) y del error de ubicación.
Ejemplo (desde aswg/):  python scripts/real_audio/validate_models.py --world strat --trials 6
"""
import argparse, datetime as dt, pathlib, pickle, sys, time
from dataclasses import replace

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))
import numpy as np  # noqa: E402

from aswg.adsb.trajectory import Trajectory  # noqa: E402
from aswg.atmosphere import AtmosphereProfile  # noqa: E402
from aswg.audio.curves import curve_steepness, curves_to_events, detect_curves  # noqa: E402
from aswg.search.cpa import cpa_points  # noqa: E402
from aswg.search.locate import SearchConfig, _model_g, _robust_cost_batch, event_obs_from_event  # noqa: E402
from aswg.search.prescreen import PrescreenConfig, prescreen, refine_hits  # noqa: E402
from aswg.search.propagation import stratified_terms  # noqa: E402
from aswg.sim.trajectories import straight_pass  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(ROOT / "scripts" / "real_audio" / "_cache"))
ap.add_argument("--day", default="2026-09-08")
ap.add_argument("--window", nargs=2, default=["20:15", "21:05"])
ap.add_argument("--center", nargs=2, type=float, default=[6000.0, -4500.0])
ap.add_argument("--half", type=float, default=15000.0)
ap.add_argument("--step", type=float, default=1000.0)
ap.add_argument("--trials", type=int, default=6)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--snr", type=float, default=3.0)
ap.add_argument("--decoys", type=int, default=5)
ap.add_argument("--refine", type=int, default=8, help="parejas candidatas que se refinan con cada modelo")
ap.add_argument("--world", choices=["strat", "homog"], default="strat")
ap.add_argument("--models", default="ABCD")
ap.add_argument("--k", type=float, default=2.0)
ap.add_argument("--trust-ranges", action="store_true", help="usa los rangos d/v del ajuste rectilíneo (auto_pairs los ignora por defecto)")
ap.add_argument("--uncov-sigma", type=float, default=25.0, help="ver auto_pairs.py: 25 = comportamiento actual; 2-3 tolera curvas fusionadas")
ap.add_argument("--diag-pre", action="store_true", help="tras el preajuste (modelo A) muestra, por vuelo plantado, si sus mejores eventos superan max_cost / entran en la lista de parejas")
ap.add_argument("--only-trial", type=int, default=None, help="con --diag-pre: solo ese intento (los demás se generan igual para conservar la semilla, pero sin preajuste)")
ap.add_argument("--diag", action="store_true", help="solo detección: coste de cada vuelo plantado contra cada evento en la posición verdadera (segundos por intento, sin preajuste)")
ap.add_argument("--legacy-refine", action="store_true", help="afinado antiguo (refine_top, rejilla fija) en vez de la búsqueda de patrones; sirve para comparar")
ap.add_argument("--drift-sigma", type=float, default=0.006, help="σ de la pendiente de f0 (fracción por 10 s) del modelo")
args = ap.parse_args()

# perfil real del 8-sep-2026 20:46 UTC (nodos impresos por auto_pairs --weather); sustituible por un JSON de Open-Meteo
PROF = AtmosphereProfile(np.array([0, 500, 1000, 2000, 3000, 5000, 7000, 10000.0]), np.array([347.7, 344.3, 341.8, 338.6, 335.6, 328.6, 321.3, 306.0]),
                         np.array([0.6, 1.4, 2.8, 1.6, 6.4, 10.2, 10.5, 12.0]), np.array([-1.5, -1.4, -1.3, -6.5, -7.7, -11.2, -14.8, -16.0]), source="nodos 8-sep-2026")
origin, tracks = pickle.load(open(pathlib.Path(args.cache) / f"tracks_{args.day}.pkl", "rb"))
ts = lambda hhmm: dt.datetime.strptime(f"{args.day} {hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp()  # noqa: E731
t_w0, t_w1 = ts(args.window[0]), ts(args.window[1])
classes = ("piston", "turboprop", "unknown", "jet")
tracks = [q for q in tracks if q.t1 >= t_w0 and q.t0 <= t_w1 and q.engine_class in classes]
rec_len, SR = t_w1 - t_w0, 2000
cfg0 = SearchConfig(region_half_m=args.half, region_center_m=tuple(args.center), step_m=args.step, audible_range_m=0.0, candidate_classes=classes, uncertainty_pairs=2, uncov_sigma=args.uncov_sigma)
MODELS = {"A": replace(cfg0), "B": replace(cfg0, f0_drift_sigma=args.drift_sigma), "C": replace(cfg0, atmosphere=PROF),
          "D": replace(cfg0, atmosphere=PROF, f0_drift_sigma=args.drift_sigma)}
NAMES = {"A": "homogéneo, f0 cte", "B": "homogéneo + pendiente f0", "C": "estratificado, f0 cte", "D": "estratificado + pendiente f0"}
rng = np.random.default_rng(args.seed)
print(f"mundo={args.world} | {len(tracks)} pistas, {rec_len / 60:.0f} min, {args.trials} intentos, modelos {args.models}", flush=True)


def render(traj, obs, t, f0, slope, tc, atm, c=343.0, n_harm=4, decay=0.6):
    """Σ_k decay^(k-1)/r · sin(2π k φ(te)); φ(te) = f0·(te + a·(te − tc)²/20) → f(te) = f0·(1 + a·(te − tc)/10). Retardo estratificado si hay atm."""
    tg = np.arange(t[0], t[-1] + 0.005, 0.005)
    te = tg.copy()
    xb = np.broadcast_to(obs, (tg.size, 3))
    for _ in range(8):
        P = traj.position(te)
        if atm is None:
            tau = np.linalg.norm(P - obs, axis=1) / c
        else:
            tau, _ = stratified_terms(P, np.zeros_like(P), xb, atm)
        te = tg - tau
    cov = (te >= traj.t_min) & (te <= traj.t_max)  # suena solo mientras la trayectoria cubre la emisión
    te = np.clip(te, traj.t_min, traj.t_max)
    r = np.linalg.norm(traj.position(te) - obs, axis=1)
    te_i, r_i = np.interp(t, tg, te), np.interp(t, tg, r)
    ph = f0 * (te_i + slope * (te_i - tc) ** 2 / 20.0)
    y = sum(decay ** (k - 1) * np.sin(2 * np.pi * k * ph) for k in range(1, n_harm + 1) if k * f0 * 1.4 < SR / 2)
    ramp = np.clip(np.minimum(te_i - traj.t_min, traj.t_max - te_i) / 1.0, 0.0, 1.0) * np.interp(t, tg, cov.astype(float)).round()
    return y * (500.0 / r_i) * ramp


def pick_scene():
    for _ in range(400):
        obs = np.array([args.center[0] + rng.uniform(-8000, 8000), args.center[1] + rng.uniform(-8000, 8000), cfg0.obs_height_m])
        good = []
        for q in tracks:
            try:
                cp = cpa_points(q.trajectory, obs[None, :], cfg0.c, cfg0.cpa_dt_grid_s)
            except Exception:
                continue
            tc = float(cp.t_cpa[0])
            if cp.valid[0] and 1500 <= cp.d_cpa[0] <= 7000 and 40 <= cp.speed[0] <= 220 and t_w0 + 250 <= tc <= t_w1 - 250 and q.trajectory.t_min <= tc - 150 and q.trajectory.t_max >= tc + 150:
                good.append((q, tc))
        rng.shuffle(good)
        for i, (qa, ta) in enumerate(good):
            for qb, tb in good[i + 1:]:
                if abs(ta - tb) >= 400 and qa.icao24 != qb.icao24:
                    return obs, sorted([(ta, qa), (tb, qb)], key=lambda x: x[0])
    raise SystemExit("sin escenas válidas")


def key(h):
    return (h.ev_i, h.ev_j, h.tr_i, h.tr_j)


rows = []
for trial in range(args.trials):
    t_tr = time.time()
    obs, pair = pick_scene()
    atm_w = PROF if args.world == "strat" else None
    evs, slopes = [], []
    for (tc, q) in pair:
        a = float(rng.normal(-0.005, 0.003)) if (args.world == "strat" and q.engine_class == "jet") else 0.0
        slopes.append(a)
        tt = np.linspace(tc - 170.0, tc + 170.0, 341)
        evs.append((Trajectory(tt - t_w0, q.trajectory.position(tt), q.trajectory.velocity(tt)), float(rng.uniform(100, 250)), a, tc - t_w0))
    taken = [tc - t_w0 for tc, _ in pair]
    nd = 0
    while nd < args.decoys:
        tcen = rng.uniform(150, rec_len - 150)
        if min(abs(tcen - x) for x in taken) < 200:
            continue
        sp = straight_pass(rng.uniform(40, 140), rng.uniform(200, 1500), rng.uniform(500, 5000) * rng.choice([-1, 1]), t0=-150, t1=150, t_center=tcen)
        tt = np.linspace(sp.t_min, sp.t_max, 301)
        evs.append((Trajectory(tt, sp.position(tt) + np.array([obs[0], obs[1], 0.0])), float(rng.uniform(100, 300)), 0.0, tcen))
        taken.append(tcen)
        nd += 1
    t = np.arange(0.0, rec_len, 1.0 / SR)
    y = np.zeros_like(t)
    for traj, f0, a, tc in evs:
        idx = np.nonzero((t >= traj.t_min) & (t <= traj.t_max + 90.0))[0]
        y[idx] += render(traj, obs, t[idx], f0, a, tc, atm_w)
    act = y != 0.0
    y = y + np.random.default_rng(int(rng.integers(1 << 30))).normal(0.0, np.sqrt(np.mean(y[act] ** 2) / 10 ** (args.snr / 10)), y.size)
    curves = detect_curves(y, SR, min_dur_s=12.0, z_low=2.5, min_hi=8)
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
    cover = [any(e.t[0] - 40 <= tc - t_w0 <= e.t[-1] + 40 for e in obs_ev) for tc, _ in pair]
    info = f"[{trial}] cubren {cover} {sorted(truth)} ({pair[0][1].engine_class}/{pair[1][1].engine_class}, pendientes {slopes[0] * 100:+.2f}/{slopes[1] * 100:+.2f} %/10s) eventos {len(obs_ev)}"
    def best_events(k, n=2):
        out = []
        for j, e in enumerate(obs_ev):
            g = np.stack([_model_g(evs[k][0], e.t + dd, obs, cfg0.c, 0.0, None, None) for dd in np.arange(-4.0, 4.1, 1.0)])
            out.append((float(np.min(_robust_cost_batch(e.f, g, e.w, cfg0.sigma_hz, None, 0.0, args.uncov_sigma)[0])), j))
        return sorted(out)[:n]

    if args.diag_pre and args.only_trial is not None and trial != args.only_trial:
        continue
    if args.diag:
        print(info)
        for k, (tc_k, q_k) in enumerate(pair):
            res_k = []
            for j, e in enumerate(obs_ev):
                g = np.stack([_model_g(evs[k][0], e.t + dd, obs, cfg0.c, 0.0, None, None) for dd in np.arange(-4.0, 4.1, 1.0)])
                c0 = _robust_cost_batch(e.f, g, e.w, cfg0.sigma_hz, None, 0.0, args.uncov_sigma)
                c1 = _robust_cost_batch(e.f, g, e.w, cfg0.sigma_hz, e.t, args.drift_sigma, args.uncov_sigma)
                res_k.append((float(np.min(c1[0])), float(np.min(c0[0])), float(c0[1][int(np.argmin(c0[0]))]), j, e))
            res_k.sort()
            for cB, cA, rmsA, j, e in res_k[:2]:
                print(f"    {q_k.icao24} ({q_k.engine_class}, a={slopes[k] * 100:+.2f} %/10s) ← evento {j}: t {e.t[0]:.0f}-{e.t[-1]:.0f} s (CPA real {tc_k - t_w0:.0f}) f {e.f[0]:.0f}→{e.f[-1]:.0f} Hz | coste f0 cte {cA:.3f} (rms {rmsA:.1f} Hz) | con pendiente {cB:.3f}")
        continue
    if len(obs_ev) < 2:
        print(info + " | <2 eventos", flush=True)
        rows.append(None)
        continue
    pre_res = {}
    for m in ("A", "B"):
        if (m == "A" and ("A" in args.models or "C" in args.models)) or (m == "B" and ("B" in args.models or "D" in args.models)):
            pre_res[m] = prescreen(obs_ev, tracks, MODELS[m], PrescreenConfig(top_pairs=100, max_cost=3.0, override_ranges=not args.trust_ranges, max_hits=50000, refine_frac=0.0 if args.legacy_refine else 0.10))
    if args.diag_pre:
        r0 = pre_res.get("A") or next(iter(pre_res.values()))
        idx = {q.icao24: i for i, q in enumerate(r0.tracks)}
        print(info)
        print(f"  preajuste: {r0.stats.get('n_event_pairs_allowed')} pares de eventos permitidos, {len(r0.all_hits)} parejas en la lista; max_cost {3.0}")
        for k, (tc_k, q_k) in enumerate(pair):
            i_tr = idx.get(q_k.icao24)
            print(f"  {q_k.icao24} ({q_k.engine_class}): {'NO está entre los vuelos candidatos' if i_tr is None else 'candidato #' + str(i_tr)}")
            for cexact, j in best_events(k):
                e = obs_ev[j]
                it = r0.items[j] if j < len(r0.items) else None
                msg = "sin items"
                if it is not None and i_tr is not None:
                    fl, co = np.asarray(it[0]), np.asarray(it[2])
                    m = fl == i_tr
                    msg = f"pasa max_cost: mejor coste barato {co[m].min():.3f} ({int(m.sum())} celdas)" if m.any() else "NO pasa (geometría/rangos o coste barato > max_cost)"
                print(f"     evento {j}: t {e.t[0]:.0f}-{e.t[-1]:.0f} s f {e.f[0]:.0f}→{e.f[-1]:.0f} Hz | coste exacto en la verdad {cexact:.3f} | preajuste: {msg} | mejor del evento {float(r0.event_best[j]):.3f}")
        ev_k = [[j for _, j in best_events(k)] for k in range(2)]
        hit = [h for h in r0.all_hits if set(h.icao24s) == truth]
        print(f"  ¿la pareja plantada está en la lista? {'sí, ' + str(len(hit)) + ' variantes' if hit else 'no'}")
        continue
    ref_obj = next(iter(pre_res.values()))
    score = lambda h: h.logp + args.k * h.cost  # noqa: E731

    def rank_of(hs):
        r = [i + 1 for i, h in enumerate(sorted(hs, key=score)) if set(h.icao24s) == truth]
        return min(r) if r else None

    pre_rank = {m: rank_of(r.all_hits) for m, r in pre_res.items()}
    cand, seen = {}, set()
    for m, r in pre_res.items():  # candidatas: mejores del preajuste de cada rama (el mismo conjunto para los 4 modelos)
        for h in sorted(r.all_hits, key=score)[: args.refine]:
            if key(h) not in seen:
                seen.add(key(h))
                cand[key(h)] = h
    logp = {m: {key(h): h.logp for h in r.all_hits} for m, r in pre_res.items()}
    final = {}
    for m in args.models:
        src = "A" if m in "AC" else "B"
        ref_obj.hits = list(cand.values())
        t_m = time.time()
        ref = refine_hits(ref_obj, obs_ev, MODELS[m], top=len(cand))
        sc = []
        for h, c in ref:
            if c is None:
                continue
            lp = logp[src].get(key(h), h.logp)
            sc.append((lp + args.k * c.cost, set(c.icao24s) == truth, c))
        sc.sort(key=lambda x: x[0])
        rk = next((i + 1 for i, (_, ok, _) in enumerate(sc) if ok), None)
        err = None
        if rk is not None:
            c = next(c for _, ok, c in sc if ok)
            err = float(np.hypot(c.x_enu[0] - obs[0], c.x_enu[1] - obs[1]))
        final[m] = (rk, err, time.time() - t_m)
    rows.append({"pre": pre_rank, "final": final})
    print(info + f" | preajuste rango {pre_rank} | final (rango, error m): " + ", ".join(f"{m}={v[0]}/{'-' if v[1] is None else round(v[1])}" for m, v in final.items()) + f" | {time.time() - t_tr:.0f} s", flush=True)

print("\n=== RESUMEN ===")
ok = [r for r in rows if r]
print(f"mundo={args.world}: {len(ok)}/{len(rows)} intentos con ≥ 2 eventos")
for m in args.models:
    f1 = sum(r["final"][m][0] == 1 for r in ok)
    errs = [r["final"][m][1] for r in ok if r["final"][m][0] == 1 and r["final"][m][1] is not None]
    print(f"  {m} {NAMES[m]:<30}: pareja plantada #1 {f1}/{len(ok)} | error mediano {np.median(errs) if errs else float('nan'):.0f} m, máx {max(errs) if errs else float('nan'):.0f} m (n={len(errs)})")
for m, nm in (("A", "homogéneo"), ("B", "homogéneo + pendiente")):
    v = [r["pre"].get(m) for r in ok if m in r["pre"]]
    if v:
        print(f"  preajuste {nm}: rango de la pareja plantada {v}")

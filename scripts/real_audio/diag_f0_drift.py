"""Diagnóstico en la posición verdadera: ¿la deriva de f0 (régimen del motor) explica el rms del CRJ9 mejor que el viento? (D-043)

Para cada vuelo de --truth (a su propia pista y desfase, SIN buscar posición) calcula coste y rms con el modelo exacto
f = f0·(1 + a·(t − t_med))·g(t) para varias atmósferas, con y sin la pendiente a. El PC12 (hélice a régimen constante) es el control.
Uso (desde aswg/):  python scripts/real_audio/diag_f0_drift.py [--weather-json ARCHIVO.json]
"""
import argparse, pathlib, pickle, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend" / "src"))
from aswg.atmosphere import AtmosphereProfile, fetch_profile, profile_from_openmeteo  # noqa: E402
from aswg.audio.curves import curves_to_events  # noqa: E402
from aswg.search.cpa import cpa_points  # noqa: E402
from aswg.search.locate import SearchConfig, _model_g, event_obs_from_event  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=str(ROOT / "scripts" / "real_audio" / "_cache"))
ap.add_argument("--day", default="2026-09-08")
ap.add_argument("--truth", default="a38237,a1dfeb")
ap.add_argument("--truth-rec", nargs=2, type=float, default=[1282.0, 2156.1])
ap.add_argument("--weather-json", default=None)
ap.add_argument("--sigma", type=float, default=2.0)
args = ap.parse_args()
cache = pathlib.Path(args.cache)
curves = pickle.load(open(cache / "curves.pkl", "rb"))
origin, tracks = pickle.load(open(cache / f"tracks_{args.day}.pkl", "rb"))
cfg = SearchConfig(c=343.0)
xo = np.array([0.0, 0.0, cfg.obs_height_m])
t_utc = 1788900000.0 + 0.0  # solo para el nombre; el perfil se interpola en 20:46 UTC
t_utc = 1788900360.0  # 2026-09-08 20:46 UTC

# ---- atmósfera: JSON de Open-Meteo si se da; si no, los 7 nodos impresos por auto_pairs --weather (20:46 UTC)
if args.weather_json:
    import json
    prof = profile_from_openmeteo(json.load(open(args.weather_json)), t_utc, source="open-meteo/archivo")
else:
    z = np.array([0, 500, 1000, 2000, 3000, 5000, 7000], float)
    c = np.array([347.7, 344.3, 341.8, 338.6, 335.6, 328.6, 321.3])
    u = np.array([0.6, 1.4, 2.8, 1.6, 6.4, 10.2, 10.5])
    v = np.array([-1.5, -1.4, -1.3, -6.5, -7.7, -11.2, -14.8])
    prof = AtmosphereProfile(z, c, u, v, source="nodos impresos (auto_pairs --weather)", t_utc=t_utc)


def scaled(p, ws=1.0, cs=None):
    """viento ×ws; c(z) = c_suelo + cs·(c(z) − c_suelo) (cs=0 → isotermo, 1 → perfil)"""
    c = p.c if cs is None else p.c[0] + cs * (p.c - p.c[0])
    return AtmosphereProfile(p.z, c, p.u * ws, p.v * ws, source=p.source, t_utc=p.t_utc, refraction=p.refraction)


def fit(f, g, w, t, drift, sigma):
    ok = np.isfinite(g)
    if ok.sum() < 8:
        return np.inf, np.nan, np.nan
    fo, go, wo, to = f[ok], g[ok], w[ok], t[ok]
    tm = np.sum(wo * to) / np.sum(wo)
    X = np.stack([go, go * (to - tm) / 10.0], 1) if drift else go[:, None]
    wr = wo.copy()
    for _ in range(4):
        A = X * wr[:, None]
        beta = np.linalg.lstsq(A.T @ X, A.T @ fo, rcond=None)[0]
        r = (fo - X @ beta) / sigma
        wr = wo / np.sqrt(1.0 + r * r)
    r = (fo - X @ beta) / sigma
    cost = np.sum(wo * 2.0 * (np.sqrt(1.0 + r * r) - 1.0)) / np.sum(wo)
    rms = float(np.sqrt(np.sum(wo * (fo - X @ beta) ** 2) / np.sum(wo)))
    return float(cost), rms, (float(beta[1] / beta[0]) if drift else 0.0)  # pendiente relativa por 10 s


flights = []
for k, icao in enumerate(args.truth.split(",")):
    best = None
    for q in [q for q in tracks if q.icao24 == icao]:
        cp = cpa_points(q.trajectory, xo[None, :], cfg.c, cfg.cpa_dt_grid_s)
        if cp.valid[0] and (best is None or cp.d_cpa[0] < best[1]):
            best = (q, float(cp.d_cpa[0]), float(cp.t_cpa[0]))
    q, d, tcpa = best
    rec = args.truth_rec[k]
    cand = [c for c in curves if c.t[0] < rec + 60 and c.t[-1] > rec - 60]
    # la curva que mejor encaja con el modelo homogéneo (misma elección que auto_pairs)
    def c0(cv):
        w = np.clip(cv.z, 1.0, None)
        return min(fit(cv.f, _model_g(q.trajectory, cv.t + tcpa - rec + dd, xo, 343.0), w, cv.t, False, args.sigma)[0] for dd in np.arange(-20, 20.1, 1.0))
    cv = min(cand, key=c0)
    flights.append((icao, q, tcpa - rec, cv))
    print(f"{icao} ({q.type_code}): d_cpa {d:.0f} m | curva t {cv.t[0]:.0f}-{cv.t[-1]:.0f} s, {cv.f[0]:.0f}→{cv.f[-1]:.0f} Hz, {cv.t.size} puntos")

print(prof.summary())
variants = [("homogénea c=343", None, 343.0), ("homogénea c=335", None, 335.0)]
for name, ws, cs in [("T (sin viento)", 0.0, 1.0), ("viento perfil ×0.5 (c homog.)", 0.5, 0.0), ("viento perfil ×1 (c homog.)", 1.0, 0.0), ("viento perfil ×2 (c homog.)", 2.0, 0.0),
                     ("T + viento ×0.5", 0.5, 1.0), ("T + viento ×1  [completa]", 1.0, 1.0), ("T + viento ×2", 2.0, 1.0), ("T + viento ×3", 3.0, 1.0)]:
    variants.append((name, scaled(prof, ws, cs), 343.0))

print(f"\n{'variante':<32}" + "".join(f" | {fl[0]} {m:<6}" + " " * 11 for fl in flights for m in ("fijo", "deriva"))[0:0])
hdr = f"{'variante':<32}"
for fl in flights:
    hdr += f" | {fl[0]} f0 cte: rms  coste | f0 deriva: rms  coste  a/10s  dt"
print(hdr)
for name, atm, cc in variants:
    row = f"{name:<32}"
    for icao, q, shift, cv in flights:
        w = np.clip(cv.z, 1.0, None)
        out = []
        for drift in (False, True):
            best = None
            for dd in np.arange(-8.0, 8.1, 0.5):
                g = _model_g(q.trajectory, cv.t + shift + dd, xo, cc, 0.0, None, atm)
                r = fit(cv.f, g, w, cv.t, drift, args.sigma) + (dd,)
                if best is None or r[0] < best[0]:
                    best = r
            out.append(best)
        (c1, r1, _, _), (c2, r2, a2, d2) = out
        row += f" | {r1:12.2f} {c1:6.3f} | {r2:11.2f} {c2:6.3f} {a2:+6.3f} {d2:+4.1f}"
    print(row)

# ---- ¿mueve la deriva de f0 la posición? mínimo del coste medio de ambos vuelos en una malla ±3 km (desfase común ±8 s)
import time
half, step = 3000.0, 250.0
offs = np.arange(-half, half + 1, step)
s0 = float(np.mean([fl[2] for fl in flights]))
print("\n=== MALLA ±3 km (coste medio de los dos vuelos; desfase común ±8 s). f0 de cada vuelo: cte / deriva solo CRJ9 / deriva ambos ===")
for name, atm, cc in [variants[0], variants[1], variants[-4 + 0] if False else variants[7]]:
    for mode in ("cte", "deriva CRJ9", "deriva ambos"):
        t0 = time.time()
        C = np.full((offs.size, offs.size), np.inf)
        for iy, n in enumerate(offs):
            for ix, e in enumerate(offs):
                x = np.array([e, n, cfg.obs_height_m])
                best = np.inf
                for sh in np.arange(-8.0, 8.1, 1.0):
                    tot = 0.0
                    for (icao, q, shift, cv) in flights:
                        drift = mode == "deriva ambos" or (mode == "deriva CRJ9" and icao == "a38237")
                        g = _model_g(q.trajectory, cv.t + s0 + sh, x, cc, 0.0, None, atm)
                        tot += fit(cv.f, g, np.clip(cv.z, 1.0, None), cv.t, drift, args.sigma)[0]
                    best = min(best, tot / len(flights))
                C[iy, ix] = best
        iy, ix = np.unravel_index(np.argmin(C), C.shape)
        i0 = int(np.argmin(abs(offs)))
        print(f"{name:<28} f0 {mode:<13}: mínimo {C[iy, ix]:.3f} en E {offs[ix]:+6.0f} N {offs[iy]:+6.0f} (error {np.hypot(offs[ix], offs[iy]):5.0f} m) | coste en la verdad {C[i0, i0]:.3f} | {time.time() - t0:.0f} s", flush=True)

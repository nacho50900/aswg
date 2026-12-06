"""Parche 2 de backend/src/aswg/api/main.py: curvas observadas/modelo en el resultado y servir el frontend (Docker). Idempotente; copia main.py.bak2."""
import pathlib, shutil, sys
p = pathlib.Path("backend/src/aswg/api/main.py"); s = p.read_text(encoding="utf-8")
if "_add_curves" in s: sys.exit("ya aplicado")
def rep(old, new):
    global s
    if s.count(old) != 1: sys.exit(f"anclaje no encontrado (o repetido): {old[:60]!r}")
    s = s.replace(old, new)
rep("        _job_set(job_id, status=\"done\", stage=\"Terminado\"", "        _add_curves(out, res, tracks, cfg)\n        _job_set(job_id, status=\"done\", stage=\"Terminado\"")
rep("def _run_auto_job(", '''def _add_curves(out: dict, res, tracks, cfg, n: int = 3, max_pts: int = 140) -> None:
    """Añade a las mejores candidatas la curva observada (ridge) y la del modelo en la posición de `locate` (f0·g), por evento. Best-effort."""
    from aswg.search.locate import _model_g
    try:
        for item, r in zip(out["candidates"][:n], res.ranked):
            c, curves = r.cand, []
            for k, (ic, e) in enumerate(zip(c.icao24s, (r.hit.ev_i, r.hit.ev_j))):
                ob = res.obs[e]
                trs = [t for t in tracks if t.icao24 == ic]
                tr = min(trs, key=lambda t: abs(0.5 * (t.t0 + t.t1) - c.heard_cpa[k]))
                idx = np.unique(np.linspace(0, ob.t.size - 1, min(max_pts, ob.t.size)).round().astype(int))
                g = _model_g(tr.trajectory, ob.t[idx] + c.shift_s + c.delta_s, c.x_enu, cfg.c, cfg.lapse_k, cfg.wind_vec, res.atmosphere)
                fm = c.f0_hz[k] * np.asarray(g, float)
                curves.append({"icao24": ic, "t": [float(x) for x in ob.t[idx]], "f_obs": [float(x) for x in ob.f[idx]],
                               "f_model": [float(x) if np.isfinite(x) else None for x in fm]})
            item["curves"] = curves
    except Exception:  # noqa: BLE001  (las gráficas son opcionales)
        pass


def _run_auto_job(''')
s += '''

_UI = os.environ.get("ASWG_FRONTEND_DIR")
if _UI and Path(_UI).is_dir():  # imagen Docker: la API sirve también la interfaz en "/"
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_UI, html=True), name="ui")
'''
shutil.copy(p, p.with_suffix(".py.bak2")); p.write_text(s, encoding="utf-8"); print("parche 2 aplicado")

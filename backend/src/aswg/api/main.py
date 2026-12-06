"""API v0: detectar eventos en un WAV y localizar con un CSV ADS-B del servidor.

`/analyze` es síncrono (eventos ya fijados por el detector de núcleo). `/auto-locate` + `/jobs/{id}` ejecutan el pipeline AUTOMÁTICO
(curvas → parejas → locate → evidencia, D-037) como trabajo en segundo plano: tarda minutos y la UI consulta el estado.
Seguridad: `adsb_file` se resuelve SOLO dentro de ASWG_DATA_DIR (por defecto backend/data/processed).
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from scipy.io import wavfile
from scipy.signal import resample_poly

from aswg.adsb.aircraft_types import SEED_TYPES, load_type_table
from aswg.adsb.flights import build_tracks
from aswg.adsb.loader import load_csv
from aswg.audio.events import Event, analyze_recording
from aswg.geo.enu import enu_to_geodetic
from aswg.atmosphere import fetch_profile
from aswg.search.auto import AutoConfig, AutoResult, auto_locate, region_shape
from aswg.search.locate import SearchConfig, event_obs_from_event, locate

TARGET_SR = 2000
DATA_DIR = Path(os.environ.get("ASWG_DATA_DIR", Path(__file__).resolve().parents[3] / "data" / "processed"))
TYPES_FILE = DATA_DIR.parent / "raw" / "icao_types.json"

app = FastAPI(title="ASWG - Airplane SoundWave Geolocalization", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def read_wav(raw: bytes) -> tuple[np.ndarray, int]:
    """WAV (cualquier PCM/float, mono o multicanal) -> mono float normalizado a TARGET_SR."""
    try:
        sr, data = wavfile.read(io.BytesIO(raw))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"no se pudo leer el WAV ({e}). Convierte con: ffmpeg -i entrada -ac 1 salida.wav")
    y = data.astype(np.float64)
    if data.dtype.kind in "iu":
        y = (y - (np.iinfo(data.dtype).max + 1 if data.dtype.kind == "u" else 0)) / (np.iinfo(data.dtype).max + 1)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != TARGET_SR:
        g = gcd(TARGET_SR, sr)
        y = resample_poly(y, TARGET_SR // g, sr // g)
    return y, TARGET_SR


def _event_json(i: int, ev: Event) -> dict:
    p, s = ev.fit.params, ev.fit.sigma
    return {
        "index": i,
        "t0": float(ev.t0), "t1": float(ev.t1), "t_cpa": float(ev.t_cpa),
        "f0_hz": p["f0"], "v_m_s": p["v"], "d_cpa_m": p["d_cpa"],
        "sigma": s, "rms_hz": float(ev.fit.rms_hz), "n_points": int(ev.fit.n_points),
    }


@app.post("/events")
async def events(audio: UploadFile = File(...), t_start: float = Form(0.0)) -> dict:
    y, sr = read_wav(await audio.read())
    evs = analyze_recording(y, sr, t_start=t_start)
    return {"duration_s": len(y) / sr, "n_events": len(evs), "events": [_event_json(i, e) for i, e in enumerate(evs)]}


def _safe_data_path(name: str) -> Path:
    p = (DATA_DIR / name).resolve()
    try:
        p.relative_to(DATA_DIR.resolve())
    except ValueError:
        raise HTTPException(400, "adsb_file debe estar dentro del directorio de datos")
    if not p.is_file():
        raise HTTPException(404, f"no existe {name} en el directorio de datos")
    return p


@app.post("/analyze")
async def analyze(
    audio: UploadFile = File(...),
    adsb_file: str = Form(...),
    lat0: float = Form(...),
    lon0: float = Form(...),
    h0: float = Form(0.0),
    region_half_m: float = Form(15000.0),
    step_m: float = Form(500.0),
    obs_height_m: float = Form(0.0),
    n_events: int | None = Form(None),
    t_start: float = Form(0.0),
) -> dict:
    """Audio + ADS-B -> eventos y candidatos con región de incertidumbre (lat/lon).

    (lat0, lon0, h0) = centro de la región de búsqueda y altura elipsoidal del suelo ahí.
    `n_events` fuerza cuántos eventos usar (los más prominentes); por defecto todos los detectados.
    """
    from aswg.audio.events import select_events

    y, sr = read_wav(await audio.read())
    evs = analyze_recording(y, sr, t_start=t_start)
    if n_events:
        evs = select_events(evs, n_events)
    if len(evs) < 2:
        raise HTTPException(422, f"se detectaron {len(evs)} eventos; hacen falta al menos 2")
    table = load_csv(_safe_data_path(adsb_file))
    origin = (lat0, lon0, h0)
    types = load_type_table(TYPES_FILE) if TYPES_FILE.is_file() else SEED_TYPES
    tracks = build_tracks(table, origin, type_table=types)
    cfg = SearchConfig(region_half_m=region_half_m, step_m=step_m, obs_height_m=obs_height_m)
    stats: dict = {}
    cands = locate([event_obs_from_event(e) for e in evs], tracks, cfg, stats_out=stats)
    by_id = {t.icao24: t for t in tracks}

    def ll(xy3: np.ndarray) -> tuple[float, float]:
        la, lo, _ = enu_to_geodetic(np.atleast_2d(xy3), origin)
        return float(la[0]), float(lo[0])

    out = []
    for c in cands:
        lat, lon = ll(c.x_enu)
        item = {
            "icao24s": list(c.icao24s),
            "type_codes": [by_id[i].type_code for i in c.icao24s],
            "lat": lat, "lon": lon, "cost": c.cost, "rms_hz": list(c.rms_hz), "f0_hz": list(c.f0_hz),
        }
        r = c.region
        if r is not None:
            clat, clon = ll(r.centroid)
            la, lo, _ = enu_to_geodetic(r.points, origin)
            item["region"] = {
                "centroid": {"lat": clat, "lon": clon},
                "extent_major_m": r.extent_major_m, "extent_minor_m": r.extent_minor_m,
                "azimuth_deg": r.azimuth_deg, "margin_m": r.margin_m, "truncated": r.truncated,
                "points_geojson": {"type": "MultiPoint", "coordinates": [[float(o), float(a)] for a, o in zip(la, lo)]},
            }
        out.append(item)
    return {"events": [_event_json(i, e) for i, e in enumerate(evs)], "candidates": out, "stats": stats}


# ---------------------------------------------------------------- pipeline automático (trabajos en segundo plano)
JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()
_EXECUTOR = ThreadPoolExecutor(max_workers=1)  # una búsqueda a la vez: consume mucha CPU
MAX_JOBS = 20
CANCEL: set[str] = set()


class JobCancelled(Exception):
    pass


def _jobs_dir() -> Path:
    d = DATA_DIR.parent / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _persist(job_id: str) -> None:
    try:
        with _JOBS_LOCK:
            j = dict(JOBS.get(job_id) or {})
        if j:
            (_jobs_dir() / f"{job_id}.json").write_text(json.dumps(j), encoding="utf-8")
    except Exception:  # noqa: BLE001  (persistir es best-effort)
        pass


def _load_job(job_id: str) -> dict | None:
    if not re.fullmatch(r"[0-9a-fA-F-]{8,40}", job_id):
        return None
    f = _jobs_dir() / f"{job_id}.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
    except Exception:  # noqa: BLE001
        return None


def _progress_cb(job_id: str):
    def cb(stage, frac):
        if job_id in CANCEL:
            raise JobCancelled()
        _job_set(job_id, stage=stage, progress=float(frac))
    return cb


def _parse_utc(s: str | None) -> float | None:
    """ISO 8601 ('2026-09-08T20:15:00Z', '2026-09-08 20:15') o epoch en segundos -> epoch UTC."""
    if s is None or not str(s).strip():
        return None
    s = str(s).strip()
    try:
        return float(s)
    except ValueError:
        pass
    try:
        d = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        raise HTTPException(400, f"fecha no válida: {s!r} (usa ISO 8601, p. ej. 2026-09-08T20:15:00Z)")
    return (d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)).timestamp()


def _job_set(job_id: str, **kw) -> None:
    with _JOBS_LOCK:
        JOBS[job_id].update(kw)


def _auto_json(res: AutoResult, origin: tuple[float, float, float], type_by_icao: dict[str, str | None], n_top: int = 5) -> dict:
    def ll(xy3: np.ndarray) -> tuple[float, float]:
        la, lo, _ = enu_to_geodetic(np.atleast_2d(xy3), origin)
        return float(la[0]), float(lo[0])

    cands = []
    for i, r in enumerate(res.ranked[:n_top]):
        c = r.cand
        lat, lon = ll(c.x_enu)
        item = {
            "icao24s": list(c.icao24s), "type_codes": [type_by_icao.get(h) for h in c.icao24s],
            "lat": lat, "lon": lon, "position_source": "locate", "cost": float(c.cost), "score": float(r.score), "log10p": float(r.hit.logp),
            "rms_hz": list(c.rms_hz), "f0_hz": list(c.f0_hz), "heard_cpa_utc": [float(x) for x in c.heard_cpa],
        }
        if i == 0 and res.evidence is not None and res.x_evidence is not None:
            item["lat_locate"], item["lon_locate"] = lat, lon
            item["lat"], item["lon"] = ll(res.x_evidence)
            item["position_source"] = "spectrogram_evidence" + ("+atmosphere" if res.atmosphere is not None else "")
            if res.alt is not None and res.alt.get("x_evidence") is not None:
                alat, alon = ll(res.alt["x_evidence"])
                llat, llon = ll(res.alt["x_locate"])
                item["alt"] = {"label": "sonido homogéneo (sin meteorología)", "lat": alat, "lon": alon, "lat_locate": llat, "lon_locate": llon}
            if res.atmosphere is not None:
                item["atmosphere"] = {"source": res.atmosphere.source, "summary": res.atmosphere.summary()}
            ev = res.evidence
            cen, major, minor, az = region_shape(ev["points"], ev["step_m"])
            clat, clon = ll(cen)
            la, lo, _ = enu_to_geodetic(ev["points"], origin)
            item["region"] = {
                "centroid": {"lat": clat, "lon": clon}, "extent_major_m": major, "extent_minor_m": minor, "azimuth_deg": az,
                "margin": ev["margin"], "truncated": ev["truncated"], "peak": ev["peak"], "at_locate": ev["at_locate"],
                "points_geojson": {"type": "MultiPoint", "coordinates": [[float(o), float(a)] for a, o in zip(la, lo)]},
            }
        cands.append(item)
    return {
        "events": [_event_json(i, e) for i, e in enumerate(res.events)],
        "candidates": cands,
        "auto": {"stats": res.stats, "caveats": [
            "La ubicación es una estimación: con dos eventos una dirección queda casi libre (~±1 km en la validación real).",
            "La región es orientativa (celdas cerca del pico de evidencia), no un intervalo de confianza.",
            "Validado con una grabación real y simulaciones; el criterio de decisión se ajustó con ese caso.",
        ]},
        "stats": {"warnings": res.warnings},
    }


def _add_curves(out: dict, res, tracks, cfg, n: int = 3, max_pts: int = 140) -> None:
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


def _run_auto_job(job_id: str, y: np.ndarray, sr: int, adsb_path: Path, origin: tuple[float, float, float], cfg: SearchConfig,
                  w0: float | None, w1: float | None, weather=None) -> None:
    try:
        if job_id in CANCEL:
            raise JobCancelled()
        _job_set(job_id, status="running", stage="Cargando ADS-B", progress=0.0)
        table = load_csv(adsb_path)
        types = load_type_table(TYPES_FILE) if TYPES_FILE.is_file() else SEED_TYPES
        tracks = build_tracks(table, origin, type_table=types)
        if w0 is not None:
            tracks = [t for t in tracks if t.t1 >= w0]
        if w1 is not None:
            tracks = [t for t in tracks if t.t0 <= w1]
        res = auto_locate(y, sr, tracks, cfg, AutoConfig(weather=weather), progress=_progress_cb(job_id))
        out = _auto_json(res, origin, {t.icao24: t.type_code for t in tracks})
        _add_curves(out, res, tracks, cfg)
        _job_set(job_id, status="done", stage="Terminado", progress=1.0, result=out)
    except JobCancelled:
        _job_set(job_id, status="cancelled", stage="Cancelado")
    except Exception as e:  # noqa: BLE001
        _job_set(job_id, status="error", error=f"{type(e).__name__}: {e}")
    finally:
        _persist(job_id)
        CANCEL.discard(job_id)


@app.post("/auto-locate")
async def auto_locate_endpoint(
    audio: UploadFile = File(...),
    adsb_file: str = Form(...),
    lat0: float = Form(...),
    lon0: float = Form(...),
    h0: float = Form(0.0),
    region_half_m: float = Form(15000.0),
    step_m: float = Form(1000.0),
    obs_height_m: float = Form(0.0),
    window_start: str | None = Form(None),
    window_end: str | None = Form(None),
    sound_speed: float = Form(343.0),
    wind_east: float = Form(0.0),
    wind_north: float = Form(0.0),
    use_weather: bool = Form(False),
) -> dict:
    """Audio + ADS-B -> trabajo en segundo plano que detecta las curvas, elige la pareja de vuelos y localiza. Devuelve {job_id}.

    `window_start`/`window_end` (ISO 8601 UTC o epoch) restringen los vuelos a la ventana horaria plausible de la grabación; sin ellas se
    usa todo el fichero (más lento y con más falsas coincidencias). `sound_speed` (m/s en el suelo; 343 a 20 °C = 331,3 + 0,606·T) afecta al desajuste del modelo. `wind_east`/`wind_north` (m/s, viento uniforme medido o de reanálisis; 0 = sin viento; D-041) corrigen el desajuste del
    modelo. La corrección por altitud (D-039) se DESCARTÓ con datos reales (D-040); el viento NO debe ajustarse por mínimo coste (D-041).
    `use_weather` descarga de Open-Meteo el viento y la temperatura por altura para el día y la hora del paso (sin clave; necesita internet en el servidor)
    y refina la pareja elegida con propagación estratificada y refracción (D-042); si falla, avisa y usa sonido homogéneo. Consulta `GET /jobs/{job_id}` hasta status = done | error."""
    y, sr = read_wav(await audio.read())
    path = _safe_data_path(adsb_file)
    w0, w1 = _parse_utc(window_start), _parse_utc(window_end)
    if w0 is not None and w1 is not None and w1 <= w0:
        raise HTTPException(400, "window_end debe ser posterior a window_start")
    if not 300.0 <= sound_speed <= 360.0:
        raise HTTPException(400, "sound_speed fuera de rango (300-360 m/s)")
    if abs(wind_east) > 60.0 or abs(wind_north) > 60.0:
        raise HTTPException(400, "viento fuera de rango (±60 m/s)")
    cfg = SearchConfig(region_half_m=region_half_m, step_m=step_m, obs_height_m=obs_height_m, c=sound_speed, wind=(wind_east, wind_north, 0.0))
    job_id = uuid.uuid4().hex
    with _JOBS_LOCK:
        while len(JOBS) >= MAX_JOBS:
            old = next((k for k, v in JOBS.items() if v["status"] in ("done", "error", "cancelled")), None)
            if old is None:
                raise HTTPException(429, "demasiados trabajos en curso; espera a que termine alguno")
            del JOBS[old]
        JOBS[job_id] = {"status": "queued", "stage": "En cola", "progress": 0.0, "result": None, "error": None, "duration_s": len(y) / sr}
    weather = None
    if use_weather:
        cache_dir = DATA_DIR.parent / "raw" / "atmosphere"
        weather = lambda t_utc: fetch_profile(lat0, lon0, t_utc, cache_dir=cache_dir)  # noqa: E731
    _EXECUTOR.submit(_run_auto_job, job_id, y, sr, path, (lat0, lon0, h0), cfg, w0, w1, weather)
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            job = _load_job(job_id)
        if job is None:
            raise HTTPException(404, "trabajo desconocido")
        return dict(job)


@app.delete("/jobs/{job_id}")
def cancel_job(job_id: str) -> dict:
    """Cancelación cooperativa: el trabajo se detiene en la siguiente actualización de progreso (al acabar el evento en curso)."""
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "trabajo desconocido")
        if job["status"] in ("done", "error", "cancelled"):
            return {"status": job["status"]}
        CANCEL.add(job_id)
    return {"status": "cancelling"}


@app.get("/datasets")
def datasets() -> list[dict]:
    """Ficheros ADS-B disponibles dentro de ASWG_DATA_DIR."""
    return [{"name": f.name, "mb": round(f.stat().st_size / 1e6, 1)} for f in sorted(DATA_DIR.glob("*")) if f.is_file() and f.suffix.lower() in (".csv", ".gz", ".parquet")]


_UI = os.environ.get("ASWG_FRONTEND_DIR")
if _UI and Path(_UI).is_dir():  # imagen Docker: la API sirve también la interfaz en "/"
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=_UI, html=True), name="ui")

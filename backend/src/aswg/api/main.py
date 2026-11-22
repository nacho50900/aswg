"""API v0 (síncrona): detectar eventos en un WAV y localizar con un CSV ADS-B del servidor.

Las peticiones pueden tardar de segundos a minutos (búsqueda). Pendiente: jobs en segundo plano.
Seguridad: `adsb_file` se resuelve SOLO dentro de ASWG_DATA_DIR (por defecto backend/data/processed).
"""
from __future__ import annotations

import io
import os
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
from aswg.search.locate import SearchConfig, event_obs_from_event, locate

TARGET_SR = 2000
DATA_DIR = Path(os.environ.get("ASWG_DATA_DIR", Path(__file__).resolve().parents[3] / "data" / "processed"))
TYPES_FILE = DATA_DIR.parent / "raw" / "icao_types.json"

app = FastAPI(title="ASWG - Airplane SoundWave Geolocalization", version="0.2.0")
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

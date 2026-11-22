"""Cargador genérico de muestras ADS-B (independiente de la fuente, D-002).

Esquema canónico (`AdsbTable`): icao24, t (epoch s), lat°, lon°, alt_m, alt_is_baro, type_code.
Las fuentes se adaptan con `colmap` (nombre de columna -> campo canónico). Por defecto
nombres estilo OpenSky; ajustar para ADS-B Exchange/adsb.lol (altitudes en ft: alt_unit="ft").
"""
from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FT_TO_M = 0.3048

DEFAULT_COLMAP = {
    "icao24": "icao24",
    "t": "time",
    "lat": "lat",
    "lon": "lon",
    "alt_geom": "geoaltitude",
    "alt_baro": "baroaltitude",
    "type_code": "typecode",
    "gs": "gs_ms",  # opcionales: velocidad sobre el suelo (m/s), rumbo (°), vel. vertical (m/s)
    "track": "track_deg",
    "vrate": "vrate_ms",
}


@dataclass
class AdsbTable:
    icao24: np.ndarray  # (N,) str
    t: np.ndarray  # (N,) float, epoch s
    lat: np.ndarray
    lon: np.ndarray
    alt_m: np.ndarray  # geométrica si existe; si no, barométrica
    alt_is_baro: np.ndarray  # (N,) bool: True si alt_m viene de barométrica (error de 10-100+ m)
    type_code: np.ndarray  # (N,) str, "" si desconocido
    gs_ms: np.ndarray | None = None  # (N,) m/s, NaN si no hay
    track_deg: np.ndarray | None = None  # (N,) ° respecto al norte verdadero
    vrate_ms: np.ndarray | None = None  # (N,) m/s

    def __len__(self) -> int:
        return int(self.t.size)


def _num(x: str | None) -> float:
    try:
        return float(x) if x not in (None, "") else float("nan")
    except ValueError:
        return float("nan")


def load_csv(
    path: str | Path,
    colmap: dict[str, str] | None = None,
    alt_unit: str = "m",
) -> AdsbTable:
    """Lee CSV y descarta filas sin tiempo/posición/altitud válidos."""
    cm = {**DEFAULT_COLMAP, **(colmap or {})}
    scale = FT_TO_M if alt_unit == "ft" else 1.0
    cols: dict[str, list] = {k: [] for k in ("icao24", "t", "lat", "lon", "ag", "ab", "tc", "gs", "tr", "vr")}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cols["icao24"].append((row.get(cm["icao24"]) or "").strip().lower())
            cols["t"].append(_num(row.get(cm["t"])))
            cols["lat"].append(_num(row.get(cm["lat"])))
            cols["lon"].append(_num(row.get(cm["lon"])))
            cols["ag"].append(_num(row.get(cm["alt_geom"])) * scale)
            cols["ab"].append(_num(row.get(cm["alt_baro"])) * scale)
            cols["tc"].append((row.get(cm["type_code"]) or "").strip().upper())
            cols["gs"].append(_num(row.get(cm["gs"])))
            cols["tr"].append(_num(row.get(cm["track"])))
            cols["vr"].append(_num(row.get(cm["vrate"])))
    t, lat, lon = (np.array(cols[k], float) for k in ("t", "lat", "lon"))
    ag, ab = np.array(cols["ag"], float), np.array(cols["ab"], float)
    use_baro = ~np.isfinite(ag)
    alt = np.where(use_baro, ab, ag)
    ok = np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alt) & (
        np.array(cols["icao24"]) != ""
    )
    return AdsbTable(
        icao24=np.array(cols["icao24"])[ok],
        t=t[ok],
        lat=lat[ok],
        lon=lon[ok],
        alt_m=alt[ok],
        alt_is_baro=use_baro[ok],
        type_code=np.array(cols["tc"])[ok],
        gs_ms=np.array(cols["gs"], float)[ok],
        track_deg=np.array(cols["tr"], float)[ok],
        vrate_ms=np.array(cols["vr"], float)[ok],
    )


def write_table_csv(table: "AdsbTable", path: str | Path) -> None:
    """Escribe la tabla canónica a CSV(.gz) que `load_csv` lee de vuelta (incluye gs/track/vrate si existen)."""
    n = len(table)
    nan = np.full(n, np.nan)
    gs = table.gs_ms if table.gs_ms is not None else nan
    tk = table.track_deg if table.track_deg is not None else nan
    vr = table.vrate_ms if table.vrate_ms is not None else nan
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["icao24", "time", "lat", "lon", "geoaltitude", "baroaltitude", "typecode", "gs_ms", "track_deg", "vrate_ms"])
        f = lambda v: "" if not np.isfinite(v) else repr(float(v))  # noqa: E731
        for i in range(n):
            alt = float(table.alt_m[i])
            baro = bool(table.alt_is_baro[i])
            w.writerow([table.icao24[i], repr(float(table.t[i])), repr(float(table.lat[i])), repr(float(table.lon[i])),
                        "" if baro else repr(alt), repr(alt) if baro else "", table.type_code[i], f(gs[i]), f(tk[i]), f(vr[i])])

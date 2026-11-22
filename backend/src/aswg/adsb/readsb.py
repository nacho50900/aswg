"""Lector de trazas readsb (formato de adsb.lol `globe_history`: `traces/xx/trace_full_<hex>.json`).

Cada fichero es JSON (normalmente gzip) de UN avión y UN día UTC:
  {"icao": "ab62b1", "r": matrícula, "t": tipo ICAO, "timestamp": epoch_base,
   "trace": [[seg_tras_timestamp, lat, lon, alt_ft|"ground"|null, gs_kt, track, flags, vrate,
              detalles|null, fuente, alt_geom_ft, ...], ...]}
flags: bit0 = posición vieja (>20 s), bit3 = el campo alt es geométrico.
Resolución temporal NO uniforme (medido en un día real: mediana 4 s, p10 1.8 s, p90 9.5 s).
"""
from __future__ import annotations

import gzip
import io
import json
import re
import tarfile
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

from aswg.adsb.loader import AdsbTable

FT_TO_M = 0.3048
KT_TO_MS = 0.514444
FTMIN_TO_MS = 0.00508
DEFAULT_SOURCES = ("adsb_icao", "adsb_icao_nt", "adsr_icao")  # sin mlat ni tisb (posición peor)
_TRACE_RE = re.compile(r"(?:^|/)traces/[0-9a-f]{2}/trace_full_([0-9a-f]{6})\.json$")

BBox = tuple[float, float, float, float]  # lat_min, lat_max, lon_min, lon_max


def parse_trace(
    d: dict,
    bbox: BBox | None = None,
    t_window: tuple[float, float] | None = None,
    sources: Iterable[str] | None = DEFAULT_SOURCES,
) -> dict[str, np.ndarray] | None:
    """Un dict de traza -> arrays por punto, o None si no queda ningún punto válido."""
    icao = str(d.get("icao", "")).lower()
    if not icao or icao.startswith("~"):  # direcciones no-ICAO (TIS-B anónimo)
        return None
    allowed = set(sources) if sources is not None else None
    t0 = float(d.get("timestamp", 0.0))
    rows = []
    for p in d.get("trace") or []:
        if len(p) < 7 or p[1] is None or p[2] is None:
            continue
        flags = int(p[6] or 0)
        if flags & 1:  # posición vieja
            continue
        if allowed is not None and len(p) > 9 and p[9] is not None and p[9] not in allowed:
            continue
        t = t0 + float(p[0])
        if t_window and not (t_window[0] <= t <= t_window[1]):
            continue
        lat, lon = float(p[1]), float(p[2])
        if bbox and not (bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3]):
            continue
        alt, geom = p[3], (p[10] if len(p) > 10 else None)
        if alt == "ground":
            continue
        if geom is not None:
            alt_ft, is_baro = float(geom), False
        elif isinstance(alt, (int, float)):
            alt_ft, is_baro = float(alt), not (flags & 8)
        else:
            continue
        gs = float(p[4]) * KT_TO_MS if isinstance(p[4], (int, float)) else np.nan
        trk = float(p[5]) if isinstance(p[5], (int, float)) else np.nan
        vr = p[11] if len(p) > 11 and isinstance(p[11], (int, float)) else p[7] if isinstance(p[7], (int, float)) else None
        rows.append((t, lat, lon, alt_ft * FT_TO_M, is_baro, gs, trk, np.nan if vr is None else float(vr) * FTMIN_TO_MS))
    if not rows:
        return None
    a = np.array(rows, dtype=float)
    n = a.shape[0]
    return {
        "icao24": np.full(n, icao),
        "t": a[:, 0], "lat": a[:, 1], "lon": a[:, 2], "alt_m": a[:, 3],
        "alt_is_baro": a[:, 4].astype(bool),
        "type_code": np.full(n, str(d.get("t") or "").upper()),
        "gs_ms": a[:, 5], "track_deg": a[:, 6], "vrate_ms": a[:, 7],
    }


def _loads(raw: bytes) -> dict:
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    return json.loads(raw)


class ChainedReader(io.RawIOBase):
    """Concatena ficheros (p. ej. `.tar.aa` + `.tar.ab`) como un único flujo."""

    def __init__(self, paths: Iterable[str | Path]) -> None:
        self._paths = [Path(p) for p in paths]
        self._i = 0
        self._f = None

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while True:
            if self._f is None:
                if self._i >= len(self._paths):
                    return 0
                self._f = open(self._paths[self._i], "rb")
                self._i += 1
            n = self._f.readinto(b)
            if n:
                return n
            self._f.close()
            self._f = None


def iter_trace_files(source: str | Path | list[str | Path]) -> Iterator[tuple[str, bytes]]:
    """(nombre, bytes) de cada `trace_full_*.json` desde un directorio extraído, un .tar o partes .tar.aa/.ab.

    Un tar truncado (descarga parcial) termina el iterador sin error.
    """
    if isinstance(source, (str, Path)) and Path(source).is_dir():
        for p in sorted(Path(source).glob("traces/*/trace_full_*.json")):
            yield p.name, p.read_bytes()
        return
    if hasattr(source, "read"):  # flujo ya abierto (p. ej. HTTP en streaming, stdin)
        stream = source
    else:
        paths = [source] if isinstance(source, (str, Path)) else list(source)
        stream = io.BufferedReader(ChainedReader(paths), buffer_size=1 << 20)
    try:
        with tarfile.open(fileobj=stream, mode="r|") as tf:
            for m in tf:
                if m.isfile() and _TRACE_RE.search(m.name):
                    f = tf.extractfile(m)
                    if f is not None:
                        yield m.name, f.read()
    except (tarfile.ReadError, EOFError):
        return


def load_readsb(
    source: str | Path | list[str | Path],
    bbox: BBox | None = None,
    t_window: tuple[float, float] | None = None,
    sources: Iterable[str] | None = DEFAULT_SOURCES,
    max_files: int | None = None,
) -> AdsbTable:
    """Carga trazas readsb a la tabla canónica, filtrando por caja geográfica y ventana temporal."""
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("icao24", "t", "lat", "lon", "alt_m", "alt_is_baro", "type_code", "gs_ms", "track_deg", "vrate_ms")
    }
    for i, (_, raw) in enumerate(iter_trace_files(source)):
        if max_files is not None and i >= max_files:
            break
        try:
            out = parse_trace(_loads(raw), bbox, t_window, sources)
        except (ValueError, OSError, EOFError):
            continue  # fichero corrupto/truncado
        if out is not None:
            for k, v in out.items():
                parts[k].append(v)
    if not parts["t"]:
        e = np.array([])
        return AdsbTable(e.astype(str), e, e, e, e, e.astype(bool), e.astype(str), e, e, e)
    return AdsbTable(**{k: np.concatenate(v) for k, v in parts.items()})

"""De muestras ADS-B a `FlightTrack`: segmentación por avión y huecos, y paso a ENU."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aswg.adsb.aircraft_types import classify
from aswg.adsb.loader import AdsbTable
from aswg.adsb.trajectory import Trajectory
from aswg.geo.enu import enu_velocity_to_origin, geodetic_to_enu


@dataclass
class FlightTrack:
    icao24: str
    type_code: str
    engine_class: str  # piston | turboprop | jet | unknown
    alt_is_baro: bool  # True si alguna muestra usa altitud barométrica (menos precisa)
    t0: float
    t1: float
    trajectory: Trajectory  # en el marco ENU de `origin`, tiempo = epoch s


def build_tracks(
    table: AdsbTable,
    origin: tuple[float, float, float],
    type_table: dict[str, str] | None = None,
    max_gap_s: float = 30.0,
    min_points: int = 8,
    use_velocity: bool = True,
    smooth: bool = True,
    sigma_pos_m: float = 5.0,
    sigma_vel_ms: float = 1.0,
    jerk: float = 0.1,
) -> list[FlightTrack]:
    """Un `FlightTrack` por (avión, tramo continuo). `origin` = (lat°, lon°, h elipsoidal m).

    Ordena por tiempo, elimina marcas de tiempo duplicadas (se queda con la última) y
    parte el vuelo donde haya huecos > `max_gap_s` (no se interpola sobre huecos).
    Si la tabla trae gs/track/vrate y `use_velocity`, se usan además las velocidades. Con `smooth` (por
    defecto) se suavizan posición y velocidad con un Kalman-RTS antes de interpolar (D-016).
    """
    has_vel = use_velocity and table.gs_ms is not None and table.track_deg is not None and table.vrate_ms is not None
    tracks: list[FlightTrack] = []
    for icao in np.unique(table.icao24):
        sel = np.nonzero(table.icao24 == icao)[0]
        order = sel[np.argsort(table.t[sel], kind="stable")]
        t = table.t[order]
        # dedupe: última muestra por marca de tiempo
        keep = np.concatenate([t[1:] != t[:-1], [True]])
        order, t = order[keep], t[keep]
        cuts = np.nonzero(np.diff(t) > max_gap_s)[0] + 1
        for idx in np.split(np.arange(t.size), cuts):
            if idx.size < min_points:
                continue
            rows = order[idx]
            enu = geodetic_to_enu(table.lat[rows], table.lon[rows], table.alt_m[rows], origin)
            vel = None
            if has_vel:
                gs, trk, vr = table.gs_ms[rows], np.deg2rad(table.track_deg[rows]), table.vrate_ms[rows]
                v_local = np.column_stack([gs * np.sin(trk), gs * np.cos(trk), np.where(np.isfinite(vr), vr, 0.0)])
                v_local[~np.isfinite(v_local).all(axis=1)] = np.nan  # sin gs/track: se rellena por diferencias finitas
                vel = enu_velocity_to_origin(table.lat[rows], table.lon[rows], v_local, origin)
            codes = [c for c in table.type_code[rows] if c]
            code = codes[-1] if codes else ""
            tracks.append(
                FlightTrack(
                    icao24=str(icao),
                    type_code=code,
                    engine_class=classify(code, type_table),
                    alt_is_baro=bool(table.alt_is_baro[rows].any()),
                    t0=float(table.t[rows[0]]),
                    t1=float(table.t[rows[-1]]),
                    trajectory=(
                        Trajectory.smoothed(table.t[rows], enu, vel, sigma_pos_m, sigma_vel_ms, jerk)
                        if smooth
                        else Trajectory(table.t[rows], enu, vel)
                    ),
                )
            )
    return tracks

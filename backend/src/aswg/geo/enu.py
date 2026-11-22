"""Conversión WGS84 geodésico <-> ECEF <-> ENU local, en numpy puro (sin pyproj).

Alturas SIEMPRE elipsoidales (ver D-004 y geo/geoid.py para pasar de/a ortométrica).
"""
from __future__ import annotations

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def geodetic_to_ecef(lat_deg, lon_deg, h_m) -> np.ndarray:
    lat, lon = np.deg2rad(np.asarray(lat_deg, float)), np.deg2rad(np.asarray(lon_deg, float))
    h = np.asarray(h_m, float)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def ecef_to_geodetic(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ECEF -> (lat°, lon°, h m). Iteración de punto fijo; válido lejos de los polos."""
    xyz = np.asarray(xyz, float)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    p = np.hypot(x, y)
    lon = np.arctan2(y, x)
    lat = np.arctan2(z, p * (1.0 - WGS84_E2))
    h = np.zeros_like(p)
    for _ in range(8):
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
    return np.rad2deg(lat), np.rad2deg(lon), h


def _rot(lat0_deg: float, lon0_deg: float) -> np.ndarray:
    la, lo = np.deg2rad(lat0_deg), np.deg2rad(lon0_deg)
    return np.array(
        [
            [-np.sin(lo), np.cos(lo), 0.0],
            [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
            [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)],
        ]
    )


def geodetic_to_enu(lat, lon, h, origin: tuple[float, float, float]) -> np.ndarray:
    """(lat°, lon°, h elipsoidal m) -> ENU (N,3) m respecto a `origin` = (lat0°, lon0°, h0 m)."""
    ecef0 = geodetic_to_ecef(*origin)
    d = geodetic_to_ecef(lat, lon, h) - ecef0
    return d @ _rot(origin[0], origin[1]).T


def enu_to_geodetic(
    enu: np.ndarray, origin: tuple[float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ecef = geodetic_to_ecef(*origin) + np.asarray(enu, float) @ _rot(origin[0], origin[1])
    return ecef_to_geodetic(ecef)


def enu_velocity_to_origin(
    lat_deg, lon_deg, v_local: np.ndarray, origin: tuple[float, float, float]
) -> np.ndarray:
    """Velocidad en el ENU LOCAL de cada punto (este/norte/arriba reales ahí) -> ENU del origen.

    Corrige la convergencia de meridianos y la inclinación de la vertical (a 50 km: ~0.5°, que sobre
    70 m/s son ~0.5 m/s de error si se ignora).
    """
    la, lo = np.deg2rad(np.atleast_1d(np.asarray(lat_deg, float))), np.deg2rad(np.atleast_1d(np.asarray(lon_deg, float)))
    r = np.zeros((la.size, 3, 3))
    r[:, 0, 0], r[:, 0, 1] = -np.sin(lo), np.cos(lo)
    r[:, 1, 0], r[:, 1, 1], r[:, 1, 2] = -np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)
    r[:, 2, 0], r[:, 2, 1], r[:, 2, 2] = np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)
    v_ecef = np.einsum("nji,nj->ni", r, np.asarray(v_local, float))
    return v_ecef @ _rot(origin[0], origin[1]).T

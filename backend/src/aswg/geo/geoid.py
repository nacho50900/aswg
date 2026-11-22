"""Ondulación del geoide N (h_elipsoidal = H_ortométrica + N). Interfaz enchufable (D-004).

ADS-B da altitud geométrica (elipsoidal); los DEM suelen ser ortométricos (EGM96/EGM2008).
Para el observador: h_elip = H_dem + N. Sin modelo EGM real aquí: usar `ConstantGeoid` con el N
local (consultable en calculadoras EGM oficiales) o implementar un `GeoidModel` con rejilla.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np


class GeoidModel(Protocol):
    def undulation(self, lat_deg, lon_deg) -> np.ndarray: ...


class ConstantGeoid:
    """N constante (m). Válido en áreas pequeñas (N varía poco en decenas de km)."""

    def __init__(self, n_m: float) -> None:
        self.n_m = float(n_m)

    def undulation(self, lat_deg, lon_deg) -> np.ndarray:
        return np.full(np.broadcast(lat_deg, lon_deg).shape, self.n_m)


def orthometric_to_ellipsoidal(h_ortho, lat_deg, lon_deg, geoid: GeoidModel) -> np.ndarray:
    return np.asarray(h_ortho, float) + geoid.undulation(lat_deg, lon_deg)


def ellipsoidal_to_orthometric(h_ellip, lat_deg, lon_deg, geoid: GeoidModel) -> np.ndarray:
    return np.asarray(h_ellip, float) - geoid.undulation(lat_deg, lon_deg)

"""Perfil de la atmósfera para la propagación del sonido: velocidad del sonido y viento por altura (D-042).

`AtmosphereProfile` guarda, por nodos de altura SOBRE EL OBSERVADOR, la velocidad del sonido (con temperatura y humedad) y el viento (E, N).
`profile_from_openmeteo` lo construye con la respuesta de Open-Meteo (niveles de presión: temperatura, humedad relativa, viento y altura
geopotencial, más superficie) interpolada en el tiempo; `fetch_profile` descarga y guarda en caché (sin clave de API).

Fuentes (documentación de Open-Meteo): `historical-forecast-api.open-meteo.com/v1/forecast` (pronósticos de alta resolución archivados desde
2021-2022, con niveles de presión), `archive-api.open-meteo.com/v1/archive` (reanálisis ERA5 desde 1940) y `api.open-meteo.com/v1/forecast` (reciente).
Desde el sandbox de desarrollo NO se pudo llamar a la API real: los tests usan respuestas simuladas con el formato documentado.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import ssl
import urllib.error
import urllib.parse
import urllib.request
import warnings
from dataclasses import dataclass, field, replace

import numpy as np

LEVELS_HPA = (1000, 975, 950, 925, 900, 850, 800, 700, 600, 500, 400, 300)
SURFACE_VARS = ("temperature_2m", "relative_humidity_2m", "surface_pressure", "wind_speed_10m", "wind_direction_10m")
LEVEL_VARS = ("temperature", "relative_humidity", "wind_speed", "wind_direction", "geopotential_height")
HOSTS = {
    "historical-forecast": "https://historical-forecast-api.open-meteo.com/v1/forecast",
    "forecast": "https://api.open-meteo.com/v1/forecast",
    "archive": "https://archive-api.open-meteo.com/v1/archive",
}


def sound_speed(t_c: np.ndarray, rh: np.ndarray | None = None, p_hpa: np.ndarray | float | None = None) -> np.ndarray:
    """Velocidad del sonido (m/s) del aire: c = sqrt(γ R_d T_v) = 20.047·sqrt(T_v) con la temperatura virtual T_v (humedad) si se conoce rh y p."""
    t_c = np.asarray(t_c, dtype=float)
    tk = t_c + 273.15
    if rh is not None and p_hpa is not None:
        es = 6.112 * np.exp(17.62 * t_c / (243.12 + t_c))  # presión de vapor de saturación (Magnus), hPa
        e = np.clip(np.asarray(rh, dtype=float), 0.0, 100.0) / 100.0 * es
        tk = tk / (1.0 - 0.378 * e / np.asarray(p_hpa, dtype=float))
    return 20.047 * np.sqrt(tk)


def wind_components(speed: np.ndarray, direction_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(hacia el este, hacia el norte) desde velocidad y dirección meteorológica (de DÓNDE sopla, grados horarios desde el norte)."""
    th = np.radians(np.asarray(direction_deg, dtype=float))
    sp = np.asarray(speed, dtype=float)
    return -sp * np.sin(th), -sp * np.cos(th)


@dataclass
class AtmosphereProfile:
    z: np.ndarray  # altura sobre el observador (m), creciente
    c: np.ndarray  # velocidad del sonido (m/s) en cada nodo
    u: np.ndarray  # viento hacia el este (m/s)
    v: np.ndarray  # viento hacia el norte (m/s)
    t_c: np.ndarray | None = None
    source: str = ""
    t_utc: float | None = None
    meta: dict = field(default_factory=dict)
    refraction: bool = True  # el rayo se curva hacia donde el sonido es más lento (corrige la dirección en la fuente)

    def c_at(self, h: np.ndarray) -> np.ndarray:
        return np.interp(h, self.z, self.c)

    def wind_at(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.interp(h, self.z, self.u), np.interp(h, self.z, self.v)

    # --- variantes para separar el efecto de cada ingrediente
    def without_wind(self) -> "AtmosphereProfile":
        return replace(self, u=np.zeros_like(self.u), v=np.zeros_like(self.v), source=self.source + " (sin viento)")

    def isothermal(self) -> "AtmosphereProfile":
        return replace(self, c=np.full_like(self.c, self.c[0]), source=self.source + " (c del suelo constante)")

    def straight_rays(self) -> "AtmosphereProfile":
        return replace(self, refraction=False, source=self.source + " (rayos rectos)")

    @staticmethod
    def linear(c0: float = 343.0, k: float = 0.0, wind: tuple[float, float] = (0.0, 0.0), top: float = 12000.0) -> "AtmosphereProfile":
        """Perfil analítico c(z) = c0 − k·z con viento uniforme (pruebas y comparaciones)."""
        z = np.array([0.0, top])
        return AtmosphereProfile(z, np.array([c0, c0 - k * top]), np.full(2, wind[0]), np.full(2, wind[1]), source="lineal")

    def summary(self) -> str:
        zs = [0.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0, 7000.0]
        rows = []
        for h in zs:
            if h > self.z[-1]:
                continue
            uu, vv = self.wind_at(np.array([h]))
            sp = float(np.hypot(uu[0], vv[0]))
            frm = float((np.degrees(np.arctan2(-uu[0], -vv[0]))) % 360.0)
            rows.append(f"    {h:6.0f} m: c {float(self.c_at(np.array([h]))[0]):6.1f} m/s, viento {sp:4.1f} m/s desde {frm:3.0f}° (→ E {uu[0]:+5.1f}, N {vv[0]:+5.1f})")
        when = dt.datetime.fromtimestamp(self.t_utc, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if self.t_utc else "?"
        return f"Atmósfera [{self.source}] {when}, {len(self.z)} nodos hasta {self.z[-1]:.0f} m:\n" + "\n".join(rows)


def _interp_time(times: np.ndarray, values: np.ndarray, t: float) -> float:
    return float(np.interp(t, times, values))


def profile_from_openmeteo(data: dict, t_utc: float, z_obs_msl: float | None = None, refraction: bool = True, source: str = "open-meteo") -> AtmosphereProfile:
    """Perfil a partir de una respuesta JSON de Open-Meteo pedida con `timeformat=unixtime` y `wind_speed_unit=ms`.

    Alturas: los niveles de presión traen `geopotential_height_{L}hPa` (m sobre el nivel del mar); la altura sobre el observador es esa
    menos la elevación del observador (`z_obs_msl`, por defecto la `elevation` de la respuesta). Se descartan los niveles bajo el suelo."""
    h = data["hourly"]
    times = np.asarray(h["time"], dtype=float)
    if times.size == 0 or not (times[0] - 3600.0 <= t_utc <= times[-1] + 3600.0):
        raise ValueError("la respuesta no cubre el instante pedido")
    z_obs = float(data.get("elevation", 0.0)) if z_obs_msl is None else float(z_obs_msl)

    def at(name: str) -> float:
        arr = h.get(name)
        if arr is None or any(x is None for x in arr):
            raise KeyError(name)
        return _interp_time(times, np.asarray(arr, dtype=float), t_utc)

    zs, ts, rhs, ps, us, vs = [0.0], [at("temperature_2m")], [at("relative_humidity_2m")], [at("surface_pressure")], [], []
    u0, v0 = wind_components(np.array(_interp_time(times, np.asarray(h["wind_speed_10m"], float), t_utc)), np.array(_wind_dir_interp(times, h, "10m", t_utc)))
    us.append(float(u0)); vs.append(float(v0))
    used = 0
    for L in LEVELS_HPA:
        try:
            gph, tc, rh = at(f"geopotential_height_{L}hPa"), at(f"temperature_{L}hPa"), at(f"relative_humidity_{L}hPa")
            sp = at(f"wind_speed_{L}hPa")
            dr = _wind_dir_interp(times, h, f"{L}hPa", t_utc)
        except KeyError:
            continue
        z = gph - z_obs
        if z <= zs[-1] + 30.0:  # bajo el suelo o casi pegado al nodo anterior
            continue
        e, n = wind_components(np.array(sp), np.array(dr))
        zs.append(z); ts.append(tc); rhs.append(rh); ps.append(float(L)); us.append(float(e)); vs.append(float(n))
        used += 1
    if used == 0:
        raise KeyError("la respuesta no trae niveles de presión")
    t_arr = np.asarray(ts)
    c = sound_speed(t_arr, np.asarray(rhs), np.asarray(ps))
    return AtmosphereProfile(np.asarray(zs), c, np.asarray(us), np.asarray(vs), t_arr, source, float(t_utc),
                             {"elevation": z_obs, "levels_used": used, "lat": data.get("latitude"), "lon": data.get("longitude")}, refraction)


def _wind_dir_interp(times: np.ndarray, h: dict, tag: str, t: float) -> float:
    """Interpola la dirección del viento por componentes (evita el salto 359° → 0°)."""
    name_s, name_d = (f"wind_speed_{tag}", f"wind_direction_{tag}")
    s = np.asarray(h[name_s], dtype=float)
    d = np.asarray(h[name_d], dtype=float)
    e, n = wind_components(s, d)
    ee, nn = _interp_time(times, e, t), _interp_time(times, n, t)
    return float(np.degrees(np.arctan2(-ee, -nn)) % 360.0)


def ssl_context(insecure: bool | None = None) -> ssl.SSLContext:
    """Contexto TLS para las descargas. Por defecto VERIFICA los certificados, con el paquete de `certifi` (Mozilla) si está instalado: arregla el
    `CERTIFICATE_VERIFY_FAILED` típico de Windows con certificados raíz desactualizados. `insecure=True` (o la variable de entorno ASWG_INSECURE_SSL=1)
    desactiva la verificación: solo para datos públicos como la meteorología, y bajo tu responsabilidad (un intermediario podría falsear la respuesta)."""
    if insecure is None:
        insecure = os.environ.get("ASWG_INSECURE_SSL", "").strip().lower() in ("1", "true", "yes", "si", "sí")
    if insecure:
        warnings.warn("Verificación de certificados TLS DESACTIVADA para la descarga meteorológica.", RuntimeWarning, stacklevel=2)
        return ssl._create_unverified_context()
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_SSL_HINT = (" | Sugerencias: (1) pip install -U certifi; (2) comprueba la fecha y hora del sistema y actualiza Windows (certificados raíz); "
             "(3) si no se puede arreglar, reintenta con --insecure (o ASWG_INSECURE_SSL=1): sin verificación un intermediario podría falsear los datos meteorológicos.")


def _request_url(host: str, lat: float, lon: float, day: str, pressure_levels: bool) -> str:
    names = list(SURFACE_VARS)
    if pressure_levels:
        names += [f"{v}_{L}hPa" for L in LEVELS_HPA for v in LEVEL_VARS]
    q = {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "hourly": ",".join(names), "wind_speed_unit": "ms",
         "timeformat": "unixtime", "start_date": day, "end_date": day, "timezone": "GMT"}
    return HOSTS[host] + "?" + urllib.parse.urlencode(q, safe=",")


def fetch_profile(lat: float, lon: float, t_utc: float, cache_dir: str | pathlib.Path | None = None, timeout: float = 30.0,
                  refraction: bool = True, z_obs_msl: float | None = None, opener=None, insecure: bool | None = None) -> AtmosphereProfile:
    """Perfil de la atmósfera sobre (lat, lon) en el instante `t_utc` (epoch). Prueba, por orden, pronósticos históricos (≥ 2022), el pronóstico
    reciente y el reanálisis; guarda cada respuesta en `cache_dir` (por rejilla de 0.1° y día). Lanza RuntimeError con el motivo si ninguna sirve."""
    if opener is None:
        ctx = ssl_context(insecure)
        opener = lambda url, timeout=30.0: urllib.request.urlopen(url, timeout=timeout, context=ctx)  # noqa: E731
    d = dt.datetime.fromtimestamp(t_utc, dt.timezone.utc)
    day = d.strftime("%Y-%m-%d")
    order = (["historical-forecast"] if d.year >= 2022 else []) + ["forecast", "archive"]
    cache = pathlib.Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    errors = []
    for host in order:
        path = cache / f"{host}_{round(lat, 1):.1f}_{round(lon, 1):.1f}_{day}.json" if cache else None
        try:
            if path and path.is_file():
                data = json.loads(path.read_text())
            else:
                with opener(_request_url(host, lat, lon, day, True), timeout=timeout) as r:
                    data = json.loads(r.read().decode("utf-8"))
                if data.get("error"):
                    raise RuntimeError(data.get("reason", "error de la API"))
                if path:
                    path.write_text(json.dumps(data))
            return profile_from_openmeteo(data, t_utc, z_obs_msl, refraction, source=f"open-meteo/{host}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{host}: {type(e).__name__}: {e}")
    hint = _SSL_HINT if any("CERTIFICATE_VERIFY_FAILED" in e or "SSLError" in e for e in errors) else ""
    raise RuntimeError("no se pudo obtener la atmósfera: " + " | ".join(errors) + hint)

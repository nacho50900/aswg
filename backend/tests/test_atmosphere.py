import json
import ssl
import urllib.error

import numpy as np
import pytest

from aswg.atmosphere import (LEVELS_HPA, AtmosphereProfile, fetch_profile, profile_from_openmeteo, sound_speed, ssl_context, wind_components)
from aswg.search.locate import _model_g
from aswg.search.propagation import stratified_terms
from aswg.sim.universe import make_universe

T0 = 1_788_898_000.0  # 2026-09-08 ≈ 19:46 UTC
DAY0 = T0 - (T0 % 86400)


def _fake_openmeteo(elevation=30.0, wind_from=270.0, hours=24):
    """Respuesta con el formato documentado: atmósfera estándar (6.5 K/km), viento del oeste creciente con la altura."""
    times = [DAY0 + 3600.0 * i for i in range(hours)]
    h = {"time": times}
    h["temperature_2m"] = [20.0 + 0.1 * i for i in range(hours)]
    h["relative_humidity_2m"] = [60.0] * hours
    h["surface_pressure"] = [1013.0] * hours
    h["wind_speed_10m"] = [3.0] * hours
    h["wind_direction_10m"] = [wind_from] * hours
    for L in LEVELS_HPA:
        z = 44330.0 * (1.0 - (L / 1013.25) ** 0.1903)  # altura estándar del nivel (m)
        h[f"geopotential_height_{L}hPa"] = [z] * hours
        h[f"temperature_{L}hPa"] = [20.0 - 6.5 * z / 1000.0 + 0.1 * i for i in range(hours)]
        h[f"relative_humidity_{L}hPa"] = [50.0] * hours
        h[f"wind_speed_{L}hPa"] = [3.0 + 0.004 * z] * hours
        h[f"wind_direction_{L}hPa"] = [wind_from] * hours
    return {"latitude": 40.88, "longitude": -73.52, "elevation": elevation, "hourly": h}


def test_sound_speed_matches_known_values_and_humidity_raises_it():
    assert abs(float(sound_speed(20.0)) - 343.2) < 0.2
    assert abs(float(sound_speed(0.0)) - 331.3) < 0.2
    dry = float(sound_speed(30.0, 0.0, 1013.0))
    humid = float(sound_speed(30.0, 100.0, 1013.0))
    assert 1.5 < humid - dry < 4.0  # ≈ +2.8 m/s a 30 °C y 100 % de humedad


def test_wind_components_use_the_meteorological_convention():
    e, n = wind_components(np.array([10.0]), np.array([270.0]))  # viento DEL oeste: sopla hacia el este
    assert abs(e[0] - 10.0) < 1e-9 and abs(n[0]) < 1e-9
    e, n = wind_components(np.array([10.0]), np.array([0.0]))  # del norte: sopla hacia el sur
    assert abs(e[0]) < 1e-9 and abs(n[0] + 10.0) < 1e-9


def test_profile_from_openmeteo_builds_a_consistent_profile():
    data = _fake_openmeteo()
    p = profile_from_openmeteo(data, T0)
    assert p.z[0] == 0.0 and np.all(np.diff(p.z) > 0) and p.meta["levels_used"] >= 8
    assert 340.0 < float(p.c_at(np.array([0.0]))[0]) < 349.0  # suelo a ~20 °C
    assert float(p.c_at(np.array([5000.0]))[0]) < float(p.c_at(np.array([0.0]))[0]) - 15.0  # más lento arriba
    u, v = p.wind_at(np.array([0.0, 5000.0]))
    assert u[1] > u[0] > 0 and np.all(np.abs(v) < 1e-6)  # del oeste: hacia el este, creciente con la altura
    # los niveles bajo el suelo se descartan: con el observador a 600 m el de 1000 hPa (~110 m) desaparece
    q = profile_from_openmeteo(data, T0, z_obs_msl=600.0)
    assert q.z.size < p.z.size and np.all(q.z[1:] > 30.0)
    # interpolación horaria: a la media hora, la temperatura es la media
    t_mid = DAY0 + 3600.0 * 5.5
    a, b = profile_from_openmeteo(data, DAY0 + 3600.0 * 5), profile_from_openmeteo(data, DAY0 + 3600.0 * 6)
    m = profile_from_openmeteo(data, t_mid)
    assert abs(m.t_c[0] - 0.5 * (a.t_c[0] + b.t_c[0])) < 1e-9


def test_profile_rejects_responses_that_do_not_cover_the_time_or_lack_levels():
    data = _fake_openmeteo()
    with pytest.raises(ValueError):
        profile_from_openmeteo(data, DAY0 + 3 * 86400.0)
    for k in [k for k in data["hourly"] if "hPa" in k]:
        del data["hourly"][k]
    with pytest.raises(KeyError):
        profile_from_openmeteo(data, T0)


def test_fetch_profile_uses_cache_falls_back_between_services_and_reports_failures(tmp_path):
    payload = json.dumps(_fake_openmeteo()).encode()
    calls = []

    class Resp:
        def __init__(self, b): self.b = b
        def read(self): return self.b
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def opener(url, timeout=0):
        calls.append(url)
        if "historical-forecast" in url:
            raise OSError("sin red")
        return Resp(payload)

    p = fetch_profile(40.88, -73.52, T0, cache_dir=tmp_path, opener=opener)
    assert "forecast" in p.source and len(calls) == 2 and "historical-forecast" in calls[0]
    assert "wind_speed_850hPa" in calls[1] and "timeformat=unixtime" in calls[1] and "wind_speed_unit=ms" in calls[1]
    fetch_profile(40.88, -73.52, T0, cache_dir=tmp_path, opener=lambda *a, **k: (_ for _ in ()).throw(AssertionError("debió usar la caché")))
    with pytest.raises(RuntimeError, match="no se pudo obtener"):
        fetch_profile(10.0, 10.0, T0, cache_dir=tmp_path, opener=lambda *a, **k: (_ for _ in ()).throw(OSError("sin red")))


# ---- trazador de rayos de referencia (2D, plano vertical), independiente del modelo bajo prueba
def _trace(h, theta0, c0, g, ds=5.0):
    x, z, th, tau = 0.0, h, theta0, 0.0

    def f(zz, tt):
        cz = c0 + g * zz
        return np.cos(tt), np.sin(tt), -(g / cz) * np.cos(tt), 1.0 / cz

    for _ in range(20000):
        k1 = f(z, th); k2 = f(z + 0.5 * ds * k1[1], th + 0.5 * ds * k1[2]); k3 = f(z + 0.5 * ds * k2[1], th + 0.5 * ds * k2[2]); k4 = f(z + ds * k3[1], th + ds * k3[2])
        dx, dz, dth, dtau = (ds * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6 for i in range(4))
        if z + dz <= 0.0:
            fr = z / (-dz)
            return x + fr * dx, tau + fr * dtau
        x, z, th, tau = x + dx, z + dz, th + dth, tau + dtau
        if th > 0 and z > 1.5 * h + 2000:
            return None
    return None


def _solve(h, R, c0, g):
    prev = None
    for deg in np.arange(-89.0, -0.04, 0.25):
        th = np.radians(deg)
        r = _trace(h, th, c0, g)
        if r is None:
            return None
        if r[0] >= R:
            lo, hi = prev, th
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                fm = _trace(h, mid, c0, g)
                if fm is None or fm[0] >= R: hi = mid
                else: lo = mid
            return _trace(h, 0.5 * (lo + hi), c0, g)[1]
        prev = th
    return None


@pytest.mark.parametrize("h,R", [(679.0, 4800.0), (2000.0, 5000.0), (5500.0, 2600.0)])
def test_stratified_propagator_matches_an_independent_ray_tracer(h, R):
    c0, k = 343.0, 0.00394  # gradiente estándar (6.5 K/km)
    atm = AtmosphereProfile.linear(c0, k)
    vx, dR = 100.0, 0.5
    tau_true = _solve(h, R, c0, -k)
    dtau_dR = (_solve(h, R + dR, c0, -k) - _solve(h, R - dR, c0, -k)) / (2 * dR)
    g_true = 1.0 / (1.0 + dtau_dR * vx)
    tau_m, g_m = stratified_terms(np.array([R, 0.0, h]), np.array([vx, 0.0, 0.0]), np.zeros(3), atm)
    _, g_straight = stratified_terms(np.array([R, 0.0, h]), np.array([vx, 0.0, 0.0]), np.zeros(3), atm.straight_rays())
    assert abs(float(tau_m) - tau_true) < 5e-3 and abs(float(g_m) - g_true) < 1e-5
    assert abs(float(g_straight) - g_true) > 10 * abs(float(g_m) - g_true) + 3e-4  # sin refracción el error es mucho mayor


def test_stratified_propagator_reduces_to_the_homogeneous_and_uniform_wind_models():
    uni = make_universe(seed=1, n_random=5)
    tr = uni.planted[0].trajectory
    t = np.linspace(tr.t_min + 80.0, tr.t_max - 80.0, 300)
    g0 = _model_g(tr, t, uni.observer, 343.0)
    assert np.nanmax(np.abs(_model_g(tr, t, uni.observer, 343.0, 0.0, None, AtmosphereProfile.linear(343.0, 0.0)) - g0)) < 1e-12
    w = np.array([10.0, -6.0, 0.0])
    gw = _model_g(tr, t, uni.observer, 343.0, 0.0, w)
    assert np.nanmax(np.abs(_model_g(tr, t, uni.observer, 343.0, 0.0, None, AtmosphereProfile.linear(343.0, 0.0, (10.0, -6.0))) - gw)) < 1e-12


def test_ssl_context_verifies_by_default_and_only_disables_on_explicit_request(monkeypatch):
    monkeypatch.delenv("ASWG_INSECURE_SSL", raising=False)
    assert ssl_context().verify_mode == ssl.CERT_REQUIRED and ssl_context(False).check_hostname
    with pytest.warns(RuntimeWarning, match="DESACTIVADA"):
        ctx = ssl_context(True)
    assert ctx.verify_mode == ssl.CERT_NONE and not ctx.check_hostname
    monkeypatch.setenv("ASWG_INSECURE_SSL", "1")
    with pytest.warns(RuntimeWarning):
        assert ssl_context().verify_mode == ssl.CERT_NONE
    monkeypatch.setenv("ASWG_INSECURE_SSL", "0")
    assert ssl_context().verify_mode == ssl.CERT_REQUIRED


def test_fetch_profile_passes_the_tls_context_and_explains_certificate_failures(tmp_path, monkeypatch):
    seen = {}

    def fake_urlopen(url, timeout=0, context=None):
        seen["ctx"] = context
        raise urllib.error.URLError(ssl.SSLCertVerificationError("CERTIFICATE_VERIFY_FAILED certificate has expired"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.delenv("ASWG_INSECURE_SSL", raising=False)
    with pytest.raises(RuntimeError, match="certifi.*--insecure"):
        fetch_profile(40.88, -73.52, T0, cache_dir=tmp_path)
    assert seen["ctx"].verify_mode == ssl.CERT_REQUIRED
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError):
        fetch_profile(40.88, -73.52, T0, cache_dir=tmp_path, insecure=True)
    assert seen["ctx"].verify_mode == ssl.CERT_NONE

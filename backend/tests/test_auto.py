import io
import time

import numpy as np
from fastapi.testclient import TestClient
from scipy.io import wavfile

import aswg.api.main as api
from aswg.geo.enu import enu_to_geodetic
from aswg.constants import SOUND_LAPSE_PER_M
from aswg.audio.events import analyze_recording
from aswg.search.auto import AutoConfig, auto_locate, region_shape
from aswg.search.locate import SearchConfig
from aswg.sim.synth import synthesize_scene
from aswg.sim.universe import make_universe

CFG = SearchConfig(earth_curvature=False, compute_region=False)
ORIGIN = (40.0, -4.0, 700.0)  # arbitrario
T0_EPOCH = 1_700_000_000.0
SR = 2000


def _csv_from_universe(uni, path):
    lines = ["icao24,time,lat,lon,geoaltitude,baroaltitude,typecode"]
    for tr in uni.tracks:
        kn = tr.trajectory._spline.x
        lat, lon, h = enu_to_geodetic(tr.trajectory.position(kn), ORIGIN)
        for t, la, lo, hh in zip(kn, lat, lon, h):
            lines.append(f"{tr.icao24},{float(t) + T0_EPOCH!r},{float(la)!r},{float(lo)!r},{float(hh)!r},,{tr.type_code}")
    path.write_text("\n".join(lines))


def _wav(uni):
    ev = [(t.trajectory.shifted(-uni.rec_start), f0) for t, f0 in zip(uni.planted, (130.0, 110.0))]
    _, y = synthesize_scene(ev, uni.observer, 0.0, uni.rec_len, sr=SR, snr_db=5.0, seed=1)
    buf = io.BytesIO()
    wavfile.write(buf, SR, (y / np.abs(y).max() * 30000).astype(np.int16))
    return buf.getvalue()


def _scene():
    uni = make_universe(seed=1, n_random=40)
    ev = [(t.trajectory.shifted(-uni.rec_start), f0) for t, f0 in zip(uni.planted, (130.0, 110.0))]
    _, y = synthesize_scene(ev, uni.observer, 0.0, uni.rec_len, sr=SR, snr_db=5.0, seed=1)
    return uni, y


def test_region_shape_of_a_north_south_valley():
    pts = np.array([[0, 0, 0], [0, 500, 0], [0, 1000, 0], [0, 1500, 0], [500, 1000, 0]], float)
    cen, major, minor, az = region_shape(pts, 500.0)
    assert min(az, 180.0 - az) < 10.0  # eje mayor casi norte-sur (el punto a 500 m al este lo inclina unos 5°)
    assert 1900.0 < major < 2100.0 and 950.0 < minor < 1100.0 and abs(cen[1] - 800.0) < 1e-9


def test_auto_locate_finds_the_planted_pair_and_site():
    uni, y = _scene()
    stages = []
    res = auto_locate(y, SR, uni.tracks, CFG, progress=lambda st, fr: stages.append((st, fr)))
    assert res.ranked and set(res.ranked[0].cand.icao24s) == set(uni.truth_icao)
    assert np.linalg.norm(res.x_locate[:2] - uni.observer[:2]) < 250.0
    assert res.x_evidence is not None and np.linalg.norm(res.x_evidence[:2] - uni.observer[:2]) < 400.0
    assert res.evidence["points"].shape[0] >= 1 and stages[-1][1] == 1.0 and not res.warnings


def test_auto_locate_reports_too_few_events():
    uni, _ = _scene()
    res = auto_locate(np.random.default_rng(0).normal(size=SR * 120) * 0.01, SR, uni.tracks, CFG)
    assert res.ranked == [] and res.warnings


def test_api_auto_locate_job_flow(tmp_path, monkeypatch):
    uni = make_universe(seed=1, n_random=40)
    _csv_from_universe(uni, tmp_path / "adsb.csv")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    c = TestClient(api.app)
    form = {"adsb_file": "adsb.csv", "lat0": ORIGIN[0], "lon0": ORIGIN[1], "h0": ORIGIN[2], "region_half_m": 15000}
    assert c.post("/auto-locate", files={"audio": ("a.wav", _wav(uni))}, data={**form, "adsb_file": "../x.csv"}).status_code == 400
    assert c.post("/auto-locate", files={"audio": ("a.wav", _wav(uni))}, data={**form, "window_start": "ayer"}).status_code == 400
    assert c.get("/jobs/no-existe").status_code == 404
    r = c.post("/auto-locate", files={"audio": ("a.wav", _wav(uni))}, data=form)
    assert r.status_code == 200, r.text
    job = r.json()["job_id"]
    t0 = time.time()
    while time.time() - t0 < 600:
        st = c.get(f"/jobs/{job}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(2.0)
    assert st["status"] == "done", st
    best = st["result"]["candidates"][0]
    assert set(best["icao24s"]) == set(uni.truth_icao)
    la, lo, _ = enu_to_geodetic(uni.observer[None, :], ORIGIN)
    dn = (best["lat"] - float(la[0])) * 111_000.0
    de = (best["lon"] - float(lo[0])) * 111_000.0 * np.cos(np.radians(ORIGIN[0]))
    assert np.hypot(dn, de) < 500.0
    assert best["region"]["points_geojson"]["type"] == "MultiPoint" and st["result"]["auto"]["caveats"]


def test_altitude_correction_changes_the_model_only_when_asked():
    # El sonido es más lento a la altura del avión: con el gradiente el Doppler y el retardo crecen; con k = 0 el modelo no cambia.
    from aswg.search.locate import _model_g

    uni = make_universe(seed=1, n_random=5)
    tr = uni.planted[0].trajectory
    t = np.linspace(tr.t_min + 60.0, tr.t_max - 60.0, 400)
    g0 = _model_g(tr, t, uni.observer, 343.0)
    assert np.allclose(g0, _model_g(tr, t, uni.observer, 343.0, 0.0), equal_nan=True)
    g1 = _model_g(tr, t, uni.observer, 343.0, SOUND_LAPSE_PER_M)
    assert np.nanmax(np.abs(g1 - 1.0)) > np.nanmax(np.abs(g0 - 1.0))  # c menor ⇒ mayor desplazamiento Doppler
    ratio = np.nanmax(np.abs(g1 - 1.0)) / np.nanmax(np.abs(g0 - 1.0))
    assert 1.003 < ratio < 1.02  # a 600 m de altura: ≈ +0.9 %


def test_api_rejects_a_silly_sound_speed(tmp_path, monkeypatch):
    uni = make_universe(seed=1, n_random=5)
    _csv_from_universe(uni, tmp_path / "adsb.csv")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    c = TestClient(api.app)
    form = {"adsb_file": "adsb.csv", "lat0": ORIGIN[0], "lon0": ORIGIN[1], "h0": ORIGIN[2], "sound_speed": 1000}
    assert c.post("/auto-locate", files={"audio": ("a.wav", _wav(uni))}, data=form).status_code == 400
    assert c.post("/auto-locate", files={"audio": ("a.wav", _wav(uni))}, data={**form, "sound_speed": 343, "wind_east": 90}).status_code == 400


def test_wind_model_matches_the_numerical_derivative_of_the_delay():
    # g = 1/(1 + v_r/c_eff + (w·v_perp)/c_eff²) debe ser la derivada exacta del retardo con c_eff = c − w·u (lo que genera el simulador).
    from aswg.search.doppler_model import emission_times
    from aswg.search.locate import _model_g
    from aswg.search.prescreen import _exact_g_batch

    uni = make_universe(seed=1, n_random=5)
    tr = uni.planted[0].trajectory
    t = np.linspace(tr.t_min + 80.0, tr.t_max - 80.0, 600)
    w = np.array([10.0, -6.0, 0.0])
    g_num = np.gradient(emission_times(t, tr, uni.observer, 343.0, iters=14, wind=w), t)
    g_an = _model_g(tr, t, uni.observer, 343.0, 0.0, w)
    assert np.nanmax(np.abs(g_an - g_num)) < 3e-4
    g_b = _exact_g_batch(tr, np.tile(t, (2, 1)), np.tile(uni.observer, (2, 1)), 343.0, iters=14, wind=w)[0]
    assert np.nanmax(np.abs(g_b - g_an)) < 1e-6
    assert np.nanmax(np.abs(g_an - _model_g(tr, t, uni.observer, 343.0))) > 2e-3  # el viento cambia g de forma apreciable


def test_cost_at_true_site_drops_with_the_true_wind():
    # Audio sintetizado con viento (8, −5): la curva medida se ajusta mejor con ese viento que sin él (posición verdadera, vuelo verdadero).
    from aswg.search.locate import _model_g, _robust_cost

    uni = make_universe(seed=1, n_random=5)
    wind = np.array([8.0, -5.0, 0.0])
    ev = [(t.trajectory.shifted(-uni.rec_start), f0) for t, f0 in zip(uni.planted, (130.0, 110.0))]
    _, y = synthesize_scene(ev, uni.observer, 0.0, uni.rec_len, sr=SR, snr_db=5.0, seed=1, wind=wind)
    events = analyze_recording(y, SR, t_start=0.0)
    assert len(events) >= 2
    costs = {}
    for name, w in (("sin", None), ("con", wind)):
        tot = 0.0
        for e, tr in zip(events[:2], uni.planted[:2]):
            tot += min(_robust_cost(e.f, _model_g(tr.trajectory, e.t + uni.rec_start + d, uni.observer, 343.0, 0.0, w), np.ones_like(e.t), 2.0)[0] for d in np.arange(-4.0, 4.1, 1.0))
        costs[name] = tot / 2.0
    assert costs["con"] < 0.8 * costs["sin"], costs


def test_auto_locate_with_a_weather_provider_keeps_the_homogeneous_solution_as_alternative():
    from aswg.atmosphere import AtmosphereProfile

    uni, y = _scene()
    asked = []

    def provider(t_utc):
        asked.append(t_utc)
        return AtmosphereProfile.linear(343.0, 0.0)  # perfil homogéneo: debe reproducir la solución sin meteorología

    res = auto_locate(y, SR, uni.tracks, CFG, AutoConfig(weather=provider))
    assert len(asked) == 1 and res.atmosphere is not None and res.alt is not None and not res.warnings
    assert set(res.ranked[0].cand.icao24s) == set(uni.truth_icao)
    assert np.linalg.norm(res.x_locate[:2] - res.alt["x_locate"][:2]) < 50.0 and np.linalg.norm(res.x_evidence[:2] - res.alt["x_evidence"][:2]) < 300.0
    assert "weather" in res.stats and np.linalg.norm(res.x_locate[:2] - uni.observer[:2]) < 250.0


def test_auto_locate_survives_a_failing_weather_provider():
    uni, y = _scene()

    def provider(t_utc):
        raise RuntimeError("sin red")

    res = auto_locate(y, SR, uni.tracks, CFG, AutoConfig(weather=provider, evidence=False))
    assert res.atmosphere is None and res.alt is None and any("meteorología no disponible" in w for w in res.warnings)
    assert set(res.ranked[0].cand.icao24s) == set(uni.truth_icao)


def test_api_use_weather_flows_through_the_job(tmp_path, monkeypatch):
    from aswg.atmosphere import AtmosphereProfile

    uni = make_universe(seed=1, n_random=40)
    _csv_from_universe(uni, tmp_path / "adsb.csv")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path / "processed")
    (tmp_path / "processed").mkdir()
    (tmp_path / "processed" / "adsb.csv").write_text((tmp_path / "adsb.csv").read_text())
    seen = {}

    def fake_fetch(lat, lon, t_utc, cache_dir=None, **kw):
        seen.update(lat=lat, lon=lon, t=t_utc, cache=str(cache_dir))
        return AtmosphereProfile.linear(343.0, 0.0)

    monkeypatch.setattr(api, "fetch_profile", fake_fetch)
    c = TestClient(api.app)
    form = {"adsb_file": "adsb.csv", "lat0": ORIGIN[0], "lon0": ORIGIN[1], "h0": ORIGIN[2], "region_half_m": 15000, "use_weather": "true"}
    job = c.post("/auto-locate", files={"audio": ("a.wav", _wav(uni))}, data=form).json()["job_id"]
    t0 = time.time()
    while time.time() - t0 < 600:
        st = c.get(f"/jobs/{job}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(2.0)
    assert st["status"] == "done", st
    best = st["result"]["candidates"][0]
    assert best["position_source"] == "spectrogram_evidence+atmosphere" and "alt" in best and best["atmosphere"]["source"] == "lineal"
    assert abs(seen["lat"] - ORIGIN[0]) < 1e-9 and seen["cache"].endswith("atmosphere") and seen["t"] > 1e9

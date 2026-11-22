import io

import numpy as np
from fastapi.testclient import TestClient
from scipy.io import wavfile

import aswg.api.main as api
from aswg.geo.enu import enu_to_geodetic
from aswg.sim.synth import synthesize_scene
from aswg.sim.universe import make_universe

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


def test_read_wav_resamples_and_mixes():
    buf = io.BytesIO()
    t = np.arange(0, 2.0, 1 / 8000)
    st = np.stack([np.sin(2 * np.pi * 100 * t), np.sin(2 * np.pi * 100 * t)], axis=1)
    wavfile.write(buf, 8000, (st * 20000).astype(np.int16))
    y, sr = api.read_wav(buf.getvalue())
    assert sr == 2000 and abs(len(y) - 4000) <= 2 and y.ndim == 1 and 0.5 < np.abs(y).max() < 0.7


def test_api_rejects_bad_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    c = TestClient(api.app)
    assert c.get("/health").json() == {"status": "ok"}
    assert c.post("/events", files={"audio": ("a.wav", b"no es un wav")}).status_code == 400
    wav = _wav(make_universe(seed=1, n_random=5))
    form = {"adsb_file": "../secreto.csv", "lat0": 40.0, "lon0": -4.0}
    assert c.post("/analyze", files={"audio": ("a.wav", wav)}, data=form).status_code == 400
    form["adsb_file"] = "no_existe.csv"
    assert c.post("/analyze", files={"audio": ("a.wav", wav)}, data=form).status_code == 404


def test_api_end_to_end_locates_planted_site(tmp_path, monkeypatch):
    uni = make_universe(seed=1, n_random=40)
    _csv_from_universe(uni, tmp_path / "adsb.csv")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    c = TestClient(api.app)
    ev = c.post("/events", files={"audio": ("a.wav", _wav(uni))}).json()
    assert ev["n_events"] == 2
    form = {"adsb_file": "adsb.csv", "lat0": ORIGIN[0], "lon0": ORIGIN[1], "h0": ORIGIN[2], "region_half_m": 15000}
    r = c.post("/analyze", files={"audio": ("a.wav", _wav(uni))}, data=form)
    assert r.status_code == 200, r.text
    best = r.json()["candidates"][0]
    assert best["icao24s"] == list(uni.truth_icao)
    la, lo, _ = enu_to_geodetic(uni.observer[None, :], ORIGIN)
    dn = (best["lat"] - float(la[0])) * 111_000.0
    de = (best["lon"] - float(lo[0])) * 111_000.0 * np.cos(np.radians(ORIGIN[0]))
    assert np.hypot(dn, de) < 250.0
    reg = best["region"]
    assert reg["points_geojson"]["type"] == "MultiPoint" and len(reg["points_geojson"]["coordinates"]) >= 1

import csv
import gzip
import json

import numpy as np

from aswg.adsb.aircraft_types import class_from_icao_desc, classify, is_propeller_candidate, load_type_table
from aswg.adsb.flights import build_tracks
from aswg.adsb.loader import load_csv
from aswg.adsb.readsb import KT_TO_MS, parse_trace
from aswg.adsb.trajectory import Trajectory
from aswg.geo.enu import _rot, enu_to_geodetic, enu_velocity_to_origin
from aswg.search.locate import EARTH_R, make_grid
from aswg.sim.trajectories import kinematic_track, straight_pass

ORIGIN = (40.0, -4.0, 700.0)


def test_icao_desc_classes_and_json_table(tmp_path):
    assert class_from_icao_desc("L1P") == "piston" and class_from_icao_desc("L2T") == "turboprop"
    assert class_from_icao_desc("L2J") == "jet" and class_from_icao_desc("H2T") == "helicopter"
    assert class_from_icao_desc("G1P") == "piston" and class_from_icao_desc("A1E") == "piston"
    assert class_from_icao_desc("") == "unknown" and class_from_icao_desc("L") == "unknown"
    f = tmp_path / "types.json"
    f.write_text(json.dumps({"P28R": ["PIPER", "L1P", "L"], "CRJX": ["CRJ", "L2J", "M"], "EC35": ["EC", "H2T", "L"]}))
    tbl = load_type_table(f)
    assert classify("p28r", tbl) == "piston" and classify("CRJX", tbl) == "jet"
    assert classify("EC35", tbl) == "helicopter" and classify("ZZZZ", tbl) == "unknown"
    assert not is_propeller_candidate("helicopter") and is_propeller_candidate("turboprop")


def test_velocity_frame_correction():
    v0 = np.array([[70.0, 20.0, 1.5]])
    lat, lon, _ = enu_to_geodetic(np.array([[50000.0, 30000.0, 800.0]]), ORIGIN)
    v_ecef = v0 @ _rot(*ORIGIN[:2])
    la, lo = np.deg2rad(lat[0]), np.deg2rad(lon[0])
    r_local = _rot(lat[0], lon[0])
    v_local = (r_local @ v_ecef[0])[None, :]  # lo que da ADS-B en el ENU local del avión
    assert np.allclose(enu_velocity_to_origin(lat, lon, v_local, ORIGIN), v0, atol=1e-6)
    assert np.linalg.norm(v_local - v0) > 0.3  # ignorar la corrección sí importa a 50 km


def _curved_truth():
    t = np.arange(0.0, 400.0, 1.0)
    pos = kinematic_track(t, (0.0, 0.0, 800.0), 70.0, 90.0, turn_rate_deg_s=1.0, accel=0.05, t_ref=0.0)
    return t, Trajectory(t, pos)


def _vel_err(tr, dense, tt):
    return float(np.sqrt(np.mean(np.sum((tr.velocity(tt) - dense.velocity(tt)) ** 2, axis=1))))


def test_smoothing_beats_interpolation_with_noisy_sparse_samples():
    rng = np.random.default_rng(0)
    t, dense = _curved_truth()
    ts = t[::4]
    p_noisy = dense.position(ts) + rng.normal(0, 8.0, (ts.size, 3))
    v_noisy = dense.velocity(ts) + rng.normal(0, 0.7, (ts.size, 3))
    tt = np.arange(20.0, 380.0, 0.5)
    spline = Trajectory(ts, p_noisy)
    hermite_raw = Trajectory(ts, p_noisy, v_noisy)  # pasa por los puntos ruidosos: no mejora
    smooth_pos = Trajectory.smoothed(ts, p_noisy, sigma_pos=8.0)
    smooth_vel = Trajectory.smoothed(ts, p_noisy, v_noisy, sigma_pos=8.0, sigma_vel=0.7)
    e = {k: _vel_err(v, dense, tt) for k, v in dict(spline=spline, raw=hermite_raw, sp=smooth_pos, sv=smooth_vel).items()}
    assert e["sv"] < e["spline"] / 2.0 and e["sv"] < e["sp"]  # con velocidades medidas, mejor aún
    assert e["sp"] < e["spline"]


def test_smoothing_does_not_distort_clean_curved_track():
    t, dense = _curved_truth()
    ts = t[::4]
    sm = Trajectory.smoothed(ts, dense.position(ts), dense.velocity(ts))
    tt = np.arange(20.0, 380.0, 0.5)
    assert _vel_err(sm, dense, tt) < 0.5
    assert np.max(np.linalg.norm(sm.position(tt) - dense.position(tt), axis=1)) < 3.0


def test_readsb_parses_velocity_fields():
    pts = [[float(i * 4), 40.0, -4.0, 1000, 70.0, 90.0, 0, 640, None, "adsb_icao", 1100, 896, None, None] for i in range(3)]
    out = parse_trace({"icao": "abc123", "t": "C172", "timestamp": 1.0e9, "trace": pts})
    assert np.allclose(out["gs_ms"], 70.0 * KT_TO_MS) and np.allclose(out["track_deg"], 90.0)
    assert np.allclose(out["vrate_ms"], 896 * 0.00508)  # preferida la geométrica (campo 11)


def test_curvature_puts_grid_on_the_ground():
    g = make_grid(20000.0, 20000.0, 0.0, curvature=True)  # incluye (20 km, 0)
    p = g[(np.isclose(g[:, 0], 20000.0)) & (np.isclose(g[:, 1], 0.0))][0]
    assert abs(p[2] + 20000.0**2 / (2 * EARTH_R)) < 1e-9
    _, _, h = enu_to_geodetic(p[None, :], ORIGIN)
    assert abs(h[0] - ORIGIN[2]) < 2.0  # sobre la superficie (elipsoide a la altura del origen), no 31 m por encima
    flat = make_grid(20000.0, 20000.0, 0.0, curvature=False)
    assert np.all(flat[:, 2] == 0.0)


def test_build_tracks_uses_adsb_velocity(tmp_path):
    sim = straight_pass(90.0, 500.0, lateral_offset=300.0, t0=-60.0, t1=60.0)
    t = sim.t_min + np.arange(0, sim.t_max - sim.t_min + 1e-9, 4.0)
    lat, lon, h = enu_to_geodetic(sim.position(t), ORIGIN)
    v0 = sim.velocity(t)
    rows = []
    for i in range(t.size):
        v_ecef = v0[i] @ _rot(*ORIGIN[:2])
        vl = _rot(lat[i], lon[i]) @ v_ecef  # ENU local del avión
        gs, trk = float(np.hypot(vl[0], vl[1])), float(np.degrees(np.arctan2(vl[0], vl[1])) % 360)
        rows.append([f"{float(t[i]) + 1e9!r}", repr(float(lat[i])), repr(float(lon[i])), repr(float(h[i])), repr(gs), repr(trk), repr(float(vl[2]))])
    p = tmp_path / "v.csv.gz"
    with gzip.open(p, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["time", "lat", "lon", "geoaltitude", "gs_ms", "track_deg", "vrate_ms"])
        for r in rows:
            w.writerow(r)
    # icao24 y tipo son obligatorios en el cargador: se añaden como columnas constantes
    txt = gzip.open(p, "rt").read().splitlines()
    with gzip.open(p, "wt") as fh:
        fh.write("icao24,typecode," + txt[0] + "\n")
        fh.writelines(f"abc123,C172,{ln}\n" for ln in txt[1:])
    tr = build_tracks(load_csv(p), ORIGIN, max_gap_s=30.0)[0]
    assert tr.trajectory.has_velocity
    tt = 1e9 + np.linspace(-50.0, 50.0, 41)
    assert np.max(np.abs(tr.trajectory.velocity(tt) - sim.velocity(tt - 1e9))) < 0.2


def test_robust_smoother_resists_position_outliers():
    from aswg.adsb.smoothing import rts_smooth

    rng = np.random.default_rng(3)
    t, dense = _curved_truth()
    ts = t[::4]
    p = dense.position(ts) + rng.normal(0, 4.0, (ts.size, 3))
    v = dense.velocity(ts) + rng.normal(0, 0.7, (ts.size, 3))
    bad = rng.random(ts.size) < 0.08  # 8% de posiciones con salto de ~100 m (glitch ADS-B)
    p[bad] += rng.normal(0, 1.0, (bad.sum(), 3)) * 100.0 / np.sqrt(3.0)
    tt = np.arange(20.0, 380.0, 0.5)
    err = {}
    for robust in (False, True):
        sm = Trajectory.smoothed(ts, p, v, sigma_pos=4.0, sigma_vel=0.7, robust=robust)
        err[robust] = _vel_err(sm, dense, tt)
    assert bad.sum() >= 3
    assert err[True] < err[False] / 1.5 and err[True] < 1.0


def test_robust_smoother_neutral_on_gaussian_noise():
    rng = np.random.default_rng(4)
    t, dense = _curved_truth()
    ts = t[::4]
    p = dense.position(ts) + rng.normal(0, 5.0, (ts.size, 3))
    v = dense.velocity(ts) + rng.normal(0, 1.0, (ts.size, 3))
    tt = np.arange(20.0, 380.0, 0.5)
    e = [_vel_err(Trajectory.smoothed(ts, p, v, robust=r), dense, tt) for r in (False, True)]
    assert e[1] < e[0] * 1.15  # no empeora apreciablemente con ruido gaussiano puro


def test_emission_times_with_wind_use_effective_sound_speed():
    from aswg.search.doppler_model import emission_times

    traj = straight_pass(70.0, 500.0, lateral_offset=700.0, t0=-100.0, t1=100.0)
    obs = np.zeros(3)
    wind = np.array([8.0, -5.0, 0.0])
    t_obs = np.linspace(-30.0, 30.0, 40)
    te = emission_times(t_obs, traj, obs, wind=wind, iters=12)
    d = traj.position(te) - obs
    r = np.linalg.norm(d, axis=1)
    c_eff = 343.0 + (-d / r[:, None]) @ wind
    assert np.max(np.abs(te + r / c_eff - t_obs)) < 1e-6  # satisface t_obs = t_e + r/(c + w·n)
    te0 = emission_times(t_obs, traj, obs, iters=12)
    assert 0.001 < np.max(np.abs(te - te0)) < 0.5  # el viento mueve el tiempo de emisión décimas de segundo como mucho
    assert np.allclose(emission_times(t_obs, traj, obs, iters=12, wind=np.zeros(3)), te0)

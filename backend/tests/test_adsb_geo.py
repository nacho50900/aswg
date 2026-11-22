import csv

import numpy as np

from aswg.adsb.aircraft_types import classify, is_propeller_candidate, load_type_table
from aswg.adsb.flights import build_tracks
from aswg.adsb.loader import load_csv
from aswg.geo.enu import enu_to_geodetic, geodetic_to_enu
from aswg.geo.geoid import ConstantGeoid, ellipsoidal_to_orthometric, orthometric_to_ellipsoidal
from aswg.search.doppler_model import doppler_curve
from aswg.sim.trajectories import straight_pass

ORIGIN = (40.0, -4.0, 700.0)  # arbitrario, solo para tests
T0 = 1_700_000_000.0


def test_enu_roundtrip_and_scale():
    rng = np.random.default_rng(0)
    enu = rng.uniform(-20000, 20000, (50, 3)) + [0, 0, 1500]
    lat, lon, h = enu_to_geodetic(enu, ORIGIN)
    back = geodetic_to_enu(lat, lon, h, ORIGIN)
    assert np.max(np.abs(back - enu)) < 1e-4
    # 0.01° de latitud ≈ 1.11 km al norte
    n = geodetic_to_enu(ORIGIN[0] + 0.01, ORIGIN[1], ORIGIN[2], ORIGIN)
    assert abs(n[1] - 1111.0) < 15.0 and abs(n[0]) < 1.0


def test_geoid_roundtrip():
    g = ConstantGeoid(50.0)
    h = orthometric_to_ellipsoidal(np.array([700.0]), 40.0, -4.0, g)
    assert h[0] == 750.0
    assert ellipsoidal_to_orthometric(h, 40.0, -4.0, g)[0] == 700.0


def _write_csv(path, rows):
    cols = ["icao24", "time", "lat", "lon", "geoaltitude", "baroaltitude", "typecode"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)


def _r(x):
    return repr(float(x))


def _rows_from_sim(traj, icao, code, t_shift=T0, baro=False):
    t = traj.t_min + np.arange(0, traj.t_max - traj.t_min + 1e-9, 1.0)
    lat, lon, h = enu_to_geodetic(traj.position(t), ORIGIN)
    return [
        [icao, _r(ti + t_shift), _r(la), _r(lo), "" if baro else _r(hh), _r(hh - 40.0) if baro else "", code]
        for ti, la, lo, hh in zip(t, lat, lon, h)
    ]


def test_end_to_end_roundtrip_doppler(tmp_path):
    sim = straight_pass(90.0, 500.0, lateral_offset=300.0)
    rows = _rows_from_sim(sim, "abc123", "C172")
    # otro avión (jet) intercalado + muestra duplicada + fila inválida
    jet = straight_pass(220.0, 3000.0, lateral_offset=900.0)
    rows += _rows_from_sim(jet, "def456", "A320")
    rows.append(rows[5])
    rows.append(["abc123", "", "", "", "", "", "C172"])
    rng = np.random.default_rng(1)
    rng.shuffle(rows)
    p = tmp_path / "adsb.csv"
    _write_csv(p, rows)

    table = load_csv(p)
    tracks = build_tracks(table, ORIGIN)
    assert sorted(tr.icao24 for tr in tracks) == ["abc123", "def456"]
    prop = [tr for tr in tracks if tr.engine_class in ("piston", "turboprop")]
    assert [tr.icao24 for tr in prop] == ["abc123"]

    tr = prop[0]
    t_obs = T0 + np.linspace(-40, 40, 200)
    f_new = doppler_curve(t_obs, tr.trajectory, np.zeros(3), 130.0)
    f_ref = doppler_curve(t_obs - T0, sim, np.zeros(3), 130.0)
    assert np.max(np.abs(f_new - f_ref)) < 0.05


def test_gap_splits_flight_and_baro_flag(tmp_path):
    sim = straight_pass(90.0, 500.0, t0=-60.0, t1=60.0)
    rows = [r for r in _rows_from_sim(sim, "abc123", "", baro=True) if not (-10.0 < float(r[1]) - T0 < 10.0)]
    p = tmp_path / "gap.csv"
    _write_csv(p, rows)
    tracks = build_tracks(load_csv(p), ORIGIN, max_gap_s=15.0)
    assert len(tracks) == 2 and all(tr.alt_is_baro for tr in tracks)
    assert all(tr.engine_class == "unknown" for tr in tracks)


def test_type_classification(tmp_path):
    assert classify("c172") == "piston" and classify("DH8D") == "turboprop" and classify("B738") == "jet"
    assert classify("ZZZZ") == "unknown" and classify(None) == "unknown"
    assert is_propeller_candidate("unknown") and not is_propeller_candidate("unknown", include_unknown=False)
    f = tmp_path / "t.csv"
    f.write_text("type_code,engine_type\nXYZ1,Turboprop/Turboshaft\nXYZ2,Jet\n")
    tbl = load_type_table(f)
    assert classify("xyz1", tbl) == "turboprop" and classify("XYZ2", tbl) == "jet"

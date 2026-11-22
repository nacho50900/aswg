import gzip
import io
import json
import tarfile

import numpy as np

from aswg.adsb.flights import build_tracks
from aswg.adsb.loader import load_csv
from aswg.adsb.readsb import FT_TO_M, ChainedReader, load_readsb, parse_trace

TS = 1793836800.0
G = "adsb_icao"


def _trace(icao="abc123", typ="C172", extra=()):
    pts = [[float(i * 4), 40.0 + i * 0.001, -4.0, 1000, 70.0, 0.0, 0, 0, None, G, 1100, 0, None, None] for i in range(12)]
    return {"icao": icao, "t": typ, "timestamp": TS, "trace": pts + list(extra)}


def test_parse_conversions_and_filters():
    d = _trace(extra=[
        [60.0, 40.1, -4.0, "ground", 5.0, 0.0, 0, 0, None, G, None],   # en tierra: fuera
        [64.0, 40.1, -4.0, 1000, 70.0, 0.0, 1, 0, None, G, 1100],       # posición vieja: fuera
        [68.0, 40.1, -4.0, 1000, 70.0, 0.0, 0, 0, None, "mlat", 1100],  # mlat: fuera por defecto
        [72.0, 40.1, -4.0, 2000, 70.0, 0.0, 0, 0, None, G],              # solo baro (sin campo 10)
        [76.0, 40.1, -4.0, 2000, 70.0, 0.0, 8, 0, None, G],              # flag 8: alt ya geométrica
    ])
    out = parse_trace(d)
    assert out["t"].size == 14
    assert np.isclose(out["alt_m"][0], 1100 * FT_TO_M) and not out["alt_is_baro"][0]  # geométrica preferida
    assert out["alt_is_baro"][12] and not out["alt_is_baro"][13]
    assert np.isclose(out["alt_m"][12], 2000 * FT_TO_M) and out["type_code"][0] == "C172"
    assert np.isclose(out["t"][1] - out["t"][0], 4.0) and out["t"][0] == TS
    assert parse_trace(d, sources=None)["t"].size == 15  # sin filtro de fuente entra el mlat
    assert parse_trace(_trace(icao="~abc123")) is None
    assert parse_trace(d, bbox=(0.0, 1.0, 0.0, 1.0)) is None
    assert parse_trace(d, t_window=(TS + 8, TS + 20))["t"].size == 4


def _make_tar(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for icao, typ in (("abc123", "C172"), ("def456", "A320")):
            raw = gzip.compress(json.dumps(_trace(icao, typ)).encode())
            ti = tarfile.TarInfo(f"traces/{icao[-2:]}/trace_full_{icao}.json")
            ti.size = len(raw)
            tf.addfile(ti, io.BytesIO(raw))
        ti = tarfile.TarInfo("heatmap/0.bin.ttf")
        ti.size = 4
        tf.addfile(ti, io.BytesIO(b"abcd"))
    data = buf.getvalue()
    half = len(data) // 2
    a, b = tmp_path / "x.tar.aa", tmp_path / "x.tar.ab"
    a.write_bytes(data[:half])
    b.write_bytes(data[half:])
    return data, [a, b]


def test_tar_parts_and_truncation(tmp_path):
    data, parts = _make_tar(tmp_path)
    assert ChainedReader(parts).readall() == data
    t = load_readsb(parts)
    assert sorted(set(t.icao24)) == ["abc123", "def456"] and len(t) == 24
    only_first = load_readsb(parts[:1])  # descarga parcial: no debe lanzar
    assert len(only_first) <= len(t)


def test_directory_to_tracks_and_csv_gz(tmp_path):
    d = tmp_path / "traces" / "23"
    d.mkdir(parents=True)
    (d / "trace_full_abc123.json").write_bytes(gzip.compress(json.dumps(_trace()).encode()))
    t = load_readsb(tmp_path)
    tracks = build_tracks(t, (40.0, -4.0, 700.0), max_gap_s=30.0, min_points=8)
    assert len(tracks) == 1 and tracks[0].engine_class == "piston" and not tracks[0].alt_is_baro
    # ciclo por CSV.gz con el cargador genérico
    p = tmp_path / "o.csv.gz"
    with gzip.open(p, "wt", newline="") as fh:
        fh.write("icao24,time,lat,lon,geoaltitude,baroaltitude,typecode\n")
        for i in range(len(t)):
            fh.write(f"{t.icao24[i]},{float(t.t[i])!r},{float(t.lat[i])!r},{float(t.lon[i])!r},{float(t.alt_m[i])!r},,{t.type_code[i]}\n")
    t2 = load_csv(p)
    assert len(t2) == len(t) and np.allclose(t2.alt_m, t.alt_m)


def test_stream_source_and_csv_writer_roundtrip(tmp_path):
    from aswg.adsb.loader import write_table_csv

    data, _ = _make_tar(tmp_path)
    t = load_readsb(io.BufferedReader(io.BytesIO(data)))  # flujo, no ruta
    assert sorted(set(t.icao24)) == ["abc123", "def456"]
    p = tmp_path / "w.csv.gz"
    write_table_csv(t, p)
    t2 = load_csv(p)
    assert len(t2) == len(t) and np.allclose(t2.alt_m, t.alt_m) and np.allclose(t2.gs_ms, t.gs_ms)
    assert np.allclose(t2.track_deg, t.track_deg) and np.allclose(t2.vrate_ms, t.vrate_ms)

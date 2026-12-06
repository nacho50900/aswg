"""Cancelación, persistencia y listado de ficheros ADS-B de la API (requiere parche 1 de tools/)."""
from fastapi.testclient import TestClient

import aswg.api.main as m


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "DATA_DIR", tmp_path / "processed")
    (tmp_path / "processed").mkdir()
    m.JOBS.clear()
    m.CANCEL.clear()
    return TestClient(m.app)


def test_datasets_lists_adsb_files_only(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    (tmp_path / "processed" / "dia.csv").write_text("x")
    (tmp_path / "processed" / "notas.txt").write_text("x")
    assert [d["name"] for d in c.get("/datasets").json()] == ["dia.csv"]


def test_cancel_before_start_persists_and_survives_restart(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    m.JOBS["abc12345"] = {"status": "queued", "stage": "En cola", "progress": 0.0, "result": None, "error": None}
    assert c.delete("/jobs/abc12345").json() == {"status": "cancelling"}
    m._run_auto_job("abc12345", None, 1, None, (0, 0, 0), None, None, None)  # se cancela antes de leer nada
    assert c.get("/jobs/abc12345").json()["status"] == "cancelled"
    m.JOBS.clear()  # "reinicio" del servidor
    assert c.get("/jobs/abc12345").json()["status"] == "cancelled"


def test_unknown_and_malformed_job_ids(tmp_path, monkeypatch):
    c = _client(tmp_path, monkeypatch)
    assert c.get("/jobs/deadbeef").status_code == 404
    assert c.get("/jobs/..%2Fetc").status_code == 404
    assert c.delete("/jobs/nope").status_code == 404

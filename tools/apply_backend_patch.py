"""Parche idempotente de backend/src/aswg/api/main.py: cancelar trabajos, persistirlos en disco y listar ficheros ADS-B.
Uso (desde la raíz de aswg): python tools/apply_backend_patch.py   -> hace copia main.py.bak y aborta sin tocar nada si algún anclaje no coincide."""
import pathlib, shutil, sys
p = pathlib.Path("backend/src/aswg/api/main.py"); s = p.read_text(encoding="utf-8")
if "JobCancelled" in s: sys.exit("ya aplicado")
def rep(old, new):
    global s
    if s.count(old) != 1: sys.exit(f"anclaje no encontrado (o repetido): {old[:60]!r}")
    s = s.replace(old, new)
rep("import io\nimport os\n", "import io\nimport json\nimport os\nimport re\n")
rep("MAX_JOBS = 20\n", '''MAX_JOBS = 20
CANCEL: set[str] = set()


class JobCancelled(Exception):
    pass


def _jobs_dir() -> Path:
    d = DATA_DIR.parent / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _persist(job_id: str) -> None:
    try:
        with _JOBS_LOCK:
            j = dict(JOBS.get(job_id) or {})
        if j:
            (_jobs_dir() / f"{job_id}.json").write_text(json.dumps(j), encoding="utf-8")
    except Exception:  # noqa: BLE001  (persistir es best-effort)
        pass


def _load_job(job_id: str) -> dict | None:
    if not re.fullmatch(r"[0-9a-fA-F-]{8,40}", job_id):
        return None
    f = _jobs_dir() / f"{job_id}.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
    except Exception:  # noqa: BLE001
        return None


def _progress_cb(job_id: str):
    def cb(stage, frac):
        if job_id in CANCEL:
            raise JobCancelled()
        _job_set(job_id, stage=stage, progress=float(frac))
    return cb
''')
rep('v["status"] in ("done", "error")', 'v["status"] in ("done", "error", "cancelled")')
rep('        _job_set(job_id, status="running", stage="Cargando ADS-B", progress=0.0)\n', '        if job_id in CANCEL:\n            raise JobCancelled()\n        _job_set(job_id, status="running", stage="Cargando ADS-B", progress=0.0)\n')
rep("progress=lambda st, fr: _job_set(job_id, stage=st, progress=float(fr)))", "progress=_progress_cb(job_id))")
rep('''    except Exception as e:  # noqa: BLE001
        _job_set(job_id, status="error", error=f"{type(e).__name__}: {e}")
''', '''    except JobCancelled:
        _job_set(job_id, status="cancelled", stage="Cancelado")
    except Exception as e:  # noqa: BLE001
        _job_set(job_id, status="error", error=f"{type(e).__name__}: {e}")
    finally:
        _persist(job_id)
        CANCEL.discard(job_id)
''')
rep('''        if job is None:
            raise HTTPException(404, "trabajo desconocido (¿reiniciaste el servidor?)")
        return dict(job)''', '''        if job is None:
            job = _load_job(job_id)
        if job is None:
            raise HTTPException(404, "trabajo desconocido")
        return dict(job)''')
s += '''

@app.delete("/jobs/{job_id}")
def cancel_job(job_id: str) -> dict:
    """Cancelación cooperativa: el trabajo se detiene en la siguiente actualización de progreso (al acabar el evento en curso)."""
    with _JOBS_LOCK:
        job = JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, "trabajo desconocido")
        if job["status"] in ("done", "error", "cancelled"):
            return {"status": job["status"]}
        CANCEL.add(job_id)
    return {"status": "cancelling"}


@app.get("/datasets")
def datasets() -> list[dict]:
    """Ficheros ADS-B disponibles dentro de ASWG_DATA_DIR."""
    return [{"name": f.name, "mb": round(f.stat().st_size / 1e6, 1)} for f in sorted(DATA_DIR.glob("*")) if f.is_file() and f.suffix.lower() in (".csv", ".gz", ".parquet")]
'''
shutil.copy(p, p.with_suffix(".py.bak")); p.write_text(s, encoding="utf-8"); print("parche aplicado; copia en main.py.bak")

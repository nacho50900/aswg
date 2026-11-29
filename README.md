# ASWG — Airplane SoundWave Geolocalization

> **Para arrancar rápido: `INICIO.md`.**

Herramienta para geolocalizar dónde se grabó un audio (o vídeo) a partir de las curvas Doppler
de aviones de hélice captadas en la pista, cruzándolas con datos históricos ADS-B y un DEM.

Metodología de referencia: `docs/reference/ejemplo_metodologia.txt`.

## Estructura

```
backend/    Python: audio, ADS-B, geodesia, búsqueda/scoring, API (FastAPI)
frontend/   UI web (v0: página estática; ver docs/DECISIONS.md D-003)
docs/       ROADMAP, ARCHITECTURE, DECISIONS, SESSION_NOTES, reference/
scripts/    utilidades sueltas (descarga de datos, benchmarks)
WORKLOG.txt registro cronológico de trabajo (una entrada por sesión)
```

## Arranque rápido

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"          # añade ".[data]" cuando toque ADS-B/DEM/audio real
pytest
uvicorn aswg.api.main:app --reload   # http://127.0.0.1:8000/health
```

## Localización automática (audio + ADS-B)

```bash
uvicorn aswg.api.main:app            # y en otra terminal: cd frontend && python -m http.server 5173  → http://localhost:5173
python scripts/real_audio/auto_pairs.py --truth ICAO1,ICAO2   # diagnóstico con una pareja conocida
python scripts/real_audio/validate_synthetic.py --trials 6    # Monte Carlo con tus vuelos reales plantados
```
`POST /auto-locate` (trabajo en segundo plano) + `GET /jobs/{id}`. Método, resultados medidos y **límites** (validado con una sola grabación real,
incertidumbre ~±1 km): `docs/AUTO_PIPELINE.md`.

## Datos reales (ADS-B)

```bash
python scripts/fetch_icao_types.py                      # tabla de tipos -> backend/data/raw/icao_types.json
python scripts/adsblol_fetch.py --date AAAA-MM-DD --bbox LAT0 LAT1 LON0 LON1 --hours H0 H1 \
       --out backend/data/processed/adsb.csv.gz         # varios GB de descarga; parseo de minutos
```
Luego `load_csv` -> `build_tracks(table, origin, type_table=load_type_table(...))` -> `locate(...)`.
Fuente: adsb.lol (ODbL 1.0): citar a adsb.lol y a sus alimentadores.

## Flujo entre sesiones

1. Al empezar: leer `docs/SESSION_NOTES.md` (estado actual + siguiente paso) y el final de `WORKLOG.txt`.
2. Al terminar: añadir entrada a `WORKLOG.txt` y actualizar `docs/SESSION_NOTES.md`.
3. Decisiones técnicas nuevas: `docs/DECISIONS.md`.

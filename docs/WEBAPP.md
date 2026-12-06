# Webapp ASWG

## Arranque
**Local:** `uvicorn aswg.api.main:app --port 8000` (desde `backend/src`, con `ASWG_DATA_DIR` apuntando a la carpeta con los ADS-B) y abre `frontend/index.html`.
**Docker:** `docker compose up --build` y abre http://localhost:8000 (API e interfaz en el mismo contenedor). Los datos van en `backend/data/` (`processed/` ADS-B, `raw/` tipos y atmósfera, `jobs/` resultados).

## Uso
1. Sube el audio (.wav), elige el fichero ADS-B (la lista sale de `GET /datasets`), indica posición aproximada y ventana horaria UTC.
2. Sigue el progreso (etapa y eventos del preajuste). «Cancelar» detiene el trabajo al terminar el evento en curso.
3. Resultado: mapa con la estimación, zona de incertidumbre **orientativa** (no es un intervalo de confianza), parejas candidatas, consenso entre ellas, curvas observada/modelo y descarga GeoJSON.

## API
| Método | Ruta | |
|---|---|---|
| POST | `/auto-locate` | multipart: `audio`, `adsb_file`, `lat0`, `lon0`, ventana y ajustes → `{job_id}` |
| GET | `/jobs/{id}` | estado, etapa, progreso y resultado (persiste en `data/jobs/` tras reiniciar) |
| DELETE | `/jobs/{id}` | cancelación cooperativa |
| GET | `/datasets` | ficheros ADS-B disponibles |
| GET | `/health` | comprobación |

## Rendimiento
- El preajuste procesa los eventos en hilos: `PrescreenConfig.workers` (0 = todos los núcleos, 1 = en serie).
- Paso de rejilla recomendado: 1000 m (el afinado es continuo; 500 m solo multiplica el tiempo por ~3).
- Tiempos medidos en un solo núcleo con 19 eventos: ~6 min a 1000 m.

## Límites conocidos
- Los trabajos en ejecución se pierden si se reinicia el servidor; los terminados no.
- La confianza («clara/moderada/ambigua») y el consenso son heurísticos, sin calibrar.
- La curva modelo se evalúa en la posición de `locate`, que puede diferir unos cientos de metros del pico de evidencia del mapa.

# ASWG — Inicio rápido

Localiza dónde se grabó un audio a partir de las curvas Doppler de los aviones que se oyen, cruzándolas con el ADS-B del día.
Esta página es el resumen para arrancar; el detalle está en `docs/AUTO_PIPELINE.md`.

## 1. Requisitos (una vez)
- Python 3.10 o superior y, para convertir audio/vídeo, **ffmpeg** en el PATH.
- Instalar el backend (desde esta carpeta):
```bat
cd backend
python -m venv .venv
.venv\Scripts\activate          (Linux/Mac: source .venv/bin/activate)
pip install -e ".[dev]"
```

## 2. Datos (una vez por grabación)
```bat
python scripts/fetch_icao_types.py
python scripts/adsblol_stream.py --date 2026-09-08 --bbox 40.1 41.6 -74.5 -72.5 --hours 20 21.5 --out backend/data/processed/adsb_2026-09-08.csv.gz
```
(Si falla por `aswg` no importable: `set PYTHONPATH=backend\src`. La descarga es de unos 4 GB, tarda minutos y se reanuda. Ajusta fecha, caja y horas a TU caso.)

Audio: la interfaz admite WAV. Conviértelo a mono y 2 kHz (es lo que se ha probado):
```bat
ffmpeg -i "backend/data/Unknown location sound.webm" -ac 1 -ar 2000 grabacion.wav
```

## 3. Arrancar
Dos terminales, desde esta carpeta:
```bat
cd backend && uvicorn aswg.api.main:app          (API en http://127.0.0.1:8000)
cd frontend && python -m http.server 5173        (interfaz en http://localhost:5173)
```
**Abre http://localhost:5173** (no el archivo `index.html`: la API solo acepta ese origen y el navegador bloquea el resto).

## 4. Usar «Localizar automático»
Rellena: el WAV, el fichero ADS-B (`adsb_2026-09-08.csv.gz`), el **centro** de la zona donde crees que pudo ser (lat/lon), el radio (15000 m)
y, muy recomendable, la **ventana horaria UTC** plausible de la grabación (p. ej. `2026-09-08T20:15:00Z` a `2026-09-08T21:05:00Z`).
Pulsa el botón y espera unos minutos (se ve la etapa y el %). Una búsqueda a la vez.

Cómo leer el resultado:
- Casilla **«usar la meteorología real»**: descarga viento y temperatura por altura de Open-Meteo (sin clave; el servidor necesita internet) y refina con propagación estratificada; marcador **azul** = solución sin meteorología.
- **Candidato 1** = pareja de vuelos elegida. La posición mostrada es el pico de evidencia del espectrograma (marcador **verde**); el punto de `locate`, en **rojo**.
- La **región** (puntos) es orientativa y no es un intervalo de confianza. Espera ~±1 km en una dirección.
- Los **avisos** (decisión poco clara, región tocando el borde…) importan: léelos.

## 5. Por línea de comandos (diagnóstico)
```bat
python scripts/real_audio/auto_pairs.py --truth ICAO1,ICAO2 --obs-enu 0 0     (con pareja conocida: rangos, paisaje, región, evidencia)
python scripts/real_audio/auto_pairs.py --truth ICAO1,ICAO2 --c-sweep         (barrido de la velocidad del sonido)
python scripts/real_audio/auto_pairs.py --truth ICAO1,ICAO2 --wind-sweep      (¿explica el viento el desajuste del modelo? D-040/D-041)
python scripts/real_audio/auto_pairs.py --truth ICAO1,ICAO2 --wind 0 -12            (pipeline completo con un viento dado, m/s hacia E y N)
python scripts/fetch_weather.py --lat 40.87 --lon -73.52 --time 2026-09-08T20:38:49Z   (comprueba que Open-Meteo responde en tu red)
   (si falla con CERTIFICATE_VERIFY_FAILED: pip install -U certifi; revisa la fecha/hora del PC; último recurso: añade --insecure,
    o define ASWG_INSECURE_SSL=1 para la app: sin verificación TLS un intermediario podría falsear la meteorología)
python scripts/real_audio/auto_pairs.py --truth ICAO1,ICAO2 --weather               (meteorología real del día: tabla por ingrediente)
python scripts/real_audio/validate_synthetic.py --trials 6                    (Monte Carlo con tus vuelos reales plantados)
```
Los pasos lentos (curvas, pistas) se guardan en `scripts/real_audio/_cache/` (ignorado por git).

## 6. Lo que hay que saber
- Validado con **una sola grabación real** (pareja correcta #1, posición a ~0,6-1 km) y con simulaciones (#1 en 5 de 6 intentos, error 10-118 m).
- No probado: audio con voz continua, otros días/zonas, el frontend en navegadores reales, varias búsquedas en paralelo.
- Los trabajos viven en memoria: se pierden si reinicias el servidor.

## 7. Tests
`cd backend && pytest` (89 tests; algunos duran minutos; por archivo si hace falta, p. ej. `pytest tests/test_auto.py`).

## 8. Más
`docs/AUTO_PIPELINE.md` (método, resultados, límites, cómo mejorar la precisión) · `docs/DECISIONS.md` (D-036, D-037) · `docs/SESSION_NOTES.md` (estado y siguiente paso)

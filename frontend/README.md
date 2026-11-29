# Frontend

`index.html` estático (sin build): sube un WAV, indica fichero ADS-B y región, llama a `POST /analyze` y muestra
eventos, candidatos y un mapa (Leaflet + OpenStreetMap, requiere internet en el navegador) con la región de incertidumbre.

Dos modos: **Localizar** (eventos del detector de núcleo, `POST /analyze`, síncrono) y **Localizar automático** (`POST /auto-locate` + sondeo de `GET /jobs/{id}`:
detecta las curvas, elige la pareja de vuelos y localiza; tarda minutos; admite ventana horaria UTC opcional, recomendable). El modo automático muestra el
pico de evidencia del espectrograma (verde) y el mejor punto de `locate` (rojo) en el mapa, con los avisos y límites de la estimación.

NO está probado en un navegador (solo la API tiene tests). Plan (D-003): migrar a Vite + React cuando el flujo se estabilice.

```bash
cd backend && uvicorn aswg.api.main:app --reload      # API en :8000
cd frontend && python -m http.server 5173             # UI en http://localhost:5173
```
El fichero ADS-B debe estar en `backend/data/processed` (ver README raíz: `scripts/adsblol_fetch.py`).

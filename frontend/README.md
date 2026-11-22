# Frontend

`index.html` estático (sin build): sube un WAV, indica fichero ADS-B y región, llama a `POST /analyze` y muestra
eventos, candidatos y un mapa (Leaflet + OpenStreetMap, requiere internet en el navegador) con la región de incertidumbre.

NO está probado en un navegador (solo la API tiene tests). Plan (D-003): migrar a Vite + React cuando el flujo se estabilice.

```bash
cd backend && uvicorn aswg.api.main:app --reload      # API en :8000
cd frontend && python -m http.server 5173             # UI en http://localhost:5173
```
El fichero ADS-B debe estar en `backend/data/processed` (ver README raíz: `scripts/adsblol_fetch.py`).

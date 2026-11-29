# Notas de sesión (estado vivo)

> Sobrescribir en cada sesión: contiene el estado ACTUAL, no el histórico (eso va en WORKLOG.txt).

## Estado actual
- Pipeline completo sobre datos sintéticos + lectores para datos reales de adsb.lol. 89 tests OK (~11 min en total; ejecutar por tramos, algunos duran minutos).
- Audio: espectrograma, ridge Viterbi, detección de eventos (histéresis), ajuste rectilíneo de núcleo (`analyze_recording`).
- ADS-B real: `adsb/readsb.py` (+ velocidades), `scripts/adsblol_fetch.py`, `scripts/fetch_icao_types.py` (tabla de tipos; no incluida en el repo), `build_tracks` con suavizado Kalman-RTS.
- Búsqueda: `locate` con filtros, scoring y refinado para N ≥ 2 eventos (D-021); salida = candidatos con `Region` de incertidumbre (D-019). Un tercer evento con otro rumbo cierra el valle de trazas paralelas.
- Regresión en simulación (SNR 5 dB, ADS-B exacto): rango 1 en 10/10 semillas con 60 vuelos (rectas y viraje 0.3°/s) y 5/5 con 300; error del mejor punto mediano 35 m (máx 79 m, límite de la rejilla de 100 m).
- Validación con tráfico real (D-025): 6 escenas × (sin perturbar, deriva 15 m) = 12/12 en rango 1, error 0–35 m, región con la verdad. Fallos previos corregidos: aviones que maniobran, aviones lentos y lejanos, ancla temporal (D-026, D-027, D-028).
- Simulador: `make_universe(planted_wiggle_deg=..., planted_wiggle_period_s=...)` crea vuelos que serpentean (maniobras); con ±50° y periodo 100 s el ajuste rectilíneo no es fiable, se usan rangos amplios y aun así el par verdadero sale primero (35 m, 3/3 semillas; ~25 s por búsqueda). Con ±25° y 150 s los ajustes siguen fiables.
- 14 escenas reales (D-032): 14/14 en rango 1, error mediano 0 m, máx 106 m, región con la verdad 14/14, pero EN MUESTRA. Viento de 10 m/s sin modelar: 14/14 en rango 1, error mediano 35 m, máx 106 m. SNR 0 dB: 14/14, mediana 0 m, máx 79 m. Fuera de muestra (5 pares no usados): 5/5, 0 m. 52 tests OK (~4.7 min).
- AUDIO REAL (D-034): `Unknown_location_sound.webm` (1 h). Las dos curvas se ajustan, el ADS-B de adsb.lol del 2026-09-08 las explica (CRJ9 a38237 20:38:49 UTC y PC12 a1dfeb 20:53:24 UTC) y `locate` a ciegas (ventana horaria + región ±15 km) devuelve ese par a 106 m de la verdad con la región conteniéndola; margen sobre el 2º par estrecho (coste 0.79 vs 0.88). El intento anterior con otro audio (sound.mp3) fue inválido y se retractó (D-033).
- LOCALIZACIÓN AUTOMÁTICA (D-036/D-037, `docs/AUTO_PIPELINE.md`): `search/auto.py` + `/auto-locate` + `/jobs/{id}` + botón en el frontend. Audio real de 1 h: pareja CRJ9 + PC12 #1 sin ventanas manuales; posición a 570 m (pico de evidencia) / 1061 m (`locate`); Monte Carlo con 295 vuelos reales: #1 en 5/6, error 10-118 m. VALIDADO CON UNA SOLA GRABACIÓN REAL; incertidumbre ~±1 km en una dirección; región orientativa.
- Nuevo: `audio/matched.py` (filtro adaptado con armónicos, 3 tests), `scripts/adsblol_stream.py` (día en streaming), `write_table_csv`, `scripts/real_audio/` (exploración ad hoc).
- Geometría: con trazas casi paralelas el valle es largo (ver D-019). El resultado fiable es la región, no el punto.
- Datos reales procesados: ~20 000 trazas de un día de 2026 (descarga parcial) en una caja ibérica de prueba: 769 tramos; 58 de hélice (41 pistón + 17 turbohélice). Muestreo mediano 4 s.
- API v0 (`/events`, `/analyze`) y frontend con mapa (sin probar en navegador). Suavizador robusto a atípicos (D-022). Escalado: radio 50 km en 47 s (simulación, D-024).
- Límites conocidos: viento sin modelar (≈1 Hz con 10 m/s, D-023), sin terreno/DEM (observador a altura constante sobre el elipsoide), filtro de silencio duro (D-013), región con margen heurístico (D-019), el suavizador no es robusto a atípicos, los escenarios sintéticos de viraje ≥1.5°/s sostenido son órbitas (ver corrección en DECISIONS).

## Siguiente paso
Otra grabación con verdad conocida (o más escenas sintéticas con desajuste de modelo) para validar k, el margen de la región y el pico de evidencia; luego alargar fragmentos cortos (ridge guiado por el modelo), audio con voz continua, jobs persistentes, DEM.

## Preguntas abiertas
- Región inicial de pruebas (centro + radio), fecha UTC y ventana horaria de la grabación de prueba.
- Otra grabación propia con ubicación conocida (la única validada es el vídeo de referencia).

## Cómo retomar
1. `cd backend && pip install -e ".[dev]" && pytest`
2. Leer ROADMAP.md y últimas entradas de WORKLOG.txt.

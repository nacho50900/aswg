# Roadmap

Estado: [ ] pendiente · [~] en curso · [x] hecho

## Fase 0 — Andamiaje
- [x] Estructura de proyecto, docs, WORKLOG
- [x] Modelo directo Doppler con tiempo de emisión retardado + tests
- [ ] Repo git + CI mínima (pytest)

## Fase 1 — Simulador sintético (ground truth)
- [x] Generador de trayectorias de prueba (rectas y con maniobras)
- [x] Síntesis de audio: hélice con armónicos + ruido + efecto Doppler (tiempo retardado)
- [ ] Utilidad de compresión (mp3/AMR) para probar robustez
- [x] Segundo evento + hueco de silencio en el simulador (`synthesize_scene`)

## Fase 2 — Audio → mediciones
- [x] Espectrograma de alta resolución (ventana 1–4 s) validado (tests con audio sintético)
- [x] Ridge tracking con Viterbi + fuerza por frame (peso). Falta: incertidumbre por frame
- [x] Ajuste paramétrico rectilíneo (f0, v, d_cpa, t_cpa) con rangos (`audio/fit.py`)
- [x] Ajuste con pasadas curvas suaves: ajuste de núcleo (D-020) y aviso por rms alto. Pasadas con vueltas/órbitas: fuera de alcance (múltiples CPA)
- [x] Detección automática de eventos y offset entre eventos (`audio/events.py`, D-008)

## Fase 3 — Datos
- [x] Fuente ADS-B decidida (adsb.lol, D-002). Lector readsb + script de descarga/extracción a CSV.gz hechos y probados con trazas reales (D-014). Falta: ejecutar un día completo en la región de trabajo
- [x] Filtro hélice/jet/helicóptero con tabla ICAO descargable (D-015)
- [x] Interpolación de trayectorias (`flights.build_tracks`: huecos, duplicados) y marco ENU (`geo/enu.py`, numpy puro, D-009)
- [~] Geoide: interfaz `GeoidModel` + `ConstantGeoid` (`geo/geoid.py`). Falta: lector de DEM (Copernicus GLO-30 / MDT IGN) y N real

## Fase 4 — Búsqueda
- [x] Filtro de velocidad y distancia sobre CPA por celda (`search/cpa.py`, `locate.py`)
- [x] Candidatos por distancia oblicua en rejilla (no tubo explícito; ver D-011)
- [x] Filtro de offset temporal con CPA retardado (tolerancia por discretización, D-011)
- [x] Filtro de silencio entre eventos (duro, asume ADS-B completo; D-013)
- [x] Refinado a 100 m y scoring por curva modelada contra el ridge (f0 en forma cerrada, δ común, evento 2 bloqueado; D-012)
- [x] Región de incertidumbre en vez de punto (D-019). Falta calibrarla con datos reales
- [x] Suavizado Kalman-RTS y velocidades ADS-B (D-016, D-017); curvatura terrestre (D-018)
- [x] Búsqueda con N ≥ 2 eventos (D-021)
- [ ] Aceleración: hoy ~2–10 s por búsqueda (rejilla 61×61, 60–300 vuelos); no necesaria aún. Para regiones grandes: rejilla jerárquica o por tubos

## Fase 5 — Producto
- [~] API: `/events`, `/analyze` y `/auto-locate` + `/jobs/{id}` (trabajos en segundo plano en memoria, D-037) hechas y probadas; faltan trabajos persistentes, varios en paralelo y autenticación
- [~] Frontend: formulario + modo automático con sondeo + tablas + mapa; probado solo con jsdom y fetch simulado, no en un navegador real; faltan espectrograma y curvas medidas vs modeladas
- [ ] Validación con grabaciones propias en ubicación conocida

- [x] Validación con tráfico ADS-B real y audio sintético (D-025): 12/12 en rango 1

- [x] Detección de eventos sin silencio (picos) y ancla temporal calibrada con tráfico real (D-030, D-031)
- [x] Viento (10 m/s) y SNR 0 dB completos; 5 pares fuera de muestra: todos en rango 1. Falta otro día/zona completa y datos reales

- [x] Validación con audio real del vídeo de referencia (D-034): par correcto en rango 1 a 106 m de la verdad, con las limitaciones indicadas (no totalmente ciego, margen sobre el 2º estrecho). Falta: detector automático de eventos en este audio (hoy los ridges se extraen en ventanas elegidas a ojo) y búsqueda sin ventana horaria

- [x] Selección automática de la pareja y localización sin ventanas manuales (D-036, D-037): audio real #1, posición a 0,6-1 km; Monte Carlo #1 en 5/6. Límites en `docs/AUTO_PIPELINE.md`
- [ ] Validar con otra grabación de ubicación conocida; alargar fragmentos cortos; audio con voz continua

## Siguiente paso sugerido
1. Datos reales del usuario: fecha UTC, ventana horaria, centro y radio; grabación con coordenadas conocidas → medir error y cobertura real de la región (calibrar `region_margin_m`).
2. Probar N≥3 con ADS-B ruidoso y tráfico más denso; jobs en segundo plano en la API; probar el frontend en un navegador.
3. Lector DEM + geoide real; candidatos por tubos para regiones > ~50 km de radio; scoring por brillo de espectrograma.

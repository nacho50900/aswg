# Exploración con audio real — scripts ad hoc

Scripts exploratorios (rutas fijas a /tmp y /home/claude, sin pulir). El audio válido es `Unknown_location_sound.webm`
(ffmpeg -ac 1 -ar 2000 → /tmp/real2k.wav); ubicación de referencia 40.8764, −73.5262.
Flujo que dio el resultado de D-034: `fit_events.py` + `fit_e1.py` (ridge y ajuste de las dos curvas, ventanas elegidas a ojo) →
`match_params.py` / `around.py` / `explain_e1.py` (qué pasadas ADS-B explican cada curva, con la ubicación conocida) →
`blind_real.py` (búsqueda a ciegas con `locate`). `near.py`, `pairs2037.py`, `scan_real.py`, `an_scan.py`, `joint.py`, `generic.py`,
`inject.py` son del primer intento con un audio equivocado (D-033, retractado); se conservan solo como herramientas genéricas.

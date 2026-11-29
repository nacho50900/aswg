# Localización automática (D-036 / D-037)

Dado un audio y un ADS-B del día, localiza dónde se grabó **sin ventanas de tiempo ni bandas de frecuencia manuales**.
Código: `backend/src/aswg/search/auto.py` (pipeline), `search/prescreen.py` (preajuste, afinado, evidencia),
`audio/curves.py` (detector), `atmosphere.py` + `search/propagation.py` (meteorología y propagación estratificada, D-042), `api/main.py` (`/auto-locate`, `/jobs/{id}`), `frontend/index.html` (botón «Localizar automático»).

## Qué hace, paso a paso

1. **Curvas.** `detect_curves` (espectrograma blanqueado, picos enlazados, forma Doppler, ventanas de 0,34-2,8 s) → grupos de curvas
   solapadas → un evento por grupo (la más empinada y la de mayor puntuación). Se descartan los eventos que caen < 15 Hz: los casi planos
   los explica cualquier vuelo.
2. **Preajuste** (`prescreen`). Una pasada para todos los eventos a la vez:
   - Etapa 1 de `locate` una sola vez (CPA de cada vuelo en cada celda).
   - Coste **exacto** (emisión retardada sobre la trayectoria ADS-B real) de cada (evento, vuelo, celda), con dos anclas temporales por evento
     (máxima caída y cruce de la frecuencia media) y desfases de ±4 s; las 2000 mejores hipótesis por evento se **afinan** en subcelda
     (±0,35 celda) y desfase fino (±6 s, paso 1,5 s).
   - Coherencia: dos eventos distintos (≥ 30 s de separación, sin solape) con dos vuelos distintos, en la misma celda y con el mismo
     desfase grabación→UTC ajustado.
   - Cada candidata lleva `coste` y `log10p` (suma de log10 de la fracción de hipótesis del evento que ajustan igual o mejor).
3. **Decisión.** `locate` con solo los dos vuelos de cada candidata (~2-4 s cada una, región completa) y puntuación final
   `log10p + k·coste` (k = 2; la decisión fue insensible a k de 0 a 16 en el Monte Carlo).
4. **Evidencia directa del espectrograma** (`mf_landscape`). Media del espectrograma blanqueado a lo largo de la curva que predice cada
   celda (vuelo ADS-B, desfase y f0 óptimos), sin extraer ridges: usa las colas débiles y toda la pasada. Se da el pico (paso fino 250 m)
   como mejor punto, la posición de `locate` como alternativa y las celdas a ≤ 0,2 del pico como región orientativa.

## Cómo usarlo

**App.** `uvicorn aswg.api.main:app` y, en otra terminal, `cd frontend && python -m http.server 5173` → http://localhost:5173 → «Localizar automático» (la API solo admite ese origen; abrir `index.html` como archivo la bloquea por CORS). Campos: audio WAV, fichero ADS-B (en `backend/data/processed`),
centro lat/lon, radio, ventana horaria UTC **recomendable** (menos vuelos = más rápido y menos falsas coincidencias), paso (1000 m por defecto).
`POST /auto-locate` devuelve `{job_id}`; `GET /jobs/{id}` devuelve `status` (queued/running/done/error), `stage`, `progress` y, al terminar, `result`
con `events`, `candidates` (hasta 5; la primera lleva `lat/lon` del pico de evidencia, `lat_locate/lon_locate` y `region`) y `auto.caveats`.
Una búsqueda a la vez; los trabajos viven en memoria (se pierden al reiniciar).

**Scripts** (`scripts/real_audio/`, Windows y Linux):
- `auto_pairs.py [--truth ICAO,ICAO --truth-rec T1 T2 --obs-enu E N]`: pipeline con caché en `_cache/`, y con `--truth` diagnósticos
  (calibración del modelo barato, rangos de la pareja conocida, paisaje de coste, eventos de apoyo, región, evidencia, estimación final).
- `validate_synthetic.py --trials 6`: Monte Carlo con vuelos REALES de tu ADS-B plantados en audio sintético con pasadas ficticias de distractor.

## Resultados medidos

| Caso | Resultado |
|---|---|
| Audio real (1 h; CRJ9 a38237 + PC12 a1dfeb; 295 vuelos en la ventana; 19 eventos) | Pareja conocida **#1** (coste 0,180; log10p −6,3), sin ventanas manuales. Posición de `locate` a **1061 m** de la verdad; pico de evidencia a **570 m**. Tiempo ~3-8 min (según el PC). |
| Monte Carlo, 6 intentos con 295 vuelos reales | Detector cubre ambos vuelos 6/6; decisión final **#1 en 5/6** para cualquier k de 0 a 16; error 10-118 m (mediana 33 m) cuando acierta; un intento falla con todos los k (no analizado). |
| Simulación limpia | Pareja #1 y error de decenas de metros. |

## Límites (léelos antes de fiarte del resultado)

- **Validado con UNA grabación real.** El criterio de decisión (`log10p + k·coste`), el margen de la región y la preferencia por el pico de evidencia
  se ajustaron viendo ese caso. En el Monte Carlo `k` no importó, pero la validación real sigue siendo n = 1.
- **Precisión.** Con dos eventos una dirección queda casi libre: en el audio real la cima de evidencia es plana en N-S (~±1 km) y estrecha en E-O
  (~±0,5-1 km), y hay un segundo máximo a ~4 km. El límite es la información de la señal (el CRJ9 es un fragmento de 22 s y ajusta mal, rms 2 Hz),
  no la rejilla: la pasada final a 100 m devolvió el mismo punto.
- **Región.** Es orientativa, **no** un intervalo de confianza: con el margen de coste la posición verdadera quedó fuera por 0,01; el margen cambió
  entre ejecuciones (+0,095, +0,25, +0,31).
- **Eventos de apoyo** (tercer paso coherente que ataría la dirección libre): no existe ninguno válido en la grabación real; el criterio exige
  |δ| ≤ 4 s, caída ≥ 30 Hz y un solo evento por vuelo.
- **Calidad del detector.** Si un vuelo no llega como evento (curva empalmada, ruido), no hay búsqueda que lo recupere; con `detect_curves` por defecto
  (otros parámetros) una escena sintética no recuperaba la pareja. Los parámetros del pipeline son `z_low = 2,5`, `min_hi = 8`, `min_dur_s = 12`.
- **Sin probar:** audio con voz continua; otros días, zonas o aviones; el frontend en un navegador real (solo jsdom con `fetch` simulado); varias
  búsquedas simultáneas (el servidor ejecuta una).
- **Coste.** El preajuste exacto cuesta minutos con ~300 vuelos y ~20 eventos; con paso 500 m es ~4 veces más. Recorta la ventana horaria.

## Cosas que NO funcionaron (para no repetirlas)

- Coste rectilíneo en el preajuste: el PC12 (123 s, rumbo variable) y el CRJ9 (aproximación curva) salían con coste > 3 en su celda verdadera.
- Anclar los eventos en el `t_cpa` del detector (erra 24 s) o solo en la máxima pendiente (erra 19 s a 6 km): se usan dos anclas y el desfase ajustado.
- Rangos d/v «fiables» del ajuste rectilíneo: excluyeron al PC12 real (d 6111 m).
- Dar peso al apoyo de terceros eventos en el ranking y puntuar solo por coste o solo por evidencia (se combinan).
- Eventos casi planos y fragmentos del mismo paso formando pareja (se filtran por caída mínima y separación/solape).

## Siguientes pasos razonables

1. Otra grabación con verdad conocida (o más escenas sintéticas con desajuste de modelo) para validar `k`, el margen y el pico de evidencia.
2. Alargar los fragmentos cortos con seguimiento de ridge guiado por el modelo (o programación dinámica de trayectorias monótonas) donde haya señal.
3. Audio con voz continua; jobs persistentes y varias búsquedas en paralelo; DEM/geoide real.

## Cómo mejorar la precisión (de mayor a menor rentabilidad esperada)

La precisión actual (~0,6-1 km en el único caso real; cima de evidencia plana ~±1 km en una dirección) la limita la información de la señal y el desajuste
del modelo, no la rejilla. Palancas, con cómo comprobar cada una:

1. **Desajuste del modelo (velocidad del sonido, viento, refracción).** Medido en el audio real: en la posición verdadera el coste baja de 0,43 a 0,163 con c = 335 m/s (error de `locate`
   71 m) y a 0,195 con un viento de 12 m/s del norte (381 m); ajustar c o el viento por mínimo coste NO es fiable (valle degenerado) y la corrección por altitud con rayos rectos empeora
   (D-038, D-040, D-041). **Implementado (D-042, sin validar con el audio real):** atmósfera real por altura (viento, temperatura, humedad de Open-Meteo para el día y la hora del paso) y
   propagación estratificada con refracción, validada contra un trazador de rayos independiente (error del Doppler ~10⁻⁶ frente a 10⁻³ con rayos rectos). Se activa con la casilla «usar la
   meteorología real» (app) o `--weather` (script, con tabla por ingrediente); `scripts/fetch_weather.py` comprueba la conexión. La solución homogénea se conserva como alternativa.
2. **Más eventos coherentes.** Un tercer paso con otro rumbo cierra el valle (D-021). En la grabación real no hay ninguno válido, pero otras sí podrían:
   usa grabaciones largas o varias del mismo sitio, y recorta la ventana ADS-B.
3. **Desfase UTC conocido.** El valle es, en gran parte, la degeneración posición a lo largo de la traza ↔ desfase grabación→UTC. Si la hora exacta de inicio
   de la grabación se conoce (metadatos, reloj en pantalla) a unos segundos, el desfase deja de ser incógnita y la ubicación se ata mucho. Hoy el pipeline lo ajusta
   libremente; falta un parámetro opcional `utc_start ± σ`.
4. **Más información de cada paso.** Sumar armónicos en la evidencia del espectrograma (`mf_landscape` usa una sola línea), ampliar el relleno temporal (`pad_s`,
   hoy 60 s) y probar ventanas más largas para las colas débiles; alargar los fragmentos cortos con seguimiento de ridge guiado por el modelo o programación
   dinámica de trayectorias monótonas. Prueba en sintético (armónicos) y en el audio real (el pico debe acercarse a la posición verdadera sin perder el máximo).
5. **Más muestras de validación.** Sin otra grabación con verdad conocida no se puede saber si el pico de evidencia es mejor que `locate` en general ni calibrar
   el margen de la región: es lo que más reduciría la incertidumbre sobre la propia herramienta.
6. **Terreno.** El observador está a altura constante sobre el elipsoide (sin DEM): afecta poco con aviones a 4-6 km, pero cuenta en distancias cortas.

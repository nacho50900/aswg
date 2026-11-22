# Arquitectura

## Pipeline

```
audio ──► espectrograma ──► ridge f(t) ──► ajuste (f0, v, d_cpa, t_cpa) + rangos
                                                   │
ADS-B (Parquet) ──► trayectorias interpoladas ─────┤
DEM ──► altura observador / distancia oblicua ─────┤
                                                   ▼
                    búsqueda por etapas (velocidad → tubo de distancia → offset
                    temporal retardado → silencio) ──► refinado 100 m
                                                   ▼
                    curva modelada (tiempo de emisión) vs espectrograma ──► score
                                                   ▼
                                          ranking de candidatos
```

## Módulos del backend (`backend/src/aswg/`)

| Módulo | Responsabilidad |
|---|---|
| `constants.py` | velocidad del sonido y constantes |
| `audio/` | espectrograma, ridge, (futuro) ajuste y detección de eventos |
| `adsb/` | `Trajectory` (spline), (futuro) cargador Parquet, filtro hélice/jet |
| `geo/` | (futuro) ENU, DEM, geoide |
| `search/` | `doppler_model` (modelo directo), (futuro) filtros, scoring |
| `api/` | FastAPI |

## Conceptos clave
- **CPA**: punto de máximo acercamiento. **CPA retardado**: instante en que el observador lo oye (+ r/c, con distancia oblicua).
- **Tiempo de emisión**: resolver `t_e + |p(t_e) - o| / c = t_obs`. Usar la velocidad radial en `t_obs` da una curva distinta, no solo retrasada (cubierto por test).
- **Evento 2 bloqueado**: su posición temporal respecto al evento 1 la fija la geometría del vuelo; solo se corrige el error de medida en el evento 1.
- **Silencio**: la ausencia de otros vuelos entre eventos también es señal.

## Convenciones
- Marco ENU local en metros; tiempo en segundos (UTC epoch o relativo, documentarlo en cada API).
- Altura del avión y DEM en la misma referencia (D-004).

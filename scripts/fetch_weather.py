"""Descarga (y guarda en caché) el perfil de la atmósfera de Open-Meteo para un lugar y un instante UTC (D-042) y lo resume.

Sirve para comprobar que el servicio responde en tu red antes de usar `--weather` o «usar la meteorología real» en la app:
  python scripts/fetch_weather.py --lat 40.8764 --lon -73.5262 --time 2026-09-08T20:38:49Z
Las respuestas quedan en backend/data/raw/atmosphere (ignorado por git).
"""
import argparse
import datetime as dt
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend" / "src"))

from aswg.atmosphere import fetch_profile  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--lat", type=float, required=True)
ap.add_argument("--lon", type=float, required=True)
ap.add_argument("--time", required=True, help="instante UTC ISO 8601, p. ej. 2026-09-08T20:38:49Z")
ap.add_argument("--insecure", action="store_true", help="NO verifica los certificados TLS (solo si falla con CERTIFICATE_VERIFY_FAILED y no puedes arreglarlo; ver INICIO.md)")
ap.add_argument("--cache", default=str(ROOT / "backend" / "data" / "raw" / "atmosphere"))
args = ap.parse_args()
d = dt.datetime.fromisoformat(args.time.replace("Z", "+00:00"))
t = (d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)).timestamp()
try:
    print(fetch_profile(args.lat, args.lon, t, cache_dir=args.cache, insecure=True if args.insecure else None).summary())
except RuntimeError as e:
    sys.exit(str(e))

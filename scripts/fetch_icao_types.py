"""Descarga la tabla de tipos ICAO (clase/motores/tipo de motor) a backend/data/raw/icao_types.json.

Fuente: base de datos del proyecto readsb-protobuf (Mictronics), derivada de designadores ICAO.
No se incluye en el repositorio (licencia de los datos sin verificar): se descarga en local.
Uso:  python scripts/fetch_icao_types.py
Luego: tabla = load_type_table("backend/data/raw/icao_types.json"); build_tracks(..., type_table=tabla)
"""
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/Mictronics/readsb-protobuf/dev/webapp/src/db/types.json"
OUT = Path("backend/data/raw/icao_types.json")

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as r:
        OUT.write_bytes(r.read())
    print("escrito", OUT, OUT.stat().st_size, "bytes")

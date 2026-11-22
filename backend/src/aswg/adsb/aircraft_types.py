"""Clasificación de tipos ICAO por motor (hélice vs jet vs helicóptero).

SEED_TYPES es una lista corta y NO autoritativa, solo para pruebas sin red. Para datos reales usar
`load_type_table()` con la tabla JSON descargada por `scripts/fetch_icao_types.py` (formato
`{"C172": ["nombre", "L1P", "L"], ...}`: la descripción ICAO es [clase][nº motores][tipo de motor],
p. ej. L1P = avión 1 motor pistón, L2T = turbohélice bimotor, L2J = jet bimotor, H2T = helicóptero turbina).
También acepta CSV (`type_code, engine_type`). Tipo desconocido -> "unknown".
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

PROP = ("piston", "turboprop")

_PISTON = (
    "C150 C152 C172 C177 C182 C206 C210 P28A PA28 PA32 PA34 PA44 SR20 SR22 DA20 DA40 DA42 DA62 "
    "BE33 BE35 BE36 BE55 BE58 M20P AA5"
).split()
_TURBOPROP = (
    "C208 PC12 BE20 BE9L B190 AT43 AT45 AT72 AT76 DH8A DH8B DH8C DH8D SF34 SB20 E120 JS41 SW4 "
    "TBM7 TBM8 TBM9 P180 C441 PC6T C130 A400"
).split()
_JET = (
    "A318 A319 A320 A321 A20N A21N A332 A333 A339 A359 A35K A388 B737 B738 B739 B38M B744 B748 "
    "B752 B763 B772 B77W B788 B789 E170 E190 E75L CRJ2 CRJ7 CRJ9 CL60 C25A C25B C510 C56X C680 "
    "FA7X GLF4 GLF5 LJ45"
).split()

SEED_TYPES: dict[str, str] = {
    **{k: "piston" for k in _PISTON},
    **{k: "turboprop" for k in _TURBOPROP},
    **{k: "jet" for k in _JET},
}

_NORMALIZE = {
    "piston": "piston",
    "turboprop/turboshaft": "turboprop",
    "turboprop": "turboprop",
    "turboshaft": "turboprop",
    "jet": "jet",
}


def class_from_icao_desc(desc: str | None) -> str:
    """Descripción ICAO de 3 caracteres (p. ej. 'L2T') -> piston|turboprop|jet|helicopter|unknown.

    H (helicóptero) y T (convertiplano) van a 'helicopter': su ruido de rotor no sigue el modelo de
    hélice y se excluyen de los candidatos por defecto. Motor eléctrico (E) se trata como hélice.
    """
    if not desc or len(desc) < 3:
        return "unknown"
    if desc[0] in ("H", "T"):
        return "helicopter"
    return {"P": "piston", "E": "piston", "T": "turboprop", "J": "jet", "R": "jet"}.get(desc[-1], "unknown")


def load_type_table(path: str | Path) -> dict[str, str]:
    """JSON (código -> [nombre, desc ICAO, wtc]) o CSV (type_code, engine_type) -> {código: clase}."""
    if str(path).lower().endswith(".json"):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return {k.upper(): class_from_icao_desc(v[1] if len(v) > 1 else None) for k, v in data.items()}
    out: dict[str, str] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            code = row["type_code"].strip().upper()
            out[code] = _NORMALIZE.get(row["engine_type"].strip().lower(), "unknown")
    return out


def classify(type_code: str | None, table: dict[str, str] | None = None) -> str:
    if not type_code:
        return "unknown"
    return (table if table is not None else SEED_TYPES).get(type_code.strip().upper(), "unknown")


def is_propeller_candidate(engine_class: str, include_unknown: bool = True) -> bool:
    return engine_class in PROP or (include_unknown and engine_class == "unknown")

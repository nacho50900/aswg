"""Descarga un día de adsb.lol `globe_history` y lo reduce a un CSV.gz canónico (caja + ventana).

Uso:
  python scripts/adsblol_fetch.py --date 2026-11-05 --bbox 40.0 42.5 -6.5 -3.0 \\
      --hours 9 14 --out backend/data/processed/adsblol_2026-11-05.csv.gz

Un día pesa ~2-6 GB repartido en partes (.tar.aa, .tar.ab, ...). Se descargan a --raw (con reanudación)
y se leen en streaming. Licencia ODbL 1.0: citar a adsb.lol y a sus alimentadores.
Estructura de URL verificada para 2026: github.com/adsblol/globe_history_<año>/releases/download/
v<AAAA.MM.DD>-planes-readsb-prod-0/v<AAAA.MM.DD>-planes-readsb-prod-0.tar.aa (otros años pueden variar).
"""
import argparse
import csv
import datetime as dt
import gzip
import sys
import urllib.error
import urllib.request
from pathlib import Path

from aswg.adsb.loader import write_table_csv
from aswg.adsb.readsb import load_readsb

PARTS = ["aa", "ab", "ac", "ad", "ae"]


def part_url(date: dt.date, part: str, pod: str = "prod-0") -> str:
    tag = f"v{date:%Y.%m.%d}-planes-readsb-{pod}"
    return f"https://github.com/adsblol/globe_history_{date.year}/releases/download/{tag}/{tag}.tar.{part}"


def download(url: str, dest: Path) -> bool:
    """Descarga con reanudación. False si la parte no existe (404)."""
    have = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "ab") as out:
            while chunk := r.read(1 << 20):
                out.write(chunk)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        if e.code == 416:  # ya completa
            return True
        raise
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="AAAA-MM-DD (UTC)")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("LAT0", "LAT1", "LON0", "LON1"), required=True)
    ap.add_argument("--hours", nargs=2, type=float, default=[0, 24], metavar=("H0", "H1"), help="ventana UTC")
    ap.add_argument("--raw", default="backend/data/raw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pod", default="prod-0")
    a = ap.parse_args()

    date = dt.date.fromisoformat(a.date)
    raw = Path(a.raw)
    raw.mkdir(parents=True, exist_ok=True)
    paths = []
    for part in PARTS:
        dest = raw / f"v{date:%Y.%m.%d}-planes-readsb-{a.pod}.tar.{part}"
        print("descargando", dest.name, file=sys.stderr)
        if not download(part_url(date, part, a.pod), dest):
            dest.unlink(missing_ok=True)
            break
        paths.append(dest)
    if not paths:
        sys.exit("no se encontró ninguna parte (¿fecha/pod/año?)")

    t0 = dt.datetime(date.year, date.month, date.day, tzinfo=dt.timezone.utc).timestamp()
    table = load_readsb(paths, bbox=tuple(a.bbox), t_window=(t0 + 3600 * a.hours[0], t0 + 3600 * a.hours[1]))
    write_table_csv(table, a.out)
    print(f"escritas {len(table)} muestras en {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

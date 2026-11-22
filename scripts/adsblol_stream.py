"""Procesa un día de adsb.lol EN STREAMING (sin guardar los ~4 GB) y escribe un CSV.gz de una caja y ventana.

Uso:
  python scripts/adsblol_stream.py --date 2026-09-08 --bbox 40.1 41.6 -74.5 -72.5 --hours 0 24 \\
      --out backend/data/processed/adsb_2026-09-08.csv.gz

Descarga con reanudación (Range) si se corta la conexión. Tarda varios minutos (red + parseo en 1 núcleo).
Licencia ODbL 1.0: citar a adsb.lol y a sus alimentadores.
"""
import argparse
import datetime as dt
import io
import sys
import urllib.error
import urllib.request

from aswg.adsb.loader import write_table_csv
from aswg.adsb.readsb import load_readsb

PARTS = ["aa", "ab", "ac", "ad", "ae"]


def part_url(date: dt.date, part: str, pod: str = "prod-0") -> str:
    tag = f"v{date:%Y.%m.%d}-planes-readsb-{pod}"
    return f"https://github.com/adsblol/globe_history_{date.year}/releases/download/{tag}/{tag}.tar.{part}"


class HttpChain(io.RawIOBase):
    """Concatena partes remotas como un flujo; reabre con Range si la conexión falla."""

    def __init__(self, urls, retries=8):
        self.urls, self.i, self.off, self.resp, self.retries = list(urls), 0, 0, None, retries

    def readable(self):
        return True

    def _open(self):
        req = urllib.request.Request(self.urls[self.i], headers={"Range": f"bytes={self.off}-"} if self.off else {})
        self.resp = urllib.request.urlopen(req, timeout=60)

    def readinto(self, b):
        fails = 0
        while True:
            if self.i >= len(self.urls):
                return 0
            try:
                if self.resp is None:
                    self._open()
                n = self.resp.readinto(b)
                if n:
                    self.off += n
                    return n
                self.resp.close(); self.resp, self.i, self.off = None, self.i + 1, 0
            except urllib.error.HTTPError as e:
                if e.code in (404, 416):  # no hay más partes / parte ya completa
                    self.resp, self.i, self.off = None, self.i + 1, 0
                    continue
                raise
            except (OSError, urllib.error.URLError):
                fails += 1
                if fails > self.retries:
                    raise
                self.resp = None
                print(f"reintentando parte {self.i} desde byte {self.off} ({fails})", file=sys.stderr, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("LAT0", "LAT1", "LON0", "LON1"), required=True)
    ap.add_argument("--hours", nargs=2, type=float, default=[0, 24])
    ap.add_argument("--out", required=True)
    ap.add_argument("--pod", default="prod-0")
    a = ap.parse_args()
    date = dt.date.fromisoformat(a.date)
    t0 = dt.datetime(date.year, date.month, date.day, tzinfo=dt.timezone.utc).timestamp()
    stream = io.BufferedReader(HttpChain([part_url(date, p, a.pod) for p in PARTS]), buffer_size=1 << 20)
    table = load_readsb(stream, bbox=tuple(a.bbox), t_window=(t0 + 3600 * a.hours[0], t0 + 3600 * a.hours[1]))
    write_table_csv(table, a.out)
    print(f"escritas {len(table)} muestras ({len(set(table.icao24))} aviones) en {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()

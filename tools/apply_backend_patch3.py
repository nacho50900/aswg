"""Parche 3: progreso por evento durante el preajuste (backend/src/aswg/search/auto.py). Idempotente; copia auto.py.bak."""
import pathlib, shutil, sys
p = pathlib.Path("backend/src/aswg/search/auto.py"); s = p.read_text(encoding="utf-8")
if "eventos)" in s and "progress=lambda k, n" in s: sys.exit("ya aplicado")
old = "res = prescreen(obs, tracks, cfg, PrescreenConfig(top_pairs=ac.top_pairs, override_ranges=True))"
if s.count(old) != 1: sys.exit("anclaje no encontrado: la llamada a prescreen() de tu auto.py es distinta")
new = ("res = prescreen(obs, tracks, cfg, PrescreenConfig(top_pairs=ac.top_pairs, override_ranges=True),\n"
       "                    progress=lambda k, n: emit(f\"Buscando parejas coherentes con ADS-B ({k}/{n} eventos)\", 0.15 + 0.40 * k / n))")
shutil.copy(p, p.with_suffix(".py.bak")); p.write_text(s.replace(old, new), encoding="utf-8"); print("parche 3 aplicado")

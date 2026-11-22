import sys, pickle, datetime as dt
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from aswg.adsb.loader import load_csv
from aswg.adsb.flights import build_tracks
from aswg.adsb.aircraft_types import load_type_table
from aswg.search.cpa import cpa_points
day=sys.argv[1]
LAT,LON=40.87640272275212,-73.52621126294873
tab=load_csv(f"/home/claude/aswg/backend/data/processed/adsb_{day}.csv.gz")
print("tabla",len(tab),"muestras",len(set(tab.icao24)),"aviones",flush=True)
m=(np.abs(tab.lat-LAT)<0.30)&(np.abs(tab.lon-LON)<0.40)
from aswg.adsb.loader import AdsbTable
sub=AdsbTable(*(getattr(tab,k)[m] for k in ("icao24","t","lat","lon","alt_m","alt_is_baro","type_code","gs_ms","track_deg","vrate_ms")))
print("en caja ±0.3°/±0.4°:",len(sub),"muestras,",len(set(sub.icao24)),"aviones",flush=True)
origin=(LAT,LON,0.0)
types=load_type_table("/home/claude/aswg/backend/data/raw/icao_types.json")
tr=build_tracks(sub,origin,type_table=types,max_gap_s=60.0,min_points=6)
print("tramos",len(tr),flush=True)
pickle.dump((origin,tr),open(f"/tmp/tracks_{day}.pkl","wb"))
x=np.zeros((1,3)); rows=[]
for t in tr:
    try: c=cpa_points(t.trajectory,x)
    except Exception: continue
    if c.valid[0] and c.d_cpa[0]<9000:
        rows.append((c.t_cpa[0],t.icao24,t.type_code,t.engine_class,float(c.d_cpa[0]),float(c.speed[0]),t))
rows.sort(key=lambda r:r[0])
print("pasadas a <9 km:",len(rows),"| por clase:",{k:sum(1 for r in rows if r[3]==k) for k in ("piston","turboprop","jet","helicopter","unknown")},flush=True)
fmt=lambda ts: dt.datetime.fromtimestamp(ts,dt.timezone.utc).strftime("%H:%M:%S")
print("\nPASADAS DE HÉLICE/DESCONOCIDO a <6 km (hora UTC oída del CPA | hora NY EDT):")
sel=[r for r in rows if r[3] in ("piston","turboprop","unknown") and r[4]<6000]
for r in sel: print(f"  {fmt(r[0])} UTC | {fmt(r[0]-4*3600)} NY | {r[1]} {r[2] or '?':5s} {r[3]:9s} d={r[4]:5.0f} m v={r[5]:5.1f} m/s")
print("\nPAREJAS con desfase 920±25 s (solo hélice/desconocido <6 km):")
for i,a in enumerate(sel):
    for b in sel[i+1:]:
        if abs((b[0]-a[0])-920)<=25: print(f"  {fmt(a[0])}->{fmt(b[0])} UTC (NY {fmt(a[0]-4*3600)}) {a[1]}({a[2]}) d={a[4]:.0f} v={a[5]:.0f} -> {b[1]}({b[2]}) d={b[4]:.0f} v={b[5]:.0f} | desfase {b[0]-a[0]:.0f} s")

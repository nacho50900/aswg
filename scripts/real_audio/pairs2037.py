import sys, pickle, datetime as dt
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from aswg.search.cpa import cpa_points
day=sys.argv[1]
origin,tr=pickle.load(open(f"/tmp/tracks_{day}.pkl","rb"))
ts=lambda h: dt.datetime.strptime(day+" "+h,"%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp()
fmt=lambda x: dt.datetime.fromtimestamp(x,dt.timezone.utc).strftime("%H:%M:%S")
x=np.zeros((1,3)); rows=[]
for t in tr:
    if t.engine_class not in ("piston","turboprop","unknown"): continue
    try: c=cpa_points(t.trajectory,x)
    except Exception: continue
    if c.valid[0] and c.d_cpa[0]<15000: rows.append((c.t_cpa[0],t.icao24,t.type_code,t.engine_class,float(c.d_cpa[0]),float(c.speed[0])))
rows.sort()
print("pasadas hélice/desconocido <15 km, día completo:",len(rows))
print("\nPAREJAS (evento1 entre 20:30 y 20:45 UTC; evento2 a 920±15 s):")
n=0
for a in rows:
    if not (ts("20:30")<=a[0]<=ts("20:45")): continue
    for b in rows:
        if abs((b[0]-a[0])-920)<=15:
            n+=1; print(f"  {fmt(a[0])} {a[1]}({a[2] or '?'},{a[3][:4]}) d={a[4]:5.0f} v={a[5]:4.0f}  ->  {fmt(b[0])} {b[1]}({b[2] or '?'},{b[3][:4]}) d={b[4]:5.0f} v={b[5]:4.0f} | Δ={b[0]-a[0]:.0f} s")
print("total parejas:",n)
print("\nTodas las pasadas hélice/desconocido entre 20:00 y 21:30 UTC (d<15 km):")
for r in rows:
    if ts("20:00")<=r[0]<=ts("21:30"): print(f"  {fmt(r[0])} {r[1]} {r[2] or '?':5s} {r[3]:9s} d={r[4]:6.0f} v={r[5]:5.1f}")

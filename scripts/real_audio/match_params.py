import sys, pickle, datetime as dt
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from aswg.search.cpa import cpa_points
fmt=lambda x: dt.datetime.fromtimestamp(x,dt.timezone.utc).strftime("%H:%M:%S")
E1=dict(v=85.3,d=976.0,t=1282.0); E2=dict(v=137.9,d=6118.0,t=2156.1)
for day in ("2026-09-08","2025-09-08"):
    origin,tr=pickle.load(open(f"/tmp/tracks_{day}.pkl","rb")); x=np.zeros((1,3)); rows=[]
    for t in tr:
        try: c=cpa_points(t.trajectory,x)
        except Exception: continue
        if c.valid[0] and c.d_cpa[0]<20000: rows.append((float(c.t_cpa[0]),t.icao24,t.type_code,t.engine_class,float(c.d_cpa[0]),float(c.speed[0])))
    print(f"\n=== {day}: {len(rows)} pasadas a <20 km (todas las clases)")
    def sel(E,tol_v,tol_d): return [r for r in rows if abs(r[5]-E['v'])/E['v']<=tol_v and abs(r[4]-E['d'])/E['d']<=tol_d]
    s1=sel(E1,0.12,0.30); s2=sel(E2,0.12,0.15)
    print("candidatas a E1 (v±12%, d±30%):",[(fmt(r[0]),r[1],r[2] or '?',round(r[4]),round(r[5],1)) for r in s1])
    print("candidatas a E2 (v±12%, d±15%):",[(fmt(r[0]),r[1],r[2] or '?',round(r[4]),round(r[5],1)) for r in s2])
    print("parejas con desfase 874 s ±40 (E1→E2):")
    for a in s1:
        for b in s2:
            if abs((b[0]-a[0])-(E2['t']-E1['t']))<=40: print(f"   {fmt(a[0])} {a[1]}({a[2] or '?'}) d={a[4]:.0f} v={a[5]:.1f}  ->  {fmt(b[0])} {b[1]}({b[2] or '?'}) d={b[4]:.0f} v={b[5]:.1f} | Δ={b[0]-a[0]:.0f} s")

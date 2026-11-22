import sys, pickle, datetime as dt
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from aswg.search.cpa import cpa_points
day="2026-09-08"
origin,tr=pickle.load(open(f"/tmp/tracks_{day}.pkl","rb"))
ts=lambda h: dt.datetime.strptime(day+" "+h,"%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
fmt=lambda x: dt.datetime.fromtimestamp(x,dt.timezone.utc).strftime("%H:%M:%S")
x=np.zeros((1,3)); rows=[]
for t in tr:
    try: c=cpa_points(t.trajectory,x)
    except Exception: continue
    if c.valid[0] and c.d_cpa[0]<8000 and ts("20:35:00")<=c.t_cpa[0]<=ts("20:43:00"): rows.append((c.t_cpa[0],t.icao24,t.type_code,t.engine_class,float(c.d_cpa[0]),float(c.speed[0]),t))
rows.sort(key=lambda r:r[0])
for r in rows:
    tk=r[6]; alt=tk.trajectory.position(np.array([tk.t0+(tk.t1-tk.t0)/2]))[0][2]
    print(f"  {fmt(r[0])} {r[1]} {r[2] or '?':5s} {r[3]:10s} d={r[4]:5.0f} v={r[5]:5.1f} | tramo {fmt(tk.t0)}-{fmt(tk.t1)}")
# ¿hay algún tramo que SE ACERQUE <3 km sin que su CPA caiga válido (extremo del tramo)?
print("\ntramos activos a 20:38:50 UTC con posición a <6 km del punto (aunque su CPA caiga fuera del tramo):")
T=ts("20:38:50")
for t in tr:
    if t.t0<=T-60 and t.t1>=T+60:
        p=t.trajectory.position(np.array([T]))[0]; d=np.linalg.norm(p)
        if d<8000: print(f"  {t.icao24} {t.type_code or '?':5s} {t.engine_class:10s} a 20:38:50 dist={d:5.0f} m  vel={np.linalg.norm(t.trajectory.velocity(np.array([T]))[0]):.0f} m/s  alt={p[2]:.0f} m")

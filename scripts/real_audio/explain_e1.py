import sys, pickle, datetime as dt
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from aswg.search.cpa import cpa_points
from aswg.search.locate import _model_g, _robust_cost_batch
day="2026-09-08"
origin,tr=pickle.load(open(f"/tmp/tracks_{day}.pkl","rb"))
fit_p,rms,sig,t_r,f_r,st=pickle.load(open("/tmp/fit_e1.pkl","rb"))
w=np.clip(st-0.4*st.max(),0,None); w=w/w.max() if w.max()>0 else np.ones_like(st)
ts=lambda h: dt.datetime.strptime(day+" "+h,"%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp()
fmt=lambda x: dt.datetime.fromtimestamp(x,dt.timezone.utc).strftime("%H:%M:%S")
x=np.zeros(3); rows=[]
for t in tr:
    try: c=cpa_points(t.trajectory,x[None,:])
    except Exception: continue
    if not (c.valid[0] and c.d_cpa[0]<12000): continue
    Tc=float(c.t_cpa[0])
    if not (ts("20:25:00")<=Tc<=ts("20:55:00")): continue
    # alineación: CPA del modelo ↔ t_cpa de la curva (1282.0), con desfase libre ±40 s
    deltas=np.arange(-40,40.01,0.25); tau=(t_r-fit_p["t_cpa"])[None,:]+deltas[:,None]
    g=_model_g(t.trajectory,(Tc+tau).ravel(),x,343.0).reshape(tau.shape)
    cost,rmsm,f0=_robust_cost_batch(f_r,g,w,2.0); j=int(np.argmin(cost))
    rows.append((float(cost[j]),float(rmsm[j]),float(f0[j]),float(deltas[j]),t.icao24,t.type_code,t.engine_class,Tc,float(c.d_cpa[0]),float(c.speed[0])))
rows.sort()
print("¿Qué avión explica la curva 1? (coste de ajustar su curva modelada al ridge; menor=mejor)")
for r in rows[:8]: print(f"  coste {r[0]:6.2f} rms {r[1]:5.1f} Hz f0={r[2]:6.1f} δ={r[3]:+5.1f} s | {r[4]} {r[5] or '?':5s} {r[6]:10s} CPA {fmt(r[7])} d={r[8]:5.0f} v={r[9]:5.1f}")
print("... peores:",[round(r[0],1) for r in rows[-3:]],"| n =",len(rows))

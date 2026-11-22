import sys, pickle, datetime as dt
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from aswg.audio.matched import peak_significance
day=sys.argv[1]
res=pickle.load(open(f"/tmp/scan_{day}.pkl","rb"))
t=np.arange(len(res[0][7]))*0.4+1.0   # centros de columna del espectrograma (ventana 2 s)
rows=[]
for k,ic,ty,cl,Tc,d,v,sc,f0b in res:
    kk,z=peak_significance(sc); rows.append((z,kk,ic,ty,cl,Tc,d,v,float(f0b[kk]),float(sc[kk])))
rows.sort(reverse=True)
fmt=lambda ts: dt.datetime.fromtimestamp(ts,dt.timezone.utc).strftime("%H:%M:%S")
zs=np.array([r[0] for r in rows]); print("z de pico por vuelo: mediana %.1f p90 %.1f máx %.1f (n=%d)"%(np.median(zs),np.percentile(zs,90),zs.max(),len(zs)))
print("\nTOP 15 vuelos por significancia (t_rec = instante del CPA en la grabación):")
for z,kk,ic,ty,cl,Tc,d,v,f0,s in rows[:15]:
    print(f"  z={z:5.1f} t_rec={t[kk]:7.1f} s f0={f0:5.1f} Hz | {ic} {ty or '?':5s} {cl:9s} d={d:5.0f} v={v:5.1f} | CPA {fmt(Tc)} UTC (NY {fmt(Tc-4*3600)})")
top=[r for r in rows if r[0]>=zs.max()*0.6][:12]
print("\nPAREJAS entre los vuelos más significativos: (desfase en grabación vs desfase modelado)")
for i,a in enumerate(top):
    for b in top[i+1:]:
        ra,rb=(a,b) if t[a[1]]<=t[b[1]] else (b,a)
        d_rec=t[rb[1]]-t[ra[1]]; d_mod=rb[5]-ra[5]
        if abs(d_rec-d_mod)<8: print(f"  {ra[2]}({ra[3]}) t_rec {t[ra[1]]:.0f} + {rb[2]}({rb[3]}) t_rec {t[rb[1]]:.0f} | Δrec {d_rec:.0f} s vs Δmodelo {d_mod:.0f} s | z {ra[0]:.1f}/{rb[0]:.1f}")

import sys, pickle, time, datetime as dt
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram
from aswg.audio.ridge import extract_ridge_viterbi
from aswg.audio.fit import fit_doppler
from aswg.search.locate import EventObs, SearchConfig, locate
from aswg.geo.enu import enu_to_geodetic
sr,y=wavfile.read("/tmp/real2k.wav"); y=y.astype(float)/32768.0
fit1,rms1,sig1,t1,f1,st1=pickle.load(open("/tmp/fit_e1.pkl","rb"))
a,b=2075,2195; seg=y[int(a*sr):int(b*sr)]; nper=int(2.0*sr)
f,t,S=spectrogram(seg,fs=sr,nperseg=nper,noverlap=nper-int(0.2*sr),mode="magnitude"); t=t+a+1.0; s=20*np.log10(S+1e-9)
r,st=extract_ridge_viterbi(f,s,95.0,185.0,jump_penalty_db=4.0)
m=(t>=2112)&(t<=2185)&(st>np.percentile(st[(t>=2112)&(t<=2185)],25))
fit2=fit_doppler(t[m],r[m],weights=np.clip(st[m],1,None)); t2,f2,st2=t[m],r[m],st[m]
def obs(fit,tt,ff,ss,rms):
    w=np.clip(ss-0.4*ss.max(),0,None); w=w/w.max()
    return EventObs(fit.params["t_cpa"],(300.0,7000.0),(30.0,160.0),tt,ff,w,fit.params["f0"],rms,3.0,False)
ev=[obs(type("F",(),{"params":fit1})(),t1,f1,st1,rms1),obs(fit2,t2,f2,st2,fit2.rms_hz)]
print("eventos: t_cpa %.1f y %.1f s | desfase %.1f s"%(ev[0].t_cpa,ev[1].t_cpa,ev[1].t_cpa-ev[0].t_cpa),flush=True)
day="2026-09-08"; origin,tr=pickle.load(open(f"/tmp/tracks_{day}.pkl","rb"))
ts=lambda h: dt.datetime.strptime(day+" "+h,"%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc).timestamp()
tr=[q for q in tr if q.t1>=ts("20:15") and q.t0<=ts("21:05") and q.engine_class in ("piston","turboprop","unknown","jet")]
print("pistas candidatas (ventana 20:00–21:30 UTC, hélice+jet):",len(tr),flush=True)
cfg=SearchConfig(region_half_m=15000.0,region_center_m=(6000.0,-4500.0),audible_range_m=0.0,candidate_classes=("piston","turboprop","unknown","jet"),uncertainty_pairs=2)
t0=time.time(); st={}; c=locate(ev,tr,cfg,stats_out=st); print("locate %.0f s | %s"%(time.time()-t0,{k:v for k,v in st.items() if k!='warnings'}),flush=True)
fmt=lambda x: dt.datetime.fromtimestamp(x,dt.timezone.utc).strftime("%H:%M:%S")
for i,cc in enumerate(c[:5]):
    la,lo,_=enu_to_geodetic(cc.x_enu[None,:],origin)
    err=float(np.linalg.norm(cc.x_enu[:2]))
    reg=cc.region
    print(f"#{i+1} {cc.icao24s} coste {cc.cost:.3f} | ({la[0]:.5f}, {lo[0]:.5f}) a {err:.0f} m de la verdad | CPAs {[fmt(h) for h in cc.heard_cpa]} UTC"+("" if reg is None else f" | región {reg.extent_major_m:.0f}x{reg.extent_minor_m:.0f} m, contiene verdad: {reg.contains(np.zeros(3))}"))

import sys, pickle, time
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from aswg.audio.matched import whitened_spectrogram, scan_event, peak_significance
from aswg.search.cpa import cpa_points
from aswg.search.locate import _model_g
day=sys.argv[1]
origin,tr=pickle.load(open(f"/tmp/tracks_{day}.pkl","rb"))
sr,y=wavfile.read("/tmp/real2k.wav"); y=y.astype(float)/32768.0
f,t,z=whitened_spectrogram(y,sr,window_s=2.0,hop_s=0.4,fmin=60.0,fmax=800.0); dt=float(t[1]-t[0])
print("espectrograma",z.shape,"hop %.2f s"%dt,flush=True)
x=np.zeros(3); xs=x[None,:]
cands=[]
for k,tk in enumerate(tr):
    if tk.engine_class not in ("piston","turboprop","unknown","helicopter"): continue
    try: c=cpa_points(tk.trajectory,xs)
    except Exception: continue
    if c.valid[0] and c.d_cpa[0]<10000: cands.append((k,float(c.t_cpa[0]),float(c.d_cpa[0]),float(c.speed[0])))
print("candidatos a escanear:",len(cands),flush=True)
tau=np.arange(-100.0,100.0+1e-9,2*dt)           # paso 0.8 s
f0g=np.arange(90.0,211.0,1.5)
res=[]; t0=time.time()
for n,(k,Tc,d,v) in enumerate(cands):
    tk=tr[k]; g=_model_g(tk.trajectory,Tc+tau,x,343.0)
    if np.isfinite(g).sum()<0.5*len(g): continue
    sc,f0b=scan_event(z,f,dt,g,tau,f0g,harmonics=(1,2,3))
    res.append((k,tk.icao24,tk.type_code,tk.engine_class,Tc,d,v,sc,f0b))
    if n%10==0: print(" %d/%d (%.0f s)"%(n,len(cands),time.time()-t0),flush=True)
pickle.dump(res,open(f"/tmp/scan_{day}.pkl","wb")); print("hecho",len(res),flush=True)

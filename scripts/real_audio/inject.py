import sys, pickle, time
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from aswg.audio.matched import whitened_spectrogram, scan_event
from aswg.audio.fit import linear_doppler
from aswg.sim.synth import synthesize
from aswg.sim.trajectories import straight_pass
sr,y0=wavfile.read("/tmp/real2k.wav"); y0=y0.astype(float)/32768.0
# curva sintética: v=100 m/s, d=4000 m, f0=151 Hz, 3 armónicos, CPA oído en t=1000 s de la grabación
traj=straight_pass(100.0,4000.0,t0=-700.0,t1=700.0)
tt,ys=synthesize(traj,np.zeros(3),-300.0,300.0,sr=sr,f0=151.0,n_harmonics=3,ref_distance=4000.0,snr_db=None)
t_cpa_heard=4000.0/343.0
start=int((1000.0-300.0-t_cpa_heard*0)*sr)  # el CPA oído (en t_obs≈11.66 s) cae en 1000+11.66; ajustamos abajo
rs=slice(start,start+len(ys))
shapes=[(v,d) for v in (70,100,130) for d in (2500,4000,6000)]
tau=np.arange(-150.0,150.0+1e-9,0.8); f0g=np.arange(90.0,211.0,1.5)
def blind(yy):
    f,t,z=whitened_spectrogram(yy,sr,window_s=2.0,hop_s=0.4,fmin=60.0,fmax=800.0); dt=float(t[1]-t[0])
    best=np.full(z.shape[1],-np.inf); arg=np.zeros((z.shape[1],2))
    for v,d in shapes:
        sc,f0b=scan_event(z,f,dt,linear_doppler(tau,1.0,float(v),float(d),0.0),tau,f0g)
        u=sc>best; best[u]=sc[u]; arg[u,0]=v; arg[u,1]=f0b[u]
    return t,best,arg
print("amplitud | amp. máx del tono (rel. al ruido del audio en 120-180 Hz) | pico: t_rec  S  | z robusto | f0 | ¿en t correcto?",flush=True)
base_rms=np.sqrt(np.mean(y0[int(600*sr):int(900*sr)]**2))
for a in (0.0,0.02,0.05,0.10,0.20):
    y=y0.copy()
    if a>0: y[rs]+=a*ys[:len(y[rs])]
    t,S,A=blind(y)
    med=np.median(S); mad=1.4826*np.median(np.abs(S-med)); k=int(np.argmax(S))
    # ventana esperada: CPA oído = 1000 s (inicio de ys corresponde a t_obs=-300 s -> CPA oído en t_obs=t_cpa_heard)
    exp=1000.0-300.0+(300.0+t_cpa_heard)
    near=np.abs(t-exp)<15; kn=int(np.argmax(np.where(near,S,-np.inf)))
    print(f"a={a:4.2f} | pico global t={t[k]:7.1f} S={S[k]:.3f} z={(S[k]-med)/mad:5.1f} f0={A[k,1]:.1f} | cerca de lo esperado ({exp:.0f} s): S={S[kn]:.3f} z={(S[kn]-med)/mad:5.1f} f0={A[kn,1]:.1f} | tono/ruido rms {a*np.sqrt(np.mean(ys**2))/base_rms:.3f}",flush=True)

import sys, pickle
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from aswg.audio.matched import whitened_spectrogram, scan_event
from aswg.audio.fit import linear_doppler
sr,y=wavfile.read("/tmp/real2k.wav"); y=y.astype(float)/32768.0
f,t,z=whitened_spectrogram(y,sr,window_s=2.0,hop_s=0.4,fmin=50.0,fmax=900.0); dt=float(t[1]-t[0])
tau=np.arange(-150.0,150.0+1e-9,2*dt)
# distribución nula de S para una forma fija
def S_for(v,d,f0g,harm=(1,2),wts=(1.0,0.8),core=60.0):
    g=linear_doppler(tau,1.0,float(v),float(d),0.0)
    return scan_event(z,f,dt,g,tau,f0g,harmonics=harm,weights=wts,core_s=core)
for name,(v,d,f0c,tc) in {"E2 (PC12)":(138.0,6118.0,113.4,2156.1),"E1 (CRJ9, ajuste)":(85.3,976.0,382.4,1282.0)}.items():
    for harm,wts in (((1,),(1.0,)),((1,2),(1.0,0.8))):
        for core in (30.0,60.0):
            S,f0b=S_for(v,d,np.arange(f0c-8,f0c+8.1,1.0),harm,wts,core)
            ref,_=S_for(v,d,np.arange(60.0,421.0,2.0),harm,wts,core)  # distribución nula con f0 libre (como en la detección)
            med=np.median(ref); mad=1.4826*np.median(np.abs(ref-med)); k=int(np.argmin(np.abs(t-tc)))
            w=slice(max(k-10,0),k+11); j=w.start+int(np.argmax(S[w]))
            print(f"{name} armónicos {harm} core {core:.0f}: S en el sitio {S[j]:.3f} (t={t[j]:.1f}, f0={f0b[j]:.0f}) | nulo: mediana {med:.3f} MAD {mad:.3f} p99.9 {np.percentile(ref,99.9):.3f} máx {ref.max():.3f} → z={(S[j]-med)/mad:.1f}")

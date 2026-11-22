import sys, pickle
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram
from aswg.audio.ridge import extract_ridge_viterbi
from aswg.audio.fit import fit_doppler, linear_doppler
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sr,y=wavfile.read("/tmp/real2k.wav"); y=y.astype(float)/32768.0
a,b=1235,1345; seg=y[int(a*sr):int(b*sr)]; nper=int(2.0*sr)
f,t,S=spectrogram(seg,fs=sr,nperseg=nper,noverlap=nper-int(0.2*sr),mode="magnitude"); t=t+a+1.0
s=20*np.log10(S+1e-9); s=s-np.median(s,axis=1,keepdims=True)     # quita líneas estacionarias
fm=(f>=290)&(f<=520)
res={}
for pen in (0.6,1.0,1.5):
    r,st=extract_ridge_viterbi(f,s,290.0,520.0,jump_penalty_db=pen)
    m=(t>=1258)&(t<=1318)&(st>np.percentile(st[(t>=1258)&(t<=1318)],30))
    fit=fit_doppler(t[m],r[m],weights=np.clip(st[m],1,None)); p=fit.params
    print(f"pen {pen}: f0={p['f0']:.1f} v={p['v']:.1f} d={p['d_cpa']:.0f} t_cpa={p['t_cpa']:.1f} rms={fit.rms_hz:.2f} n={m.sum()}")
    res[pen]=(fit,r,st,m)
pen=1.0; fit,r,st,m=res[pen]; p=fit.params
fig,ax=plt.subplots(figsize=(13,4.2)); Z=s[fm]
ax.imshow(Z,aspect="auto",origin="lower",extent=[t[0],t[-1],f[fm][0],f[fm][-1]],cmap="magma",vmin=-3,vmax=14)
tt=np.linspace(1258,1318,300); ax.plot(tt,linear_doppler(tt,p["f0"],p["v"],p["d_cpa"],p["t_cpa"]),"c--",lw=1); ax.plot(t[m],r[m],"g.",ms=2)
fig.tight_layout(); fig.savefig("/tmp/fit_e1.png",dpi=62)
pickle.dump((fit.params,fit.rms_hz,fit.sigma,t[m],r[m],st[m]),open("/tmp/fit_e1.pkl","wb"))

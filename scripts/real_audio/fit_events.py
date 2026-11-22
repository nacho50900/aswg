import sys, pickle
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram
from aswg.audio.ridge import extract_ridge_viterbi
from aswg.audio.fit import fit_doppler, linear_doppler
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sr,y=wavfile.read("/tmp/real2k.wav"); y=y.astype(float)/32768.0
def spec(a,b,win=2.0,hop=0.2):
    seg=y[int(a*sr):int(b*sr)]; nper=int(win*sr)
    f,t,S=spectrogram(seg,fs=sr,nperseg=nper,noverlap=nper-int(hop*sr),mode="magnitude")
    return f,t+a+win/2.0,20*np.log10(S+1e-9)
out={}
cfg={"E1":dict(a=1235,b=1345,f1=290,f2=520,keep=(1255,1325)),"E2":dict(a=2075,b=2195,f1=95,f2=185,keep=(2112,2185))}
fig,axs=plt.subplots(2,1,figsize=(13,8))
for ax,(k,c) in zip(axs,cfg.items()):
    f,t,s=spec(c["a"],c["b"]); r,st=extract_ridge_viterbi(f,s,c["f1"],c["f2"],jump_penalty_db=4.0)
    m=(t>=c["keep"][0])&(t<=c["keep"][1])&(st>np.percentile(st[(t>=c["keep"][0])&(t<=c["keep"][1])],25))
    fit=fit_doppler(t[m],r[m],weights=np.clip(st[m],1,None))
    p=fit.params; out[k]=(p,fit.rms_hz,fit.sigma)
    print(f"{k}: f0={p['f0']:.1f} Hz  v={p['v']:.1f} m/s  d_cpa={p['d_cpa']:.0f} m  t_cpa={p['t_cpa']:.1f} s | rms {fit.rms_hz:.2f} Hz, {m.sum()} puntos | σ: v {fit.sigma['v']:.1f} d {fit.sigma['d_cpa']:.0f} t {fit.sigma['t_cpa']:.2f}")
    fm=(f>=c["f1"])&(f<=c["f2"]); Z=s[fm]-np.median(s[fm],axis=1,keepdims=True)
    ax.imshow(Z,aspect="auto",origin="lower",extent=[t[0],t[-1],f[fm][0],f[fm][-1]],cmap="magma",vmin=-3,vmax=14)
    tt=np.linspace(c["keep"][0],c["keep"][1],300); ax.plot(tt,linear_doppler(tt,p["f0"],p["v"],p["d_cpa"],p["t_cpa"]),"c--",lw=1); ax.plot(t[m],r[m],"g.",ms=2); ax.set_title(k)
fig.tight_layout(); fig.savefig("/tmp/fits.png",dpi=62)
print("desfase t_cpa2 - t_cpa1 = %.1f s (el vídeo da 920 s)"%(out["E2"][0]["t_cpa"]-out["E1"][0]["t_cpa"]))
pickle.dump(out,open("/tmp/fits.pkl","wb"))

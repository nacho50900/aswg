import sys, pickle, time
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from aswg.audio.matched import whitened_spectrogram, scan_event
from aswg.audio.fit import linear_doppler
sr,y=wavfile.read("/tmp/real2k.wav"); y=y.astype(float)/32768.0
f,t,z=whitened_spectrogram(y,sr,window_s=2.0,hop_s=0.4,fmin=60.0,fmax=800.0); dt=float(t[1]-t[0])
tau=np.arange(-150.0,150.0+1e-9,2*dt); f0g=np.arange(90.0,211.0,1.5)
shapes=[(v,d) for v in (50,70,90,110,130) for d in (1500,2500,4000,6000,9000)]
def full_scan(zz):
    best=np.full(zz.shape[1],-np.inf); arg=np.zeros((zz.shape[1],3))
    for v,d in shapes:
        g=linear_doppler(tau,1.0,float(v),float(d),0.0)
        sc,f0b=scan_event(zz,f,dt,g,tau,f0g,harmonics=(1,2,3))
        u=sc>best; best[u]=sc[u]; arg[u]=np.column_stack([np.full(u.sum(),v),np.full(u.sum(),d),f0b[u]])
    return best,arg
t0=time.time(); S,A=full_scan(z); print("barrido real %.0f s"%(time.time()-t0),flush=True)
rng=np.random.default_rng(0); blk=int(10.0/dt); nb=z.shape[1]//blk
null_max=[]
for r in range(4):
    perm=rng.permutation(nb); zz=np.concatenate([z[:,p*blk:(p+1)*blk] for p in perm],axis=1)
    Sn,_=full_scan(zz); null_max.append(float(Sn.max())); print(" nulo %d: máx %.3f (%.0f s)"%(r,Sn.max(),time.time()-t0),flush=True)
pickle.dump((t,S,A,null_max),open("/tmp/generic.pkl","wb"))
med=np.median(S); mad=1.4826*np.median(np.abs(S-med))
print("puntuación real: mediana %.3f MAD %.3f máx %.3f | máximos de nulos %s"%(med,mad,S.max(),np.round(null_max,3)))
# picos separados >= 60 s
order=np.argsort(S)[::-1]; peaks=[]
for i in order:
    if all(abs(t[i]-t[j])>=60 for j in peaks): peaks.append(i)
    if len(peaks)>=10: break
print("\nTOP picos (t_rec del CPA | puntuación | z robusto | forma v,d | f0):")
for i in peaks: print(f"  t={t[i]:7.1f} s  S={S[i]:.3f}  z={(S[i]-med)/mad:5.1f}  v={A[i,0]:.0f} m/s d={A[i,1]:.0f} m f0={A[i,2]:.1f} Hz")

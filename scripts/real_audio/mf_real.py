import sys, pickle, time
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from aswg.audio.detect_mf import scan_candidates
sr,y=wavfile.read("/tmp/real2k.wav"); y=y.astype(float)/32768.0
t0=time.time(); cands,t,zr=scan_candidates(y,sr,z_min=4.0,max_candidates=15)
print("scan %.0f s | z robusto: mediana %.2f p99 %.2f máx %.2f"%(time.time()-t0,np.median(zr),np.percentile(zr,99),zr.max()),flush=True)
for i,c in enumerate(cands): print(f"  #{i+1:2d} t_cpa={c.t_cpa:7.1f} s  z={c.z:5.1f}  f0={c.f0:5.1f} Hz  v={c.v:4.0f} d={c.d:5.0f}")
pickle.dump((cands,t,zr),open("/tmp/mf_cands.pkl","wb"))

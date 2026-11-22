import sys, pickle, time
sys.path.insert(0,"/home/claude/aswg/backend/src")
import numpy as np
from scipy.io import wavfile
from aswg.audio.curves import detect_curves
sr,y=wavfile.read("/tmp/real2k.wav"); y=y.astype(float)/32768.0
t0=time.time(); cs=detect_curves(y,sr,min_dur_s=12.0,z_low=2.5,min_hi=8); print("detect_curves %.0f s | %d curvas"%(time.time()-t0,len(cs)),flush=True)
cs.sort(key=lambda c:-c.score)
for i,c in enumerate(cs[:30]):
    sl=np.polyfit(c.t,c.f,1)[0]
    print(f"  #{i+1:2d} score {c.score:5.1f} t {c.t[0]:7.1f}-{c.t[-1]:7.1f} ({c.t[-1]-c.t[0]:4.0f} s) f {c.f[0]:5.1f}->{c.f[-1]:5.1f} Hz drop {c.net_drop_hz:5.1f} mono {c.mono_frac:.2f} n={len(c.t)} pend.media {sl:+.2f} Hz/s")
pickle.dump(cs,open("/tmp/auto_curves4.pkl","wb"))

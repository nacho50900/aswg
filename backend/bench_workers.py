import sys, time
sys.path.insert(0, "src"); sys.path.insert(0, ".")
from tests.test_prescreen import _scene, CFG
from aswg.search.prescreen import prescreen, PrescreenConfig

uni, events = _scene()
for w in (1, 2, 4, 8):
    t = time.time()
    prescreen(events, uni.tracks, CFG, PrescreenConfig(workers=w))
    print(f"workers={w}: {time.time() - t:.1f} s")
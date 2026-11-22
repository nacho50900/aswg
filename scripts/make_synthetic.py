"""Genera un WAV sintético + ground truth JSON para probar el pipeline.

Uso:  python scripts/make_synthetic.py --out backend/data/processed/synth_01
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from aswg.sim.synth import synthesize, synthesize_scene
from aswg.sim.trajectories import maneuvering_pass, straight_pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="prefijo de salida (sin extensión)")
    ap.add_argument("--speed", type=float, default=90.0)
    ap.add_argument("--altitude", type=float, default=500.0)
    ap.add_argument("--offset", type=float, default=0.0, help="distancia lateral al CPA (m)")
    ap.add_argument("--f0", type=float, default=130.0)
    ap.add_argument("--snr", type=float, default=10.0)
    ap.add_argument("--maneuver", action="store_true")
    ap.add_argument("--sr", type=int, default=2000)
    ap.add_argument("--two-events", action="store_true", help="2º evento a 300 s (75 m/s, 700 m, offset 400 m, f0=110)")
    a = ap.parse_args()

    make = maneuvering_pass if a.maneuver else straight_pass
    traj = make(a.speed, a.altitude, a.offset)
    if a.two_events:
        traj2 = straight_pass(75.0, 700.0, 400.0, t_center=300.0)
        t0, t1 = -60.0, 400.0
        t, y = synthesize_scene([(traj, a.f0), (traj2, 110.0)], np.zeros(3), t0, t1, sr=a.sr, snr_db=a.snr)
    else:
        t0, t1 = -30.0, 30.0
        t, y = synthesize(traj, np.zeros(3), t0, t1, sr=a.sr, f0=a.f0, snr_db=a.snr)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(out.with_suffix(".wav"), a.sr, (y / np.abs(y).max() * 32000).astype(np.int16))
    out.with_suffix(".json").write_text(json.dumps({
        "observer_enu_m": [0, 0, 0], "speed_m_s": a.speed, "altitude_m": a.altitude,
        "lateral_offset_m": a.offset, "f0_hz": a.f0, "snr_db": a.snr,
        "maneuver": a.maneuver, "sr": a.sr, "t_start_s": t0, "t_end_s": t1,
        "two_events": a.two_events,
    }, indent=2))
    print(f"escrito {out.with_suffix('.wav')} y .json")


if __name__ == "__main__":
    main()

import numpy as np

from aswg.audio.fit import fit_doppler, linear_doppler
from aswg.audio.ridge import extract_ridge, extract_ridge_viterbi
from aswg.audio.spectrogram import compute_spectrogram
from aswg.constants import SPEED_OF_SOUND as C
from aswg.search.doppler_model import doppler_curve
from aswg.sim.synth import synthesize
from aswg.sim.trajectories import straight_pass

F0, V, H, SR = 130.0, 90.0, 500.0, 2000


def test_linear_doppler_matches_numeric_model():
    traj = straight_pass(V, H, lateral_offset=300.0)
    d = float(np.hypot(300.0, H))
    t = np.linspace(-40, 40, 300)
    num = doppler_curve(t, traj, np.zeros(3), F0)
    ana = linear_doppler(t, F0, V, d, d / C)
    assert np.max(np.abs(num - ana)) < 1e-3


def _measure(snr_db, viterbi, seed=0):
    traj = straight_pass(V, H)
    t, y = synthesize(traj, np.zeros(3), -30.0, 30.0, sr=SR, f0=F0, snr_db=snr_db, seed=seed)
    f, tt, s_db = compute_spectrogram(y, SR, window_s=1.0, overlap=0.9, fmax=500.0)
    if viterbi:
        ridge, strength = extract_ridge_viterbi(f, s_db, 90.0, 200.0)
    else:
        ridge, strength = extract_ridge(f, s_db, 90.0, 200.0), None
    return -30.0 + tt, ridge, strength


def test_fit_recovers_parameters_clean():
    t, ridge, _ = _measure(10.0, viterbi=True)
    fit = fit_doppler(t, ridge)
    p = fit.params
    assert fit.success
    assert abs(p["f0"] - F0) < 2.0
    assert abs(p["v"] - V) / V < 0.08
    assert abs(p["d_cpa"] - H) / H < 0.2
    assert abs(p["t_cpa"] - H / C) < 0.8


def test_fit_ranges_contain_truth():
    t, ridge, _ = _measure(10.0, viterbi=True)
    r = fit_doppler(t, ridge).ranges(k=3.0, inflate=2.0)
    truth = {"f0": F0, "v": V, "d_cpa": H, "t_cpa": H / C}
    for name, val in truth.items():
        assert r[name][0] <= val <= r[name][1], name


def test_viterbi_not_worse_than_argmax_at_low_snr():
    traj = straight_pass(V, H)
    errs = {}
    for viterbi in (False, True):
        e = []
        for seed in range(5):
            t, ridge, _ = _measure(-8.0, viterbi, seed)
            model = doppler_curve(t, traj, np.zeros(3), F0)
            e.append(np.median(np.abs(ridge - model)))
        errs[viterbi] = float(np.mean(e))
    assert errs[True] <= errs[False]

import numpy as np

from aswg.audio.ridge import extract_ridge
from aswg.audio.spectrogram import compute_spectrogram
from aswg.search.doppler_model import doppler_curve
from aswg.sim.synth import synthesize
from aswg.sim.trajectories import maneuvering_pass, straight_pass

F0, SR = 130.0, 2000


def _ridge_vs_model(traj, t0, t1):
    obs = np.zeros(3)
    t, y = synthesize(traj, obs, t0, t1, sr=SR, f0=F0, snr_db=10.0)
    f, tt, s_db = compute_spectrogram(y, SR, window_s=1.0, overlap=0.9, fmax=500.0)
    ridge = extract_ridge(f, s_db, 90.0, 200.0)
    model = doppler_curve(t0 + tt, traj, obs, F0)
    return ridge, model


def test_synth_ridge_matches_model_straight():
    traj = straight_pass(90.0, 500.0)
    ridge, model = _ridge_vs_model(traj, -30.0, 30.0)
    assert np.median(np.abs(ridge - model)) < 1.5


def test_synth_ridge_matches_model_maneuvering():
    traj = maneuvering_pass(90.0, 500.0, lateral_offset=300.0)
    ridge, model = _ridge_vs_model(traj, -30.0, 30.0)
    assert np.median(np.abs(ridge - model)) < 1.5


def test_trajectory_coverage_error():
    traj = straight_pass(90.0, 500.0, t0=-10.0, t1=10.0)
    try:
        synthesize(traj, np.zeros(3), -30.0, 30.0)
    except ValueError:
        return
    raise AssertionError("debía fallar por cobertura insuficiente")


def test_kinematic_track_constant_velocity():
    from aswg.sim.trajectories import kinematic_track

    t = np.arange(0.0, 11.0, 1.0)
    pos = kinematic_track(t, (0.0, 0.0, 100.0), 50.0, 90.0)  # rumbo Este
    assert np.allclose(pos[-1], [500.0, 0.0, 100.0], atol=1e-6)

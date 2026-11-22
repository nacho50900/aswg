import numpy as np

from aswg.adsb.trajectory import Trajectory
from aswg.constants import SPEED_OF_SOUND as C
from aswg.search.doppler_model import doppler_curve, doppler_curve_naive

V, H, F0 = 90.0, 500.0, 130.0


def straight_pass() -> Trajectory:
    t = np.arange(-120.0, 121.0, 1.0)  # muestras tipo ADS-B a 1 Hz
    pos = np.column_stack([V * t, np.zeros_like(t), np.full_like(t, H)])
    return Trajectory(t, pos)


def test_frequency_equals_f0_at_delayed_cpa():
    traj, obs = straight_pass(), np.zeros(3)
    t_cpa_delayed = H / C  # CPA emitido en t=0, oído tras recorrer H metros
    f = doppler_curve(np.array([t_cpa_delayed]), traj, obs, F0)
    assert abs(f[0] - F0) < 0.01


def test_curve_decreases_monotonically_approach_to_recede():
    traj, obs = straight_pass(), np.zeros(3)
    t = np.linspace(-40, 40, 400)
    f = doppler_curve(t, traj, obs, F0)
    assert np.all(np.diff(f) < 0)
    assert f[0] > F0 > f[-1]


def test_far_field_limits():
    traj, obs = straight_pass(), np.zeros(3)
    f = doppler_curve(np.array([-80.0, 80.0]), traj, obs, F0)
    assert f[0] < F0 / (1 - V / C) and f[0] > F0
    assert f[1] > F0 / (1 + V / C) and f[1] < F0


def test_naive_model_is_not_a_delayed_copy():
    traj, obs = straight_pass(), np.zeros(3)
    t = np.linspace(-40, 40, 400)
    right = doppler_curve(t, traj, obs, F0)
    naive = doppler_curve_naive(t, traj, obs, F0)
    # Retrasar el naive por H/c no reproduce el modelo correcto
    shifted = np.interp(t, t + H / C, naive)
    assert np.max(np.abs(right - shifted)) > 0.05

import numpy as np

from aswg.audio.matched import peak_significance, scan_event, whitened_spectrogram
from aswg.search.doppler_model import doppler_curve
from aswg.sim.synth import synthesize
from aswg.sim.trajectories import straight_pass

SR = 2000


def _scene(snr_db, with_clicks):
    traj = straight_pass(80.0, 700.0, lateral_offset=500.0, t0=-200.0, t1=200.0)
    t, y = synthesize(traj, np.zeros(3), 0.0 + (-120.0), 120.0, sr=SR, f0=151.0, n_harmonics=3, snr_db=snr_db, seed=2)
    if with_clicks:  # clics de banda ancha como los del audio real
        rng = np.random.default_rng(5)
        for c in rng.integers(0, len(y) - 400, 60):
            y[c : c + 200] += rng.normal(0, 6.0 * y.std(), 200)
    return traj, y


def test_matched_filter_finds_buried_curve_with_clicks():
    traj, y = _scene(snr_db=-12.0, with_clicks=True)
    f, t, z = whitened_spectrogram(y, SR)
    dt = float(t[1] - t[0])
    from aswg.search.cpa import cpa_points

    cp = cpa_points(traj, np.zeros(3))
    tau = np.arange(-150.0, 150.0 + 1e-9, dt)
    g = doppler_curve(cp.t_cpa[0] + tau, traj, np.zeros(3), 1.0)  # factor Doppler g(τ)
    sc, f0s = scan_event(z, f, dt, g, tau, np.arange(100.0, 220.0, 1.0))
    k, zr = peak_significance(sc)
    assert abs(t[k] - (cp.t_cpa[0] + 120.0)) < 3.0  # el audio empieza en t_obs = −120 s: tiempo de grabación = t_obs + 120
    assert abs(f0s[k] - 151.0) <= 2.0
    assert zr > 6.0


def test_matched_filter_pure_noise_has_low_significance():
    rng = np.random.default_rng(7)
    y = rng.normal(0, 1.0, 240 * SR)
    f, t, z = whitened_spectrogram(y, SR)
    dt = float(t[1] - t[0])
    traj = straight_pass(80.0, 700.0, lateral_offset=500.0, t0=-200.0, t1=200.0)
    from aswg.search.cpa import cpa_points

    cp = cpa_points(traj, np.zeros(3))
    tau = np.arange(-150.0, 150.0 + 1e-9, dt)
    g = doppler_curve(cp.t_cpa[0] + tau, traj, np.zeros(3), 1.0)
    sc, _ = scan_event(z, f, dt, g, tau, np.arange(100.0, 220.0, 1.0))
    assert peak_significance(sc)[1] < 6.0


def test_scan_event_accepts_coarser_tau_step():
    traj, y = _scene(snr_db=-12.0, with_clicks=False)
    f, t, z = whitened_spectrogram(y, SR)
    dt = float(t[1] - t[0])
    from aswg.search.cpa import cpa_points

    cp = cpa_points(traj, np.zeros(3))
    res = []
    for step in (1, 2):
        tau = np.arange(-150.0, 150.0 + 1e-9, dt * step)
        g = doppler_curve(cp.t_cpa[0] + tau, traj, np.zeros(3), 1.0)
        sc, _ = scan_event(z, f, dt, g, tau, np.arange(140.0, 160.0, 1.0))
        res.append(t[int(np.argmax(sc))])
    assert abs(res[0] - res[1]) <= 1.0 and abs(res[1] - (cp.t_cpa[0] + 120.0)) < 3.0

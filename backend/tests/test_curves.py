import numpy as np

from aswg.audio.curves import curves_to_events, detect_curves
from aswg.sim.synth import synthesize
from aswg.sim.trajectories import straight_pass

SR = 2000


def _noisy_scene(seed=0, with_stationary=True):
    """600 s de ruido + clics + líneas fijas, con dos pasadas Doppler tenues en t≈180 s y t≈420 s."""
    rng = np.random.default_rng(seed)
    n = 600 * SR
    y = rng.normal(0, 1.0, n)
    t = np.arange(n) / SR
    if with_stationary:
        for f0 in (120.0, 183.0, 245.0):
            y += 0.35 * np.sin(2 * np.pi * f0 * t)
    for c in rng.integers(0, n - 500, 80):  # clics
        y[c : c + 250] += rng.normal(0, 8.0, 250)
    truth = []
    for t_cpa, f0, v, d in ((180.0, 151.0, 100.0, 1500.0), (420.0, 120.0, 85.0, 2500.0)):
        traj = straight_pass(v, 500.0, lateral_offset=np.sqrt(d**2 - 500.0**2), t0=-900.0, t1=900.0)
        tt, ys = synthesize(traj, np.zeros(3), -150.0, 150.0, sr=SR, f0=f0, n_harmonics=3, ref_distance=d, snr_db=None)
        t_heard = d / 343.0
        start = int((t_cpa - 150.0 - t_heard) * SR)
        y[start : start + len(ys)] += 0.5 * ys
        truth.append(t_cpa)
    return y, truth


def test_detects_buried_doppler_curves_and_ignores_lines_and_clicks():
    y, truth = _noisy_scene()
    curves = detect_curves(y, SR)
    assert len(curves) >= 2
    # cada pasada verdadera tiene una curva cuyo punto de inflexión (mitad de la caída) está cerca de t_cpa
    for t_cpa in truth:
        near = [c for c in curves if c.t[0] - 5 <= t_cpa <= c.t[-1] + 5]
        assert near, f"no se detectó la curva de t={t_cpa}"
    # ninguna curva es una línea estacionaria (120/183/245 Hz fijas)
    assert all(c.net_drop_hz >= 4.0 and c.mono_frac >= 0.8 for c in curves)


def test_pure_noise_with_clicks_gives_no_curves():
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1.0, 600 * SR)
    for c in rng.integers(0, len(y) - 500, 80):
        y[c : c + 250] += rng.normal(0, 8.0, 250)
    assert detect_curves(y, SR) == []


def test_curves_to_events_feeds_the_search_objects():
    from aswg.search.locate import event_obs_from_event

    y, _ = _noisy_scene()
    evs = curves_to_events(detect_curves(y, SR))
    assert len(evs) >= 2 and all(e.t is not None and e.t_peak is not None for e in evs)
    obs = [event_obs_from_event(e) for e in evs]
    assert all(len(o.t) > 10 for o in obs)


def test_group_events_merges_fragments_and_ranks_by_steepness():
    from aswg.audio.curves import Curve, group_events

    def mk(t0, t1, f0, f1):
        t = np.linspace(t0, t1, 80)
        return Curve(t, np.linspace(f0, f1, 80), np.full(80, 4.0), 30.0, f0 - f1, 1.0)

    steep, fragment, slow = mk(100, 140, 300, 200), mk(105, 135, 150, 100), mk(500, 700, 80, 66)
    out = group_events([slow, fragment, steep])
    assert len(out) == 2  # steep y fragment solapan y forman un evento
    # el representante del grupo es la curva más empinada en pendiente RELATIVA (el fragmento 150→100 Hz, 0.013/s,
    # supera a 300→200 Hz, 0.010/s) y el evento más empinado va primero
    assert out[0][1] > out[1][1] and abs(out[0][0].t[0] - 105) < 1e-9

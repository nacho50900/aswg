import numpy as np

from aswg.audio.events import analyze_recording, event_offsets
from aswg.constants import SPEED_OF_SOUND as C
from aswg.sim.synth import synthesize_scene
from aswg.sim.trajectories import maneuvering_pass, straight_pass, true_cpa

SR = 2000
OBS = np.zeros(3)


def _scene(seed=0, snr=10.0):
    t1 = straight_pass(90.0, 500.0, t_center=0.0)
    t2 = straight_pass(75.0, 700.0, lateral_offset=400.0, t_center=300.0)
    t, y = synthesize_scene([(t1, 130.0), (t2, 110.0)], OBS, -60.0, 400.0, sr=SR, snr_db=snr, seed=seed)
    return t, y, (t1, t2)


def test_scene_has_silence_between_events():
    t, y, _ = _scene(snr=None)
    gap = (t > 155) & (t < 200)  # evento 1 se oye hasta ~151 s, el 2 desde ~206 s
    assert np.all(y[gap] == 0.0)


def test_detects_two_events_and_offset():
    t, y, (t1, t2) = _scene()
    events = analyze_recording(y, SR, t_start=-60.0)
    assert len(events) == 2
    c1, c2 = true_cpa(t1, OBS), true_cpa(t2, OBS)
    for ev, truth in zip(events, (c1, c2)):
        assert ev.t0 <= truth["t_cpa"] <= ev.t1
        assert abs(ev.t_cpa - truth["t_cpa"]) < 1.0
    true_off = c2["t_cpa"] - c1["t_cpa"]
    assert abs(event_offsets(events)[0] - true_off) < 1.0


def test_fit_bias_grows_with_maneuver():
    from aswg.audio.fit import fit_doppler
    from aswg.audio.ridge import extract_ridge_viterbi
    from aswg.audio.spectrogram import compute_spectrogram
    from aswg.sim.synth import synthesize

    out = {}
    for name, (turn, acc) in {"clean": (0.0, 0.0), "mild": (0.3, 0.1), "strong": (1.0, 0.4)}.items():
        tr = maneuvering_pass(90.0, 500.0, 300.0, turn_rate_deg_s=turn, accel=acc)
        _, y = synthesize(tr, OBS, -30.0, 30.0, sr=SR, snr_db=10.0)
        f, tt, s = compute_spectrogram(y, SR, window_s=1.0, overlap=0.9, fmax=500.0)
        r, _ = extract_ridge_viterbi(f, s, 60.0, 260.0)
        fit = fit_doppler(-30.0 + tt, r)
        truth = true_cpa(tr, OBS)
        out[name] = (abs(fit.params["d_cpa"] / truth["d_cpa"] - 1), fit.rms_hz)
    assert out["mild"][0] < 0.10 and out["clean"][0] < 0.03
    assert out["clean"][1] < out["mild"][1] < out["strong"][1]  # el rms sí delata el sesgo


def test_pure_noise_has_no_events():
    rng = np.random.default_rng(1)
    y = rng.normal(0.0, 1.0, 300 * SR)
    assert analyze_recording(y, SR) == []


def test_peak_fallback_when_events_never_go_silent():
    from aswg.audio.events import detect_segments, detect_segments_peaks

    t = np.arange(0.0, 700.0, 0.2)
    rng = np.random.default_rng(0)
    s = 30.0 + rng.normal(0, 0.8, t.size)  # fuerza de base alta: aviones lejanos siempre audibles
    for c in (100.0, 450.0):
        s += 9.0 * np.exp(-0.5 * ((t - c) / 25.0) ** 2)  # acercamientos
    assert detect_segments(t, s) == []  # el umbral bimodal no separa nada (brecha < 10 dB)
    segs = detect_segments_peaks(t, s)
    assert len(segs) == 2
    assert segs[0][0] < 100.0 < segs[0][1] and segs[1][0] < 450.0 < segs[1][1] and segs[0][1] < segs[1][0]


def test_peak_fallback_ignores_pure_noise_strength():
    from aswg.audio.events import detect_segments_peaks

    t = np.arange(0.0, 700.0, 0.2)
    s = 7.0 + np.random.default_rng(1).normal(0, 1.0, t.size)
    assert detect_segments_peaks(t, s) == []

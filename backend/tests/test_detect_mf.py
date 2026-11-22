import numpy as np

from aswg.audio.detect_mf import detect_events, scan_candidates
from tests.test_curves import SR, _noisy_scene


def test_matched_filter_detector_finds_both_buried_events():
    y, truth = _noisy_scene()
    cands, _, _ = scan_candidates(y, SR, z_min=4.0)
    assert len(cands) >= 2
    top = sorted(cands, key=lambda c: -c.z)[:4]
    for t_cpa in truth:
        assert any(abs(c.t_cpa - t_cpa) < 12.0 for c in top), t_cpa


def test_refined_event_has_ridge_and_fit_for_the_stronger_pass():
    # El detector (EXPERIMENTAL) refina bien el evento más claro; el más tenue (z≈4) se detecta como candidato
    # pero su ridge refinado puede quedar por debajo del mínimo de puntos.
    y, truth = _noisy_scene()
    evs, cands = detect_events(y, SR, z_min=4.0)
    near = [e for e in evs if abs(e.t_peak - truth[1]) < 25.0]
    assert near and len(near[0].t) > 30


def test_pure_noise_has_no_candidates():
    rng = np.random.default_rng(11)
    y = rng.normal(0, 1.0, 900 * SR)
    for c in rng.integers(0, len(y) - 500, 120):
        y[c : c + 250] += rng.normal(0, 8.0, 250)
    cands, _, _ = scan_candidates(y, SR, z_min=7.0)
    assert cands == []

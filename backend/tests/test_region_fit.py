import numpy as np

from aswg.audio.events import analyze_recording
from aswg.audio.fit import fit_doppler, linear_doppler
from aswg.constants import SPEED_OF_SOUND as C
from aswg.search.cpa import cpa_points
from aswg.search.locate import SearchConfig, event_obs_from_event, locate
from aswg.sim.synth import synthesize_scene
from aswg.sim.universe import make_universe

SR = 2000
REGION_CFG = SearchConfig(earth_curvature=False)  # universo sintético plano; región activada


def _record(uni, snr=5.0, seed=0):
    ev = [(tr.trajectory.shifted(-uni.rec_start), f0) for tr, f0 in zip(uni.planted, (130.0, 110.0, 120.0))]
    return synthesize_scene(ev, uni.observer, 0.0, uni.rec_len, sr=SR, snr_db=snr, seed=seed)


def test_fit_rms_is_in_hz_even_with_weights():
    t = np.linspace(-30, 30, 300)
    f = linear_doppler(t, 130.0, 70.0, 600.0, 0.0) + np.random.default_rng(0).normal(0, 0.5, t.size)
    r0 = fit_doppler(t, f).rms_hz
    r1 = fit_doppler(t, f, weights=np.full(t.size, 40.0)).rms_hz
    assert 0.3 < r0 < 0.7 and abs(r1 - r0) / r0 < 0.2  # antes con pesos salía ~40× mayor


def test_core_fit_reduces_bias_on_mildly_curved_pass():
    uni = make_universe(seed=1, planted_turn_deg_s=0.5, n_random=5)
    _, y = _record(uni)
    ev = analyze_recording(y, SR, t_start=0.0)
    truth = [cpa_points(t.trajectory, uni.observer) for t in uni.planted]
    assert len(ev) == 2 and all(e.fit_full is not None for e in ev)
    for e, tr in zip(ev, truth):
        err_core = abs(e.fit.params["d_cpa"] / tr.d_cpa[0] - 1)
        err_full = abs(e.fit_full.params["d_cpa"] / tr.d_cpa[0] - 1)
        assert err_core < 0.10 and err_core < err_full


def _run(angle, seed=1):
    uni = make_universe(seed=seed, heading_b_offset_deg=float(angle))
    _, y = _record(uni, seed=seed)
    obs = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    cands = locate(obs, uni.tracks, REGION_CFG)
    best = next(c for c in cands if c.icao24s == uni.truth_icao)
    return uni, best


def test_region_small_when_tracks_cross_at_large_angle():
    uni, best = _run(90)
    r = best.region
    assert r is not None and r.contains(uni.observer)
    assert r.extent_major_m <= 450.0 and not r.truncated


def test_region_is_elongated_when_tracks_nearly_parallel():
    uni, best = _run(8)
    r = best.region
    assert r is not None and r.contains(uni.observer)
    assert r.extent_major_m >= 3.0 * r.extent_minor_m and r.extent_major_m >= 500.0


def test_third_event_breaks_parallel_degeneracy():
    # 2 eventos con trazas casi paralelas (8°): valle largo (test anterior). Un tercero a 80° lo cierra.
    uni3 = make_universe(seed=1, n_events=3, heading_b_offset_deg=8.0, heading_c_offset_deg=80.0)
    _, y = _record(uni3, seed=1)
    events = analyze_recording(y, SR, t_start=0.0)
    assert len(events) == 3
    obs = [event_obs_from_event(e) for e in events]
    cands = locate(obs, uni3.tracks, REGION_CFG)
    best = next(c for c in cands if c.icao24s == uni3.truth_icao)
    r = best.region
    assert cands[0].icao24s == uni3.truth_icao and len(best.icao24s) == 3
    assert r is not None and r.contains(uni3.observer)
    assert r.extent_major_m <= 450.0, r.extent_major_m  # con 2 eventos paralelos eran >= 500 m y 3-5x más largo que ancho
    assert np.linalg.norm(best.x_enu[:2] - uni3.observer[:2]) < 200.0


def test_strongly_maneuvering_flights_use_broad_ranges_and_still_locate():
    # Serpenteo ±50° con periodo 100 s (giros de hasta ~3°/s), como los vuelos de entrenamiento reales:
    # el ajuste rectilíneo no es fiable -> rangos amplios y ancla temporal incierta (D-026, D-027).
    uni = make_universe(seed=1, planted_wiggle_deg=50.0, planted_wiggle_period_s=100.0, heading_b_offset_deg=60.0)
    _, y = _record(uni, seed=1)
    obs = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    assert len(obs) == 2 and not all(o.ranges_trusted for o in obs)  # se ejercita la ruta de rangos amplios
    cands = locate(obs, uni.tracks, REGION_CFG)
    best = next(c for c in cands if c.icao24s == uni.truth_icao)
    assert cands[0].icao24s == uni.truth_icao
    assert np.linalg.norm(best.x_enu[:2] - uni.observer[:2]) < 150.0
    assert best.region is not None and best.region.contains(uni.observer)


def test_region_uses_the_right_track_when_an_aircraft_has_several_segments():
    # Un mismo icao24 con varios tramos en el día (frecuente con datos reales): la región debe calcularse con el
    # tramo de la combinación elegida, no con otro tramo del mismo avión (antes salía region=None).
    from dataclasses import replace

    uni = make_universe(seed=1, n_random=20)
    a, b = uni.planted
    extra = replace(a, trajectory=a.trajectory.shifted(4000.0), t0=a.t0 + 4000.0, t1=a.t1 + 4000.0)
    _, y = _record(uni, seed=1)
    obs = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    for tracks in (uni.tracks + [extra], [extra] + uni.tracks):  # el orden decide qué tramo pisaba al otro
        best = locate(obs, tracks, REGION_CFG)[0]
        assert best.icao24s == uni.truth_icao
        assert best.region is not None and best.region.contains(uni.observer)

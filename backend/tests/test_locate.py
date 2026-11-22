import numpy as np

from aswg.audio.events import analyze_recording
from aswg.search.cpa import cpa_points
from aswg.search.locate import SearchConfig, event_obs_from_event, locate
from aswg.sim.synth import synthesize_scene
from aswg.sim.trajectories import straight_pass, true_cpa
from aswg.sim.universe import make_universe

SR = 2000
PLANAR = SearchConfig(earth_curvature=False, compute_region=False)  # el universo sintético es un plano ENU


def test_cpa_points_matches_true_cpa():
    traj = straight_pass(90.0, 500.0, lateral_offset=300.0, t_center=1000.0)
    obs = np.array([[0.0, 0.0, 0.0], [100.0, -200.0, 50.0]])
    cp = cpa_points(traj, obs)
    for i in range(2):
        tc = true_cpa(traj, obs[i])
        assert abs(cp.d_cpa[i] - tc["d_cpa"]) < 0.5
        assert abs(cp.t_cpa[i] - tc["t_cpa"]) < 0.05
        assert abs(cp.speed[i] - 90.0) < 0.1
    assert cp.valid.all()


def _record(uni, f0s=(130.0, 110.0, 120.0), snr=5.0, seed=0):
    ev = [(tr.trajectory.shifted(-uni.rec_start), f0) for tr, f0 in zip(uni.planted, f0s)]
    return synthesize_scene(ev, uni.observer, 0.0, uni.rec_len, sr=SR, snr_db=snr, seed=seed)


def test_locate_recovers_planted_location():
    uni = make_universe(seed=1)
    _, y = _record(uni)
    events = analyze_recording(y, SR, t_start=0.0)
    assert len(events) == 2
    obs = [event_obs_from_event(e) for e in events]
    cands = locate(obs, uni.tracks, PLANAR)
    assert cands, "sin candidatos"
    best = cands[0]
    assert best.icao24s == uni.truth_icao
    assert np.linalg.norm(best.x_enu[:2] - uni.observer[:2]) < 200.0
    if len(cands) > 1:
        assert cands[1].cost > 1.5 * best.cost  # el segundo es claramente peor


def test_missing_truth_gives_worse_cost():
    uni = make_universe(seed=1)
    _, y = _record(uni)
    obs = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    good = locate(obs, uni.tracks, PLANAR)[0]
    others = [t for t in uni.tracks if t.icao24 != "a00002"]  # quitamos el vuelo B verdadero
    bad = locate(obs, others, PLANAR)
    assert not bad or bad[0].cost > 2.0 * good.cost


def test_scoring_discriminates_among_many_decoys():
    uni = make_universe(seed=1, n_random=150)
    _, y = _record(uni)
    obs = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    cands = locate(obs, uni.tracks, PLANAR)
    assert cands[0].icao24s == uni.truth_icao
    assert cands[0].stats["pairs_scored"] >= 3, "el scoring no se ha ejercitado contra señuelos"
    assert cands[1].cost > 3.0 * cands[0].cost


def test_silence_filter_rejects_audible_decoy_between_events():
    from aswg.sim.universe import _planted

    uni = make_universe(seed=1)
    t_mid = 0.5 * (uni.truth_heard_cpa[0] + uni.truth_heard_cpa[1])
    decoy = _planted("d00001", "C172", uni.observer, 40.0, 60.0, 400.0, 800.0, t_mid)
    _, y = _record(uni)
    obs = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    cands = locate(obs, uni.tracks + [decoy], PLANAR)
    assert uni.truth_icao not in [c.icao24s for c in cands]  # filtro duro: asume ADS-B completo


def test_detect_segments_hysteresis():
    from aswg.audio.events import detect_segments

    t = np.arange(0.0, 600.0, 0.2)
    s = np.full(t.size, 5.0)
    s[(t > 50) & (t < 250)] = 40.0
    s[(t > 140) & (t < 143)] = 18.0  # bache dentro del evento 1: no debe partirlo
    s[(t > 400) & (t < 520)] = 38.0
    s += np.random.default_rng(0).normal(0, 1.0, t.size)
    segs = detect_segments(t, s)
    assert len(segs) == 2
    assert segs[0][0] < 55 and segs[0][1] > 245 and segs[1][0] < 405


def test_jet_events_need_candidate_classes_option():
    # Con audio real una de las dos curvas era de un jet: por defecto solo se consideran hélice/desconocidos.
    from dataclasses import replace

    uni = make_universe(seed=1, n_random=25)
    tracks = [replace(t, engine_class="jet") if t.icao24 == uni.truth_icao[0] else t for t in uni.tracks]
    _, y = _record(uni)
    obs = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    default = locate(obs, tracks, PLANAR)
    assert uni.truth_icao not in [c.icao24s for c in default]
    wide = SearchConfig(earth_curvature=False, compute_region=False, candidate_classes=("piston", "turboprop", "unknown", "jet"))
    best = locate(obs, tracks, wide)[0]
    assert best.icao24s == uni.truth_icao
    assert np.linalg.norm(best.x_enu[:2] - uni.observer[:2]) < 200.0

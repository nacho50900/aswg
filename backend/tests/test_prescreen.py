from dataclasses import replace

import numpy as np

from aswg.audio.events import analyze_recording
from aswg.search.locate import SearchConfig, event_obs_from_event
from aswg.search.prescreen import PrescreenConfig, prescreen, refine_hits
from aswg.sim.synth import synthesize_scene
from aswg.sim.universe import make_universe

SR = 2000
CFG = SearchConfig(earth_curvature=False, compute_region=False, audible_range_m=0.0)  # plano ENU; sin silencio


def _scene(seed=1, n_random=60):
    uni = make_universe(seed=seed, n_events=3, heading_b_offset_deg=40.0, heading_c_offset_deg=80.0, n_random=n_random)
    ev = [(tr.trajectory.shifted(-uni.rec_start), f0) for tr, f0 in zip(uni.planted, (130.0, 110.0, 120.0))]
    _, y = synthesize_scene(ev, uni.observer, 0.0, uni.rec_len, sr=SR, snr_db=5.0, seed=seed)
    events = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    assert len(events) == 3
    return uni, events


def test_prescreen_ranks_true_pair_first_and_sees_third_event_as_support():
    uni, events = _scene()
    res = prescreen(events, uni.tracks, CFG)
    assert res.hits, "sin parejas"
    top3 = res.hits[:3]
    assert all(set(h.icao24s) <= set(uni.truth_icao) for h in top3)  # las tres parejas verdaderas, por delante de todo
    assert {(h.ev_i, h.ev_j) for h in top3} == {(0, 1), (0, 2), (1, 2)}
    best = min(top3, key=lambda h: np.linalg.norm(h.x_enu[:2] - uni.observer[:2]))
    assert np.linalg.norm(best.x_enu[:2] - uni.observer[:2]) < 2000.0  # media de dos posiciones afinadas (hasta pair_dist_m); locate fija la posición final
    assert any(h.n_support >= 1 for h in top3)  # el tercer evento apoya al menos a una de las parejas verdaderas (con valles planos la posición del preajuste varía entre plataformas)
    assert np.all(np.isfinite(res.event_best)) and res.event_best.max() < 2.5


def test_prescreen_downranks_pairs_with_a_decoy_event():
    uni, events = _scene()
    e0 = events[0]
    # evento falso: mismo ridge que el 0 pero 300 s después y 40 Hz más agudo (ningún avión lo explica en esa celda)
    decoy = replace(e0, t=e0.t + 300.0 + 0.5 * (events[1].t_cpa - e0.t_cpa), f=e0.f + 40.0, t_cpa=e0.t_cpa + 300.0 + 0.5 * (events[1].t_cpa - e0.t_cpa))
    res = prescreen(events + [decoy], uni.tracks, CFG)
    assert res.hits
    assert all(h.ev_i != 3 and h.ev_j != 3 for h in res.hits[:3])  # el señuelo no entra entre las mejores
    assert res.event_best[3] > 1.5 * res.event_best[:3].max()


def test_refine_hits_recovers_location_even_if_prescreen_cell_is_wrong():
    # Con solo 2 eventos verdaderos, la mejor celda GRUESA de la pareja verdadera quedaba a ~3.6 km del observador
    # (la identidad de la pareja sí es la correcta); `locate` con esos dos vuelos y la región completa la corrige.
    uni, events = _scene()
    ev2 = events[:2]
    res = prescreen(ev2, uni.tracks, CFG, PrescreenConfig(top_pairs=5))
    assert set(res.hits[0].icao24s) == {"a00001", "a00002"}
    hit, cand = refine_hits(res, ev2, CFG, top=3)[0]
    assert cand is not None and set(cand.icao24s) == {"a00001", "a00002"}
    assert np.linalg.norm(cand.x_enu[:2] - uni.observer[:2]) < 200.0


def test_prescreen_never_pairs_fragments_of_the_same_pass():
    # El detector devuelve a veces dos curvas del MISMO paso (fragmentos/armónicos): cualquier par de vuelos que pase a
    # la vez "explicaría" esa pareja de eventos; no deben formar pareja entre sí.
    uni, events = _scene()
    e0 = events[0]
    dup = replace(e0, t=e0.t + 4.0, t_cpa=e0.t_cpa + 4.0)
    res = prescreen(events + [dup], uni.tracks, CFG)
    assert all({h.ev_i, h.ev_j} != {0, 3} for h in res.hits)
    assert res.stats["n_event_pairs_allowed"] == 5  # de 6 pares posibles se excluye el (0, duplicado)


def test_mf_landscape_peaks_at_true_location():
    # Evidencia directa del espectrograma: con los vuelos y el desfase correctos, el pico de la malla cae en el observador.
    from aswg.search.prescreen import mf_landscape

    uni = make_universe(seed=1, n_events=3, heading_b_offset_deg=40.0, heading_c_offset_deg=80.0, n_random=60)
    ev = [(tr.trajectory.shifted(-uni.rec_start), f0) for tr, f0 in zip(uni.planted, (130.0, 110.0, 120.0))]
    _, y = synthesize_scene(ev, uni.observer, 0.0, uni.rec_len, sr=SR, snr_db=5.0, seed=1)
    events = [event_obs_from_event(e) for e in analyze_recording(y, SR, t_start=0.0)]
    x0 = uni.observer + np.array([1000.0, -1000.0, 0.0])  # centro de la malla desplazado: el pico debe salir en (-1000, +1000)
    out = mf_landscape(y, SR, events[:2], list(uni.planted[:2]), (130.0, 110.0), x0, uni.rec_start, CFG, half_m=3000.0, step_m=500.0)
    iy, ix = np.unravel_index(np.argmax(out["total"]), out["total"].shape)
    assert abs(out["offs"][ix] + 1000.0) <= 500.0 and abs(out["offs"][iy] - 1000.0) <= 500.0

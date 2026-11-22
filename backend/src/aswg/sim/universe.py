"""Universo ADS-B sintético con una grabación plantada (ground truth) para validar la búsqueda."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aswg.adsb.aircraft_types import SEED_TYPES, classify
from aswg.adsb.flights import FlightTrack
from aswg.adsb.trajectory import Trajectory
from aswg.constants import SPEED_OF_SOUND
from aswg.search.cpa import cpa_points
from scipy.integrate import cumulative_trapezoid

from aswg.sim.trajectories import kinematic_track

_BY_CLASS = {k: sorted(c for c, v in SEED_TYPES.items() if v == k) for k in ("piston", "turboprop", "jet")}


@dataclass
class Universe:
    tracks: list[FlightTrack]
    observer: np.ndarray
    truth_icao: tuple[str, ...]
    truth_heard_cpa: tuple[float, ...]  # base de tiempo ADS-B (absoluta)
    rec_start: float  # t_grabación = t_absoluto - rec_start
    rec_len: float
    planted: tuple[FlightTrack, ...]


def _track(icao, code, p0, speed, heading, t_ref, half_span=300.0, rate=1.0, turn_rate=0.0) -> FlightTrack:
    t = t_ref + np.arange(-half_span, half_span + 1e-9, 1.0 / rate)
    pos = kinematic_track(t, tuple(p0), speed, heading, turn_rate_deg_s=turn_rate, t_ref=t_ref)
    return FlightTrack(icao, code, classify(code), False, float(t[0]), float(t[-1]), Trajectory(t, pos))


def _wiggle_track(icao, code, p0, speed, heading, t_ref, wiggle_deg, period, half_span=300.0) -> FlightTrack:
    """Avión que serpentea: rumbo = heading + wiggle·sin(2π(t−t_ref)/period). Imita maniobras reales."""
    t = t_ref + np.arange(-half_span, half_span + 1e-9, 1.0)
    h = np.deg2rad(heading + wiggle_deg * np.sin(2.0 * np.pi * (t - t_ref) / period))
    cx = cumulative_trapezoid(speed * np.sin(h), t, initial=0.0)
    cy = cumulative_trapezoid(speed * np.cos(h), t, initial=0.0)
    pos = np.column_stack([p0[0] + cx - np.interp(t_ref, t, cx), p0[1] + cy - np.interp(t_ref, t, cy), np.full_like(t, p0[2])])
    return FlightTrack(icao, code, classify(code), False, float(t[0]), float(t[-1]), Trajectory(t, pos))


def _planted(
    icao, code, observer, heading, speed, altitude, ground_offset, t_emit, turn_rate=0.0, wiggle_deg=0.0, wiggle_period=150.0
) -> FlightTrack:
    th = np.deg2rad(heading)
    perp = np.array([np.cos(th), -np.sin(th), 0.0])
    p0 = observer + ground_offset * perp + np.array([0.0, 0.0, altitude])
    if wiggle_deg > 0:
        return _wiggle_track(icao, code, p0, speed, heading, t_emit, wiggle_deg, wiggle_period)
    return _track(icao, code, p0, speed, heading, t_emit, turn_rate=turn_rate)


def make_universe(
    seed: int = 0,
    n_random: int = 60,
    region_half_m: float = 15000.0,
    span_s: tuple[float, float] = (300.0, 6900.0),
    observer: tuple[float, float, float] = (2300.0, -4100.0, 0.0),
    t_emit_a: float = 1500.0,
    offset_s: float = 700.0,
    audible_range_m: float = 3000.0,
    planted_turn_deg_s: float = 0.0,
    heading_b_offset_deg: float | None = None,
    n_events: int = 2,
    planted_wiggle_deg: float = 0.0,
    planted_wiggle_period_s: float = 150.0,
    heading_c_offset_deg: float | None = None,
    c: float = SPEED_OF_SOUND,
) -> Universe:
    """Dos vuelos hélice plantados pasan junto al observador; el resto es ruido aleatorio.

    Se descartan los vuelos hélice aleatorios que serían audibles dentro de la grabación
    (la grabación plantada solo contiene los dos eventos).
    """
    rng = np.random.default_rng(seed)
    obs = np.asarray(observer, float)
    ha, hb = rng.uniform(0, 360), rng.uniform(0, 360)  # siempre se sortean (mantiene el flujo aleatorio)
    if heading_b_offset_deg is not None:
        hb = ha + heading_b_offset_deg  # ángulo entre trazas controlado (0° = paralelas)
    heads = [ha, hb]
    if n_events > 2:
        hc = rng.uniform(0, 360)
        heads.append(ha + heading_c_offset_deg if heading_c_offset_deg is not None else hc)
    specs = [
        ("a00001", "PA28", 70.0, 600.0, 700.0),
        ("a00002", "C208", 85.0, 900.0, 1100.0),
        ("a00003", "C172", 60.0, 500.0, 900.0),
    ]
    planted = [
        _planted(icao, code, obs, heads[k], speed, alt, off, t_emit_a + k * offset_s, planted_turn_deg_s * (-1) ** k,
                 planted_wiggle_deg, planted_wiggle_period_s)
        for k, (icao, code, speed, alt, off) in enumerate(specs[:n_events])
    ]
    heard = tuple(float(cpa_points(t.trajectory, obs, c).t_cpa[0]) for t in planted)
    rec_start, rec_end = heard[0] - 100.0, heard[-1] + 100.0

    tracks = list(planted)
    for k in range(n_random):
        kind = rng.choice(["piston", "turboprop", "jet"], p=[0.35, 0.25, 0.4])
        code = str(rng.choice(_BY_CLASS[kind]))
        prop = kind != "jet"
        speed = rng.uniform(50, 110) if prop else rng.uniform(150, 250)
        alt = rng.uniform(300, 3000) if prop else rng.uniform(3000, 11000)
        p0 = [rng.uniform(-region_half_m, region_half_m), rng.uniform(-region_half_m, region_half_m), alt]
        tr = _track(f"r{k:05d}", code, p0, speed, rng.uniform(0, 360), rng.uniform(*span_s))
        if prop:
            cp = cpa_points(tr.trajectory, obs, c)
            if cp.valid[0] and cp.d_cpa[0] < audible_range_m + 500.0 and rec_start - 60 < cp.t_cpa[0] < rec_end + 60:
                continue
        tracks.append(tr)
    return Universe(tracks, obs, tuple(t.icao24 for t in planted), heard, rec_start, rec_end - rec_start, tuple(planted))

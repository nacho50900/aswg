"""Constantes físicas compartidas."""

SPEED_OF_SOUND = 343.0  # m/s a ~20 °C. Refinar con temperatura: 331.3 + 0.606 * T(°C)


def speed_of_sound(temp_c: float) -> float:
    """Velocidad del sonido en aire seco (m/s) para una temperatura en °C."""
    return 331.3 + 0.606 * temp_c
# Gradiente estándar de la atmósfera: 6.5 K/km y dc/dT ≈ 0.606 m/s/K → la velocidad del sonido baja ≈ 0.0039 m/s por metro de altura (D-039).
SOUND_LAPSE_PER_M = 0.606 * 6.5 / 1000.0

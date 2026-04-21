"""
audio_generator.py
──────────────────
Generates synthetic audio signals:
  - Impulse sound  : a sharp transient (click / dirac-like pulse)
  - Sample sound   : a rich multi-harmonic tone (simulates a musical note or voice)
"""

import numpy as np


# ─────────────────────────────────────────────────────────────
# Impulse Sound
# ─────────────────────────────────────────────────────────────

def generate_impulse_sound(sample_rate: int, duration: float = 0.1,
                           amplitude: float = 1.0) -> np.ndarray:
    """
    Generate a near-ideal impulse (Dirac-delta approximation).
    A short Gaussian-shaped pulse that approximates an acoustic click.

    Parameters
    ----------
    sample_rate : int   — audio sample rate in Hz
    duration    : float — total signal duration in seconds
    amplitude   : float — peak amplitude

    Returns
    -------
    np.ndarray  — mono audio signal, float32, range [-1, 1]
    """
    n_samples = int(sample_rate * duration)
    signal = np.zeros(n_samples, dtype=np.float32)

    # Place Gaussian pulse at 10 % into the signal
    center = int(0.1 * n_samples)
    sigma  = int(0.005 * sample_rate)   # 5 ms width
    t      = np.arange(n_samples) - center
    pulse  = amplitude * np.exp(-0.5 * (t / sigma) ** 2)

    signal += pulse.astype(np.float32)
    return _normalize(signal)


# ─────────────────────────────────────────────────────────────
# Sample Sound (dry / anechoic)
# ─────────────────────────────────────────────────────────────

def generate_sample_sound(sample_rate: int, duration: float = 3.0,
                          base_freq: float = 220.0) -> np.ndarray:
    """
    Generate a complex multi-harmonic audio sample.

    Combines:
      • Fundamental + harmonics (simulate a musical instrument)
      • Amplitude envelope (ADSR-like shape)
      • Low-level white noise floor

    Parameters
    ----------
    sample_rate : int   — audio sample rate in Hz
    duration    : float — signal duration in seconds
    base_freq   : float — fundamental frequency in Hz (default A3 = 220 Hz)

    Returns
    -------
    np.ndarray  — mono audio signal, float32, range [-1, 1]
    """
    n_samples = int(sample_rate * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)

    # ── Harmonic series ──────────────────────────────────────
    harmonics = [
        (1,    1.00),   # fundamental
        (2,    0.60),   # 2nd harmonic
        (3,    0.35),   # 3rd harmonic
        (4,    0.20),   # 4th harmonic
        (5,    0.12),   # 5th harmonic
        (6,    0.07),   # 6th harmonic
        (7,    0.04),   # 7th harmonic
        (8,    0.02),   # 8th harmonic
    ]

    signal = np.zeros(n_samples, dtype=np.float64)
    for harmonic, amplitude in harmonics:
        freq = base_freq * harmonic
        # Slight frequency modulation for naturalness
        fm   = 0.003 * np.sin(2 * np.pi * 0.8 * t)
        signal += amplitude * np.sin(2 * np.pi * freq * (t + fm))

    # ── ADSR Envelope ────────────────────────────────────────
    envelope = _adsr_envelope(n_samples, sample_rate,
                              attack=0.05, decay=0.1,
                              sustain_level=0.7, release=0.4)
    signal *= envelope

    # ── Noise floor ──────────────────────────────────────────
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0, 0.005, n_samples)
    signal += noise

    return _normalize(signal.astype(np.float32))


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _adsr_envelope(n_samples: int, sample_rate: int,
                   attack: float, decay: float,
                   sustain_level: float, release: float) -> np.ndarray:
    """Return an ADSR amplitude envelope of length n_samples."""
    duration    = n_samples / sample_rate
    n_attack    = int(attack  * sample_rate)
    n_decay     = int(decay   * sample_rate)
    n_release   = int(release * sample_rate)
    n_sustain   = n_samples - n_attack - n_decay - n_release
    n_sustain   = max(n_sustain, 0)

    env_attack  = np.linspace(0, 1, n_attack,  endpoint=False)
    env_decay   = np.linspace(1, sustain_level, n_decay,  endpoint=False)
    env_sustain = np.full(n_sustain, sustain_level)
    env_release = np.linspace(sustain_level, 0, n_release)

    envelope = np.concatenate([env_attack, env_decay, env_sustain, env_release])
    # Pad or trim to exact length
    if len(envelope) < n_samples:
        envelope = np.pad(envelope, (0, n_samples - len(envelope)))
    return envelope[:n_samples]


def _normalize(signal: np.ndarray) -> np.ndarray:
    """Normalize signal to [-1, 1]."""
    peak = np.max(np.abs(signal))
    if peak > 1e-9:
        signal = signal / peak
    return signal
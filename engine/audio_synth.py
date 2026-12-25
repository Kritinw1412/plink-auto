"""Procedural musical audio synthesizer with circular reverb for seamless looping."""
from __future__ import annotations

import wave
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np


def _add_circular(buf: np.ndarray, start_idx: int, sig: np.ndarray, pan: float = 0.0) -> None:
    """Add mono signal into stereo buffer (N, 2) with exact circular wrap-around."""
    total = buf.shape[0]
    n = sig.shape[0]
    if n == 0 or total == 0:
        return
    # Equal-power stereo pan in [-1, 1]
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (np.pi * 0.25)
    gl = np.cos(angle)
    gr = np.sin(angle)

    start = int(start_idx) % total
    end = start + n
    if end <= total:
        buf[start:end, 0] += sig * gl
        buf[start:end, 1] += sig * gr
    else:
        first = total - start
        buf[start:, 0] += sig[:first] * gl
        buf[start:, 1] += sig[:first] * gr
        rem = n - first
        if rem <= total:
            buf[:rem, 0] += sig[first:] * gl
            buf[:rem, 1] += sig[first:] * gr
        else:
            idx = (np.arange(n) + start) % total
            np.add.at(buf[:, 0], idx, sig * gl)
            np.add.at(buf[:, 1], idx, sig * gr)


def synth_bounce_note(freq: float, velocity: float, sr: int) -> np.ndarray:
    """Warm crystalline marimba/bell pluck."""
    dur = 0.55
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    # Fast attack, smooth exponential decay
    attack = 1.0 - np.exp(-t / 0.0025)
    env = attack * np.exp(-t * (6.2 + min(freq / 600.0, 4.0)))
    env_h2 = attack * np.exp(-t * 11.5)
    env_h3 = attack * np.exp(-t * 19.0)

    # Subtle FM shimmer for bell tone
    mod = np.sin(2.0 * np.pi * freq * 2.0 * t) * np.exp(-t * 18.0) * 0.35
    sig = (
        0.72 * np.sin(2.0 * np.pi * freq * t + mod) * env
        + 0.22 * np.sin(2.0 * np.pi * freq * 2.0 * t) * env_h2
        + 0.08 * np.sin(2.0 * np.pi * freq * 3.0 * t) * env_h3
    )
    # Soft click transient
    click = np.exp(-t * 220.0) * np.sin(2.0 * np.pi * freq * 4.0 * t) * 0.14
    amp = 0.22 * float(np.clip(velocity, 0.25, 1.0))
    return ((sig + click) * amp).astype(np.float32)


def synth_ring_shatter(tier: int, scale_hz: List[float], sr: int) -> np.ndarray:
    """Tight sub-thump + sparkling chord chime scaled by ring tier."""
    dur = 1.15
    t = np.arange(int(sr * dur), dtype=np.float32) / sr
    out = np.zeros_like(t)

    # Tight sub punch
    f_sub = 95.0 - min(tier, 11) * 2.5
    phase_sub = 2.0 * np.pi * (f_sub * t + 18.0 * (1.0 - np.exp(-t * 28.0)) / 28.0)
    sub = np.sin(phase_sub) * np.exp(-t * 9.5) * (1.0 - np.exp(-t / 0.003)) * 0.34
    out += sub

    # Rising crystalline triad arpeggio
    base_idx = min(tier, len(scale_hz) - 3)
    chord_idxs = [base_idx, min(base_idx + 2, len(scale_hz) - 1), min(base_idx + 4, len(scale_hz) - 1)]
    for k, ci in enumerate(chord_idxs):
        delay = int(k * 0.038 * sr)
        if delay >= len(t):
            continue
        tn = t[: len(t) - delay]
        f = scale_hz[ci]
        env = (1.0 - np.exp(-tn / 0.004)) * np.exp(-tn * (3.6 + k * 0.4))
        tone = (
            0.7 * np.sin(2.0 * np.pi * f * tn)
            + 0.3 * np.sin(2.0 * np.pi * f * 2.0 * tn) * np.exp(-tn * 6.0)
        ) * env * 0.16
        out[delay:] += tone

    # Subtle glass sparkle
    rng = np.random.default_rng(1000 + tier)
    noise = rng.standard_normal(len(t)).astype(np.float32)
    # High-pass-ish quick shimmer via first diff
    shimmer = np.diff(noise, prepend=0.0) * np.exp(-t * 14.0) * (1.0 - np.exp(-t / 0.005)) * 0.045
    out += shimmer
    return out.astype(np.float32)


def add_ambient_pad(buf: np.ndarray, duration: float, sr: int) -> None:
    """Periodic low ambient pad so seam t=duration -> t=0 is mathematically seamless."""
    total = buf.shape[0]
    t = np.arange(total, dtype=np.float32) / sr
    # Fundamental D2/A2/F3 frequencies snapped to exact integer cycles over duration
    freqs = [73.416, 110.0, 146.832, 220.0]
    pad_l = np.zeros(total, dtype=np.float32)
    pad_r = np.zeros(total, dtype=np.float32)

    # Energy swells smoothly toward climax (~59s) and resolves back to exact start level at 62s
    u = t / duration
    swell = np.where(
        u < 0.955,
        0.32 + 0.68 * (np.maximum(u, 0.0) / 0.955) ** 1.6,
        1.0 - 0.68 * (np.maximum(u - 0.955, 0.0) / 0.045) ** 1.2,
    ).astype(np.float32)
    # Gentle breathing modulation with exact integer cycles
    breath = (0.86 + 0.14 * np.sin(2.0 * np.pi * 4.0 * t / duration)).astype(np.float32)
    env = swell * breath

    for k, f in enumerate(freqs):
        # Snap frequency to exact integer cycles over full duration
        cycles = max(1, round(f * duration))
        f_exact = cycles / duration
        # Stereo detune (integer cycles offset +/- 1)
        fl = (cycles - (1 if k % 2 == 0 else 0)) / duration
        fr = (cycles + (1 if k % 2 == 1 else 0)) / duration
        w = 0.024 if k < 2 else 0.014
        pad_l += np.sin(2.0 * np.pi * fl * t + k * 0.7) * w
        pad_r += np.sin(2.0 * np.pi * fr * t + k * 0.7) * w

    buf[:, 0] += pad_l * env
    buf[:, 1] += pad_r * env


def add_climax_and_reform(
    buf: np.ndarray, t_climax: float, t_reform: float, duration: float, sr: int
) -> None:
    """Grand crystalline burst at climax + smooth reverse-swell converging to t=0."""
    # 1. Climax boom + golden chord
    dur_boom = 2.4
    t = np.arange(int(sr * dur_boom), dtype=np.float32) / sr
    f_drop = 120.0 * np.exp(-t * 4.5) + 42.0
    phase = 2.0 * np.pi * np.cumsum(f_drop) / sr
    boom = np.sin(phase) * np.exp(-t * 2.4) * (1.0 - np.exp(-t / 0.004)) * 0.45

    chord = [293.66, 440.00, 587.33, 698.46, 880.00, 1174.66]
    chime = np.zeros_like(t)
    for k, f in enumerate(chord):
        chime += np.sin(2.0 * np.pi * f * t) * np.exp(-t * (1.6 + k * 0.15)) * (0.09 if k < 3 else 0.055)
    chime *= 1.0 - np.exp(-t / 0.008)

    rng = np.random.default_rng(777)
    whoosh = np.diff(rng.standard_normal(len(t)).astype(np.float32), prepend=0.0)
    whoosh *= np.exp(-t * 2.2) * (1.0 - np.exp(-t / 0.02)) * 0.06
    _add_circular(buf, int(t_climax * sr), (boom + chime + whoosh).astype(np.float32), pan=0.0)

    # 2. Smooth reform reverse-swell resolving right into t=duration (seam -> t=0)
    dur_ref = max(0.3, duration - t_reform)
    tr = np.arange(int(sr * dur_ref), dtype=np.float32) / sr
    ur = tr / dur_ref
    # Rises cleanly then tapers right before seam so opening bounce hits crisply
    env_r = (ur ** 2.2) * np.sin(np.pi * np.clip(ur, 0.0, 1.0) ** 0.7) ** 0.45
    swell_sig = np.zeros_like(tr)
    for k, f in enumerate([293.66, 440.00, 587.33, 880.00]):
        swell_sig += np.sin(2.0 * np.pi * f * tr) * (0.06 if k < 2 else 0.04)
    swell_sig *= env_r
    _add_circular(buf, int(t_reform * sr), swell_sig.astype(np.float32), pan=0.0)


def apply_circular_reverb(buf: np.ndarray, sr: int) -> np.ndarray:
    """Multi-tap circular stereo reverb — preserves exact seamless loop boundary."""
    taps_l = [(0.089, 0.22), (0.173, 0.16), (0.293, 0.11), (0.431, 0.075), (0.619, 0.045)]
    taps_r = [(0.113, 0.22), (0.211, 0.16), (0.337, 0.11), (0.491, 0.075), (0.677, 0.045)]
    wet = np.zeros_like(buf)
    for d_s, gain in taps_l:
        shift = int(d_s * sr)
        # Cross-feed slight stereo width
        wet[:, 0] += np.roll(buf[:, 0] * 0.75 + buf[:, 1] * 0.25, shift) * gain
    for d_s, gain in taps_r:
        shift = int(d_s * sr)
        wet[:, 1] += np.roll(buf[:, 1] * 0.75 + buf[:, 0] * 0.25, shift) * gain
    return buf + wet


def render_audio(
    events: Iterable[Tuple[str, float, float, float, int]],
    duration: float,
    scale_hz: List[float],
    t_climax: float,
    t_reform: float,
    out_wav_path: str | Path,
    sr: int = 48000,
    master_gain_db: float = -1.5,
) -> Path:
    """Render events to exact-length stereo 16-bit PCM WAV with seamless loop wrap.

    Event tuple: (kind, t_sec, value_or_vel, pan, tier_or_note_idx)
      - kind == "bounce": value_or_vel = velocity, tier_or_note_idx = note index
      - kind == "shatter": value_or_vel = velocity, tier_or_note_idx = ring tier
    """
    total = int(round(duration * sr))
    buf = np.zeros((total, 2), dtype=np.float32)

    # Sort events and rate-limit dense bounces (max 3 per 15ms)
    bounce_events = sorted([e for e in events if e[0] == "bounce"], key=lambda x: x[1])
    shatter_events = sorted([e for e in events if e[0] == "shatter"], key=lambda x: x[1])

    kept_bounces = []
    window_times: List[float] = []
    for e in bounce_events:
        te = e[1]
        window_times = [wt for wt in window_times if te - wt < 0.015]
        if len(window_times) < 3:
            kept_bounces.append(e)
            window_times.append(te)

    # Pre-cache bounce notes slightly quantized by velocity for speed
    note_cache = {}
    for _, te, vel, pan, note_idx in kept_bounces:
        f = scale_hz[int(note_idx) % len(scale_hz)]
        vq = round(float(np.clip(vel, 0.25, 1.0)) * 4.0) / 4.0
        key = (f, vq)
        if key not in note_cache:
            note_cache[key] = synth_bounce_note(f, vq, sr)
        _add_circular(buf, int(round(te * sr)), note_cache[key], pan=pan)

    for _, te, vel, pan, tier in shatter_events:
        sig = synth_ring_shatter(int(tier), scale_hz, sr) * float(np.clip(vel, 0.7, 1.2))
        _add_circular(buf, int(round(te * sr)), sig, pan=pan)

    add_ambient_pad(buf, duration, sr)
    add_climax_and_reform(buf, t_climax, t_reform, duration, sr)

    # Circular stereo reverb
    buf = apply_circular_reverb(buf, sr)

    # Soft limiter & normalize peak to master_gain_db
    buf = np.tanh(buf * 1.15)
    peak = float(np.max(np.abs(buf)))
    target_peak = 10.0 ** (master_gain_db / 20.0)
    if peak > 1e-6:
        buf *= target_peak / peak

    # Micro cross-fade of 2ms right across the wrap boundary to guarantee zero click
    fade_n = min(96, total // 100)
    if fade_n > 2:
        seam_diff = buf[0] - buf[-1]
        ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
        buf[-fade_n:] += seam_diff * (ramp * 0.5)
        buf[:fade_n] -= seam_diff * ((1.0 - ramp) * 0.5)

    pcm = np.clip(buf * 32767.0, -32768, 32767).astype(np.int16)
    out_path = Path(out_wav_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_path

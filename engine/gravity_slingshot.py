"""Gravity Slingshot — 60-body Newtonian N-body simulation with momentum-conserving merges & Supernova loop."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from audio_synth import render_audio  # noqa: E402


def hex_to_bgr(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def build_background(w: int, h: int, cx: int, cy: int, center_hex: str, edge_hex: str) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - cx) / 580.0) ** 2 + ((yy - cy) / 800.0) ** 2)
    t = np.clip(dist, 0.0, 1.0) ** 1.35
    c_in = np.array(hex_to_bgr(center_hex), dtype=np.float32)
    c_out = np.array(hex_to_bgr(edge_hex), dtype=np.float32)
    bg = c_in[None, None, :] * (1.0 - t[:, :, None]) + c_out[None, None, :] * t[:, :, None]
    rng = np.random.default_rng(606)
    noise = rng.integers(-2, 3, size=(h, w, 1), dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    # Subtle distant starfield
    for _ in range(95):
        sx = int(rng.integers(24, w - 24))
        sy = int(rng.integers(24, h - 24))
        br = int(rng.integers(55, 130))
        bg[sy, sx] = (min(255, br + 15), br, br)
    return bg


def make_text_sprite(text: str, font: ImageFont.FreeTypeFont, color_rgb: Tuple[int, int, int],
                     glow_rgb: Tuple[int, int, int] | None = None, glow_pad: int = 14) -> Tuple[np.ndarray, np.ndarray]:
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    img = Image.new("RGBA", (tw + glow_pad * 2, th + glow_pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pos = (glow_pad - bbox[0], glow_pad - bbox[1])
    if glow_rgb is not None:
        d.text(pos, text, font=font, fill=(*glow_rgb, 150))
    d.text(pos, text, font=font, fill=(*color_rgb, 255))
    arr = np.array(img, dtype=np.uint8)
    if glow_rgb is not None:
        glow_layer = cv2.GaussianBlur(arr[:, :, :3], (0, 0), 7.5)
        glow_a = cv2.GaussianBlur(arr[:, :, 3], (0, 0), 7.5)
        fg_a = arr[:, :, 3].astype(np.float32) / 255.0
        ga = (glow_a.astype(np.float32) / 255.0) * 0.58
        out_a = np.clip(fg_a + ga * (1.0 - fg_a), 0.0, 1.0)
        out_rgb = np.zeros_like(arr[:, :, :3], dtype=np.float32)
        for c in range(3):
            out_rgb[:, :, c] = np.where(
                out_a > 1e-4,
                (arr[:, :, c].astype(np.float32) * fg_a + glow_layer[:, :, c].astype(np.float32) * ga * (1.0 - fg_a)) / np.maximum(out_a, 1e-4),
                0.0,
            )
        return out_rgb[:, :, ::-1].clip(0, 255).astype(np.uint8), out_a[:, :, None]
    return arr[:, :, :3][:, :, ::-1].copy(), (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]


def blit_sprite(canvas: np.ndarray, sprite: Tuple[np.ndarray, np.ndarray], cx: int, cy: int, opacity: float = 1.0) -> None:
    if opacity <= 0.01:
        return
    bgr, alpha = sprite
    sh, sw = bgr.shape[:2]
    x0, y0 = cx - sw // 2, cy - sh // 2
    x1, y1 = x0 + sw, y0 + sh
    h, w = canvas.shape[:2]
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    a = alpha[sy0:sy1, sx0:sx1] * opacity
    roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    canvas[cy0:cy1, cx0:cx1] = np.clip(roi * (1.0 - a) + bgr[sy0:sy1, sx0:sx1].astype(np.float32) * a, 0, 255).astype(np.uint8)


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    color: Tuple[int, int, int]
    life: float
    max_life: float
    size: float


@dataclass
class Shockwave:
    x: float
    y: float
    radius: float
    max_radius: float
    color: Tuple[int, int, int]
    alpha: float


def initial_state(cfg: dict, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int]]]:
    """Deterministic initial ring of N bodies orbiting the central gravity core."""
    rng = np.random.default_rng(seed)
    n = int(cfg["physics"]["num_bodies"])
    cx = float(cfg["arena"]["cx"])
    cy = float(cfg["arena"]["cy"])
    gm_core = float(cfg["physics"]["gm_core"])
    base_r = float(cfg["physics"]["base_radius"])
    palette = [hex_to_bgr(c) for c in cfg["colors"]]

    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False) + rng.uniform(-0.04, 0.04, size=n)
    radii = rng.uniform(115.0, 405.0, size=n)
    x = cx + np.cos(angles) * radii
    y = cy + np.sin(angles) * radii

    # Orbital velocity around core with mild elliptical variation
    v_circ = np.sqrt(gm_core / radii) * rng.uniform(0.76, 1.18, size=n)
    v_rad = rng.uniform(-45.0, 45.0, size=n)
    # Mix prograde/mostly-prograde swirl
    vx = -np.sin(angles) * v_circ + np.cos(angles) * v_rad
    vy = np.cos(angles) * v_circ + np.sin(angles) * v_rad
    mass = np.ones(n, dtype=np.float64)
    rad = np.full(n, base_r, dtype=np.float64)
    # Assign 4 cosmic color families by quadrant
    cols = [palette[int((a % (2.0 * math.pi)) / (math.pi * 0.5)) % len(palette)] for a in angles]
    return x, y, vx, vy, mass, rad, cols


def step_nbody(
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    mass: np.ndarray,
    rad: np.ndarray,
    cols: List[Tuple[int, int, int]],
    trails: List[List[Tuple[float, float]]] | None,
    dt: float,
    cfg: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, int, int]], List[Tuple[float, float, int, Tuple[int, int, int]]]]:
    """One pure Newtonian N-body substep with wall/core bounce & momentum-conserving merges."""
    cx = float(cfg["arena"]["cx"])
    cy = float(cfg["arena"]["cy"])
    arena_r = float(cfg["arena"]["radius"])
    core_r = float(cfg["arena"]["core_radius"])
    gm_core = float(cfg["physics"]["gm_core"])
    gm_body = float(cfg["physics"]["gm_body"])
    soft2 = float(cfg["physics"]["softening"]) ** 2
    wall_rest = float(cfg["physics"]["wall_restitution"])
    core_rest = float(cfg["physics"]["core_restitution"])
    drag = float(cfg["physics"]["drag"])
    max_spd = float(cfg["physics"]["max_speed"])
    base_r = float(cfg["physics"]["base_radius"])
    max_r = float(cfg["physics"]["max_radius"])

    n = len(x)
    # 1. Core attraction
    dx_c = cx - x
    dy_c = cy - y
    d2_c = dx_c * dx_c + dy_c * dy_c + soft2
    inv_c = gm_core / (d2_c * np.sqrt(d2_c))
    ax = dx_c * inv_c
    ay = dy_c * inv_c

    # 2. Mutual N-body gravity (vectorized)
    if n > 1:
        rx = x[None, :] - x[:, None]
        ry = y[None, :] - y[:, None]
        d2 = rx * rx + ry * ry + soft2
        np.fill_diagonal(d2, 1e18)
        inv_d3 = gm_body / (d2 * np.sqrt(d2))
        np.fill_diagonal(inv_d3, 0.0)
        ax += np.sum(rx * inv_d3 * mass[None, :], axis=1)
        ay += np.sum(ry * inv_d3 * mass[None, :], axis=1)

    vx = (vx + ax * dt) * (1.0 - drag * dt)
    vy = (vy + ay * dt) * (1.0 - drag * dt)
    spd = np.hypot(vx, vy)
    over = spd > max_spd
    if np.any(over):
        vx[over] = vx[over] / spd[over] * max_spd
        vy[over] = vy[over] / spd[over] * max_spd

    x = x + vx * dt
    y = y + vy * dt

    # 3. Outer circular boundary & inner core bounce
    dx = x - cx
    dy = y - cy
    dist = np.hypot(dx, dy)
    safe_d = np.maximum(dist, 1e-6)
    nx = dx / safe_d
    ny = dy / safe_d

    out_mask = dist + rad > arena_r
    if np.any(out_mask):
        x[out_mask] = cx + nx[out_mask] * (arena_r - rad[out_mask] - 0.5)
        y[out_mask] = cy + ny[out_mask] * (arena_r - rad[out_mask] - 0.5)
        vn = vx[out_mask] * nx[out_mask] + vy[out_mask] * ny[out_mask]
        pos_vn = vn > 0.0
        idx_o = np.where(out_mask)[0][pos_vn]
        vx[idx_o] -= (1.0 + wall_rest) * vn[pos_vn] * nx[idx_o]
        vy[idx_o] -= (1.0 + wall_rest) * vn[pos_vn] * ny[idx_o]

    in_mask = dist - rad < core_r
    if np.any(in_mask):
        x[in_mask] = cx + nx[in_mask] * (core_r + rad[in_mask] + 0.5)
        y[in_mask] = cy + ny[in_mask] * (core_r + rad[in_mask] + 0.5)
        vn = vx[in_mask] * nx[in_mask] + vy[in_mask] * ny[in_mask]
        neg_vn = vn < 0.0
        idx_i = np.where(in_mask)[0][neg_vn]
        vx[idx_i] -= (1.0 + core_rest) * vn[neg_vn] * nx[idx_i]
        vy[idx_i] -= (1.0 + core_rest) * vn[neg_vn] * ny[idx_i]

    # 4. Momentum-conserving merges on physical overlap
    merges: List[Tuple[float, float, int, Tuple[int, int, int]]] = []
    if n > 1:
        alive = np.ones(n, dtype=bool)
        for i in range(n):
            if not alive[i]:
                continue
            for j in range(i + 1, n):
                if not alive[j]:
                    continue
                dd = math.hypot(x[j] - x[i], y[j] - y[i])
                if dd < rad[i] + rad[j]:
                    mi, mj = mass[i], mass[j]
                    mn = mi + mj
                    # Keep heavier body's color (tie -> i)
                    if mj > mi:
                        cols[i] = cols[j]
                        if trails is not None:
                            trails[i] = trails[j]
                    x[i] = (x[i] * mi + x[j] * mj) / mn
                    y[i] = (y[i] * mi + y[j] * mj) / mn
                    vx[i] = (vx[i] * mi + vx[j] * mj) / mn
                    vy[i] = (vy[i] * mi + vy[j] * mj) / mn
                    mass[i] = mn
                    rad[i] = min(max_r, base_r * math.sqrt(mn))
                    alive[j] = False
                    merges.append((float(x[i]), float(y[i]), int(mn), cols[i]))
        if not np.all(alive):
            idx_a = np.where(alive)[0]
            x = x[idx_a]
            y = y[idx_a]
            vx = vx[idx_a]
            vy = vy[idx_a]
            mass = mass[idx_a]
            rad = rad[idx_a]
            cols = [cols[k] for k in idx_a]
            if trails is not None:
                trails[:] = [trails[k] for k in idx_a]

    return x, y, vx, vy, mass, rad, cols, merges


def calibrate_seed(cfg: dict) -> Tuple[int, float, float]:
    """Find a deterministic seed where 60 bodies merge naturally down to 1 survivor in [min_dur, max_dur]."""
    fps = int(cfg["fps"])
    dt_frame = 1.0 / fps
    substeps = int(cfg["physics"]["substeps"])
    dt = dt_frame / substeps
    tail_sec = float(cfg["physics"]["celebrate_sec"]) + float(cfg["physics"]["reform_sec"])
    min_win_t = float(cfg["min_duration"]) - tail_sec
    max_win_t = float(cfg["max_duration"]) - tail_sec
    max_frames = int(math.ceil(max_win_t * fps)) + 1
    seed_base = int(cfg["seed"])

    for offset in range(180):
        seed = seed_base + offset
        x, y, vx, vy, mass, rad, cols = initial_state(cfg, seed)
        t_ten = None
        t_four = None
        t_two = None
        t_win = None
        for f_idx in range(1, max_frames + 1):
            t_frame = f_idx * dt_frame
            for si in range(substeps):
                t_sub = t_frame - dt_frame + si * dt
                x, y, vx, vy, mass, rad, cols, _ = step_nbody(x, y, vx, vy, mass, rad, cols, None, dt, cfg)
                nx_l = len(x)
                if nx_l <= 10 and t_ten is None:
                    t_ten = t_sub
                if nx_l <= 4 and t_four is None:
                    t_four = t_sub
                if nx_l == 2 and t_two is None:
                    t_two = t_sub
                if nx_l == 1:
                    t_win = t_sub
                    break
            if t_win is not None:
                break
        if t_win is not None and min_win_t <= t_win <= max_win_t:
            duel_len = (t_win - t_two) if t_two is not None else 0.0
            if (
                t_ten is not None and t_ten >= 14.0
                and t_four is not None and t_four >= 28.0
                and 4.0 <= duel_len <= 18.0
            ):
                return seed, t_win, duel_len

    raise RuntimeError(f"Seed calibration failed to find natural 60->1 merge in [{min_win_t:.1f}, {max_win_t:.1f}]s.")


def simulate(cfg: dict, seed: int) -> Tuple[List[dict], List[Tuple[str, float, float, float, int]], dict]:
    fps = int(cfg["fps"])
    dt_frame = 1.0 / fps
    substeps = int(cfg["physics"]["substeps"])
    dt = dt_frame / substeps
    cx = float(cfg["arena"]["cx"])
    cy = float(cfg["arena"]["cy"])
    n0 = int(cfg["physics"]["num_bodies"])
    cel_sec = float(cfg["physics"]["celebrate_sec"])
    ref_sec = float(cfg["physics"]["reform_sec"])
    scale_hz = cfg["audio"]["scale_hz"]

    ix, iy, ivx, ivy, imass, irad, icols = initial_state(cfg, seed)
    x, y, vx, vy, mass, rad, cols = ix.copy(), iy.copy(), ivx.copy(), ivy.copy(), imass.copy(), irad.copy(), list(icols)
    trails: List[List[Tuple[float, float]]] = [[] for _ in range(len(x))]

    particles: List[Particle] = []
    shockwaves: List[Shockwave] = []
    events: List[Tuple[str, float, float, float, int]] = []
    big_merges: List[Tuple[float, int, int]] = []
    rng_fx = np.random.default_rng(seed + 888)
    shake_mag = 0.0
    win_t: float | None = None
    frames: List[dict] = []

    frames.append({
        "bodies": [(float(x[k]), float(y[k]), float(rad[k]), int(mass[k]), cols[k], []) for k in range(len(x))],
        "particles": [],
        "shockwaves": [],
        "survivors": len(x),
        "max_mass": int(np.max(mass)),
        "shake": 0.0,
        "banner": None,
        "banner_alpha": 0.0,
        "core_pulse": 0.0,
    })

    f_idx = 0
    max_play = int(math.ceil(float(cfg["max_duration"]) * fps))
    core_pulse = 0.0
    while win_t is None and f_idx < max_play:
        f_idx += 1
        t_frame = f_idx * dt_frame
        for si in range(substeps):
            t_sub = t_frame - dt_frame + si * dt
            x, y, vx, vy, mass, rad, cols, merges = step_nbody(x, y, vx, vy, mass, rad, cols, trails, dt, cfg)
            for mx, my, mn, mcol in merges:
                pan = float(np.clip((mx - cx) / 420.0, -0.85, 0.85))
                # Heavier merges sound deeper and louder!
                note_idx = max(0, min(len(scale_hz) - 1, len(scale_hz) - 1 - int(math.sqrt(mn) * 1.4)))
                vel = min(1.0, 0.48 + mn / 55.0)
                if mn >= 10 or len(x) <= 3:
                    events.append(("shatter", t_sub, 0.92 + min(0.25, mn / 200.0), pan, note_idx))
                    shockwaves.append(Shockwave(mx, my, 14.0, 140.0 + mn * 3.0, lerp_color(mcol, (255, 255, 255), 0.35), 0.92))
                    shake_mag = max(shake_mag, 7.0 + mn * 0.22)
                    core_pulse = 1.0
                    big_merges.append((t_sub, mn, len(x)))
                else:
                    events.append(("bounce", t_sub, vel, pan, note_idx))
                    shockwaves.append(Shockwave(mx, my, 8.0, 75.0 + mn * 4.0, mcol, 0.72))
                    shake_mag = max(shake_mag, 3.0)
                n_sp = 24 if mn >= 15 else 8
                for _ in range(n_sp):
                    ang = float(rng_fx.uniform(0.0, 2.0 * math.pi))
                    sp = float(rng_fx.uniform(90.0, 380.0))
                    particles.append(Particle(mx, my, math.cos(ang) * sp, math.sin(ang) * sp,
                                              lerp_color(mcol, (255, 255, 255), 0.35), 0.0, 0.58, float(rng_fx.uniform(2.5, 5.8))))
            if len(x) == 1:
                win_t = t_sub
                shake_mag = 20.0
                shockwaves.append(Shockwave(float(x[0]), float(y[0]), 40.0, 760.0, (255, 225, 110), 1.0))
                shockwaves.append(Shockwave(cx, cy, 30.0, 700.0, cols[0], 0.95))
                events.append(("shatter", t_sub, 1.2, 0.0, 3))
                break

        for k in range(len(x)):
            trails[k].append((float(x[k]), float(y[k])))
            if len(trails[k]) > 18:
                trails[k].pop(0)
        particles = [
            Particle(p.x + p.vx * dt_frame, p.y + p.vy * dt_frame, p.vx * 0.94, p.vy * 0.94, p.color, p.life + dt_frame, p.max_life, p.size)
            for p in particles if p.life + dt_frame < p.max_life
        ]
        shockwaves = [
            Shockwave(sw.x, sw.y, sw.radius + (sw.max_radius - sw.radius) * 0.13, sw.max_radius, sw.color, sw.alpha * 0.91)
            for sw in shockwaves if sw.alpha > 0.04
        ]
        shake_mag *= 0.86
        core_pulse *= 0.88

        frames.append({
            "bodies": [(float(x[k]), float(y[k]), float(rad[k]), int(mass[k]), cols[k], list(trails[k])) for k in range(len(x))],
            "particles": [(p.x, p.y, p.color, p.size, 1.0 - p.life / p.max_life) for p in particles],
            "shockwaves": [(sw.x, sw.y, sw.radius, sw.color, sw.alpha) for sw in shockwaves],
            "survivors": len(x),
            "max_mass": int(np.max(mass)),
            "shake": shake_mag,
            "banner": None,
            "banner_alpha": 0.0,
            "core_pulse": core_pulse,
        })

    assert win_t is not None
    t_win_frame = len(frames) * dt_frame
    total_sec = max(float(cfg["min_duration"]), math.ceil((t_win_frame + cel_sec + ref_sec) * fps) / fps)
    total_frames = int(round(total_sec * fps))
    ref_frames = max(60, int(round(ref_sec * fps)))
    cel_frames = total_frames - len(frames) - ref_frames

    # Phase 2: Supernova celebration
    sx0, sy0 = float(x[0]), float(y[0])
    scol0 = cols[0]
    for ci in range(cel_frames):
        u_c = ci / max(1, cel_frames - 1)
        # Final survivor drifts smoothly toward center singularity for the Supernova
        ue = ease_in_out_cubic(min(1.0, u_c * 1.15))
        bx = sx0 * (1.0 - ue) + cx * ue
        by = sy0 * (1.0 - ue) + cy * ue
        particles = [
            Particle(p.x + p.vx * dt_frame, p.y + p.vy * dt_frame, p.vx * 0.94, p.vy * 0.94, p.color, p.life + dt_frame, p.max_life, p.size)
            for p in particles if p.life + dt_frame < p.max_life
        ]
        shockwaves = [
            Shockwave(sw.x, sw.y, sw.radius + (sw.max_radius - sw.radius) * 0.11, sw.max_radius, sw.color, sw.alpha * 0.93)
            for sw in shockwaves if sw.alpha > 0.03
        ]
        shake_mag *= 0.88
        b_alpha = min(1.0, u_c * 3.5) * (1.0 - max(0.0, (u_c - 0.72) / 0.28))
        frames.append({
            "bodies": [(bx, by, float(rad[0]) * (1.0 + 0.18 * math.sin(u_c * math.pi)), n0, scol0, [])],
            "particles": [(p.x, p.y, p.color, p.size, 1.0 - p.life / p.max_life) for p in particles],
            "shockwaves": [(sw.x, sw.y, sw.radius, sw.color, sw.alpha) for sw in shockwaves],
            "survivors": 1,
            "max_mass": n0,
            "shake": shake_mag,
            "banner": f"SUPERNOVA • x{n0}",
            "banner_alpha": b_alpha,
            "core_pulse": 1.0 - 0.3 * u_c,
        })

    # Phase 3: Seamless spiral dispersion back to exact Frame 0 minus 1-frame step!
    t_reform_start = len(frames) * dt_frame
    tx = ix - ivx * dt_frame
    ty = iy - ivy * dt_frame
    base_r = float(cfg["physics"]["base_radius"])
    for ri in range(ref_frames):
        u = ri / max(1, ref_frames - 1)
        ue = ease_in_out_cubic(u)
        swirl = (1.0 - ue) * 1.4
        cs, sn = math.cos(swirl), math.sin(swirl)
        bodies = []
        for k in range(n0):
            dx_k = (tx[k] - cx) * ue
            dy_k = (ty[k] - cy) * ue
            bx = cx + dx_k * cs - dy_k * sn
            by = cy + dx_k * sn + dy_k * cs
            # Snap strictly onto target near the end (swirl==0 at ue==1)
            br = max(2.5, base_r * (0.4 + 0.6 * ue))
            bodies.append((float(bx), float(by), br, 1, icols[k], []))

        frames.append({
            "bodies": bodies,
            "particles": [],
            "shockwaves": [],
            "survivors": 1 if u < 0.08 else n0,
            "max_mass": n0 if u < 0.08 else 1,
            "shake": 0.0,
            "banner": None,
            "banner_alpha": 0.0,
            "core_pulse": max(0.0, 0.7 * (1.0 - u)),
        })

    assert len(frames) == total_frames
    meta = {
        "total_frames": total_frames,
        "duration": total_sec,
        "win_t": win_t,
        "n0": n0,
        "big_merges": big_merges,
        "t_reform_start": t_reform_start,
        "cx": int(cx),
        "cy": int(cy),
        "arena_r": int(cfg["arena"]["radius"]),
        "core_r": int(cfg["arena"]["core_radius"]),
    }
    return frames, events, meta


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h, fps = int(cfg["width"]), int(cfg["height"]), int(cfg["fps"])

    print("[0/3] Calibrating honest 60-body Newtonian seed (60->1 natural merge >= 62s)...", flush=True)
    seed_win, cal_win_t, duel_len = calibrate_seed(cfg)
    print(f"      FOUND seed={seed_win} | 60->1 @ {cal_win_t:.2f}s | final duel={duel_len:.1f}s (in {time.time() - t0:.2f}s)", flush=True)

    print("[1/3] Simulating full N-body run + Supernova loop...", flush=True)
    t_sim = time.time()
    frames, events, meta = simulate(cfg, seed_win)
    assert abs(meta["win_t"] - cal_win_t) < 0.02, f"Calibration drift: sim={meta['win_t']:.3f} vs cal={cal_win_t:.3f}"
    print(f"      Done in {time.time() - t_sim:.2f}s | total={meta['duration']:.2f}s ({meta['total_frames']} frames) | "
          f"{len(events)} audio | {len(meta['big_merges'])} major merges", flush=True)
    for mt, mn, rem in meta["big_merges"][-6:]:
        print(f"      MERGE @ {mt:5.2f}s | mass x{mn:2d} | {rem} survivors left", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        print("[2/3] Synthesizing cosmic gravity audio (circular seamless reverb)...", flush=True)
        render_audio(
            events=events,
            duration=meta["duration"],
            scale_hz=cfg["audio"]["scale_hz"],
            t_climax=meta["win_t"],
            t_reform=meta["t_reform_start"],
            out_wav_path=wav_path,
            sr=int(cfg["audio"]["sample_rate"]),
            master_gain_db=float(cfg["audio"]["master_gain_db"]),
        )

        cx, cy = meta["cx"], meta["cy"]
        arena_r, core_r = meta["arena_r"], meta["core_r"]
        bg = build_background(w, h, cx, cy, cfg["bg"]["center"], cfg["bg"]["edge"])
        # Faint orbital guide rings & outer boundary ring
        for gr in (140, 240, 340):
            cv2.circle(bg, (cx, cy), gr, (24, 30, 52), 1, cv2.LINE_AA)
        cv2.circle(bg, (cx, cy), arena_r, (74, 92, 134), 3, cv2.LINE_AA)

        font_path = cfg["font_path"]
        font_big = ImageFont.truetype(font_path, 96)
        font_sub = ImageFont.truetype(font_path, 28)
        font_title = ImageFont.truetype(font_path, 44)
        font_banner = ImageFont.truetype(font_path, 68)
        font_mass = cv2.FONT_HERSHEY_SIMPLEX

        title_sp = make_text_sprite(cfg["title"], font_title, (240, 244, 255), (150, 175, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (150, 168, 208), None, glow_pad=8)
        banner_sp = make_text_sprite(f"SUPERNOVA • x{meta['n0']}", font_banner, (255, 255, 255), (255, 200, 85), glow_pad=22)
        surv_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        mass_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        def get_surv(sv: int) -> Tuple[np.ndarray, np.ndarray]:
            if sv not in surv_cache:
                gcol = (255, 205, 85) if sv <= 4 else (95, 220, 255)
                surv_cache[sv] = make_text_sprite(f"{sv}", font_big, (255, 255, 255), gcol, glow_pad=18)
            return surv_cache[sv]

        def get_mass_lbl(mm: int) -> Tuple[np.ndarray, np.ndarray]:
            if mm not in mass_cache:
                mass_cache[mm] = make_text_sprite(f"SURVIVORS  •  MAX MASS x{mm}", font_sub, (188, 205, 242), None, glow_pad=8)
            return mass_cache[mm]

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-t", f"{meta['duration']:.4f}",
            "-movflags", "+faststart",
            str(out_mp4),
        ]

        t_ren = time.time()
        print(f"[3/3] Rendering {len(frames)} frames -> {out_mp4} ...", flush=True)
        ffmpeg_log = Path(tmpdir) / "ffmpeg_err.log"
        bw, bh = w // 4, h // 4
        rng_sh = np.random.default_rng(777)

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None

            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)

                sh = float(st["shake"])
                ox = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                oy = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                fcx, fcy = cx + ox, cy + oy

                # 1. Central singularity core
                cp = float(st["core_pulse"])
                cr_halo = int(round(core_r + 12 + cp * 18))
                cv2.circle(glow, (fcx // 4, fcy // 4), max(4, cr_halo // 4 + 3), (220, 140, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (fcx, fcy), cr_halo, lerp_color((115, 70, 190), (255, 220, 150), cp), 2, cv2.LINE_AA)
                cv2.circle(frame, (fcx, fcy), core_r, (10, 10, 20), -1, cv2.LINE_AA)
                cv2.circle(frame, (fcx, fcy), core_r, lerp_color((195, 135, 255), (255, 245, 190), cp), 3, cv2.LINE_AA)

                # 2. Shockwaves
                for sw_x, sw_y, sw_r, sw_col, sw_a in st["shockwaves"]:
                    ip = (int(round(sw_x + ox)), int(round(sw_y + oy)))
                    cs = (int(sw_col[0] * sw_a), int(sw_col[1] * sw_a), int(sw_col[2] * sw_a))
                    cv2.circle(frame, ip, int(round(sw_r)), cs, 5, cv2.LINE_AA)
                    cv2.circle(glow, (ip[0] // 4, ip[1] // 4), max(1, int(round(sw_r / 4.0))), cs, 2, cv2.LINE_AA)

                # 3. Particles
                for px, py, pcol, psz, pa in st["particles"]:
                    if pa <= 0.03:
                        continue
                    ip = (int(round(px + ox)), int(round(py + oy)))
                    cp_col = (int(pcol[0] * pa), int(pcol[1] * pa), int(pcol[2] * pa))
                    cv2.circle(frame, ip, max(1, int(round(psz))), cp_col, -1, cv2.LINE_AA)

                # 4. Orbiting bodies + curved comet trails + mass labels on giants
                for bx, by, br, bm, bcol, trail in st["bodies"]:
                    if len(trail) >= 2:
                        tlen = len(trail)
                        for ti in range(1, tlen):
                            frac = ti / tlen
                            p1 = (int(round(trail[ti - 1][0] + ox)), int(round(trail[ti - 1][1] + oy)))
                            p2 = (int(round(trail[ti][0] + ox)), int(round(trail[ti][1] + oy)))
                            tc = (int(bcol[0] * frac * 0.62), int(bcol[1] * frac * 0.62), int(bcol[2] * frac * 0.62))
                            cv2.line(frame, p1, p2, tc, max(1, int(round(min(br, 18) * frac * 0.9))), cv2.LINE_AA)
                    ip = (int(round(bx + ox)), int(round(by + oy)))
                    ir = max(2, int(round(br)))
                    cv2.circle(frame, ip, ir + 2, (bcol[0] // 2, bcol[1] // 2, bcol[2] // 2), -1, cv2.LINE_AA)
                    cv2.circle(frame, ip, ir, bcol, -1, cv2.LINE_AA)
                    cv2.circle(frame, ip, max(2, ir // 2), lerp_color(bcol, (255, 255, 255), 0.72), -1, cv2.LINE_AA)
                    cv2.circle(glow, (ip[0] // 4, ip[1] // 4), max(2, ir // 3 + 2), bcol, -1, cv2.LINE_AA)

                # 5. Quarter-res Gaussian bloom
                blur = cv2.GaussianBlur(glow, (0, 0), 6.2)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # 5b. Crisp dark-outlined mass labels drawn AFTER bloom so they never wash out!
                for bx, by, br, bm, bcol, trail in st["bodies"]:
                    ir = max(2, int(round(br)))
                    if bm >= 3 and ir >= 12:
                        ip = (int(round(bx + ox)), int(round(by + oy)))
                        txt = f"x{bm}"
                        sc_f = 0.52 if ir < 24 else 0.72
                        tx = ip[0] - int(11 * sc_f * len(txt) * 0.6)
                        ty = ip[1] + int(8 * sc_f)
                        cv2.putText(frame, txt, (tx, ty), font_mass, sc_f, (10, 12, 22), 4, cv2.LINE_AA)
                        cv2.putText(frame, txt, (tx, ty), font_mass, sc_f, (255, 255, 255), 2, cv2.LINE_AA)

                # 6. Top counter + bottom title (Mobile Safe Zone)
                blit_sprite(frame, get_surv(int(st["survivors"])), w // 2, 232, 1.0)
                blit_sprite(frame, get_mass_lbl(int(st["max_mass"])), w // 2, 298, 0.90)
                if st["banner"] and st["banner_alpha"] > 0.02:
                    blit_sprite(frame, banner_sp, w // 2, cy - 110, float(st["banner_alpha"]))
                blit_sprite(frame, title_sp, w // 2, 1555, 0.94)
                blit_sprite(frame, sub_sp, w // 2, 1608, 0.78)

                proc.stdin.write(frame.tobytes())
                if (idx + 1) % 600 == 0 or idx == len(frames) - 1:
                    el = time.time() - t_ren
                    print(f"      Frame {idx + 1}/{len(frames)} ({(idx + 1) / max(el, 1e-4):.1f} fps render speed)", flush=True)

            proc.stdin.close()
            ret = proc.wait()

        if ret != 0:
            err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="replace") if ffmpeg_log.exists() else ""
            raise RuntimeError(f"FFmpeg failed ({ret}):\n{err_txt[-1200:]}")
        print(f"DONE in {time.time() - t0:.1f}s -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python gravity_slingshot.py <episode.json> <output.mp4>")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    render_video(cfg, Path(sys.argv[2]))


if __name__ == "__main__":
    main()

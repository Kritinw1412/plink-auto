"""Orbital Prism — 100% code-rendered 2D physics + musical synth + seamless loop MP4 exporter."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Allow running directly as `python engine/orbital_prism.py ...`
ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from audio_synth import render_audio  # noqa: E402


def hex_to_bgr(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def lerp_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def ease_out_expo(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 if t >= 1.0 else 1.0 - (2.0 ** (-10.0 * t))


@dataclass
class Orb:
    x: float
    y: float
    vx: float
    vy: float
    color: Tuple[int, int, int]
    trail: List[Tuple[float, float]] = field(default_factory=list)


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
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    is_climax: bool = False


@dataclass
class Shockwave:
    radius: float
    max_radius: float
    color: Tuple[int, int, int]
    alpha: float
    thickness: float


def build_background(w: int, h: int, cx: int, cy: int, center_hex: str, edge_hex: str) -> np.ndarray:
    """Pre-compute smooth radial vignette dark background."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - cx) / 580.0) ** 2 + ((yy - cy) / 780.0) ** 2)
    t = np.clip(dist, 0.0, 1.0) ** 1.35
    c_in = np.array(hex_to_bgr(center_hex), dtype=np.float32)
    c_out = np.array(hex_to_bgr(edge_hex), dtype=np.float32)
    bg = c_in[None, None, :] * (1.0 - t[:, :, None]) + c_out[None, None, :] * t[:, :, None]
    # Subtle star-like micro grain to prevent H.264 banding
    rng = np.random.default_rng(42)
    noise = rng.integers(-2, 3, size=(h, w, 1), dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return bg


def make_text_sprite(text: str, font: ImageFont.FreeTypeFont, color_rgb: Tuple[int, int, int],
                     glow_rgb: Tuple[int, int, int] | None = None, glow_pad: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Render crisp anti-aliased text to (BGR, alpha_float) arrays."""
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = max(1, bbox[2] - bbox[0])
    th = max(1, bbox[3] - bbox[1])
    img = Image.new("RGBA", (tw + glow_pad * 2, th + glow_pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pos = (glow_pad - bbox[0], glow_pad - bbox[1])
    if glow_rgb is not None:
        d.text(pos, text, font=font, fill=(*glow_rgb, 140))
    d.text(pos, text, font=font, fill=(*color_rgb, 255))
    arr = np.array(img, dtype=np.uint8)
    if glow_rgb is not None:
        # Soft glow behind main crisp text
        glow_layer = cv2.GaussianBlur(arr[:, :, :3], (0, 0), 7.5)
        glow_a = cv2.GaussianBlur(arr[:, :, 3], (0, 0), 7.5)
        fg_a = arr[:, :, 3].astype(np.float32) / 255.0
        ga = (glow_a.astype(np.float32) / 255.0) * 0.55
        out_a = np.clip(fg_a + ga * (1.0 - fg_a), 0.0, 1.0)
        out_rgb = np.zeros_like(arr[:, :, :3], dtype=np.float32)
        for c in range(3):
            out_rgb[:, :, c] = np.where(
                out_a > 1e-4,
                (arr[:, :, c].astype(np.float32) * fg_a + glow_layer[:, :, c].astype(np.float32) * ga * (1.0 - fg_a)) / np.maximum(out_a, 1e-4),
                0.0,
            )
        bgr = out_rgb[:, :, ::-1].clip(0, 255).astype(np.uint8)
        return bgr, out_a[:, :, None]
    bgr = arr[:, :, :3][:, :, ::-1].copy()
    alpha = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    return bgr, alpha


def blit_sprite(canvas: np.ndarray, sprite: Tuple[np.ndarray, np.ndarray], cx: int, cy: int, opacity: float = 1.0) -> None:
    if opacity <= 0.01:
        return
    bgr, alpha = sprite
    sh, sw = bgr.shape[:2]
    x0 = cx - sw // 2
    y0 = cy - sh // 2
    x1, y1 = x0 + sw, y0 + sh
    h, w = canvas.shape[:2]
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(w, x1), min(h, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    sx0, sy0 = cx0 - x0, cy0 - y0
    sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
    a = alpha[sy0:sy1, sx0:sx1] * opacity
    roi = canvas[cy0:cy1, cx0:cx1].astype(np.float32)
    canvas[cy0:cy1, cx0:cx1] = np.clip(roi * (1.0 - a) + bgr[sy0:sy1, sx0:sx1].astype(np.float32) * a, 0, 255).astype(np.uint8)


def calibrate_seed(cfg: dict) -> Tuple[int, float, float, List[float]]:
    """Find a deterministic (seed, fixed_door_width_px) where all 12 rings break naturally
    through fixed doorways with Ring 12 breaking inside climax_window. Zero cheats."""
    fps = int(cfg["fps"])
    dt_frame = 1.0 / fps
    substeps = int(cfg["physics"]["substeps"])
    dt = dt_frame / substeps

    cx = float(cfg["arena"]["cx"])
    cy = float(cfg["arena"]["cy"])
    n_rings = int(cfg["arena"]["num_rings"])
    r_in = float(cfg["arena"]["inner_radius"])
    r_out = float(cfg["arena"]["outer_radius"])
    radii = np.linspace(r_in, r_out, n_rings).tolist()

    gravity = float(cfg["physics"]["gravity"])
    restitution = float(cfg["physics"]["restitution"])
    min_speed = float(cfg["physics"]["min_speed"])
    max_speed = float(cfg["physics"]["max_speed"])
    orb_r = float(cfg["physics"]["orb_radius"])
    max_orbs = int(cfg["physics"]["max_orbs"])
    orbs_per_break = int(cfg["physics"]["orbs_per_break"])
    base_door = float(cfg["physics"]["door_width_px"])

    cw_lo, cw_hi = [float(x) for x in cfg["timeline"]["climax_window"]]
    fb_lo, fb_hi = [float(x) for x in cfg["timeline"].get("first_break_window", [1.5, 9.0])]
    max_t = cw_hi + 0.05
    max_steps = int(math.ceil(max_t / dt_frame))

    theta0 = [(-math.pi / 2.0) + (i * 0.55) for i in range(n_rings)]
    omega = [((1 if i % 2 == 0 else -1) * (0.58 + 0.045 * i)) for i in range(n_rings)]
    ox0 = cx + float(cfg["physics"]["init_orb_offset"][0])
    oy0 = cy + float(cfg["physics"]["init_orb_offset"][1])
    vx0 = float(cfg["physics"]["init_orb_vel"][0])
    vy0 = float(cfg["physics"]["init_orb_vel"][1])
    seed_base = int(cfg["seed"])

    # Candidate fixed door widths (kept constant across the entire episode!)
    door_candidates = [base_door, base_door - 4.0, base_door + 4.0, base_door - 8.0, base_door + 8.0,
                       base_door - 12.0, base_door + 12.0, base_door + 16.0, base_door + 22.0]
    door_candidates = [d for d in door_candidates if 32.0 <= d <= 90.0]

    for door_px in door_candidates:
        gap_half = [(door_px * 0.5) / rr for rr in radii]
        for offset in range(300):
            seed = seed_base + offset
            rng = np.random.default_rng(seed)
            theta = list(theta0)
            active_ring = 0
            orbs_x = [ox0]
            orbs_y = [oy0]
            orbs_vx = [vx0]
            orbs_vy = [vy0]
            break_times: List[float] = []
            aborted = False

            for f_idx in range(1, max_steps + 1):
                t_frame = f_idx * dt_frame
                for si in range(substeps):
                    t_sub = t_frame - dt_frame + si * dt
                    for i in range(active_ring, n_rings):
                        theta[i] = wrap_angle(theta[i] + omega[i] * dt)

                    rr = radii[active_ring]
                    gh = gap_half[active_ring]
                    th_a = theta[active_ring]
                    n_orbs = len(orbs_x)
                    broke_this_sub = False

                    for oi in range(n_orbs):
                        vy = orbs_vy[oi] + gravity * dt
                        x = orbs_x[oi] + orbs_vx[oi] * dt
                        y = orbs_y[oi] + vy * dt
                        vx = orbs_vx[oi]

                        dx = x - cx
                        dy = y - cy
                        dist = math.hypot(dx, dy)
                        if dist + orb_r >= rr and dist > 1e-4:
                            ang = math.atan2(dy, dx)
                            ang_diff = abs(wrap_angle(ang - th_a))
                            if ang_diff < gh:
                                # Keep position/velocity update identical to simulate()!
                                orbs_x[oi] = x
                                orbs_y[oi] = y
                                orbs_vx[oi] = vx
                                orbs_vy[oi] = vy
                                # GENUINE GAP ESCAPE
                                break_times.append(t_sub)
                                if active_ring == 0 and not (fb_lo <= t_sub <= fb_hi):
                                    aborted = True
                                    break
                                if active_ring < n_rings - 1:
                                    # Consume same RNG calls as simulate() for exact determinism!
                                    for _s in range(48):
                                        rng.uniform(-0.08, 0.08)
                                        rng.uniform(110.0, 420.0)
                                        rng.uniform(-40, 40)
                                        rng.uniform(-40, 40)
                                        rng.uniform(0.0, 0.55)
                                        rng.uniform(0.65, 1.35)
                                        rng.uniform(2.5, 6.2)
                                    for _k in range(orbs_per_break):
                                        if len(orbs_x) >= max_orbs:
                                            break
                                        sa = ang + math.pi + float(rng.uniform(-0.7, 0.7))
                                        sr_spawn = min(rr * 0.45, 95.0)
                                        spd = float(rng.uniform(320.0, 480.0))
                                        orbs_x.append(cx + math.cos(sa) * sr_spawn * 0.4)
                                        orbs_y.append(cy + math.sin(sa) * sr_spawn * 0.4)
                                        orbs_vx.append(math.cos(sa) * spd)
                                        orbs_vy.append(math.sin(sa) * spd - 90.0)
                                active_ring += 1
                                broke_this_sub = True
                                break
                            else:
                                # Solid wall bounce (identical RNG calls as simulate)
                                nx, ny = dx / dist, dy / dist
                                x = cx + nx * (rr - orb_r - 0.3)
                                y = cy + ny * (rr - orb_r - 0.3)
                                vn = vx * nx + vy * ny
                                if vn > 0.0:
                                    vx -= (1.0 + restitution) * vn * nx
                                    vy -= (1.0 + restitution) * vn * ny
                                    tx, ty = -ny, nx
                                    vx += tx * float(rng.uniform(-18.0, 18.0))
                                    vy += ty * float(rng.uniform(-18.0, 18.0))
                                    spd = math.hypot(vx, vy)
                                    if spd < min_speed:
                                        s = min_speed / max(spd, 1e-4)
                                        vx *= s
                                        vy *= s
                                    elif spd > max_speed:
                                        s = max_speed / spd
                                        vx *= s
                                        vy *= s

                        orbs_x[oi] = x
                        orbs_y[oi] = y
                        orbs_vx[oi] = vx
                        orbs_vy[oi] = vy

                    if aborted:
                        break
                    if broke_this_sub and active_ring >= n_rings:
                        break
                if aborted or active_ring >= n_rings:
                    break

            if not aborted and len(break_times) == n_rings:
                t12 = break_times[-1]
                if cw_lo <= t12 <= cw_hi:
                    return seed, door_px, t12, break_times

    raise RuntimeError(
        f"Seed calibration failed to find natural 12-ring escape in [{cw_lo}, {cw_hi}]s. "
        f"Try adjusting door_width_px or orbs_per_break."
    )


def simulate(cfg: dict, seed: int, door_px: float, t_climax: float) -> Tuple[List[dict], List[Tuple[str, float, float, float, int]], dict]:
    """Run deterministic 100%-honest physics simulation & record frame states + audio events."""
    fps = int(cfg["fps"])
    duration = float(cfg["duration"])
    num_frames = int(round(duration * fps))
    dt_frame = 1.0 / fps
    substeps = int(cfg["physics"]["substeps"])
    dt = dt_frame / substeps

    cx = float(cfg["arena"]["cx"])
    cy = float(cfg["arena"]["cy"])
    n_rings = int(cfg["arena"]["num_rings"])
    r_in = float(cfg["arena"]["inner_radius"])
    r_out = float(cfg["arena"]["outer_radius"])
    radii = np.linspace(r_in, r_out, n_rings).tolist()
    gap_half = [(door_px * 0.5) / rr for rr in radii]

    palette = [hex_to_bgr(c) for c in cfg["palette"]]
    gravity = float(cfg["physics"]["gravity"])
    restitution = float(cfg["physics"]["restitution"])
    min_speed = float(cfg["physics"]["min_speed"])
    max_speed = float(cfg["physics"]["max_speed"])
    orb_r = float(cfg["physics"]["orb_radius"])
    max_orbs = int(cfg["physics"]["max_orbs"])
    orbs_per_break = int(cfg["physics"]["orbs_per_break"])

    t_reform = t_climax + float(cfg["timeline"].get("reform_delay", 1.05))
    rng = np.random.default_rng(seed)

    # Deterministic initial ring angles & alternating angular velocities
    theta0 = [(-math.pi / 2.0) + (i * 0.55) for i in range(n_rings)]
    omega = [((1 if i % 2 == 0 else -1) * (0.58 + 0.045 * i)) for i in range(n_rings)]
    theta = list(theta0)
    intact = [True] * n_rings
    break_audit: List[Tuple[int, float, float, float, float, float]] = []

    # Exact Frame-0 primary orb state
    ox0 = cx + float(cfg["physics"]["init_orb_offset"][0])
    oy0 = cy + float(cfg["physics"]["init_orb_offset"][1])
    vx0 = float(cfg["physics"]["init_orb_vel"][0])
    vy0 = float(cfg["physics"]["init_orb_vel"][1])

    orbs: List[Orb] = [Orb(ox0, oy0, vx0, vy0, (255, 255, 255), [])]
    particles: List[Particle] = []
    shockwaves: List[Shockwave] = []
    events: List[Tuple[str, float, float, float, int]] = []

    shake_mag = 0.0
    broken_count = 0
    climax_triggered = False
    climax_snapshot_orbs: List[Tuple[float, float, Tuple[int, int, int]]] = []
    climax_snapshot_particles: List[Particle] = []
    reform_p_start: List[Tuple[float, float, float, float, Tuple[int, int, int], float]] | None = None
    ring_last_hit_flash = [0.0] * n_rings

    frames: List[dict] = []

    def break_ring(idx: int, t_now: float, break_angle: float, ang_diff: float) -> None:
        nonlocal broken_count, shake_mag
        if not intact[idx]:
            return
        # STRICT HONESTY ASSERTION: every ring breaks ONLY inside its fixed open doorway!
        assert ang_diff < gap_half[idx], (
            f"Illegal wall break on ring {idx + 1}: ang_diff={ang_diff:.4f} >= gap_half={gap_half[idx]:.4f}"
        )
        break_audit.append((idx + 1, t_now, math.degrees(break_angle), math.degrees(theta[idx]),
                            math.degrees(ang_diff), math.degrees(gap_half[idx])))
        intact[idx] = False
        broken_count += 1
        color = palette[idx % len(palette)]
        ring_r = radii[idx]

        # Crystal shards along ring circumference
        n_shards = 48 if idx < n_rings - 1 else 0
        for s in range(n_shards):
            a = (2.0 * math.pi * s) / n_shards + float(rng.uniform(-0.08, 0.08))
            spd = float(rng.uniform(110.0, 420.0))
            px = cx + math.cos(a) * ring_r
            py = cy + math.sin(a) * ring_r
            vx = math.cos(a) * spd + float(rng.uniform(-40, 40))
            vy = math.sin(a) * spd + float(rng.uniform(-40, 40))
            particles.append(
                Particle(px, py, vx, vy, lerp_color(color, (255, 255, 255), float(rng.uniform(0.0, 0.55))),
                         life=0.0, max_life=float(rng.uniform(0.65, 1.35)),
                         size=float(rng.uniform(2.5, 6.2)))
            )

        shockwaves.append(Shockwave(ring_r, ring_r + 125.0, color, 0.92, 6.0))
        shake_mag = max(shake_mag, 7.5 + idx * 0.55)
        pan = float(np.clip(math.cos(break_angle), -0.85, 0.85))
        events.append(("shatter", t_now, 0.88 + 0.025 * idx, pan, idx))

        # Spawn additional orbs near center/inner ring so action escalates richly
        if idx < n_rings - 1:
            for k in range(orbs_per_break):
                if len(orbs) >= max_orbs:
                    break
                sa = break_angle + math.pi + float(rng.uniform(-0.7, 0.7))
                sr_spawn = min(ring_r * 0.45, 95.0)
                spd = float(rng.uniform(320.0, 480.0))
                orbs.append(
                    Orb(
                        cx + math.cos(sa) * sr_spawn * 0.4,
                        cy + math.sin(sa) * sr_spawn * 0.4,
                        math.cos(sa) * spd,
                        math.sin(sa) * spd - 90.0,
                        lerp_color(color, (255, 255, 255), 0.28),
                        [],
                    )
                )

    def trigger_climax(t_now: float) -> None:
        nonlocal climax_triggered, shake_mag, climax_snapshot_particles, climax_snapshot_orbs
        if climax_triggered:
            return
        climax_triggered = True
        # Break any remaining intact rings
        for j in range(n_rings):
            if intact[j]:
                intact[j] = False
        broken_count_local = n_rings  # noqa: F841
        shake_mag = 22.0
        shockwaves.append(Shockwave(radii[-1], 760.0, (255, 240, 140), 1.0, 12.0))
        shockwaves.append(Shockwave(radii[-1] * 0.65, 680.0, (255, 160, 230), 0.9, 8.0))
        events.append(("shatter", t_now, 1.15, 0.0, n_rings - 1))

        # Save orb snapshot for smooth spiral convergence
        climax_snapshot_orbs = [(o.x, o.y, o.color) for o in orbs]

        # Generate 360 neon-gold particles anchored to the 12 exact initial rings!
        new_p: List[Particle] = []
        n_total = 360
        for p_idx in range(n_total):
            ring_i = p_idx % n_rings
            ring_r = radii[ring_i]
            # Anchor evenly around the intact part of ring_i at theta0[ring_i]
            frac = (p_idx // n_rings) / (n_total // n_rings)
            gap_a = theta0[ring_i]
            ang_span = 2.0 * math.pi - 2.0 * gap_half[ring_i]
            a_anchor = gap_a + gap_half[ring_i] + frac * ang_span
            ax = cx + math.cos(a_anchor) * ring_r
            ay = cy + math.sin(a_anchor) * ring_r

            # Launch from outer ring burst
            a_burst = a_anchor + float(rng.uniform(-0.35, 0.35))
            r_start = radii[-1] * float(rng.uniform(0.75, 1.02))
            sx = cx + math.cos(a_burst) * r_start
            sy = cy + math.sin(a_burst) * r_start
            spd = float(rng.uniform(180.0, 620.0))
            col = lerp_color(palette[ring_i], (255, 250, 210), float(rng.uniform(0.15, 0.7)))
            p_obj = Particle(
                sx, sy,
                math.cos(a_burst) * spd,
                math.sin(a_burst) * spd,
                col,
                life=0.0,
                max_life=duration - t_now,
                size=float(rng.uniform(3.0, 6.8)),
                anchor_x=ax,
                anchor_y=ay,
                is_climax=True,
            )
            new_p.append(p_obj)
        particles.extend(new_p)
        climax_snapshot_particles = new_p

    # Note: Frame 0 is recorded BEFORE stepping, so Frame 0 = exact deterministic initial state!
    for f_idx in range(num_frames):
        t_frame = f_idx * dt_frame

        if not climax_triggered:
            if f_idx > 0:
                for si in range(substeps):
                    t_sub = t_frame - dt_frame + si * dt
                    active_ring = next((i for i in range(n_rings) if intact[i]), None)
                    # Rotate intact rings
                    for i in range(n_rings):
                        if intact[i]:
                            theta[i] = wrap_angle(theta[i] + omega[i] * dt)

                    if active_ring is None:
                        continue

                    rr = radii[active_ring]
                    gh = gap_half[active_ring]
                    th_a = theta[active_ring]
                    broke_this_sub = False

                    # Update orbs & strictly check gap vs solid wall (ZERO cheats!)
                    for oi, orb in enumerate(orbs):
                        orb.vy += gravity * dt
                        orb.x += orb.vx * dt
                        orb.y += orb.vy * dt

                        dx = orb.x - cx
                        dy = orb.y - cy
                        dist = math.hypot(dx, dy)
                        if dist + orb_r >= rr and dist > 1e-4:
                            ang = math.atan2(dy, dx)
                            ang_diff = abs(wrap_angle(ang - th_a))
                            if ang_diff < gh:
                                # GENUINE GAP ESCAPE — breaks immediately on EVERY ring!
                                break_ring(active_ring, t_sub, ang, ang_diff)
                                broke_this_sub = True
                                if active_ring == n_rings - 1:
                                    trigger_climax(t_sub)
                                break
                            else:
                                # Solid wall elastic bounce (NEVER breaks on solid wall!)
                                nx, ny = dx / dist, dy / dist
                                orb.x = cx + nx * (rr - orb_r - 0.3)
                                orb.y = cy + ny * (rr - orb_r - 0.3)
                                vn = orb.vx * nx + orb.vy * ny
                                if vn > 0.0:
                                    orb.vx -= (1.0 + restitution) * vn * nx
                                    orb.vy -= (1.0 + restitution) * vn * ny
                                    tx, ty = -ny, nx
                                    orb.vx += tx * float(rng.uniform(-18.0, 18.0))
                                    orb.vy += ty * float(rng.uniform(-18.0, 18.0))

                                    spd = math.hypot(orb.vx, orb.vy)
                                    if spd < min_speed:
                                        s = min_speed / max(spd, 1e-4)
                                        orb.vx *= s
                                        orb.vy *= s
                                    elif spd > max_speed:
                                        s = max_speed / spd
                                        orb.vx *= s
                                        orb.vy *= s

                                    ring_last_hit_flash[active_ring] = 1.0
                                    note_idx = (active_ring + int((ang + math.pi) / (2.0 * math.pi) * 6)) % len(cfg["audio"]["scale_hz"])
                                    vel_norm = min(1.0, max(0.3, spd / 850.0))
                                    pan = float(np.clip(nx * 0.8, -0.85, 0.85))
                                    events.append(("bounce", t_sub, vel_norm, pan, note_idx))

                    # Update regular particles
                    alive_p: List[Particle] = []
                    for p in particles:
                        p.life += dt
                        if p.life < p.max_life:
                            p.vy += gravity * 0.32 * dt
                            p.vx *= 0.992
                            p.vy *= 0.992
                            p.x += p.vx * dt
                            p.y += p.vy * dt
                            alive_p.append(p)
                    particles = alive_p

                    if broke_this_sub and climax_triggered:
                        break

                # Update orb trails & ring flashes & shockwaves
                for orb in orbs:
                    orb.trail.append((orb.x, orb.y))
                    if len(orb.trail) > 18:
                        orb.trail.pop(0)

                for i in range(n_rings):
                    ring_last_hit_flash[i] = max(0.0, ring_last_hit_flash[i] - dt_frame * 5.2)

                shockwaves = [
                    Shockwave(sw.radius + (sw.max_radius - sw.radius) * 0.14, sw.max_radius,
                              sw.color, sw.alpha * 0.90, max(1.0, sw.thickness * 0.95))
                    for sw in shockwaves if sw.alpha > 0.04
                ]
                shake_mag *= 0.86

            frames.append({
                "mode": "play",
                "t": t_frame,
                "rings_intact": list(intact),
                "ring_theta": list(theta),
                "ring_alpha": [1.0 if intact[i] else 0.0 for i in range(n_rings)],
                "ring_flash": list(ring_last_hit_flash),
                "ring_gap": list(gap_half),
                "orbs": [(o.x, o.y, o.color, list(o.trail)) for o in orbs],
                "particles": [(p.x, p.y, p.color, p.size, 1.0 - p.life / p.max_life) for p in particles],
                "shockwaves": [(sw.radius, sw.color, sw.alpha, sw.thickness) for sw in shockwaves],
                "shake": shake_mag,
                "broken_count": broken_count,
                "orb_count": len(orbs),
                "ui_opacity": 1.0,
                "progress": min(1.0, t_frame / t_climax),
            })

        elif t_frame < t_reform:
            # CLIMAX BURST (59.15s -> 60.25s)
            if not climax_triggered:
                trigger_climax(t_frame)

            for p in particles:
                p.life += dt_frame
                if p.is_climax:
                    # Drag + slight gentle swirl
                    p.vx *= 0.945
                    p.vy *= 0.945
                    dx, dy = p.x - cx, p.y - cy
                    p.x += (p.vx - dy * 0.65) * dt_frame
                    p.y += (p.vy + dx * 0.65) * dt_frame
                else:
                    p.vx *= 0.92
                    p.vy *= 0.92
                    p.x += p.vx * dt_frame
                    p.y += p.vy * dt_frame

            shockwaves = [
                Shockwave(sw.radius + (sw.max_radius - sw.radius) * 0.11, sw.max_radius,
                          sw.color, sw.alpha * 0.93, max(1.0, sw.thickness * 0.96))
                for sw in shockwaves if sw.alpha > 0.03
            ]
            shake_mag *= 0.88

            u_c = (t_frame - t_climax) / max(0.01, t_reform - t_climax)
            frames.append({
                "mode": "climax",
                "t": t_frame,
                "rings_intact": [False] * n_rings,
                "ring_theta": list(theta0),
                "ring_alpha": [0.0] * n_rings,
                "ring_flash": [0.0] * n_rings,
                "ring_gap": list(gap_half),
                "orbs": [],
                "particles": [(p.x, p.y, p.color, p.size, max(0.15, 1.0 - 0.35 * u_c)) for p in particles],
                "shockwaves": [(sw.radius, sw.color, sw.alpha, sw.thickness) for sw in shockwaves],
                "shake": shake_mag,
                "broken_count": n_rings,
                "orb_count": len(climax_snapshot_orbs),
                "ui_opacity": max(0.0, 1.0 - u_c * 1.4),
                "progress": 1.0,
            })

        else:
            # SEAMLESS LOOP REFORM (60.25s -> 62.00s, ending at frame 3719)
            # Frame 3719 MUST land exactly 1 frame BEFORE Frame 0 in both position & velocity!
            if reform_p_start is None:
                # Capture particle burst positions once at start of reform
                reform_p_start = [(p.x, p.y, p.anchor_x, p.anchor_y, p.color, p.size) for p in climax_snapshot_particles]
            u_raw = (t_frame - t_reform) / max(0.01, (num_frames - 1) * dt_frame - t_reform)
            u_raw = max(0.0, min(1.0, u_raw))
            ue = ease_in_out_cubic(u_raw)

            # Rings fade/spiral cleanly back into EXACT theta0[i] - omega[i]*dt_frame at u_raw=1.0
            ring_alpha = [max(0.0, min(1.0, (u_raw - 0.25) / 0.68)) for _ in range(n_rings)]
            ring_alpha = [ease_out_expo(a) for a in ring_alpha]
            ring_theta_cur = [
                theta0[i] - omega[i] * dt_frame + (1.0 - ue) * ((1 if i % 2 == 0 else -1) * 0.95)
                for i in range(n_rings)
            ]
            # At u_raw == 1.0 (frame 3719), ring_alpha == 1.0, ring_theta == theta0[i] - omega[i]*dt_frame
            # so stepping 1 frame enters frame 0 at EXACT theta0[i]!

            # Particles swirl smoothly onto their ring anchor positions and fade cleanly into the rings
            p_draw = []
            swirl_ang = (1.0 - ue) * 1.15
            cos_s, sin_s = math.cos(swirl_ang), math.sin(swirl_ang)
            p_alpha = max(0.0, 1.0 - max(0.0, (u_raw - 0.68) / 0.32))
            if p_alpha > 0.01:
                for sx, sy, ax, ay, col, sz in reform_p_start:
                    # Mix start and anchor with fading swirl offset
                    lx = sx * (1.0 - ue) + ax * ue
                    ly = sy * (1.0 - ue) + ay * ue
                    dx, dy = lx - cx, ly - cy
                    rx = cx + (dx * cos_s - dy * sin_s)
                    ry = cy + (dx * sin_s + dy * cos_s)
                    # Snap strictly onto anchor without swirl near the end
                    blend = min(1.0, max(0.0, (u_raw - 0.55) / 0.45))
                    fx = rx * (1.0 - blend) + ax * blend
                    fy = ry * (1.0 - blend) + ay * blend
                    p_draw.append((fx, fy, col, sz * (1.0 - 0.45 * ue), p_alpha))

            # Primary orb converges along cubic path arriving at (ox0 - vx0*dt_frame, oy0 - vy0*dt_frame)
            # so frame 3719 -> frame 0 continues seamlessly with exact position & velocity!
            target_ox = ox0 - vx0 * dt_frame
            target_oy = oy0 - vy0 * dt_frame
            orb_u = max(0.0, min(1.0, (u_raw - 0.35) / 0.65))
            orb_e = ease_in_out_cubic(orb_u)
            orb_alpha = min(1.0, orb_u * 2.2)
            o_x = cx * (1.0 - orb_e) + target_ox * orb_e
            o_y = (cy + 36.0) * (1.0 - orb_e) + target_oy * orb_e
            orb_col = lerp_color((255, 240, 160), (255, 255, 255), orb_e)
            # Keep empty trail on frame 3719 to match frame 0 cleanly
            orbs_draw = [(o_x, o_y, orb_col, [])] if orb_alpha > 0.05 else []

            # UI smoothly fades back in showing exact initial state (0/12, 1 ORB)
            ui_op = max(0.0, min(1.0, (u_raw - 0.55) / 0.40))
            progress_cur = 1.0 - ue

            frames.append({
                "mode": "reform",
                "t": t_frame,
                "rings_intact": [True] * n_rings,
                "ring_theta": ring_theta_cur,
                "ring_alpha": ring_alpha,
                "ring_flash": [0.0] * n_rings,
                "ring_gap": list(gap_half),
                "orbs": orbs_draw,
                "particles": p_draw,
                "shockwaves": [],
                "shake": 0.0,
                "broken_count": 0,
                "orb_count": 1,
                "ui_opacity": ui_op,
                "progress": progress_cur,
                "orb_scale": 0.3 + 0.7 * ease_out_expo(orb_u) if orb_alpha > 0 else 0.0,
            })

    meta = {
        "radii": radii,
        "palette": palette,
        "num_frames": num_frames,
        "cx": cx,
        "cy": cy,
        "n_rings": n_rings,
        "ring_thickness": int(cfg["arena"]["ring_thickness"]),
        "outer_tick_radius": float(cfg["arena"]["outer_tick_radius"]),
        "num_ticks": int(cfg["arena"]["num_ticks"]),
        "orb_r": orb_r,
        "t_climax": t_climax,
        "t_reform": t_reform,
        "break_audit": break_audit,
        "seed_used": seed,
        "door_px_used": door_px,
    }
    return frames, events, meta


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w = int(cfg["width"])
    h = int(cfg["height"])
    fps = int(cfg["fps"])
    duration = float(cfg["duration"])

    print("[0/3] Calibrating pure-physics seed (fixed doorways, ZERO cheats)...", flush=True)
    seed_win, door_px_win, t_climax, cal_breaks = calibrate_seed(cfg)
    print(f"      FOUND seed={seed_win} | fixed door={door_px_win:.1f}px | ring12={t_climax:.2f}s (in {time.time() - t0:.2f}s)", flush=True)

    print(f"[1/3] Simulating physics ({int(duration * fps)} frames @ {fps} FPS)...", flush=True)
    t_sim = time.time()
    frames, events, meta = simulate(cfg, seed_win, door_px_win, t_climax)
    print(f"      Done in {time.time() - t_sim:.2f}s | {len(events)} audio events | {len(meta['break_audit'])}/12 verified gap breaks", flush=True)
    for rnum, bt, oang, gang, diff_d, gh_d in meta["break_audit"]:
        print(f"      Ring {rnum:2d} @ {bt:5.2f}s | orb={oang:6.1f} deg | gap={gang:6.1f} deg | diff={diff_d:4.1f} < {gh_d:4.1f} deg OK", flush=True)
    assert len(meta["break_audit"]) == meta["n_rings"], "Not all rings broke naturally!"
    assert abs(meta["break_audit"][-1][1] - meta["t_climax"]) < 0.02, (
        f"Calibration drift: sim ring12={meta['break_audit'][-1][1]:.3f}s vs cal={meta['t_climax']:.3f}s"
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        t_aud = time.time()
        print("[2/3] Synthesizing procedural musical audio (circular seamless reverb)...", flush=True)
        render_audio(
            events=events,
            duration=duration,
            scale_hz=cfg["audio"]["scale_hz"],
            t_climax=float(meta["t_climax"]),
            t_reform=float(meta["t_reform"]),
            out_wav_path=wav_path,
            sr=int(cfg["audio"]["sample_rate"]),
            master_gain_db=float(cfg["audio"]["master_gain_db"]),
        )
        print(f"      Done in {time.time() - t_aud:.2f}s", flush=True)

        # Prepare renderer assets
        cx, cy = int(meta["cx"]), int(meta["cy"])
        radii = meta["radii"]
        palette = meta["palette"]
        n_rings = meta["n_rings"]
        ring_th = meta["ring_thickness"]
        tick_r = meta["outer_tick_radius"]
        n_ticks = meta["num_ticks"]
        orb_r = int(round(meta["orb_r"]))

        bg = build_background(w, h, cx, cy, cfg["bg"]["center"], cfg["bg"]["edge"])

        # Precompute tick unit vectors
        tick_cos = [math.cos(2.0 * math.pi * k / n_ticks - math.pi / 2.0) for k in range(n_ticks)]
        tick_sin = [math.sin(2.0 * math.pi * k / n_ticks - math.pi / 2.0) for k in range(n_ticks)]

        # Load fonts and cache text sprites
        font_path = cfg["font_path"]
        font_big = ImageFont.truetype(font_path, 128)
        font_sub = ImageFont.truetype(font_path, 30)
        font_tag = ImageFont.truetype(font_path, 26)
        font_title = ImageFont.truetype(font_path, 38)

        title_sprite = make_text_sprite(cfg["title"], font_title, (235, 240, 255), (80, 180, 255), glow_pad=14)
        subtitle_sprite = make_text_sprite(cfg["subtitle"], font_tag, (130, 145, 185), None, glow_pad=8)
        ring_label_sprite = make_text_sprite("RINGS CLEARED", font_sub, (150, 165, 200), None, glow_pad=8)

        count_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        orb_label_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        def get_count_sprite(cnt: int) -> Tuple[np.ndarray, np.ndarray]:
            if cnt not in count_cache:
                col_bgr = lerp_color((255, 255, 255), palette[min(cnt, n_rings - 1)], 0.35 if cnt > 0 else 0.0)
                col_rgb = (col_bgr[2], col_bgr[1], col_bgr[0])
                glow_rgb = col_rgb if cnt > 0 else (160, 220, 255)
                count_cache[cnt] = make_text_sprite(f"{cnt}/{n_rings}", font_big, (255, 255, 255), glow_rgb, glow_pad=22)
            return count_cache[cnt]

        def get_orb_label(oc: int) -> Tuple[np.ndarray, np.ndarray]:
            if oc not in orb_label_cache:
                txt = "1 ORB" if oc == 1 else f"{oc} ORBS"
                orb_label_cache[oc] = make_text_sprite(txt, font_sub, (205, 220, 255), None, glow_pad=8)
            return orb_label_cache[oc]

        # Open FFmpeg direct pipe
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}",
            "-r", str(fps),
            "-i", "-",
            "-i", str(wav_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-ar", "48000",
            "-t", f"{duration:.3f}",
            "-movflags", "+faststart",
            str(out_mp4),
        ]

        t_ren = time.time()
        print(f"[3/3] Rendering {len(frames)} frames -> {out_mp4} ...", flush=True)
        ffmpeg_log = Path(tmpdir) / "ffmpeg_err.log"
        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None

            bw, bh = w // 4, h // 4
            rng_sh = np.random.default_rng(999)

            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)

                # Screen shake offset
                sh = float(st["shake"])
                if sh > 0.35:
                    ox = int(round(rng_sh.uniform(-sh, sh)))
                    oy = int(round(rng_sh.uniform(-sh, sh)))
                else:
                    ox, oy = 0, 0
                fcx, fcy = cx + ox, cy + oy

                # 1. Outer progress tick ring removed (keep clean spoiler-free look)

                # 2. Concentric rotating rings with crisp gaps
                for i in range(n_rings):
                    alpha_i = float(st["ring_alpha"][i])
                    if alpha_i <= 0.02:
                        continue
                    rr = int(round(radii[i]))
                    gap_deg = math.degrees(st["ring_gap"][i])
                    gap_center_deg = math.degrees(st["ring_theta"][i])
                    start_deg = gap_center_deg + gap_deg
                    end_deg = gap_center_deg + 360.0 - gap_deg
                    base_col = palette[i % len(palette)]
                    flash_i = float(st["ring_flash"][i])
                    col = lerp_color(base_col, (255, 255, 255), flash_i * 0.65)
                    col_a = (int(col[0] * alpha_i), int(col[1] * alpha_i), int(col[2] * alpha_i))
                    th_i = ring_th + (2 if flash_i > 0.2 else 0)
                    cv2.ellipse(frame, (fcx, fcy), (rr, rr), 0.0, start_deg, end_deg, col_a, th_i, cv2.LINE_AA)

                    # Glow copy on quarter-res buffer
                    gcol = (int(col_a[0] * 0.8), int(col_a[1] * 0.8), int(col_a[2] * 0.8))
                    cv2.ellipse(glow, (fcx // 4, fcy // 4), (rr // 4, rr // 4), 0.0, start_deg, end_deg, gcol, 2, cv2.LINE_AA)

                    # Crisp end-cap dots framing the escape gap
                    for sign in (-1.0, 1.0):
                        ea = st["ring_theta"][i] + sign * st["ring_gap"][i]
                        ex = int(round(fcx + math.cos(ea) * rr))
                        ey = int(round(fcy + math.sin(ea) * rr))
                        cv2.circle(frame, (ex, ey), ring_th // 2 + 2, lerp_color(col_a, (255, 255, 255), 0.55 * alpha_i), -1, cv2.LINE_AA)

                # 3. Shockwaves
                for sw_r, sw_col, sw_a, sw_th in st["shockwaves"]:
                    col_s = (int(sw_col[0] * sw_a), int(sw_col[1] * sw_a), int(sw_col[2] * sw_a))
                    cv2.circle(frame, (fcx, fcy), int(round(sw_r)), col_s, max(1, int(round(sw_th))), cv2.LINE_AA)
                    cv2.circle(glow, (fcx // 4, fcy // 4), int(round(sw_r / 4.0)), col_s, 2, cv2.LINE_AA)

                # 4. Particles / crystal shards
                for px, py, pcol, psz, pa in st["particles"]:
                    if pa <= 0.02:
                        continue
                    ix, iy = int(round(px + ox)), int(round(py + oy))
                    if -20 <= ix < w + 20 and -20 <= iy < h + 20:
                        c_p = (int(pcol[0] * pa), int(pcol[1] * pa), int(pcol[2] * pa))
                        rad = max(1, int(round(psz)))
                        cv2.circle(frame, (ix, iy), rad, c_p, -1, cv2.LINE_AA)
                        if rad >= 3:
                            cv2.circle(glow, (ix // 4, iy // 4), max(1, rad // 3),
                                       (c_p[0] // 2, c_p[1] // 2, c_p[2] // 2), -1, cv2.LINE_AA)

                # 5. Orbs + glowing comet trails
                orb_scale = float(st.get("orb_scale", 1.0))
                for ox_p, oy_p, ocol, trail in st["orbs"]:
                    if len(trail) >= 2:
                        tlen = len(trail)
                        for ti in range(1, tlen):
                            frac = ti / tlen
                            p1 = (int(round(trail[ti - 1][0] + ox)), int(round(trail[ti - 1][1] + oy)))
                            p2 = (int(round(trail[ti][0] + ox)), int(round(trail[ti][1] + oy)))
                            tcol = (int(ocol[0] * frac * 0.65), int(ocol[1] * frac * 0.65), int(ocol[2] * frac * 0.65))
                            cv2.line(frame, p1, p2, tcol, max(1, int(round(orb_r * frac * 1.1))), cv2.LINE_AA)
                    cur_r = max(2, int(round(orb_r * orb_scale)))
                    ip = (int(round(ox_p + ox)), int(round(oy_p + oy)))
                    cv2.circle(frame, ip, cur_r + 3, (ocol[0] // 2, ocol[1] // 2, ocol[2] // 2), -1, cv2.LINE_AA)
                    cv2.circle(frame, ip, cur_r, ocol, -1, cv2.LINE_AA)
                    cv2.circle(frame, ip, max(1, cur_r // 2 + 1), (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(glow, (ip[0] // 4, ip[1] // 4), max(2, cur_r // 2 + 2), ocol, -1, cv2.LINE_AA)

                # 6. Composite quarter-res Gaussian bloom additively
                blur = cv2.GaussianBlur(glow, (0, 0), 6.2)
                bloom_full = cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR)
                cv2.add(frame, bloom_full, dst=frame)

                # 7. Crisp UI text (respecting Mobile Safe Zone: top & bottom margins clear)
                ui_op = float(st["ui_opacity"])
                blit_sprite(frame, get_count_sprite(int(st["broken_count"])), w // 2, 265, opacity=ui_op)
                blit_sprite(frame, ring_label_sprite, w // 2, 342, opacity=ui_op * 0.85)
                blit_sprite(frame, get_orb_label(int(st["orb_count"])), w // 2, 385, opacity=ui_op * 0.92)
                blit_sprite(frame, title_sprite, w // 2, 1545, opacity=0.90)
                blit_sprite(frame, subtitle_sprite, w // 2, 1598, opacity=0.72)

                proc.stdin.write(frame.tobytes())
                if (idx + 1) % 600 == 0 or idx == len(frames) - 1:
                    elapsed = time.time() - t_ren
                    fps_eff = (idx + 1) / max(elapsed, 1e-4)
                    print(f"      Frame {idx + 1}/{len(frames)} ({fps_eff:.1f} fps render speed)", flush=True)

            proc.stdin.close()
            ret = proc.wait()
        if ret != 0:
            stderr_out = ffmpeg_log.read_text(encoding="utf-8", errors="replace") if ffmpeg_log.exists() else ""
            raise RuntimeError(f"FFmpeg failed ({ret}):\n{stderr_out[-1200:]}")
        print(f"DONE in {time.time() - t0:.1f}s -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python orbital_prism.py <episode.json> <output.mp4>")
        sys.exit(1)
    cfg_path = Path(sys.argv[1])
    out_mp4 = Path(sys.argv[2])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    render_video(cfg, out_mp4)


if __name__ == "__main__":
    main()

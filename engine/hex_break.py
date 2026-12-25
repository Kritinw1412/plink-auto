"""Hex-Break Cascade — 100% honest circle-vs-hexagon physics, HP tiers, +1 orb every 15 breaks, seamless loop."""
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
    dist = np.sqrt(((xx - cx) / 620.0) ** 2 + ((yy - cy) / 860.0) ** 2)
    t = np.clip(dist, 0.0, 1.0) ** 1.35
    c_in = np.array(hex_to_bgr(center_hex), dtype=np.float32)
    c_out = np.array(hex_to_bgr(edge_hex), dtype=np.float32)
    bg = c_in[None, None, :] * (1.0 - t[:, :, None]) + c_out[None, None, :] * t[:, :, None]
    rng = np.random.default_rng(404)
    noise = rng.integers(-2, 3, size=(h, w, 1), dtype=np.int16)
    return np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)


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
class HexTile:
    cx: float
    cy: float
    radius: float
    init_hp: int
    hp: int
    ring_dist: int
    verts: np.ndarray
    flash: float = 0.0


@dataclass
class Orb:
    x: float
    y: float
    vx: float
    vy: float
    color: Tuple[int, int, int]
    trail: List[Tuple[float, float]] = field(default_factory=list)
    is_original: bool = True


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


def hex_vertices(cx: float, cy: float, r: float) -> np.ndarray:
    """Pointy-top regular hexagon vertices (6, 2) float32."""
    angles = [math.pi / 6.0 + k * (math.pi / 3.0) for k in range(6)]
    return np.array([[cx + r * math.cos(a), cy + r * math.sin(a)] for a in angles], dtype=np.float32)


def build_hex_cluster(aw: float, ah: float, hr: float, spacing: float, rings: int) -> List[HexTile]:
    """Symmetric crystal honeycomb centered inside arena (local coords 0..aw, 0..ah)."""
    acx, acy = aw * 0.5, ah * 0.44
    step_r = hr + spacing * 0.5
    sqrt3 = math.sqrt(3.0)
    tiles: List[HexTile] = []
    for q in range(-rings, rings + 1):
        for r in range(-rings, rings + 1):
            s = -q - r
            dist = max(abs(q), abs(r), abs(s))
            if dist > rings:
                continue
            hx = acx + step_r * (sqrt3 * q + (sqrt3 * 0.5) * r)
            hy = acy + step_r * (1.5 * r)
            if hx - hr < 34 or hx + hr > aw - 34 or hy - hr < 34 or hy + hr > ah - 180:
                continue
            # 3 HP golden core, 2 HP violet mid-ring, 1 HP cyan outer crystal
            if dist <= 1:
                hp = 3
            elif dist <= 3:
                hp = 2
            else:
                hp = 1
            tiles.append(HexTile(hx, hy, hr, hp, hp, dist, hex_vertices(hx, hy, hr), 0.0))
    return tiles


def closest_point_on_hex(px: float, py: float, verts: np.ndarray) -> Tuple[float, float, float]:
    """Return (dist, qx, qy) from point (px, py) to nearest edge of hex polygon."""
    best_d2 = 1e18
    best_qx, best_qy = px, py
    for k in range(6):
        ax, ay = float(verts[k, 0]), float(verts[k, 1])
        bx, by = float(verts[(k + 1) % 6, 0]), float(verts[(k + 1) % 6, 1])
        abx, aby = bx - ax, by - ay
        ab_len2 = abx * abx + aby * aby
        t = ((px - ax) * abx + (py - ay) * aby) / max(ab_len2, 1e-9)
        t = max(0.0, min(1.0, t))
        qx, qy = ax + abx * t, ay + aby * t
        d2 = (px - qx) ** 2 + (py - qy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_qx, best_qy = qx, qy
    return math.sqrt(best_d2), best_qx, best_qy


def initial_orb(aw: float, ah: float, speed: float, seed: int) -> Orb:
    rng = np.random.default_rng(seed)
    ang_deg = float(rng.uniform(-138.0, -42.0))
    if abs(ang_deg + 90.0) < 8.0:
        ang_deg += 16.0
    ang = math.radians(ang_deg)
    return Orb(aw * 0.5, ah * 0.89, math.cos(ang) * speed, math.sin(ang) * speed, (255, 255, 255), [], True)


def step_orb_hex(
    orb: Orb,
    tiles: List[HexTile],
    aw: float,
    ah: float,
    orb_r: float,
    speed: float,
) -> int | None:
    """Bounce off arena walls or closest alive hexagon edge. Returns hit tile index or None."""
    # Wall bounce
    if orb.x - orb_r < 0.0:
        orb.x = orb_r
        orb.vx = abs(orb.vx)
    elif orb.x + orb_r > aw:
        orb.x = aw - orb_r
        orb.vx = -abs(orb.vx)
    if orb.y - orb_r < 0.0:
        orb.y = orb_r
        orb.vy = abs(orb.vy)
    elif orb.y + orb_r > ah:
        orb.y = ah - orb_r
        orb.vy = -abs(orb.vy)

    best_idx = None
    best_d = 1e18
    best_qx, best_qy = 0.0, 0.0
    for idx, t in enumerate(tiles):
        if t.hp <= 0:
            continue
        br = t.radius + orb_r + 1.0
        if abs(orb.x - t.cx) > br or abs(orb.y - t.cy) > br:
            continue
        d, qx, qy = closest_point_on_hex(orb.x, orb.y, t.verts)
        if d < orb_r and d < best_d:
            best_d = d
            best_idx = idx
            best_qx, best_qy = qx, qy

    if best_idx is None:
        return None

    tile = tiles[best_idx]
    nx = orb.x - best_qx
    ny = orb.y - best_qy
    nlen = math.hypot(nx, ny)
    if nlen < 1e-5:
        nx, ny = orb.x - tile.cx, orb.y - tile.cy
        nlen = max(1e-5, math.hypot(nx, ny))
    nx /= nlen
    ny /= nlen

    # Push cleanly outside edge & reflect velocity elastically at constant speed
    push = max(0.4, orb_r - best_d + 0.5)
    orb.x += nx * push
    orb.y += ny * push
    vn = orb.vx * nx + orb.vy * ny
    if vn < 0.0:
        orb.vx -= 2.0 * vn * nx
        orb.vy -= 2.0 * vn * ny
        spd = math.hypot(orb.vx, orb.vy)
        if spd > 1e-4:
            orb.vx = orb.vx / spd * speed
            orb.vy = orb.vy / spd * speed

    tile.hp -= 1
    return best_idx


def calibrate_seed(cfg: dict) -> Tuple[int, float, int]:
    """Find a deterministic seed where 100% of hexagons break naturally in [min_duration, max_duration]."""
    fps = int(cfg["fps"])
    dt_frame = 1.0 / fps
    substeps = int(cfg["physics"]["substeps"])
    dt = dt_frame / substeps

    aw = float(cfg["arena"]["width"])
    ah = float(cfg["arena"]["height"])
    hr = float(cfg["hex"]["radius"])
    spacing = float(cfg["hex"]["spacing"])
    rings = int(cfg["hex"]["rings"])
    speed = float(cfg["physics"]["orb_speed"])
    orb_r = float(cfg["physics"]["orb_radius"])
    spawn_every = int(cfg["physics"]["spawn_every_breaks"])
    max_orbs = int(cfg["physics"]["max_orbs"])
    tail_sec = float(cfg["physics"]["celebrate_sec"]) + float(cfg["physics"]["reform_sec"])

    min_win_t = float(cfg["min_duration"]) - tail_sec
    max_win_t = float(cfg["max_duration"]) - tail_sec
    max_frames = int(math.ceil(max_win_t * fps)) + 1

    seed_base = int(cfg["seed"])
    palette_spawn = [(255, 240, 120), (255, 110, 220), (80, 240, 255), (170, 120, 255)]

    for offset in range(180):
        seed = seed_base + offset
        tiles = build_hex_cluster(aw, ah, hr, spacing, rings)
        alive = len(tiles)
        broken = 0
        orbs = [initial_orb(aw, ah, speed, seed)]
        win_t = None

        for f_idx in range(1, max_frames + 1):
            t_frame = f_idx * dt_frame
            for si in range(substeps):
                t_sub = t_frame - dt_frame + si * dt
                for orb in list(orbs):
                    orb.x += orb.vx * dt
                    orb.y += orb.vy * dt
                    hi = step_orb_hex(orb, tiles, aw, ah, orb_r, speed)
                    if hi is not None and tiles[hi].hp == 0:
                        alive -= 1
                        broken += 1
                        if alive == 0:
                            win_t = t_sub
                            break
                        if broken % spawn_every == 0 and len(orbs) < max_orbs:
                            sa = math.radians(-45.0 if (len(orbs) % 2 == 0) else -135.0)
                            t_hit = tiles[hi]
                            orbs.append(Orb(t_hit.cx, t_hit.cy, math.cos(sa) * speed, math.sin(sa) * speed,
                                            palette_spawn[len(orbs) % len(palette_spawn)], [], False))
                if win_t is not None:
                    break
            if win_t is not None:
                break

        if win_t is not None and min_win_t <= win_t <= max_win_t:
            return seed, win_t, len(tiles)

    raise RuntimeError(f"Seed calibration failed to clear all hexes in [{min_win_t:.1f}, {max_win_t:.1f}]s.")


def simulate(cfg: dict, seed: int) -> Tuple[List[dict], List[Tuple[str, float, float, float, int]], dict]:
    fps = int(cfg["fps"])
    dt_frame = 1.0 / fps
    substeps = int(cfg["physics"]["substeps"])
    dt = dt_frame / substeps

    aw = float(cfg["arena"]["width"])
    ah = float(cfg["arena"]["height"])
    hr = float(cfg["hex"]["radius"])
    spacing = float(cfg["hex"]["spacing"])
    rings = int(cfg["hex"]["rings"])
    speed = float(cfg["physics"]["orb_speed"])
    orb_r = float(cfg["physics"]["orb_radius"])
    spawn_every = int(cfg["physics"]["spawn_every_breaks"])
    max_orbs = int(cfg["physics"]["max_orbs"])
    cel_sec = float(cfg["physics"]["celebrate_sec"])
    ref_sec = float(cfg["physics"]["reform_sec"])
    scale_hz = cfg["audio"]["scale_hz"]

    tier_cols = {
        int(k): (hex_to_bgr(v["fill"]), hex_to_bgr(v["edge"]))
        for k, v in cfg["tiers"].items()
    }
    palette_spawn = [(255, 240, 120), (255, 110, 220), (80, 240, 255), (170, 120, 255)]

    init_tiles = build_hex_cluster(aw, ah, hr, spacing, rings)
    tiles = build_hex_cluster(aw, ah, hr, spacing, rings)
    total_hex = len(tiles)
    alive = total_hex
    broken = 0

    init_orb_ref = initial_orb(aw, ah, speed, seed)
    orbs = [initial_orb(aw, ah, speed, seed)]

    particles: List[Particle] = []
    shockwaves: List[Shockwave] = []
    events: List[Tuple[str, float, float, float, int]] = []
    spawn_times: List[Tuple[float, int]] = []
    rng_fx = np.random.default_rng(seed + 777)
    shake_mag = 0.0
    win_t: float | None = None

    frames: List[dict] = []
    frames.append({
        "tiles": [(t.hp, 0.0, 1.0) for t in tiles],
        "orbs": [(o.x, o.y, o.color, [], 1.0) for o in orbs],
        "particles": [],
        "shockwaves": [],
        "alive": alive,
        "orb_count": len(orbs),
        "shake": 0.0,
        "banner": None,
        "banner_alpha": 0.0,
    })

    # Phase 1: Pure Honest Physics Play until 0 hexes remain
    f_idx = 0
    max_play = int(math.ceil(float(cfg["max_duration"]) * fps))
    while win_t is None and f_idx < max_play:
        f_idx += 1
        t_frame = f_idx * dt_frame
        for si in range(substeps):
            t_sub = t_frame - dt_frame + si * dt
            for orb in list(orbs):
                orb.x += orb.vx * dt
                orb.y += orb.vy * dt
                hi = step_orb_hex(orb, tiles, aw, ah, orb_r, speed)
                if hi is not None:
                    th = tiles[hi]
                    th.flash = 1.0
                    pan = float(np.clip((th.cx / aw) * 1.6 - 0.8, -0.85, 0.85))
                    # Pitch rises gradually as board gets cleared!
                    prog_note = int((1.0 - alive / max(1, total_hex)) * (len(scale_hz) - 4))
                    if th.hp == 0:
                        alive -= 1
                        broken += 1
                        _, ecol = tier_cols[th.init_hp]
                        events.append(("bounce", t_sub, 0.82, pan, min(len(scale_hz) - 1, prog_note + th.init_hp)))
                        for _ in range(10):
                            ang = float(rng_fx.uniform(0.0, 2.0 * math.pi))
                            sp = float(rng_fx.uniform(110.0, 360.0))
                            particles.append(Particle(th.cx, th.cy, math.cos(ang) * sp, math.sin(ang) * sp,
                                                      lerp_color(ecol, (255, 255, 255), 0.3), 0.0, 0.55, float(rng_fx.uniform(2.5, 5.5))))
                        if alive == 0:
                            win_t = t_sub
                            shake_mag = 18.0
                            events.append(("shatter", t_sub, 1.15, 0.0, 10))
                            shockwaves.append(Shockwave(th.cx, th.cy, 25.0, 740.0, (255, 225, 110), 1.0))
                            break
                        if broken % spawn_every == 0 and len(orbs) < max_orbs:
                            sa = math.radians(-45.0 if (len(orbs) % 2 == 0) else -135.0)
                            no = Orb(th.cx, th.cy, math.cos(sa) * speed, math.sin(sa) * speed,
                                     palette_spawn[len(orbs) % len(palette_spawn)], [], False)
                            orbs.append(no)
                            spawn_times.append((t_sub, len(orbs)))
                            shake_mag = max(shake_mag, 8.5)
                            shockwaves.append(Shockwave(th.cx, th.cy, 12.0, 155.0, no.color, 0.92))
                            events.append(("shatter", t_sub, 0.90, pan, 7))
                    else:
                        _, ecol = tier_cols[th.hp]
                        events.append(("bounce", t_sub, 0.55, pan, min(len(scale_hz) - 1, prog_note)))
                        for _ in range(4):
                            ang = float(rng_fx.uniform(0.0, 2.0 * math.pi))
                            sp = float(rng_fx.uniform(70.0, 220.0))
                            particles.append(Particle(th.cx, th.cy, math.cos(ang) * sp, math.sin(ang) * sp,
                                                      ecol, 0.0, 0.32, float(rng_fx.uniform(2.0, 4.0))))
            if win_t is not None:
                break

        for o in orbs:
            o.trail.append((o.x, o.y))
            if len(o.trail) > 15:
                o.trail.pop(0)
        for t in tiles:
            t.flash = max(0.0, t.flash - dt_frame * 5.0)
        particles = [
            Particle(p.x + p.vx * dt_frame, p.y + p.vy * dt_frame, p.vx * 0.93, p.vy * 0.93, p.color, p.life + dt_frame, p.max_life, p.size)
            for p in particles if p.life + dt_frame < p.max_life
        ]
        shockwaves = [
            Shockwave(sw.x, sw.y, sw.radius + (sw.max_radius - sw.radius) * 0.14, sw.max_radius, sw.color, sw.alpha * 0.90)
            for sw in shockwaves if sw.alpha > 0.04
        ]
        shake_mag *= 0.85

        frames.append({
            "tiles": [(t.hp, t.flash, 1.0) for t in tiles],
            "orbs": [(o.x, o.y, o.color, list(o.trail), 1.0) for o in orbs],
            "particles": [(p.x, p.y, p.color, p.size, 1.0 - p.life / p.max_life) for p in particles],
            "shockwaves": [(sw.x, sw.y, sw.radius, sw.color, sw.alpha) for sw in shockwaves],
            "alive": alive,
            "orb_count": len(orbs),
            "shake": shake_mag,
            "banner": None,
            "banner_alpha": 0.0,
        })

    assert win_t is not None, "Board did not clear within max_duration!"
    t_win_frame = len(frames) * dt_frame
    total_sec = max(float(cfg["min_duration"]), math.ceil((t_win_frame + cel_sec + ref_sec) * fps) / fps)
    total_frames = int(round(total_sec * fps))
    ref_frames = max(60, int(round(ref_sec * fps)))
    cel_frames = total_frames - len(frames) - ref_frames

    # Phase 2: Celebration burst
    for ci in range(cel_frames):
        u_c = ci / max(1, cel_frames - 1)
        for o in orbs:
            o.x = min(aw - orb_r, max(orb_r, o.x + o.vx * dt_frame * (1.0 - 0.85 * u_c)))
            o.y = min(ah - orb_r, max(orb_r, o.y + o.vy * dt_frame * (1.0 - 0.85 * u_c)))
            o.trail.append((o.x, o.y))
            if len(o.trail) > 15:
                o.trail.pop(0)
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
            "tiles": [(0, 0.0, 0.0) for _ in tiles],
            "orbs": [(o.x, o.y, o.color, list(o.trail), 1.0) for o in orbs],
            "particles": [(p.x, p.y, p.color, p.size, 1.0 - p.life / p.max_life) for p in particles],
            "shockwaves": [(sw.x, sw.y, sw.radius, sw.color, sw.alpha) for sw in shockwaves],
            "alive": 0,
            "orb_count": len(orbs),
            "shake": shake_mag,
            "banner": "100% CLEARED",
            "banner_alpha": b_alpha,
        })

    # Phase 3: Seamless radial crystal regrow -> lands EXACTLY 1 frame before Frame 0!
    orig_start = (orbs[0].x, orbs[0].y)
    target_orig = (init_orb_ref.x - init_orb_ref.vx * dt_frame, init_orb_ref.y - init_orb_ref.vy * dt_frame)
    extra_starts = [(o.x, o.y, o.color) for o in orbs[1:]]
    t_reform_start = len(frames) * dt_frame
    max_ring = max(t.ring_dist for t in init_tiles)

    for ri in range(ref_frames):
        u = ri / max(1, ref_frames - 1)
        ue = ease_in_out_cubic(u)
        tile_states = []
        cur_alive = 0
        for it in init_tiles:
            delay = (it.ring_dist / max(1, max_ring)) * 0.55
            lu = max(0.0, min(1.0, (u - delay) / 0.42))
            if lu > 0.02:
                cur_alive += 1
            fl = max(0.0, (1.0 - lu) * 0.9) if lu > 0.02 else 0.0
            tile_states.append((it.init_hp if lu > 0.02 else 0, fl, ease_in_out_cubic(lu)))

        cur_orbs = [(orig_start[0] * (1.0 - ue) + target_orig[0] * ue,
                     orig_start[1] * (1.0 - ue) + target_orig[1] * ue,
                     (255, 255, 255), [], 1.0)]
        esc = max(0.0, 1.0 - u * 2.1)
        if esc > 0.05:
            for ex, ey, ecol in extra_starts:
                cur_orbs.append((ex, ey, ecol, [], esc))

        frames.append({
            "tiles": tile_states,
            "orbs": cur_orbs,
            "particles": [],
            "shockwaves": [],
            "alive": cur_alive,
            "orb_count": 1 if esc <= 0.2 else 1 + len(extra_starts),
            "shake": 0.0,
            "banner": None,
            "banner_alpha": 0.0,
        })

    assert len(frames) == total_frames
    meta = {
        "total_frames": total_frames,
        "duration": total_sec,
        "win_t": win_t,
        "total_hex": total_hex,
        "spawn_times": spawn_times,
        "t_reform_start": t_reform_start,
        "tiles_geom": init_tiles,
        "tier_cols": tier_cols,
        "orb_r": int(round(orb_r)),
    }
    return frames, events, meta


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h, fps = int(cfg["width"]), int(cfg["height"]), int(cfg["fps"])
    ax0, ay0 = int(cfg["arena"]["x0"]), int(cfg["arena"]["y0"])
    aw, ah = int(cfg["arena"]["width"]), int(cfg["arena"]["height"])

    print("[0/3] Calibrating honest Hex-Break seed (natural 100% clear >= 62s)...", flush=True)
    seed_win, cal_win_t, n_hex = calibrate_seed(cfg)
    print(f"      FOUND seed={seed_win} | hexes={n_hex} | clear @ {cal_win_t:.2f}s (in {time.time() - t0:.2f}s)", flush=True)

    print("[1/3] Simulating full run + radial regrow loop...", flush=True)
    t_sim = time.time()
    frames, events, meta = simulate(cfg, seed_win)
    assert abs(meta["win_t"] - cal_win_t) < 0.02, f"Calibration drift: sim={meta['win_t']:.3f} vs cal={cal_win_t:.3f}"
    print(f"      Done in {time.time() - t_sim:.2f}s | total={meta['duration']:.2f}s ({meta['total_frames']} frames) | "
          f"{len(events)} audio | {len(meta['spawn_times'])} orb spawns", flush=True)
    for st_t, oc in meta["spawn_times"]:
        print(f"      SPAWN @ {st_t:5.2f}s -> {oc} orbs", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        print("[2/3] Synthesizing musical crystal audio (circular seamless reverb)...", flush=True)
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

        bg = build_background(w, h, w // 2, ay0 + ah // 2, cfg["bg"]["center"], cfg["bg"]["edge"])
        font_path = cfg["font_path"]
        font_big = ImageFont.truetype(font_path, 96)
        font_sub = ImageFont.truetype(font_path, 28)
        font_title = ImageFont.truetype(font_path, 44)
        font_banner = ImageFont.truetype(font_path, 76)
        font_hp = cv2.FONT_HERSHEY_SIMPLEX

        title_sp = make_text_sprite(cfg["title"], font_title, (240, 244, 255), (120, 205, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (150, 168, 205), None, glow_pad=8)
        banner_sp = make_text_sprite("100% CLEARED", font_banner, (255, 255, 255), (255, 205, 85), glow_pad=22)
        count_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        orb_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        def get_count(cnt: int) -> Tuple[np.ndarray, np.ndarray]:
            if cnt not in count_cache:
                count_cache[cnt] = make_text_sprite(f"{cnt}", font_big, (255, 255, 255), (80, 220, 255) if cnt > 20 else (255, 205, 85), glow_pad=18)
            return count_cache[cnt]

        def get_orb_lbl(oc: int) -> Tuple[np.ndarray, np.ndarray]:
            if oc not in orb_cache:
                txt = "HEXES LEFT  •  1 ORB" if oc == 1 else f"HEXES LEFT  •  {oc} ORBS"
                orb_cache[oc] = make_text_sprite(txt, font_sub, (185, 205, 240), None, glow_pad=8)
            return orb_cache[oc]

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
        rng_sh = np.random.default_rng(555)
        tiles_geom = meta["tiles_geom"]
        tier_cols = meta["tier_cols"]
        orb_r = meta["orb_r"]

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None

            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)

                sh = float(st["shake"])
                sx_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                sy_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                gx0, gy0 = ax0 + sx_off, ay0 + sy_off

                # Arena border
                cv2.rectangle(frame, (gx0 - 4, gy0 - 4), (gx0 + aw + 4, gy0 + ah + 4), (88, 108, 152), 2, cv2.LINE_AA)

                # 1. Draw alive hexagons
                for geom, (hp, fl, sc) in zip(tiles_geom, st["tiles"]):
                    if hp <= 0 or sc <= 0.04:
                        continue
                    fill, edge = tier_cols[hp]
                    if fl > 0.04:
                        fill = lerp_color(fill, edge, fl * 0.78)
                        edge = lerp_color(edge, (255, 255, 255), fl * 0.6)
                    if sc < 0.99:
                        verts = hex_vertices(geom.cx, geom.cy, geom.radius * sc)
                    else:
                        verts = geom.verts
                    pts = np.round(verts + np.array([[gx0, gy0]], dtype=np.float32)).astype(np.int32)
                    cv2.fillConvexPoly(frame, pts, fill, cv2.LINE_AA)
                    cv2.polylines(frame, [pts], True, edge, 2, cv2.LINE_AA)
                    if fl > 0.15:
                        pts_g = pts // 4
                        cv2.polylines(glow, [pts_g], True, (int(edge[0] * fl * 0.7), int(edge[1] * fl * 0.7), int(edge[2] * fl * 0.7)), 1, cv2.LINE_AA)
                    # Crisp HP digit inside tile
                    if sc > 0.65:
                        tx = int(round(gx0 + geom.cx)) - 7
                        ty = int(round(gy0 + geom.cy)) + 8
                        cv2.putText(frame, str(hp), (tx, ty), font_hp, 0.70, lerp_color(edge, (255, 255, 255), 0.65), 2, cv2.LINE_AA)

                # 2. Shockwaves
                for sw_x, sw_y, sw_r, sw_col, sw_a in st["shockwaves"]:
                    ip = (int(round(gx0 + sw_x)), int(round(gy0 + sw_y)))
                    cs = (int(sw_col[0] * sw_a), int(sw_col[1] * sw_a), int(sw_col[2] * sw_a))
                    cv2.circle(frame, ip, int(round(sw_r)), cs, 5, cv2.LINE_AA)
                    cv2.circle(glow, (ip[0] // 4, ip[1] // 4), max(1, int(round(sw_r / 4.0))), cs, 2, cv2.LINE_AA)

                # 3. Particles
                for px, py, pcol, psz, pa in st["particles"]:
                    if pa <= 0.03:
                        continue
                    ip = (int(round(gx0 + px)), int(round(gy0 + py)))
                    cp = (int(pcol[0] * pa), int(pcol[1] * pa), int(pcol[2] * pa))
                    cv2.circle(frame, ip, max(1, int(round(psz))), cp, -1, cv2.LINE_AA)

                # 4. Orbs + bright trails
                for ox_p, oy_p, ocol, trail, osc in st["orbs"]:
                    if osc <= 0.05:
                        continue
                    cur_r = max(2, int(round(orb_r * osc)))
                    if len(trail) >= 2:
                        tlen = len(trail)
                        for ti in range(1, tlen):
                            frac = ti / tlen
                            p1 = (int(round(gx0 + trail[ti - 1][0])), int(round(gy0 + trail[ti - 1][1])))
                            p2 = (int(round(gx0 + trail[ti][0])), int(round(gy0 + trail[ti][1])))
                            tc = (int(ocol[0] * frac * 0.72), int(ocol[1] * frac * 0.72), int(ocol[2] * frac * 0.72))
                            cv2.line(frame, p1, p2, tc, max(1, int(round(cur_r * frac * 1.1))), cv2.LINE_AA)
                    ip = (int(round(gx0 + ox_p)), int(round(gy0 + oy_p)))
                    cv2.circle(frame, ip, cur_r + 3, (ocol[0] // 2, ocol[1] // 2, ocol[2] // 2), -1, cv2.LINE_AA)
                    cv2.circle(frame, ip, cur_r, ocol, -1, cv2.LINE_AA)
                    cv2.circle(frame, ip, max(2, cur_r // 2 + 1), (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(glow, (ip[0] // 4, ip[1] // 4), max(2, cur_r // 2 + 2), ocol, -1, cv2.LINE_AA)

                # 5. Quarter-res Gaussian bloom
                blur = cv2.GaussianBlur(glow, (0, 0), 6.0)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # 6. Top counter + bottom title (Mobile Safe Zone)
                blit_sprite(frame, get_count(int(st["alive"])), w // 2, 232, 1.0)
                blit_sprite(frame, get_orb_lbl(int(st["orb_count"])), w // 2, 298, 0.90)
                if st["banner"] and st["banner_alpha"] > 0.02:
                    blit_sprite(frame, banner_sp, w // 2, ay0 + ah // 2, float(st["banner_alpha"]))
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
        print("Usage: python hex_break.py <episode.json> <output.mp4>")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    render_video(cfg, Path(sys.argv[2]))


if __name__ == "__main__":
    main()

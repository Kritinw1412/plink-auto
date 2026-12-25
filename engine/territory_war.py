"""Territory War (CYAN vs GOLD) — 100% honest symmetric physics + musical duel + seamless loop."""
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
    rng = np.random.default_rng(77)
    noise = rng.integers(-2, 3, size=(h, w, 1), dtype=np.int16)
    return np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def make_text_sprite(text: str, font: ImageFont.FreeTypeFont, color_rgb: Tuple[int, int, int],
                     glow_rgb: Tuple[int, int, int] | None = None, glow_pad: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    img = Image.new("RGBA", (tw + glow_pad * 2, th + glow_pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pos = (glow_pad - bbox[0], glow_pad - bbox[1])
    if glow_rgb is not None:
        d.text(pos, text, font=font, fill=(*glow_rgb, 155))
    d.text(pos, text, font=font, fill=(*color_rgb, 255))
    arr = np.array(img, dtype=np.uint8)
    if glow_rgb is not None:
        glow_layer = cv2.GaussianBlur(arr[:, :, :3], (0, 0), 7.5)
        glow_a = cv2.GaussianBlur(arr[:, :, 3], (0, 0), 7.5)
        fg_a = arr[:, :, 3].astype(np.float32) / 255.0
        ga = (glow_a.astype(np.float32) / 255.0) * 0.60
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
class Orb:
    x: float
    y: float
    vx: float
    vy: float
    team: int  # 0 = CYAN, 1 = GOLD
    trail: List[Tuple[float, float]] = field(default_factory=list)
    hits: int = 0
    pierce_left: int = 0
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


def initial_orbs(cols: int, rows: int, ts: int, speed: float, seed: int) -> List[Orb]:
    """Deterministic initial placement & non-axis-aligned launch angles (2 Cyan top, 2 Gold bottom)."""
    rng = np.random.default_rng(seed)
    aw = cols * ts
    ah = rows * ts
    # Pick clean diagonal angles avoiding exact 0/45/90 multiples
    def pick_angle(base_deg: float) -> float:
        offset = float(rng.uniform(-22.0, 22.0))
        if abs(offset) < 4.0:
            offset = math.copysign(6.0, offset if offset != 0 else 1.0)
        return math.radians(base_deg + offset)

    a0 = pick_angle(54.0)
    a1 = pick_angle(128.0)
    a2 = pick_angle(-56.0)
    a3 = pick_angle(-124.0)

    return [
        Orb(aw * 0.28, ah * 0.16, math.cos(a0) * speed, math.sin(a0) * speed, 0, [], 0, 0, True),
        Orb(aw * 0.72, ah * 0.28, math.cos(a1) * speed, math.sin(a1) * speed, 0, [], 0, 0, True),
        Orb(aw * 0.28, ah * 0.72, math.cos(a2) * speed, math.sin(a2) * speed, 1, [], 0, 0, True),
        Orb(aw * 0.72, ah * 0.84, math.cos(a3) * speed, math.sin(a3) * speed, 1, [], 0, 0, True),
    ]


def spawn_reinforcement_orb(team: int, milestone_idx: int, aw: float, ah: float, speed: float) -> Orb:
    """Deterministic symmetric reinforcement orb spawning from its team's home side."""
    # Alternate diagonal launch angles by milestone index (symmetric vertically between teams)
    base_deg = 52.0 if milestone_idx % 2 == 0 else 128.0
    if team == 1:
        base_deg = -base_deg
    ang = math.radians(base_deg)
    sx = aw * 0.5
    sy = ah * (0.12 if team == 0 else 0.88)
    return Orb(sx, sy, math.cos(ang) * speed, math.sin(ang) * speed, team, [], 0, 0, False)


def is_surrounded(grid: np.ndarray, r: int, c: int, team: int, rows: int, cols: int) -> bool:
    """True iff all in-bounds orthogonal neighbors (at least 2) belong to the enemy."""
    enemy = 1 - team
    checked = 0
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            checked += 1
            if grid[nr, nc] != enemy:
                return False
    return checked >= 2


def resolve_orb_clashes(
    orbs: List[Orb],
    grid: np.ndarray,
    rows: int,
    cols: int,
    ts: float,
    orb_r: float,
    speed: float,
) -> List[Tuple[int, int, float, float, int, int]]:
    """Symmetric Home-Turf Orb-vs-Orb Clash: when two enemy orbs collide, they bounce apart
    and the intruder (team != tile owner at midpoint) converts to the turf owner!
    Returns list of (mr, mc, mx, my, old_team, new_team)."""
    min_dist = 2.0 * orb_r
    min_d2 = min_dist * min_dist
    clashes: List[Tuple[int, int, float, float, int, int]] = []
    n = len(orbs)
    for i in range(n):
        oi = orbs[i]
        for j in range(i + 1, n):
            oj = orbs[j]
            if oi.team == oj.team:
                continue
            dx = oj.x - oi.x
            dy = oj.y - oi.y
            d2 = dx * dx + dy * dy
            if d2 < min_d2:
                dist = math.sqrt(d2) if d2 > 1e-8 else 1e-4
                nx, ny = dx / dist, dy / dist
                # Separate overlapping orbs symmetrically
                overlap = (min_dist - dist) * 0.5 + 0.5
                oi.x -= nx * overlap
                oi.y -= ny * overlap
                oj.x += nx * overlap
                oj.y += ny * overlap
                # Elastic swap of normal velocity components, preserving symmetric speed
                vi_n = oi.vx * nx + oi.vy * ny
                vj_n = oj.vx * nx + oj.vy * ny
                if vi_n - vj_n > 0.0:
                    oi.vx += (vj_n - vi_n) * nx
                    oi.vy += (vj_n - vi_n) * ny
                    oj.vx += (vi_n - vj_n) * nx
                    oj.vy += (vi_n - vj_n) * ny
                    si_spd = math.hypot(oi.vx, oi.vy)
                    sj_spd = math.hypot(oj.vx, oj.vy)
                    if si_spd > 1e-4:
                        oi.vx = oi.vx / si_spd * speed
                        oi.vy = oi.vy / si_spd * speed
                    if sj_spd > 1e-4:
                        oj.vx = oj.vx / sj_spd * speed
                        oj.vy = oj.vy / sj_spd * speed

                # Midpoint turf decides winner symmetrically
                mx = (oi.x + oj.x) * 0.5
                my = (oi.y + oj.y) * 0.5
                mr = min(rows - 1, max(0, int(my // ts)))
                mc = min(cols - 1, max(0, int(mx // ts)))
                turf_owner = int(grid[mr, mc])
                intruder = oj if oi.team == turf_owner else oi
                old_t = intruder.team
                intruder.team = turf_owner
                intruder.hits = 0
                intruder.pierce_left = 0
                clashes.append((mr, mc, mx, my, old_t, turf_owner))
    return clashes


def step_orb_capture(
    orb: Orb,
    grid: np.ndarray,
    rows: int,
    cols: int,
    ts: float,
    orb_r: float,
    aw: float,
    ah: float,
    pierce_charge: int = 10,
    pierce_count: int = 3,
) -> Tuple[int, int, bool] | None:
    """Bounce off arena walls & capture closest overlapping enemy tile (exact AABB circle-rect).
    Returns (rr, cc, ignited_pierce_now) or None."""
    # Arena wall bounce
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

    # Check overlapping enemy tiles
    c0 = max(0, int((orb.x - orb_r) // ts))
    c1 = min(cols - 1, int((orb.x + orb_r) // ts))
    r0 = max(0, int((orb.y - orb_r) // ts))
    r1 = min(rows - 1, int((orb.y + orb_r) // ts))

    best = None
    best_dist2 = 1e18
    for rr in range(r0, r1 + 1):
        ty0 = rr * ts
        ty1 = ty0 + ts
        cy = min(max(orb.y, ty0), ty1)
        dy = orb.y - cy
        for cc in range(c0, c1 + 1):
            if grid[rr, cc] == orb.team:
                continue
            tx0 = cc * ts
            tx1 = tx0 + ts
            cx = min(max(orb.x, tx0), tx1)
            dx = orb.x - cx
            d2 = dx * dx + dy * dy
            if d2 <= orb_r * orb_r and d2 < best_dist2:
                best_dist2 = d2
                best = (rr, cc, tx0 + ts * 0.5, ty0 + ts * 0.5)

    if best is None:
        return None

    rr, cc, tcx, tcy = best
    # Flip tile cleanly to orb's team
    grid[rr, cc] = orb.team
    ignited = False

    if orb.pierce_left > 0:
        # SUPER PIERCE: slice straight through enemy tile without bouncing!
        orb.pierce_left -= 1
    else:
        # Normal elastic reflection along dominant penetration axis
        dx = orb.x - tcx
        dy = orb.y - tcy
        if abs(dx) >= abs(dy):
            orb.vx = abs(orb.vx) if dx >= 0.0 else -abs(orb.vx)
        else:
            orb.vy = abs(orb.vy) if dy >= 0.0 else -abs(orb.vy)
        orb.hits += 1
        if orb.hits >= pierce_charge:
            orb.hits = 0
            orb.pierce_left = pierce_count
            ignited = True

    return (rr, cc, ignited)


def calibrate_seed(cfg: dict) -> Tuple[int, float, int, int, int]:
    """Search deterministic seeds for an exciting honest match ending naturally in [min_dur, max_dur]."""
    fps = int(cfg["fps"])
    dt_frame = 1.0 / fps
    substeps = int(cfg["physics"]["substeps"])
    dt = dt_frame / substeps

    cols = int(cfg["grid"]["cols"])
    rows = int(cfg["grid"]["rows"])
    ts = float(cfg["grid"]["tile_size"])
    aw, ah = cols * ts, rows * ts
    total_tiles = rows * cols

    speed = float(cfg["physics"]["orb_speed"])
    orb_r = float(cfg["physics"]["orb_radius"])
    celebrate_sec = float(cfg["physics"]["celebrate_sec"])
    reform_sec = float(cfg["physics"]["reform_sec"])
    pierce_charge = int(cfg["physics"].get("pierce_charge", 10))
    pierce_count = int(cfg["physics"].get("pierce_count", 3))
    milestone_pcts = [int(x) for x in cfg["physics"].get("milestone_pcts", [60, 78])]
    milestone_thresholds = [int(total_tiles * p / 100) for p in milestone_pcts]
    tail_sec = celebrate_sec + reform_sec

    min_dur = float(cfg["min_duration"])
    max_dur = float(cfg["max_duration"])
    min_win_t = min_dur - tail_sec
    max_win_t = max_dur - tail_sec
    max_frames = int(math.ceil(max_win_t * fps)) + 1

    seed_base = int(cfg["seed"])

    for offset in range(400):
        seed = seed_base + offset
        grid = np.zeros((rows, cols), dtype=np.int8)
        grid[rows // 2 :, :] = 1
        orbs = initial_orbs(cols, rows, int(ts), speed, seed)
        counts = [total_tiles // 2, total_tiles // 2]
        milestones_hit = [[False] * len(milestone_thresholds), [False] * len(milestone_thresholds)]
        conversions = 0
        reinforcements = 0
        win_t = None
        winner = -1

        for f_idx in range(1, max_frames + 1):
            t_frame = f_idx * dt_frame
            for si in range(substeps):
                t_sub = t_frame - dt_frame + si * dt
                for orb in list(orbs):
                    orb.x += orb.vx * dt
                    orb.y += orb.vy * dt
                    hit = step_orb_capture(orb, grid, rows, cols, ts, orb_r, aw, ah, pierce_charge, pierce_count)
                    if hit is not None:
                        counts[orb.team] += 1
                        counts[1 - orb.team] -= 1
                        if counts[orb.team] == total_tiles:
                            win_t = t_sub
                            winner = orb.team
                            break
                        # Check symmetric reinforcement milestones
                        for mi, thr in enumerate(milestone_thresholds):
                            if not milestones_hit[orb.team][mi] and counts[orb.team] >= thr:
                                milestones_hit[orb.team][mi] = True
                                orbs.append(spawn_reinforcement_orb(orb.team, mi, aw, ah, speed))
                                reinforcements += 1
                    # Check 4-neighbor surround conversion rule
                    cr = min(rows - 1, max(0, int(orb.y // ts)))
                    cc = min(cols - 1, max(0, int(orb.x // ts)))
                    if is_surrounded(grid, cr, cc, orb.team, rows, cols):
                        orb.team = 1 - orb.team
                        orb.hits = 0
                        orb.pierce_left = 0
                        conversions += 1
                if win_t is not None:
                    break
                # Symmetric Home-Turf Orb-vs-Orb Clash
                clashes = resolve_orb_clashes(orbs, grid, rows, cols, ts, orb_r, speed)
                conversions += len(clashes)
            if win_t is not None:
                break

        if win_t is not None and min_win_t <= win_t <= max_win_t and (conversions + reinforcements) >= 1:
            return seed, win_t, winner, conversions, reinforcements

    raise RuntimeError(
        f"Seed calibration failed to find natural 100% domination with total duration in [{min_dur}, {max_dur}]s."
    )


def simulate(cfg: dict, seed: int) -> Tuple[List[dict], List[Tuple[str, float, float, float, int]], dict]:
    fps = int(cfg["fps"])
    dt_frame = 1.0 / fps
    substeps = int(cfg["physics"]["substeps"])
    dt = dt_frame / substeps

    cols = int(cfg["grid"]["cols"])
    rows = int(cfg["grid"]["rows"])
    ts = float(cfg["grid"]["tile_size"])
    ox_g = float(cfg["grid"]["origin_x"])
    oy_g = float(cfg["grid"]["origin_y"])
    aw, ah = cols * ts, rows * ts
    total_tiles = rows * cols

    speed = float(cfg["physics"]["orb_speed"])
    orb_r = float(cfg["physics"]["orb_radius"])
    celebrate_sec = float(cfg["physics"]["celebrate_sec"])
    reform_sec = float(cfg["physics"]["reform_sec"])
    pierce_charge = int(cfg["physics"].get("pierce_charge", 10))
    pierce_count = int(cfg["physics"].get("pierce_count", 3))
    milestone_pcts = [int(x) for x in cfg["physics"].get("milestone_pcts", [60, 78])]
    milestone_thresholds = [int(total_tiles * p / 100) for p in milestone_pcts]
    scale_hz = cfg["audio"]["scale_hz"]

    team_cols = [
        {
            "tile_fill": hex_to_bgr(cfg["teams"]["cyan"]["tile_fill"]),
            "tile_edge": hex_to_bgr(cfg["teams"]["cyan"]["tile_edge"]),
            "orb": hex_to_bgr(cfg["teams"]["cyan"]["orb"]),
            "trail": hex_to_bgr(cfg["teams"]["cyan"]["trail"]),
            "bar": hex_to_bgr(cfg["teams"]["cyan"]["bar"]),
            "name": cfg["teams"]["cyan"]["name"],
        },
        {
            "tile_fill": hex_to_bgr(cfg["teams"]["gold"]["tile_fill"]),
            "tile_edge": hex_to_bgr(cfg["teams"]["gold"]["tile_edge"]),
            "orb": hex_to_bgr(cfg["teams"]["gold"]["orb"]),
            "trail": hex_to_bgr(cfg["teams"]["gold"]["trail"]),
            "bar": hex_to_bgr(cfg["teams"]["gold"]["bar"]),
            "name": cfg["teams"]["gold"]["name"],
        },
    ]

    init_grid = np.zeros((rows, cols), dtype=np.int8)
    init_grid[rows // 2 :, :] = 1
    grid = init_grid.copy()
    tile_flash = np.zeros((rows, cols), dtype=np.float32)

    init_orbs_ref = initial_orbs(cols, rows, int(ts), speed, seed)
    orbs = initial_orbs(cols, rows, int(ts), speed, seed)
    counts = [total_tiles // 2, total_tiles // 2]
    milestones_hit = [[False] * len(milestone_thresholds), [False] * len(milestone_thresholds)]

    particles: List[Particle] = []
    shockwaves: List[Shockwave] = []
    events: List[Tuple[str, float, float, float, int]] = []
    conv_log: List[Tuple[float, str, str, int, int]] = []
    reinf_log: List[Tuple[float, str, int]] = []
    pierce_count_events = 0

    win_t: float | None = None
    winner = -1
    rng_fx = np.random.default_rng(seed + 9999)
    shake_mag = 0.0

    frames: List[dict] = []

    # Record Frame 0 before stepping
    frames.append({
        "mode": "play",
        "grid": grid.copy(),
        "flash": tile_flash.copy(),
        "orbs": [(o.x, o.y, o.team, [], 0, 1.0) for o in orbs],
        "particles": [],
        "shockwaves": [],
        "counts": (counts[0], counts[1]),
        "team_orbs": (sum(1 for o in orbs if o.team == 0), sum(1 for o in orbs if o.team == 1)),
        "shake": 0.0,
        "banner": None,
        "banner_alpha": 0.0,
        "ui_opacity": 1.0,
    })

    # Phase 1: Pure Honest Physics Play until natural 100% domination
    f_idx = 0
    max_play_frames = int(math.ceil(float(cfg["max_duration"]) * fps))
    while win_t is None and f_idx < max_play_frames:
        f_idx += 1
        t_frame = f_idx * dt_frame
        for si in range(substeps):
            t_sub = t_frame - dt_frame + si * dt
            for orb in list(orbs):
                orb.x += orb.vx * dt
                orb.y += orb.vy * dt
                hit = step_orb_capture(orb, grid, rows, cols, ts, orb_r, aw, ah, pierce_charge, pierce_count)
                if hit is not None:
                    rr, cc, ignited = hit
                    counts[orb.team] += 1
                    counts[1 - orb.team] -= 1
                    tile_flash[rr, cc] = 1.0
                    hx = cc * ts + ts * 0.5
                    hy = rr * ts + ts * 0.5
                    if ignited:
                        pierce_count_events += 1
                        shockwaves.append(Shockwave(orb.x, orb.y, 10.0, 95.0, (255, 255, 255), 0.85))
                    # Musical duel: Cyan = upper bright notes, Gold = lower warm notes
                    if orb.team == 0:
                        note_idx = 5 + ((cc + rows - 1 - rr) % max(1, len(scale_hz) - 5))
                    else:
                        note_idx = (cc + rr) % 7
                    pan = float(np.clip((hx / aw) * 1.6 - 0.8, -0.85, 0.85))
                    events.append(("bounce", t_sub, 0.62 if not ignited else 0.90, pan, note_idx))
                    # Micro-sparks
                    scol = (255, 255, 255) if ignited else team_cols[orb.team]["tile_edge"]
                    for _ in range(8 if ignited else 4):
                        ang = float(rng_fx.uniform(0.0, 2.0 * math.pi))
                        sp = float(rng_fx.uniform(80.0, 300.0 if ignited else 260.0))
                        particles.append(Particle(hx, hy, math.cos(ang) * sp, math.sin(ang) * sp, scol, 0.0, 0.42, float(rng_fx.uniform(2.5, 5.2))))
                    if counts[orb.team] == total_tiles:
                        win_t = t_sub
                        winner = orb.team
                        shake_mag = 16.0
                        events.append(("shatter", t_sub, 1.15, 0.0, 10))
                        shockwaves.append(Shockwave(aw * 0.5, ah * 0.5, 40.0, 760.0, team_cols[winner]["tile_edge"], 1.0))
                        break
                    # Check symmetric reinforcement milestones
                    for mi, thr in enumerate(milestone_thresholds):
                        if not milestones_hit[orb.team][mi] and counts[orb.team] >= thr:
                            milestones_hit[orb.team][mi] = True
                            new_o = spawn_reinforcement_orb(orb.team, mi, aw, ah, speed)
                            orbs.append(new_o)
                            reinf_log.append((t_sub, team_cols[orb.team]["name"], milestone_pcts[mi]))
                            shake_mag = max(shake_mag, 8.5)
                            shockwaves.append(Shockwave(new_o.x, new_o.y, 12.0, 150.0, team_cols[orb.team]["orb"], 0.92))
                            events.append(("shatter", t_sub, 0.92, 0.0, 9 if orb.team == 0 else 5))
                # Surround conversion rule (4 orthogonal neighbors)
                cr = min(rows - 1, max(0, int(orb.y // ts)))
                cc = min(cols - 1, max(0, int(orb.x // ts)))
                if is_surrounded(grid, cr, cc, orb.team, rows, cols):
                    old_team = orb.team
                    orb.team = 1 - old_team
                    orb.hits = 0
                    orb.pierce_left = 0
                    conv_log.append((t_sub, team_cols[old_team]["name"], team_cols[orb.team]["name"], cr, cc))
                    shake_mag = max(shake_mag, 10.5)
                    shockwaves.append(Shockwave(orb.x, orb.y, 12.0, 160.0, team_cols[orb.team]["tile_edge"], 0.95))
                    pan = float(np.clip((orb.x / aw) * 1.6 - 0.8, -0.85, 0.85))
                    events.append(("shatter", t_sub, 0.95, pan, 4 if orb.team == 1 else 8))
                    for _ in range(18):
                        ang = float(rng_fx.uniform(0.0, 2.0 * math.pi))
                        sp = float(rng_fx.uniform(120.0, 420.0))
                        particles.append(Particle(orb.x, orb.y, math.cos(ang) * sp, math.sin(ang) * sp,
                                                  team_cols[orb.team]["orb"], 0.0, 0.65, float(rng_fx.uniform(3.0, 6.2))))
            if win_t is not None:
                break
            # Symmetric Home-Turf Orb-vs-Orb Clash
            for mr, mc, mx, my, old_t, new_t in resolve_orb_clashes(orbs, grid, rows, cols, ts, orb_r, speed):
                conv_log.append((t_sub, f"CLASH {team_cols[old_t]['name']}", team_cols[new_t]["name"], mr, mc))
                shake_mag = max(shake_mag, 11.5)
                shockwaves.append(Shockwave(mx, my, 14.0, 190.0, team_cols[new_t]["tile_edge"], 0.98))
                pan = float(np.clip((mx / aw) * 1.6 - 0.8, -0.85, 0.85))
                events.append(("shatter", t_sub, 1.0, pan, 9 if new_t == 0 else 5))
                for _ in range(22):
                    ang = float(rng_fx.uniform(0.0, 2.0 * math.pi))
                    sp = float(rng_fx.uniform(140.0, 460.0))
                    particles.append(Particle(mx, my, math.cos(ang) * sp, math.sin(ang) * sp,
                                              team_cols[new_t]["orb"], 0.0, 0.65, float(rng_fx.uniform(3.0, 6.4))))

        # Update trails, flashes, particles, shockwaves
        for orb in orbs:
            orb.trail.append((orb.x, orb.y))
            if len(orb.trail) > 14:
                orb.trail.pop(0)
        tile_flash = np.maximum(0.0, tile_flash - dt_frame * 3.8)
        alive_p = []
        for p in particles:
            p.life += dt_frame
            if p.life < p.max_life:
                p.x += p.vx * dt_frame
                p.y += p.vy * dt_frame
                p.vx *= 0.93
                p.vy *= 0.93
                alive_p.append(p)
        particles = alive_p
        shockwaves = [
            Shockwave(sw.x, sw.y, sw.radius + (sw.max_radius - sw.radius) * 0.14, sw.max_radius, sw.color, sw.alpha * 0.90)
            for sw in shockwaves if sw.alpha > 0.04
        ]
        shake_mag *= 0.85

        frames.append({
            "mode": "play",
            "grid": grid.copy(),
            "flash": tile_flash.copy(),
            "orbs": [(o.x, o.y, o.team, list(o.trail), o.pierce_left, 1.0) for o in orbs],
            "particles": [(p.x, p.y, p.color, p.size, 1.0 - p.life / p.max_life) for p in particles],
            "shockwaves": [(sw.x, sw.y, sw.radius, sw.color, sw.alpha) for sw in shockwaves],
            "counts": (counts[0], counts[1]),
            "team_orbs": (sum(1 for o in orbs if o.team == 0), sum(1 for o in orbs if o.team == 1)),
            "shake": shake_mag,
            "banner": None,
            "banner_alpha": 0.0,
            "ui_opacity": 1.0,
        })

    assert win_t is not None, "No winner found within max_duration!"
    t_win_frame = len(frames) * dt_frame

    # Snap total duration to exact frame boundary >= min_duration
    total_sec_raw = t_win_frame + celebrate_sec + reform_sec
    total_sec = max(float(cfg["min_duration"]), math.ceil(total_sec_raw * fps) / fps)
    total_frames = int(round(total_sec * fps))
    extra_cel_frames = int(round(celebrate_sec * fps))
    reform_frames = max(60, total_frames - len(frames) - extra_cel_frames)
    # Recompute exact celebrate frames so total == total_frames
    cel_frames = total_frames - len(frames) - reform_frames

    # Phase 2: Winner Celebration Hold (smooth coast + expanding shockwave + banner)
    win_name = f"{team_cols[winner]['name']} WINS 100%"
    for ci in range(cel_frames):
        u_c = ci / max(1, cel_frames - 1)
        for orb in orbs:
            orb.x += orb.vx * dt_frame * (1.0 - 0.85 * u_c)
            orb.y += orb.vy * dt_frame * (1.0 - 0.85 * u_c)
            # Keep inside bounds
            orb.x = min(aw - orb_r, max(orb_r, orb.x))
            orb.y = min(ah - orb_r, max(orb_r, orb.y))
            orb.trail.append((orb.x, orb.y))
            if len(orb.trail) > 14:
                orb.trail.pop(0)
        tile_flash = np.maximum(0.0, tile_flash - dt_frame * 2.5)
        alive_p = []
        for p in particles:
            p.life += dt_frame
            if p.life < p.max_life:
                p.x += p.vx * dt_frame
                p.y += p.vy * dt_frame
                p.vx *= 0.94
                p.vy *= 0.94
                alive_p.append(p)
        particles = alive_p
        shockwaves = [
            Shockwave(sw.x, sw.y, sw.radius + (sw.max_radius - sw.radius) * 0.11, sw.max_radius, sw.color, sw.alpha * 0.93)
            for sw in shockwaves if sw.alpha > 0.03
        ]
        shake_mag *= 0.88
        b_alpha = min(1.0, u_c * 3.5) * (1.0 - max(0.0, (u_c - 0.72) / 0.28))
        frames.append({
            "mode": "celebrate",
            "grid": grid.copy(),
            "flash": tile_flash.copy(),
            "orbs": [(o.x, o.y, o.team, list(o.trail), 0, 1.0) for o in orbs],
            "particles": [(p.x, p.y, p.color, p.size, 1.0 - p.life / p.max_life) for p in particles],
            "shockwaves": [(sw.x, sw.y, sw.radius, sw.color, sw.alpha) for sw in shockwaves],
            "counts": (counts[0], counts[1]),
            "team_orbs": (sum(1 for o in orbs if o.team == 0), sum(1 for o in orbs if o.team == 1)),
            "shake": shake_mag,
            "banner": win_name,
            "banner_alpha": b_alpha,
            "ui_opacity": 1.0,
        })

    # Phase 3: Seamless Loop Reform -> lands EXACTLY 1 frame before Frame 0!
    orig_start_orbs = [(o.x, o.y, o.team) for o in orbs if o.is_original]
    extra_start_orbs = [(o.x, o.y, o.team) for o in orbs if not o.is_original]
    target_orbs = [(io.x - io.vx * dt_frame, io.y - io.vy * dt_frame, io.team) for io in init_orbs_ref]
    t_reform_start = len(frames) * dt_frame

    for ri in range(reform_frames):
        u = ri / max(1, reform_frames - 1)
        ue = ease_in_out_cubic(u)

        # Diagonal/radial wave sweeps the board back to exact 50/50 init_grid
        cur_grid = grid.copy()
        cur_flash = np.zeros((rows, cols), dtype=np.float32)
        wave_pos = u * (rows + cols * 0.35 + 2.5)
        for r in range(rows):
            for c in range(cols):
                dist_metric = (rows - 1 - r) + abs(c - (cols - 1) * 0.5) * 0.35
                if dist_metric <= wave_pos:
                    cur_grid[r, c] = init_grid[r, c]
                    edge_dist = wave_pos - dist_metric
                    if 0.0 <= edge_dist < 2.2:
                        cur_flash[r, c] = max(0.0, 1.0 - edge_dist / 2.2)

        # Smoothly glide original 4 orbs back to exact Frame 0 minus 1-frame step (empty trail at u=1.0)
        cur_orbs = []
        for (sx, sy, st_t), (tx, ty, tt_t) in zip(orig_start_orbs, target_orbs):
            ox = sx * (1.0 - ue) + tx * ue
            oy = sy * (1.0 - ue) + ty * ue
            cur_team = st_t if u < 0.55 else tt_t
            cur_orbs.append((ox, oy, cur_team, [], 0, 1.0))

        # Shrink & fade out spawned reinforcement orbs smoothly before final frame
        extra_scale = max(0.0, 1.0 - u * 2.1)
        if extra_scale > 0.05:
            for sx, sy, st_t in extra_start_orbs:
                cur_orbs.append((sx, sy, st_t, [], 0, extra_scale))

        c0_cnt = int(np.sum(cur_grid == 0))
        c1_cnt = total_tiles - c0_cnt
        # At u == 1.0, exact (160, 160) & exact (2, 2) team orbs!
        t0_o = sum(1 for _, _, tm, _, _, sc in cur_orbs if tm == 0 and sc > 0.2)
        t1_o = sum(1 for _, _, tm, _, _, sc in cur_orbs if tm == 1 and sc > 0.2)

        frames.append({
            "mode": "reform",
            "grid": cur_grid,
            "flash": cur_flash,
            "orbs": cur_orbs,
            "particles": [],
            "shockwaves": [],
            "counts": (c0_cnt, c1_cnt),
            "team_orbs": (t0_o, t1_o),
            "shake": 0.0,
            "banner": None,
            "banner_alpha": 0.0,
            "ui_opacity": 1.0,
        })

    assert len(frames) == total_frames, f"Frame count mismatch: {len(frames)} vs {total_frames}"
    meta = {
        "total_frames": total_frames,
        "duration": total_sec,
        "win_t": win_t,
        "winner": winner,
        "winner_name": team_cols[winner]["name"],
        "conversions": conv_log,
        "reinforcements": reinf_log,
        "pierce_events": pierce_count_events,
        "t_reform_start": t_reform_start,
        "team_cols": team_cols,
        "cols": cols,
        "rows": rows,
        "ts": int(ts),
        "ox_g": int(ox_g),
        "oy_g": int(oy_g),
        "gap": int(cfg["grid"]["tile_gap"]),
        "orb_r": int(round(orb_r)),
    }
    return frames, events, meta


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h, fps = int(cfg["width"]), int(cfg["height"]), int(cfg["fps"])

    print("[0/3] Calibrating honest symmetric seed (ZERO cheats, natural 100% win >= 62s)...", flush=True)
    seed_win, cal_win_t, cal_winner, cal_conv, cal_reinf = calibrate_seed(cfg)
    wname = cfg["teams"]["cyan"]["name"] if cal_winner == 0 else cfg["teams"]["gold"]["name"]
    print(f"      FOUND seed={seed_win} | winner={wname} @ {cal_win_t:.2f}s | conv={cal_conv} | reinf={cal_reinf} (in {time.time() - t0:.2f}s)", flush=True)

    print("[1/3] Simulating full match + smooth reform...", flush=True)
    t_sim = time.time()
    frames, events, meta = simulate(cfg, seed_win)
    assert abs(meta["win_t"] - cal_win_t) < 0.02, f"Calibration drift: sim={meta['win_t']:.3f} vs cal={cal_win_t:.3f}"
    print(f"      Done in {time.time() - t_sim:.2f}s | total={meta['duration']:.2f}s ({meta['total_frames']} frames) | "
          f"{len(events)} audio | conv={len(meta['conversions'])} | reinf={len(meta['reinforcements'])} | pierce={meta['pierce_events']}", flush=True)
    for rt, rtm, pct in meta["reinforcements"]:
        print(f"      REINFORCE @ {rt:5.2f}s | {rtm} crossed {pct}% (+1 orb)", flush=True)
    for ct, frm, to, cr, cc in meta["conversions"]:
        print(f"      CONVERT   @ {ct:5.2f}s | {frm} -> {to} (cell {cr},{cc})", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        t_aud = time.time()
        print("[2/3] Synthesizing musical duel audio (circular seamless reverb)...", flush=True)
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
        print(f"      Done in {time.time() - t_aud:.2f}s", flush=True)

        ox_g, oy_g = meta["ox_g"], meta["oy_g"]
        cols, rows, ts, gap = meta["cols"], meta["rows"], meta["ts"], meta["gap"]
        aw, ah = cols * ts, rows * ts
        orb_r = meta["orb_r"]
        tc = meta["team_cols"]
        bg = build_background(w, h, w // 2, oy_g + ah // 2, cfg["bg"]["center"], cfg["bg"]["edge"])

        # Pre-draw subtle outer arena border on background
        cv2.rectangle(bg, (ox_g - 4, oy_g - 4), (ox_g + aw + 4, oy_g + ah + 4), (65, 78, 108), 3, cv2.LINE_AA)

        font_path = cfg["font_path"]
        font_pct = ImageFont.truetype(font_path, 52)
        font_title = ImageFont.truetype(font_path, 42)
        font_sub = ImageFont.truetype(font_path, 26)
        font_banner = ImageFont.truetype(font_path, 74)

        title_sp = make_text_sprite(cfg["title"], font_title, (240, 244, 255), (120, 190, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (150, 165, 205), None, glow_pad=8)
        cyan_lbl_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        gold_lbl_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        banner_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

        def get_pct_sprite(team: int, pct: int) -> Tuple[np.ndarray, np.ndarray]:
            cache = cyan_lbl_cache if team == 0 else gold_lbl_cache
            if pct not in cache:
                c = tc[team]["tile_edge"]
                rgb = (c[2], c[1], c[0])
                txt = f"CYAN {pct}%" if team == 0 else f"{pct}% GOLD"
                cache[pct] = make_text_sprite(txt, font_pct, (255, 255, 255), rgb, glow_pad=12)
            return cache[pct]

        def get_banner(text: str, winner_idx: int) -> Tuple[np.ndarray, np.ndarray]:
            if text not in banner_cache:
                c = tc[winner_idx]["tile_edge"]
                banner_cache[text] = make_text_sprite(text, font_banner, (255, 255, 255), (c[2], c[1], c[0]), glow_pad=22)
            return banner_cache[text]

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
        rng_sh = np.random.default_rng(321)
        bw, bh = w // 4, h // 4
        total_tiles = rows * cols
        bar_x0, bar_x1, bar_y0, bar_y1 = ox_g, ox_g + aw, 275, 299

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None

            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)

                sh = float(st["shake"])
                sx_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                sy_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                gx0, gy0 = ox_g + sx_off, oy_g + sy_off

                # 1. Draw crisp grid tiles
                g = st["grid"]
                fl = st["flash"]
                for r in range(rows):
                    y0 = gy0 + r * ts + gap
                    y1 = y0 + ts - gap * 2
                    for c in range(cols):
                        tm = int(g[r, c])
                        fv = float(fl[r, c])
                        x0 = gx0 + c * ts + gap
                        x1 = x0 + ts - gap * 2
                        fill = tc[tm]["tile_fill"]
                        edge = tc[tm]["tile_edge"]
                        if fv > 0.04:
                            fill = lerp_color(fill, edge, fv * 0.72)
                            edge = lerp_color(edge, (255, 255, 255), fv * 0.55)
                            cv2.rectangle(glow, (x0 // 4, y0 // 4), (x1 // 4, y1 // 4),
                                          (int(edge[0] * fv * 0.7), int(edge[1] * fv * 0.7), int(edge[2] * fv * 0.7)), -1)
                        cv2.rectangle(frame, (x0, y0), (x1, y1), fill, -1)
                        cv2.rectangle(frame, (x0, y0), (x1, y1), edge, 1, cv2.LINE_AA)

                # Arena outer frame glow
                cv2.rectangle(frame, (gx0 - 4, gy0 - 4), (gx0 + aw + 4, gy0 + ah + 4), (105, 125, 170), 2, cv2.LINE_AA)

                # 2. Shockwaves
                for sw_x, sw_y, sw_r, sw_col, sw_a in st["shockwaves"]:
                    ip = (int(round(gx0 + sw_x)), int(round(gy0 + sw_y)))
                    col_s = (int(sw_col[0] * sw_a), int(sw_col[1] * sw_a), int(sw_col[2] * sw_a))
                    cv2.circle(frame, ip, int(round(sw_r)), col_s, 5, cv2.LINE_AA)
                    cv2.circle(glow, (ip[0] // 4, ip[1] // 4), max(1, int(round(sw_r / 4.0))), col_s, 2, cv2.LINE_AA)

                # 3. Particles
                for px, py, pcol, psz, pa in st["particles"]:
                    if pa <= 0.03:
                        continue
                    ip = (int(round(gx0 + px)), int(round(gy0 + py)))
                    c_p = (int(pcol[0] * pa), int(pcol[1] * pa), int(pcol[2] * pa))
                    rad = max(1, int(round(psz)))
                    cv2.circle(frame, ip, rad, c_p, -1, cv2.LINE_AA)

                # 4. Orbs + comet trails + Super Pierce white-hot halo
                for ox_p, oy_p, tm, trail, pierce_left, orb_scale in st["orbs"]:
                    if orb_scale <= 0.05:
                        continue
                    tr_col = (255, 255, 255) if pierce_left > 0 else tc[tm]["trail"]
                    ob_col = tc[tm]["orb"]
                    cur_r = max(2, int(round(orb_r * orb_scale)))
                    if len(trail) >= 2:
                        tlen = len(trail)
                        for ti in range(1, tlen):
                            frac = ti / tlen
                            p1 = (int(round(gx0 + trail[ti - 1][0])), int(round(gy0 + trail[ti - 1][1])))
                            p2 = (int(round(gx0 + trail[ti][0])), int(round(gy0 + trail[ti][1])))
                            cc = (int(tr_col[0] * frac * 0.78), int(tr_col[1] * frac * 0.78), int(tr_col[2] * frac * 0.78))
                            cv2.line(frame, p1, p2, cc, max(1, int(round(cur_r * frac * (1.35 if pierce_left > 0 else 1.15)))), cv2.LINE_AA)
                    ip = (int(round(gx0 + ox_p)), int(round(gy0 + oy_p)))
                    if pierce_left > 0:
                        # Bright Super Pierce aura ring
                        cv2.circle(frame, ip, cur_r + 7, (255, 255, 255), 3, cv2.LINE_AA)
                        cv2.circle(glow, (ip[0] // 4, ip[1] // 4), max(3, cur_r // 2 + 4), (255, 255, 255), -1, cv2.LINE_AA)
                    # Dark outline ring so orb pops clearly over same-color territory
                    cv2.circle(frame, ip, cur_r + 3, (12, 16, 26), -1, cv2.LINE_AA)
                    cv2.circle(frame, ip, cur_r, ob_col, -1, cv2.LINE_AA)
                    cv2.circle(frame, ip, max(2, cur_r // 2 + 1), (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(glow, (ip[0] // 4, ip[1] // 4), max(2, cur_r // 2 + 2), tr_col, -1, cv2.LINE_AA)

                # 5. Quarter-res Gaussian bloom composite
                blur = cv2.GaussianBlur(glow, (0, 0), 6.0)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # 6. Tug-of-war top bar + live percentage + orb pips (Mobile Safe Zone)
                c0, c1 = st["counts"]
                p0 = int(round(c0 * 100.0 / total_tiles))
                p1 = 100 - p0
                split_x = int(round(bar_x0 + aw * (c0 / total_tiles)))
                cv2.rectangle(frame, (bar_x0, bar_y0), (split_x, bar_y1), tc[0]["bar"], -1)
                cv2.rectangle(frame, (split_x, bar_y0), (bar_x1, bar_y1), tc[1]["bar"], -1)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x1, bar_y1), (220, 230, 250), 2, cv2.LINE_AA)
                cv2.line(frame, (split_x, bar_y0 - 4), (split_x, bar_y1 + 4), (255, 255, 255), 3, cv2.LINE_AA)

                blit_sprite(frame, get_pct_sprite(0, p0), bar_x0 + 145, 225, 1.0)
                blit_sprite(frame, get_pct_sprite(1, p1), bar_x1 - 145, 225, 1.0)

                # Live orb count pips centered between percentages
                o0, o1 = st["team_orbs"]
                pip_x = w // 2 - ((o0 + o1 - 1) * 26) // 2
                for k in range(o0):
                    cv2.circle(frame, (pip_x + k * 26, 227), 8, tc[0]["orb"], -1, cv2.LINE_AA)
                for k in range(o1):
                    cv2.circle(frame, (pip_x + (o0 + k) * 26, 227), 8, tc[1]["orb"], -1, cv2.LINE_AA)

                # Winner banner during celebration
                if st["banner"] and st["banner_alpha"] > 0.02:
                    blit_sprite(frame, get_banner(st["banner"], meta["winner"]), w // 2, oy_g + ah // 2, float(st["banner_alpha"]))

                # Bottom title (clear of IG/TikTok caption zone)
                blit_sprite(frame, title_sp, w // 2, 1575, 0.94)
                blit_sprite(frame, sub_sp, w // 2, 1625, 0.78)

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
        print("Usage: python territory_war.py <episode.json> <output.mp4>")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    render_video(cfg, Path(sys.argv[2]))


if __name__ == "__main__":
    main()

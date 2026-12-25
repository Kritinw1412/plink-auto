"""Laser Splitter Vault — 100% honest gravity + elastic collisions, rotating laser splits armed orbs x2 up to 256 limit, seamless loop."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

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


def sample_stops_bgr(stops: List[Tuple[float, Tuple[int, int, int]]], t: float) -> Tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if t <= p1:
            local = 0.0 if p1 <= p0 else (t - p0) / (p1 - p0)
            return lerp_color(c0, c1, local)
    return stops[-1][1]


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4.0 * t * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 3) / 2.0


def build_background(w: int, h: int, cx: int, cy: int, center_hex: str, edge_hex: str) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - cx) / 590.0) ** 2 + ((yy - cy) / 860.0) ** 2)
    t = np.clip(dist, 0.0, 1.0) ** 1.35
    c_in = np.array(hex_to_bgr(center_hex), dtype=np.float32)
    c_out = np.array(hex_to_bgr(edge_hex), dtype=np.float32)
    bg = c_in[None, None, :] * (1.0 - t[:, :, None]) + c_out[None, None, :] * t[:, :, None]
    rng = np.random.default_rng(606)
    noise = rng.integers(-2, 3, size=(h, w, 1), dtype=np.int16)
    return np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def make_text_sprite(
    text: str,
    font: ImageFont.FreeTypeFont,
    color_rgb: Tuple[int, int, int],
    glow_rgb: Tuple[int, int, int] | None = None,
    glow_pad: int = 14,
) -> Tuple[np.ndarray, np.ndarray]:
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
        glow_layer = cv2.GaussianBlur(arr[:, :, :3], (0, 0), 7.0)
        glow_a = cv2.GaussianBlur(arr[:, :, 3], (0, 0), 7.0)
        fg_a = arr[:, :, 3].astype(np.float32) / 255.0
        ga = (glow_a.astype(np.float32) / 255.0) * 0.54
        out_a = np.clip(fg_a + ga * (1.0 - fg_a), 0.0, 1.0)
        out_rgb = np.zeros_like(arr[:, :, :3], dtype=np.float32)
        for c in range(3):
            out_rgb[:, :, c] = np.where(
                out_a > 1e-4,
                (arr[:, :, c].astype(np.float32) * fg_a + glow_layer[:, :, c].astype(np.float32) * ga * (1.0 - fg_a))
                / np.maximum(out_a, 1e-4),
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


def initial_orb(cfg: dict, seed: int) -> Tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    x = float(rng.uniform(-95.0, 95.0))
    y = float(rng.uniform(-310.0, -245.0))
    vx = float(rng.choice([-1.0, 1.0]) * rng.uniform(340.0, 480.0))
    vy = float(rng.uniform(120.0, 260.0))
    return x, y, vx, vy


def resolve_pair_collisions(x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, n: int, orb_r: float, rest: float) -> int:
    """Vectorized equal-mass elastic circle-circle collision resolution."""
    if n < 2:
        return 0
    min_d = 2.0 * orb_r
    min_d2 = min_d * min_d
    px = x[:n]
    py = y[:n]
    dx = px[None, :] - px[:, None]
    dy = py[None, :] - py[:, None]
    d2 = dx * dx + dy * dy
    iu, ju = np.triu_indices(n, k=1)
    pair_d2 = d2[iu, ju]
    hits = np.flatnonzero(pair_d2 < min_d2)
    if hits.size == 0:
        return 0
    for h_idx in hits:
        i = int(iu[h_idx])
        j = int(ju[h_idx])
        ddx = x[j] - x[i]
        ddy = y[j] - y[i]
        d = math.hypot(ddx, ddy)
        if d < 1e-6:
            nx, ny, overlap = 1.0, 0.0, min_d * 0.5
        else:
            nx, ny = ddx / d, ddy / d
            overlap = (min_d - d) * 0.5
        x[i] -= nx * overlap
        y[i] -= ny * overlap
        x[j] += nx * overlap
        y[j] += ny * overlap
        rvx = vx[j] - vx[i]
        rvy = vy[j] - vy[i]
        vn = rvx * nx + rvy * ny
        if vn < 0.0:
            imp = -(1.0 + rest) * vn * 0.5
            vx[i] -= imp * nx
            vy[i] -= imp * ny
            vx[j] += imp * nx
            vy[j] += imp * ny
    return int(hits.size)


def simulate_step(
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    cd: np.ndarray,
    n: int,
    theta: float,
    cfg: dict,
    dt: float,
) -> Tuple[int, List[Tuple[float, float, int]], int]:
    """Advance physics by 1 substep. Returns (new_n, split_positions, wall_hits)."""
    r_arena = float(cfg["arena_radius"])
    orb_r = float(cfg["orb_radius"])
    max_orbs = int(cfg["max_orbs"])
    grav = float(cfg["gravity"])
    half_len = float(cfg["beam_half_len"])
    split_cd = float(cfg["split_cooldown"])
    rest = float(cfg["restitution"])
    min_sp = float(cfg["min_speed"])
    max_sp = float(cfg["max_speed"])

    prev_x = x[:n].copy()
    prev_y = y[:n].copy()

    vy[:n] += grav * dt
    x[:n] += vx[:n] * dt
    y[:n] += vy[:n] * dt
    cd[:n] = np.maximum(0.0, cd[:n] - dt)

    # 1. Pairwise orb-orb collisions
    resolve_pair_collisions(x, y, vx, vy, n, orb_r, rest)

    # 2. Rotating laser crossing detection & split (x2)
    ux, uy = math.cos(theta), math.sin(theta)
    nx, ny = -uy, ux
    d_prev = prev_x * nx + prev_y * ny
    d_curr = x[:n] * nx + y[:n] * ny
    mid_u = 0.5 * ((prev_x + x[:n]) * ux + (prev_y + y[:n]) * uy)
    crossed = ((d_prev <= 0.0) & (d_curr > 0.0)) | ((d_prev >= 0.0) & (d_curr < 0.0))
    in_seg = np.abs(mid_u) <= (half_len + orb_r * 0.25)
    split_candidates = np.flatnonzero(crossed & in_seg & (cd[:n] <= 0.0))

    splits: List[Tuple[float, float, int]] = []
    ang_div = math.radians(22.0)
    ca, sa = math.cos(ang_div), math.sin(ang_div)
    for idx_arr in split_candidates:
        if n >= max_orbs:
            break
        i = int(idx_arr)
        ox, oy = float(x[i]), float(y[i])
        ovx, ovy = float(vx[i]), float(vy[i])
        sp = math.hypot(ovx, ovy)
        if sp < min_sp:
            s = min_sp / max(sp, 1e-6)
            ovx *= s
            ovy *= s
        # Parent veers +22 deg, child veers -22 deg
        vx[i] = ovx * ca - ovy * sa
        vy[i] = ovx * sa + ovy * ca
        vx[n] = ovx * ca + ovy * sa
        vy[n] = -ovx * sa + ovy * ca
        off = orb_r * 0.58
        x[i] = ox + nx * off
        y[i] = oy + ny * off
        x[n] = ox - nx * off
        y[n] = oy - ny * off
        cd[i] = split_cd
        cd[n] = split_cd
        splits.append((ox, oy, n + 1))
        n += 1

    # 3. Circular vault wall reflection
    dist = np.hypot(x[:n], y[:n])
    lim = r_arena - orb_r
    outside = dist > lim
    wall_hits = 0
    if np.any(outside):
        idxs = np.flatnonzero(outside)
        for i_arr in idxs:
            i = int(i_arr)
            d = float(dist[i])
            if d < 1e-6:
                continue
            wnx, wny = float(x[i]) / d, float(y[i]) / d
            x[i] = wnx * lim
            y[i] = wny * lim
            vn = float(vx[i]) * wnx + float(vy[i]) * wny
            if vn > 0.0:
                vx[i] = (float(vx[i]) - 2.0 * vn * wnx) * rest
                vy[i] = (float(vy[i]) - 2.0 * vn * wny) * rest
                wall_hits += 1

    # 4. Keep speeds in crisp energetic range
    sp = np.hypot(vx[:n], vy[:n])
    too_slow = (sp < min_sp) & (sp > 1e-6)
    if np.any(too_slow):
        fac = min_sp / sp[too_slow]
        vx[:n][too_slow] *= fac
        vy[:n][too_slow] *= fac
    too_fast = sp > max_sp
    if np.any(too_fast):
        fac = max_sp / sp[too_fast]
        vx[:n][too_fast] *= fac
        vy[:n][too_fast] *= fac

    return n, splits, wall_hits


def simulate_fast(cfg: dict, seed: int, max_sec: float = 100.0) -> dict | None:
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_frame = 1.0 / fps
    dt = dt_frame / substeps
    max_orbs = int(cfg["max_orbs"])
    omega = float(cfg["beam_omega"])

    x = np.zeros(max_orbs, dtype=np.float64)
    y = np.zeros(max_orbs, dtype=np.float64)
    vx = np.zeros(max_orbs, dtype=np.float64)
    vy = np.zeros(max_orbs, dtype=np.float64)
    cd = np.zeros(max_orbs, dtype=np.float64)
    x[0], y[0], vx[0], vy[0] = initial_orb(cfg, seed)
    cd[0] = 0.0
    n = 1
    t_16 = t_64 = None
    max_frames = int(max_sec * fps)

    for f_idx in range(1, max_frames + 1):
        t_frame = f_idx * dt_frame
        for si in range(substeps):
            t_sub = (f_idx - 1) * dt_frame + (si + 1) * dt
            theta = t_sub * omega
            n, _, _ = simulate_step(x, y, vx, vy, cd, n, theta, cfg, dt)
            if t_16 is None and n >= 16:
                t_16 = t_frame
            if t_64 is None and n >= 64:
                t_64 = t_frame
            if n >= max_orbs:
                return {"seed": seed, "t_climax": t_frame, "t_16": t_16, "t_64": t_64}
    return None


def calibrate_seed(cfg: dict) -> int:
    best = None
    best_score = 1e9
    for seed in range(20266000, 20266021):
        res = simulate_fast(cfg, seed, max_sec=82.0)
        if not res:
            continue
        tc = res["t_climax"]
        t16 = res["t_16"] or 0.0
        t64 = res["t_64"] or 0.0
        if not (59.5 <= tc <= 74.0):
            continue
        if not (20.0 <= t16 <= 42.0 and 36.0 <= t64 <= 56.0 and (tc - t64) >= 6.0):
            continue
        score = abs(tc - 64.0) + 0.35 * abs((tc - t64) - 11.0)
        if score < best_score:
            best_score = score
            best = res
        if tc <= 67.5 and score < 8.0:
            break
    if best is None:
        for seed in range(20266000, 20266021):
            res = simulate_fast(cfg, seed, max_sec=90.0)
            if res and 59.5 <= res["t_climax"] <= 82.0:
                print(
                    f"[CALIBRATE-FALLBACK] seed={res['seed']} climax={res['t_climax']:.2f}s "
                    f"(t16={res['t_16']:.1f}s, t64={res['t_64']:.1f}s)",
                    flush=True,
                )
                return int(res["seed"])
        raise RuntimeError("calibrate_seed: no seed hit 256 limit within [59.5, 82.0]s")
    print(
        f"[CALIBRATE] seed={best['seed']} climax={best['t_climax']:.2f}s "
        f"(t16={best['t_16']:.1f}s, t64={best['t_64']:.1f}s, finale={best['t_climax']-best['t_64']:.1f}s)",
        flush=True,
    )
    return int(best["seed"])


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h = int(cfg["width"]), int(cfg["height"])
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_frame = 1.0 / fps
    dt = dt_frame / substeps
    cx, cy = int(cfg["center"][0]), int(cfg["center"][1])
    r_arena = float(cfg["arena_radius"])
    orb_r = float(cfg["orb_radius"])
    max_orbs = int(cfg["max_orbs"])
    half_len = float(cfg["beam_half_len"])
    omega = float(cfg["beam_omega"])
    hold_sec = float(cfg["climax_hold_sec"])
    reform_sec = float(cfg["reform_sec"])
    pal = cfg["palette"]
    ring_base = hex_to_bgr(pal["ring_base"])
    laser_bgr = hex_to_bgr(pal["laser_glow"])
    stops = [(float(p), hex_to_bgr(c)) for p, c in pal["orb_stops"]]
    scale_hz = list(cfg["scale_hz"])

    seed = cfg.get("seed")
    if seed is None:
        print("[1/3] Calibrating honest seed for natural 256-orb limit breach...", flush=True)
        seed = calibrate_seed(cfg)
    else:
        seed = int(seed)
        print(f"[1/3] Using configured seed={seed}", flush=True)

    # Full simulation collecting compact frame states
    x = np.zeros(max_orbs, dtype=np.float64)
    y = np.zeros(max_orbs, dtype=np.float64)
    vx = np.zeros(max_orbs, dtype=np.float64)
    vy = np.zeros(max_orbs, dtype=np.float64)
    cd = np.zeros(max_orbs, dtype=np.float64)
    x0, y0, vx0, vy0 = initial_orb(cfg, seed)
    x[0], y[0], vx[0], vy[0] = x0, y0, vx0, vy0
    cd[0] = 0.0
    n = 1

    # Maintain per-orb hue index based on spawn order & track short trails for first 24 orbs
    orb_frac = np.zeros(max_orbs, dtype=np.float32)
    trail_hist: List[Tuple[float, float]] = []
    particles: List[Particle] = []
    audio_events: List[Tuple[str, float, float, float, int]] = []
    rng_fx = np.random.default_rng(seed + 77)

    # Vault shatter arc segments (24 segments)
    n_seg = 24
    seg_ang = 360.0 / n_seg
    seg_vels = [
        (float(rng_fx.uniform(220.0, 560.0)), float(rng_fx.uniform(-42.0, 42.0)))
        for _ in range(n_seg)
    ]

    frames: List[dict] = []
    t_climax: float | None = None
    laser_flash = 0.0
    shake = 0.0
    last_wall_snd = -1.0

    def step_fx(dt_f: float) -> None:
        nonlocal laser_flash, shake
        laser_flash *= 0.80
        shake *= 0.82
        nxt: List[Particle] = []
        for p in particles:
            p.life -= dt_f
            if p.life > 0.0:
                p.x += p.vx * dt_f
                p.y += p.vy * dt_f
                p.vx *= 0.95
                p.vy *= 0.95
                nxt.append(p)
        particles[:] = nxt

    def snap(phase: str, theta: float, n_cur: int, pos_x: np.ndarray, pos_y: np.ndarray,
             armed: np.ndarray, fracs: np.ndarray, shock_r: float = 0.0, shock_a: float = 0.0,
             banner_a: float = 0.0, seg_p: float = 0.0, bar_pct: float | None = None,
             orb_scale: float = 1.0, trail_snap: List[Tuple[float, float]] | None = None,
             beam_a: float = 1.0) -> None:
        p_val = (n_cur / max_orbs) * 100.0 if bar_pct is None else bar_pct
        frames.append({
            "phase": phase,
            "theta": theta,
            "n": n_cur,
            "x": pos_x.copy(),
            "y": pos_y.copy(),
            "armed": armed.copy(),
            "fracs": fracs.copy(),
            "laser_flash": laser_flash,
            "shake": shake,
            "shock_r": shock_r,
            "shock_a": shock_a,
            "banner_a": banner_a,
            "seg_p": seg_p,
            "bar_pct": p_val,
            "orb_scale": orb_scale,
            "beam_a": beam_a,
            "trail": list(trail_snap) if trail_snap else [],
            "particles": [(p.x, p.y, p.color, p.size, p.life / p.max_life) for p in particles],
        })

    # Frame 0 — exact initial state
    snap("play", 0.0, 1, x[:1], y[:1], np.array([True]), np.array([0.0]), trail_snap=[])

    max_phys_frames = int(105.0 * fps)
    for f_idx in range(1, max_phys_frames + 1):
        t_frame = f_idx * dt_frame
        step_fx(dt_frame)
        hit_climax = False
        theta_now = t_frame * omega
        wall_hits_f = 0

        for si in range(substeps):
            t_sub = (f_idx - 1) * dt_frame + (si + 1) * dt
            theta_now = t_sub * omega
            prev_n = n
            n, splits, wh = simulate_step(x, y, vx, vy, cd, n, theta_now, cfg, dt)
            wall_hits_f += wh
            if splits:
                for sx, sy, new_cnt in splits:
                    f_new = min(1.0, (new_cnt - 1) / (max_orbs - 1))
                    orb_frac[new_cnt - 1] = f_new
                    col_sp = sample_stops_bgr(stops, f_new)
                    laser_flash = min(1.0, laser_flash + 0.55)
                    shake = max(shake, 1.5 + 5.5 * f_new)
                    if len(particles) < 280:
                        for _ in range(5):
                            ang = float(rng_fx.uniform(0.0, math.tau))
                            spd = float(rng_fx.uniform(110.0, 340.0))
                            particles.append(Particle(sx, sy, math.cos(ang) * spd, math.sin(ang) * spd, lerp_color(col_sp, (255, 255, 255), 0.45), 0.34, 0.34, float(rng_fx.uniform(2.5, 5.2))))
                    # Rising split chime
                    note_idx = min(len(scale_hz) - 1, int(math.log2(max(1, new_cnt)) * 1.65) + (new_cnt % 3))
                    pan = float(np.clip(sx / r_arena * 0.72, -0.75, 0.75))
                    audio_events.append(("bounce", t_sub, float(np.clip(0.55 + 0.45 * f_new, 0.5, 1.0)), pan, note_idx))
                if n >= max_orbs:
                    t_climax = t_frame
                    hit_climax = True
                    break

        if wall_hits_f > 0 and (t_frame - last_wall_snd) > 0.095 and not hit_climax:
            last_wall_snd = t_frame
            note_idx = (f_idx // 6) % 8
            audio_events.append(("bounce", t_frame, 0.30, float(rng_fx.uniform(-0.45, 0.45)), note_idx))

        if n == 1:
            trail_hist.append((float(x[0]), float(y[0])))
            if len(trail_hist) > 18:
                trail_hist.pop(0)
        else:
            trail_hist.clear()

        if hit_climax:
            for k in range(110):
                ang = (k / 110.0) * math.tau + float(rng_fx.uniform(-0.04, 0.04))
                spd = float(rng_fx.uniform(240.0, 820.0))
                col_p = lerp_color(laser_bgr, (61, 200, 255), float(rng_fx.uniform(0.0, 1.0)))
                particles.append(Particle(math.cos(ang) * r_arena * 0.85, math.sin(ang) * r_arena * 0.85, math.cos(ang) * spd, math.sin(ang) * spd, col_p, 1.15, 1.15, float(rng_fx.uniform(3.5, 8.0))))
            audio_events.append(("shatter", t_frame, 1.2, 0.0, 11))
            shake = 20.0
            snap("climax", theta_now, max_orbs, x[:max_orbs], y[:max_orbs], cd[:max_orbs] <= 0.0, orb_frac[:max_orbs], shock_r=r_arena, shock_a=1.0, banner_a=1.0, seg_p=0.0, beam_a=1.0)
            break

        snap("play", theta_now, n, x[:n], y[:n], cd[:n] <= 0.0, orb_frac[:n], trail_snap=trail_hist)

    if t_climax is None:
        raise RuntimeError(f"Seed {seed} did not reach 256 orbs within {max_phys_frames / fps:.1f}s")

    # Climax hold (0.9s) — vault ring shatters outward
    climax_theta = t_climax * omega
    climax_x = x[:max_orbs].copy()
    climax_y = y[:max_orbs].copy()
    hold_frames = int(round(hold_sec * fps))
    for i in range(1, hold_frames + 1):
        u = i / hold_frames
        step_fx(dt_frame)
        # Orbs drift outward slightly as vault bursts
        drift = 1.0 + u * 0.20
        shock_r = r_arena + u * 260.0
        shock_a = max(0.0, (1.0 - u) ** 1.35)
        banner_a = min(1.0, u * 4.5) * (1.0 if u < 0.78 else max(0.0, (1.0 - u) / 0.22))
        snap(
            "climax", climax_theta + i * dt_frame * omega, max_orbs,
            climax_x * drift, climax_y * drift, np.zeros(max_orbs, dtype=bool), orb_frac[:max_orbs],
            shock_r=shock_r, shock_a=shock_a, banner_a=banner_a, seg_p=u, beam_a=max(0.0, 1.0 - u * 0.8),
        )

    # Reform (2.3s) — vortex implode back into exact Frame-0 single cyan orb & intact ring
    reform_frames = int(round(reform_sec * fps))
    t_reform = t_climax + hold_sec
    start_x = climax_x * 1.20
    start_y = climax_y * 1.20
    ang_start = np.arctan2(start_y, start_x)
    rad_start = np.hypot(start_x, start_y)
    # Snap laser smoothly back to multiple of pi (identical line to theta=0!)
    th_end_base = climax_theta + hold_frames * dt_frame * omega
    target_theta = math.ceil(th_end_base / math.pi) * math.pi

    for i in range(1, reform_frames + 1):
        u = i / reform_frames
        e = ease_in_out_cubic(u)
        step_fx(dt_frame)
        if u > 0.72:
            fade = max(0.0, (1.0 - u) / 0.28)
            for p in particles:
                p.life = min(p.life, p.max_life * fade)
        swirl = (1.0 - e) * 1.65 * u
        rr = rad_start * (1.0 - e)
        cur_x = (1.0 - e) * (rr * np.cos(ang_start + swirl)) + e * x0
        cur_y = (1.0 - e) * (rr * np.sin(ang_start + swirl)) + e * y0
        # Sub-sample visual orb count smoothly down from 256 -> 1
        cur_n_hud = max(1, int(round((1.0 - e) * max_orbs + e * 1)))
        cur_pct = (1.0 - e) * 100.0 + e * (100.0 / max_orbs)
        cur_theta = (1.0 - e) * th_end_base + e * target_theta
        cur_fracs = orb_frac[:max_orbs] * (1.0 - e)
        seg_p = max(0.0, 1.0 - ease_in_out_cubic(min(1.0, u * 1.15)))
        beam_a = min(1.0, 0.2 + u * 0.8)
        if i == reform_frames:
            particles.clear()
            laser_flash = 0.0
            shake = 0.0
            snap("reform", 0.0, 1, np.array([x0]), np.array([y0]), np.array([True]), np.array([0.0]), seg_p=0.0, bar_pct=100.0 / max_orbs, beam_a=1.0)
        else:
            snap("reform", cur_theta, cur_n_hud, cur_x, cur_y, np.zeros(max_orbs, dtype=bool), cur_fracs, seg_p=seg_p, bar_pct=cur_pct, orb_scale=max(0.55, 1.0 - 0.35 * e) if cur_n_hud > 1 else 1.0, beam_a=beam_a)

    duration = len(frames) / fps
    print(f"      Simulated {len(frames)} frames | duration={duration:.4f}s | climax={t_climax:.2f}s | audio_events={len(audio_events)}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "ep06_audio.wav"
        print("[2/3] Synthesizing procedural D-minor audio with circular reverb...", flush=True)
        render_audio(
            audio_events,
            duration=duration,
            scale_hz=scale_hz,
            t_climax=t_climax,
            t_reform=t_reform,
            out_wav_path=wav_path,
            sr=48000,
            master_gain_db=-1.5,
        )

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 44)
        font_big = ImageFont.truetype(font_path, 68)
        font_sub = ImageFont.truetype(font_path, 34)
        font_title = ImageFont.truetype(font_path, 52)
        font_banner = ImageFont.truetype(font_path, 82)

        bg = build_background(w, h, cx, cy, pal["bg_center"], pal["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (255, 95, 175), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], font_title, (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        banner_sp = make_text_sprite("256 LIMIT BREACH", font_banner, (255, 240, 195), (255, 80, 175), glow_pad=26)

        bar_w, bar_h = 620, 20
        bar_x0, bar_y0 = cx - bar_w // 2, 268

        cnt_cache = {}
        pres_cache = {}

        def get_cnt_sp(cnt: int) -> Tuple[np.ndarray, np.ndarray]:
            hot = cnt >= 192
            key = (cnt, hot)
            if key not in cnt_cache:
                g_rgb = (255, 195, 65) if hot else (95, 225, 255)
                cnt_cache[key] = make_text_sprite(f"ORBS {cnt} / {max_orbs}", font_big, (255, 255, 255), g_rgb, glow_pad=16)
            return cnt_cache[key]

        def get_pres_sp(pct_i: int) -> Tuple[np.ndarray, np.ndarray]:
            if pct_i not in pres_cache:
                pres_cache[pct_i] = make_text_sprite(f"VAULT PRESSURE: {pct_i}%", font_sub, (195, 212, 245), None, glow_pad=8)
            return pres_cache[pct_i]

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
            "-i", str(wav_path),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
            "-t", f"{duration:.4f}",
            "-movflags", "+faststart",
            str(out_mp4),
        ]

        print(f"[3/3] Rendering {len(frames)} frames -> {out_mp4} ...", flush=True)
        t_ren = time.time()
        ffmpeg_log = Path(tmpdir) / "ffmpeg_err.log"
        bw, bh = w // 4, h // 4
        rng_sh = np.random.default_rng(666)

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None

            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)

                sh = float(st["shake"])
                sx_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                sy_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                acx, acy = cx + sx_off, cy + sy_off

                frac_overall = st["bar_pct"] / 100.0
                bar_col = sample_stops_bgr(stops, frac_overall)
                rim_col = lerp_color(ring_base, bar_col, 0.25 + 0.55 * frac_overall)

                # 1. Vault ring (intact or shattered into 24 flying arc segments)
                seg_p = float(st["seg_p"])
                if seg_p <= 0.01:
                    cv2.circle(frame, (acx, acy), int(round(r_arena)), rim_col, 7, cv2.LINE_AA)
                    cv2.circle(glow, (acx // 4, acy // 4), max(1, int(round(r_arena / 4.0))), (rim_col[0] // 2, rim_col[1] // 2, rim_col[2] // 2), 2, cv2.LINE_AA)
                else:
                    for s_i in range(n_seg):
                        v_out, rot_sp = seg_vels[s_i]
                        mid_a = math.radians(s_i * seg_ang + seg_ang * 0.5)
                        off_r = v_out * seg_p
                        scx = acx + int(round(math.cos(mid_a) * off_r))
                        scy = acy + int(round(math.sin(mid_a) * off_r))
                        a0 = s_i * seg_ang + rot_sp * seg_p
                        a1 = a0 + seg_ang * 0.90
                        fade = max(0.0, 1.0 - seg_p * 0.65)
                        scol = (int(rim_col[0] * fade), int(rim_col[1] * fade), int(rim_col[2] * fade))
                        cv2.ellipse(frame, (scx, scy), (int(round(r_arena)), int(round(r_arena))), 0.0, a0, a1, scol, 7, cv2.LINE_AA)

                # 2. Rotating laser splitter beam
                ba = float(st["beam_a"])
                if ba > 0.02:
                    th = float(st["theta"])
                    ux, uy = math.cos(th), math.sin(th)
                    p1 = (int(round(acx - ux * half_len)), int(round(acy - uy * half_len)))
                    p2 = (int(round(acx + ux * half_len)), int(round(acy + uy * half_len)))
                    fl = float(st["laser_flash"])
                    glow_w = int(round(12 + fl * 12))
                    core_w = int(round(4 + fl * 4))
                    bc = lerp_color(laser_bgr, (255, 255, 255), fl * 0.45)
                    b_out = (int(bc[0] * ba), int(bc[1] * ba), int(bc[2] * ba))
                    cv2.line(frame, p1, p2, b_out, glow_w, cv2.LINE_AA)
                    cv2.line(frame, p1, p2, (int(255 * ba), int(255 * ba), int(255 * ba)), core_w, cv2.LINE_AA)
                    cv2.line(glow, (p1[0] // 4, p1[1] // 4), (p2[0] // 4, p2[1] // 4), (int(b_out[0] * 0.8), int(b_out[1] * 0.8), int(b_out[2] * 0.8)), max(2, glow_w // 4), cv2.LINE_AA)
                    # End emitter nodes
                    for ep in (p1, p2):
                        cv2.circle(frame, ep, 11, b_out, -1, cv2.LINE_AA)
                        cv2.circle(frame, ep, 5, (int(255 * ba), int(255 * ba), int(255 * ba)), -1, cv2.LINE_AA)

                # 3. Single-orb additive opening trail
                trail = st["trail"]
                if len(trail) >= 2:
                    tl = np.zeros_like(frame)
                    c0 = stops[0][1]
                    tlen = len(trail)
                    for ti in range(1, tlen):
                        frac = (ti / tlen) ** 1.35
                        q1 = (int(round(acx + trail[ti - 1][0])), int(round(acy + trail[ti - 1][1])))
                        q2 = (int(round(acx + trail[ti][0])), int(round(acy + trail[ti][1])))
                        tc = (int(c0[0] * frac * 0.48), int(c0[1] * frac * 0.48), int(c0[2] * frac * 0.48))
                        cv2.line(tl, q1, q2, tc, max(2, int(round(orb_r * frac * 0.9))), cv2.LINE_AA)
                    cv2.add(frame, tl, dst=frame)

                # 4. Shockwave
                if st["shock_a"] > 0.02:
                    sa = float(st["shock_a"])
                    cs = (int(200 * sa), int(185 * sa), int(255 * sa))
                    cv2.circle(frame, (acx, acy), int(round(st["shock_r"])), cs, 10, cv2.LINE_AA)
                    cv2.circle(glow, (acx // 4, acy // 4), max(1, int(round(st["shock_r"] / 4.0))), cs, 3, cv2.LINE_AA)

                # 5. Orbs (armed orbs display crisp bright white outer ring!)
                px_arr = st["x"]
                py_arr = st["y"]
                armed_arr = st["armed"]
                fracs_arr = st["fracs"]
                cur_r = max(4, int(round(orb_r * float(st["orb_scale"]))))
                m_cnt = len(px_arr)
                # Keep per-orb glow moderate at high counts to avoid white blowout
                g_mul = 0.55 if m_cnt < 32 else (0.28 if m_cnt < 128 else 0.14)
                for oi in range(m_cnt):
                    ix = acx + int(round(float(px_arr[oi])))
                    iy = acy + int(round(float(py_arr[oi])))
                    ocol = sample_stops_bgr(stops, float(fracs_arr[oi]))
                    cv2.circle(frame, (ix, iy), cur_r, lerp_color(ocol, (12, 12, 28), 0.35), -1, cv2.LINE_AA)
                    cv2.circle(frame, (ix, iy), max(2, cur_r - 3), ocol, -1, cv2.LINE_AA)
                    cv2.circle(frame, (ix - max(1, cur_r // 4), iy - max(1, cur_r // 4)), max(2, cur_r // 3), lerp_color(ocol, (255, 255, 255), 0.65), -1, cv2.LINE_AA)
                    if bool(armed_arr[oi]) and st["phase"] == "play":
                        cv2.circle(frame, (ix, iy), cur_r + 1, (255, 255, 255), 2, cv2.LINE_AA)
                    bg_c = (int(ocol[0] * g_mul), int(ocol[1] * g_mul), int(ocol[2] * g_mul))
                    cv2.circle(glow, (ix // 4, iy // 4), max(2, cur_r // 4 + 1), bg_c, -1, cv2.LINE_AA)

                # 6. Sparks
                for px, py, pcol, psz, pa in st["particles"]:
                    if pa <= 0.03:
                        continue
                    ip = (acx + int(round(px)), acy + int(round(py)))
                    cp = (int(pcol[0] * pa), int(pcol[1] * pa), int(pcol[2] * pa))
                    cv2.circle(frame, ip, max(1, int(round(psz))), cp, -1, cv2.LINE_AA)

                # 7. Quarter-res bloom
                blur = cv2.GaussianBlur(glow, (0, 0), 5.6)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # 8. Mobile-safe top HUD (proper cool navy track BGR)
                blit_sprite(frame, hook_sp, cx, 168, 0.96)
                blit_sprite(frame, get_cnt_sp(int(st["n"])), cx, 226, 1.0)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (68, 36, 26), -1)
                fill_w = max(0, min(bar_w, int(round(bar_w * (st["bar_pct"] / 100.0)))))
                if fill_w > 0:
                    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fill_w, bar_y0 + bar_h), bar_col, -1)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (190, 145, 118), 2, cv2.LINE_AA)
                blit_sprite(frame, get_pres_sp(int(round(st["bar_pct"]))), cx, 316, 0.92)

                if st["banner_a"] > 0.02:
                    blit_sprite(frame, banner_sp, cx, cy, float(st["banner_a"]))
                blit_sprite(frame, title_sp, cx, 1555, 0.94)
                blit_sprite(frame, sub_sp, cx, 1608, 0.80)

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
    if len(sys.argv) < 2:
        print("Usage: python laser_splitter.py <episode.json> [output.mp4]")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_mp4 = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(cfg["output"])
    render_video(cfg, out_mp4)


if __name__ == "__main__":
    main()

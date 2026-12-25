"""Crystal Prism Slicer — sweeping laser slices crystal shards x2 inside a glass tank until the pile breaches the 100% limit line, seamless loop."""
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
    rng = np.random.default_rng(707)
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
        d.text(pos, text, font=font, fill=(*glow_rgb, 150))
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


def hex_poly(cx: float, cy: float, r: float, rot: float) -> np.ndarray:
    ang = rot + np.arange(6, dtype=np.float32) * (math.pi / 3.0)
    pts = np.stack([cx + r * np.cos(ang), cy + r * np.sin(ang)], axis=1)
    return np.round(pts).astype(np.int32)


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


def initial_crystal(cfg: dict, seed: int) -> Tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    tk = cfg["tank"]
    x = float((tk["x0"] + tk["x1"]) * 0.5 + rng.uniform(-55.0, 55.0))
    y = float(tk["y0"] + float(cfg["r0"]) + 50.0)
    vx = float(rng.choice([-1.0, 1.0]) * rng.uniform(55.0, 110.0))
    vy = 0.0
    return x, y, vx, vy


def resolve_shard_collisions(x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, r: np.ndarray, n: int, rest: float) -> None:
    if n < 2:
        return
    px = x[:n]
    py = y[:n]
    pr = r[:n]
    dx = px[None, :] - px[:, None]
    dy = py[None, :] - py[:, None]
    sr = pr[None, :] + pr[:, None]
    d2 = dx * dx + dy * dy
    iu, ju = np.triu_indices(n, k=1)
    hits = np.flatnonzero(d2[iu, ju] < (sr[iu, ju] ** 2))
    if hits.size == 0:
        return
    for h_i in hits:
        i = int(iu[h_i])
        j = int(ju[h_i])
        ddx = x[j] - x[i]
        ddy = y[j] - y[i]
        min_d = r[i] + r[j]
        d = math.hypot(ddx, ddy)
        if d < 1e-6:
            nx, ny, ov = 1.0, 0.0, min_d * 0.5
        else:
            nx, ny = ddx / d, ddy / d
            ov = (min_d - d) * 0.5
        mi = r[i] * r[i]
        mj = r[j] * r[j]
        inv_sum = 1.0 / (mi + mj)
        wi = mj * inv_sum
        wj = mi * inv_sum
        x[i] -= nx * ov * 2.0 * wi
        y[i] -= ny * ov * 2.0 * wi
        x[j] += nx * ov * 2.0 * wj
        y[j] += ny * ov * 2.0 * wj
        rvx = vx[j] - vx[i]
        rvy = vy[j] - vy[i]
        vn = rvx * nx + rvy * ny
        if vn < 0.0:
            imp = -(1.0 + rest) * vn * inv_sum * mi * mj
            vx[i] -= imp * nx / mi
            vy[i] -= imp * ny / mi
            vx[j] += imp * nx / mj
            vy[j] += imp * ny / mj


def compute_fill_pct(x: np.ndarray, y: np.ndarray, r: np.ndarray, n: int, tk: dict) -> float:
    """Measure fill honestly from actual stacked crystal area relative to usable tank area."""
    usable_w = float(tk["x1"] - tk["x0"])
    usable_h = float(tk["y1"] - tk["limit_y"])
    # Random hex/circle packing occupies ~66% of bounding box area when flush with limit line
    cap_area = usable_w * usable_h * 0.66
    area = float(np.sum(math.pi * (r[:n] ** 2)))
    return min(100.0, (area / cap_area) * 100.0)


def step_physics(
    x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, r: np.ndarray,
    ang: np.ndarray, ang_v: np.ndarray, cd: np.ndarray, n: int,
    laser_x: float, prev_laser_x: float, cfg: dict, dt: float, rng: np.random.Generator,
) -> Tuple[int, List[Tuple[float, float, float]], float]:
    tk = cfg["tank"]
    x0, x1, y0, y1 = float(tk["x0"]), float(tk["x1"]), float(tk["y0"]), float(tk["y1"])
    grav = float(cfg["gravity"])
    w_rest = float(cfg["wall_restitution"])
    s_rest = float(cfg["shard_restitution"])
    damp = float(cfg["damping"])
    r_min = float(cfg["r_min"])
    s_ratio = float(cfg["split_ratio"])
    max_shards = int(cfg["max_shards"])
    slice_cd = float(cfg["slice_cooldown"])

    vy[:n] += grav * dt
    vx[:n] *= damp
    vy[:n] *= damp
    x[:n] += vx[:n] * dt
    y[:n] += vy[:n] * dt
    ang[:n] += ang_v[:n] * dt
    cd[:n] = np.maximum(0.0, cd[:n] - dt)

    # Vertical laser sweep slicing crystals crossed by laser_x
    lo_x = min(prev_laser_x, laser_x)
    hi_x = max(prev_laser_x, laser_x)
    splits: List[Tuple[float, float, float]] = []
    # Check crossing within crystal core radius
    cand = np.flatnonzero((x[:n] >= lo_x - r[:n] * 0.45) & (x[:n] <= hi_x + r[:n] * 0.45) & (cd[:n] <= 0.0))
    for i_arr in cand:
        if n >= max_shards:
            break
        i = int(i_arr)
        ri = float(r[i])
        nr = max(r_min, ri * s_ratio)
        ox, oy = float(x[i]), float(y[i])
        ovx, ovy = float(vx[i]), float(vy[i])
        lat = float(rng.uniform(115.0, 210.0))
        pop = float(rng.uniform(180.0, 320.0))
        r[i] = nr
        r[n] = nr
        x[i] = max(x0 + nr, ox - nr * 0.55)
        x[n] = min(x1 - nr, ox + nr * 0.55)
        y[n] = oy
        vx[i] = ovx - lat
        vx[n] = ovx + lat
        vy[i] = min(ovy - pop * 0.65, -pop * 0.5)
        vy[n] = min(ovy - pop, -pop * 0.75)
        ang[n] = float(ang[i] + rng.uniform(-0.8, 0.8))
        ang_v[i] = float(rng.uniform(-2.8, -0.8))
        ang_v[n] = float(rng.uniform(0.8, 2.8))
        cd[i] = slice_cd
        cd[n] = slice_cd
        splits.append((ox, oy, nr))
        n += 1

    # Shard-to-shard collisions
    resolve_shard_collisions(x, y, vx, vy, r, n, s_rest)

    # Tank boundaries
    for i in range(n):
        ri = float(r[i])
        if x[i] - ri < x0:
            x[i] = x0 + ri
            vx[i] = abs(vx[i]) * w_rest
        elif x[i] + ri > x1:
            x[i] = x1 - ri
            vx[i] = -abs(vx[i]) * w_rest
        if y[i] + ri > y1:
            y[i] = y1 - ri
            if vy[i] > 0:
                vy[i] = -vy[i] * w_rest
            vx[i] *= 0.94
            ang_v[i] *= 0.92
        elif y[i] - ri < y0:
            y[i] = y0 + ri
            vy[i] = abs(vy[i]) * w_rest

    fill_pct = compute_fill_pct(x, y, r, n, tk)
    return n, splits, fill_pct


def simulate_fast(cfg: dict, seed: int, max_sec: float = 85.0) -> dict | None:
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_frame = 1.0 / fps
    dt = dt_frame / substeps
    tk = cfg["tank"]
    x0_t, x1_t = float(tk["x0"]), float(tk["x1"])
    max_sh = int(cfg["max_shards"])
    l_spd = float(cfg["laser_speed"])

    x = np.zeros(max_sh, dtype=np.float64)
    y = np.zeros(max_sh, dtype=np.float64)
    vx = np.zeros(max_sh, dtype=np.float64)
    vy = np.zeros(max_sh, dtype=np.float64)
    r = np.zeros(max_sh, dtype=np.float64)
    ang = np.zeros(max_sh, dtype=np.float64)
    ang_v = np.zeros(max_sh, dtype=np.float64)
    cd = np.zeros(max_sh, dtype=np.float64)

    x[0], y[0], vx[0], vy[0] = initial_crystal(cfg, seed)
    r[0] = float(cfg["r0"])
    ang_v[0] = 0.65
    n = 1
    lx = x0_t + 30.0
    ldir = 1.0
    rng = np.random.default_rng(seed + 11)
    t_50 = None

    for f_idx in range(1, int(max_sec * fps) + 1):
        tf = f_idx * dt_frame
        for _ in range(substeps):
            prev_lx = lx
            lx += ldir * l_spd * dt
            if lx >= x1_t - 20.0:
                lx = x1_t - 20.0
                ldir = -1.0
            elif lx <= x0_t + 20.0:
                lx = x0_t + 20.0
                ldir = 1.0
            n, _, fill = step_physics(x, y, vx, vy, r, ang, ang_v, cd, n, lx, prev_lx, cfg, dt, rng)
            if t_50 is None and fill >= 50.0:
                t_50 = tf
            if fill >= 100.0 or (n >= max_sh and fill >= 96.0):
                return {"seed": seed, "t_climax": tf, "n": n, "fill": fill, "t_50": t_50}
    return None


def calibrate_seed(cfg: dict) -> int:
    best = None
    best_score = 1e9
    for seed in range(20267000, 20267020):
        res = simulate_fast(cfg, seed, max_sec=82.0)
        if not res:
            continue
        tc = res["t_climax"]
        if 59.5 <= tc <= 74.0:
            score = abs(tc - 64.5)
            if score < best_score:
                best_score = score
                best = res
            if score < 3.5:
                break
    if best is None:
        for seed in range(20267000, 20267020):
            res = simulate_fast(cfg, seed, max_sec=88.0)
            if res and 59.5 <= res["t_climax"] <= 82.0:
                print(f"[CALIBRATE-FALLBACK] seed={res['seed']} climax={res['t_climax']:.2f}s n={res['n']} fill={res['fill']:.1f}%", flush=True)
                return int(res["seed"])
        raise RuntimeError("calibrate_seed: no seed hit 100% tank limit in [59.5, 82.0]s")
    print(f"[CALIBRATE] seed={best['seed']} climax={best['t_climax']:.2f}s n={best['n']} fill={best['fill']:.1f}% (t50={best['t_50'] or 0:.1f}s)", flush=True)
    return int(best["seed"])


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h = int(cfg["width"]), int(cfg["height"])
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_frame = 1.0 / fps
    dt = dt_frame / substeps
    tk = cfg["tank"]
    x0_t, x1_t, y0_t, y1_t = float(tk["x0"]), float(tk["x1"]), float(tk["y0"]), float(tk["y1"])
    limit_y = float(tk["limit_y"])
    max_sh = int(cfg["max_shards"])
    l_spd = float(cfg["laser_speed"])
    hold_sec = float(cfg["climax_hold_sec"])
    reform_sec = float(cfg["reform_sec"])
    pal = cfg["palette"]
    tank_rim = hex_to_bgr(pal["tank_rim"])
    limit_red = hex_to_bgr(pal["limit_red"])
    laser_bgr = hex_to_bgr(pal["laser_core"])
    stops = [(float(p), hex_to_bgr(c)) for p, c in pal["orb_stops"]]
    scale_hz = list(cfg["scale_hz"])

    seed = int(cfg["seed"]) if cfg.get("seed") is not None else calibrate_seed(cfg)

    x = np.zeros(max_sh, dtype=np.float64)
    y = np.zeros(max_sh, dtype=np.float64)
    vx = np.zeros(max_sh, dtype=np.float64)
    vy = np.zeros(max_sh, dtype=np.float64)
    r = np.zeros(max_sh, dtype=np.float64)
    ang = np.zeros(max_sh, dtype=np.float64)
    ang_v = np.zeros(max_sh, dtype=np.float64)
    cd = np.zeros(max_sh, dtype=np.float64)
    orb_frac = np.zeros(max_sh, dtype=np.float32)

    ix0, iy0, ivx0, ivy0 = initial_crystal(cfg, seed)
    x[0], y[0], vx[0], vy[0] = ix0, iy0, ivx0, ivy0
    r[0] = float(cfg["r0"])
    ang_v[0] = 0.65
    n = 1
    lx0 = x0_t + 30.0
    lx = lx0
    ldir = 1.0
    rng = np.random.default_rng(seed + 11)
    rng_fx = np.random.default_rng(seed + 99)

    particles: List[Particle] = []
    audio_events: List[Tuple[str, float, float, float, int]] = []
    frames: List[dict] = []
    laser_flash = 0.0
    shake = 0.0
    t_climax: float | None = None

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
                p.vy += 450.0 * dt_f
                nxt.append(p)
        particles[:] = nxt

    def snap(phase: str, lx_p: float, n_cur: int, fill: float, px: np.ndarray, py: np.ndarray,
             pr: np.ndarray, pa: np.ndarray, pf: np.ndarray, armed: np.ndarray,
             banner_a: float = 0.0, beam_a: float = 1.0, shock_r: float = 0.0, shock_a: float = 0.0) -> None:
        frames.append({
            "phase": phase, "lx": lx_p, "n": n_cur, "fill": fill,
            "x": px.copy(), "y": py.copy(), "r": pr.copy(), "ang": pa.copy(),
            "fracs": pf.copy(), "armed": armed.copy(),
            "laser_flash": laser_flash, "shake": shake, "banner_a": banner_a,
            "beam_a": beam_a, "shock_r": shock_r, "shock_a": shock_a,
            "particles": [(p.x, p.y, p.color, p.size, p.life / p.max_life) for p in particles],
        })

    fill0 = compute_fill_pct(x, y, r, 1, tk)
    snap("play", lx0, 1, fill0, x[:1], y[:1], r[:1], ang[:1], orb_frac[:1], np.array([True]))

    for f_idx in range(1, int(88.0 * fps) + 1):
        tf = f_idx * dt_frame
        step_fx(dt_frame)
        hit_climax = False
        fill = 0.0
        for si in range(substeps):
            t_sub = (f_idx - 1) * dt_frame + (si + 1) * dt
            prev_lx = lx
            lx += ldir * l_spd * dt
            if lx >= x1_t - 20.0:
                lx = x1_t - 20.0
                ldir = -1.0
            elif lx <= x0_t + 20.0:
                lx = x0_t + 20.0
                ldir = 1.0
            n, splits, fill = step_physics(x, y, vx, vy, r, ang, ang_v, cd, n, lx, prev_lx, cfg, dt, rng)
            if splits:
                for sx, sy, nr in splits:
                    f_new = min(1.0, (n - 1) / (max_sh - 1))
                    orb_frac[n - 1] = f_new
                    col_sp = sample_stops_bgr(stops, f_new)
                    laser_flash = min(1.0, laser_flash + 0.45)
                    shake = max(shake, 1.5 + 4.5 * f_new)
                    if len(particles) < 260:
                        for _ in range(4):
                            a_s = float(rng_fx.uniform(0.0, math.tau))
                            sp_s = float(rng_fx.uniform(90.0, 280.0))
                            particles.append(Particle(sx, sy, math.cos(a_s) * sp_s, math.sin(a_s) * sp_s, lerp_color(col_sp, (255, 255, 255), 0.4), 0.36, 0.36, float(rng_fx.uniform(2.5, 5.2))))
                    pan = float(np.clip((sx - 540.0) / 420.0, -0.75, 0.75))
                    note_idx = int(math.log2(max(1, n)) * 1.6 + (n % 3)) % len(scale_hz)
                    audio_events.append(("bounce", t_sub, float(np.clip(0.45 + 0.55 * f_new, 0.4, 1.0)), pan, note_idx))
            if fill >= 100.0 or (n >= max_sh and fill >= 96.0):
                t_climax = tf
                hit_climax = True
                break
        if hit_climax:
            for k in range(100):
                ang_p = float(rng_fx.uniform(0.0, math.tau))
                spd_p = float(rng_fx.uniform(180.0, 720.0))
                particles.append(Particle(540.0 + float(rng_fx.uniform(-360, 360)), limit_y + float(rng_fx.uniform(-40, 280)), math.cos(ang_p) * spd_p, math.sin(ang_p) * spd_p, lerp_color(limit_red, (61, 200, 255), float(rng_fx.uniform(0, 1))), 1.15, 1.15, float(rng_fx.uniform(3.5, 8.0))))
            audio_events.append(("shatter", tf, 1.2, 0.0, 11))
            shake = 18.0
            snap("climax", lx, n, 100.0, x[:n], y[:n], r[:n], ang[:n], orb_frac[:n], np.zeros(n, dtype=bool), banner_a=1.0, shock_r=60.0, shock_a=1.0)
            break
        snap("play", lx, n, fill, x[:n], y[:n], r[:n], ang[:n], orb_frac[:n], cd[:n] <= 0.0)

    if t_climax is None:
        raise RuntimeError(f"Seed {seed} did not reach 100% tank limit.")

    # Climax hold
    hold_f = int(round(hold_sec * fps))
    c_x, c_y, c_r, c_a, c_f = x[:n].copy(), y[:n].copy(), r[:n].copy(), ang[:n].copy(), orb_frac[:n].copy()
    c_n = n
    for i in range(1, hold_f + 1):
        u = i / hold_f
        step_fx(dt_frame)
        ba = min(1.0, u * 4.5) * (1.0 if u < 0.78 else max(0.0, (1.0 - u) / 0.22))
        snap("climax", lx, c_n, 100.0, c_x, c_y, c_r, c_a, c_f, np.zeros(c_n, dtype=bool), banner_a=ba, beam_a=max(0.0, 1.0 - u * 0.8), shock_r=60.0 + u * 520.0, shock_a=max(0.0, (1.0 - u) ** 1.4))

    # Seamless reform back to exact Frame 0 single crystal
    ref_f = int(round(reform_sec * fps))
    t_reform = t_climax + hold_sec
    for i in range(1, ref_f + 1):
        u = i / ref_f
        e = ease_in_out_cubic(u)
        step_fx(dt_frame)
        if u > 0.70:
            fade = max(0.0, (1.0 - u) / 0.30)
            for p in particles:
                p.life = min(p.life, p.max_life * fade)
        cur_x = (1.0 - e) * c_x + e * ix0
        cur_y = (1.0 - e) * c_y + e * iy0
        cur_r = (1.0 - e) * c_r + e * float(cfg["r0"])
        cur_a = (1.0 - e) * c_a
        cur_f = c_f * (1.0 - e)
        cur_lx = (1.0 - e) * lx + e * lx0
        cur_n = max(1, int(round((1.0 - e) * c_n + e * 1)))
        cur_fill = (1.0 - e) * 100.0 + e * fill0
        if i == ref_f:
            particles.clear()
            laser_flash = 0.0
            shake = 0.0
            snap("reform", lx0, 1, fill0, np.array([ix0]), np.array([iy0]), np.array([float(cfg["r0"])]), np.array([0.0]), np.array([0.0]), np.array([True]))
        else:
            snap("reform", cur_lx, cur_n, cur_fill, cur_x, cur_y, cur_r, cur_a, cur_f, np.zeros(c_n, dtype=bool), beam_a=min(1.0, 0.2 + u * 0.8))

    duration = len(frames) / fps
    print(f"      Simulated {len(frames)} frames | duration={duration:.4f}s | climax={t_climax:.2f}s | shards={c_n} | audio_events={len(audio_events)}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "ep07_audio.wav"
        print("[2/3] Synthesizing procedural D-minor audio with circular reverb...", flush=True)
        render_audio(audio_events, duration=duration, scale_hz=scale_hz, t_climax=t_climax, t_reform=t_reform, out_wav_path=wav_path, sr=48000, master_gain_db=-1.5)

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 44)
        font_big = ImageFont.truetype(font_path, 68)
        font_sub = ImageFont.truetype(font_path, 34)
        font_title = ImageFont.truetype(font_path, 52)
        font_banner = ImageFont.truetype(font_path, 86)

        bg = build_background(w, h, 540, 960, pal["bg_center"], pal["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (255, 95, 175), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], font_title, (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        banner_sp = make_text_sprite("100% OVERFLOW", font_banner, (255, 240, 195), (255, 70, 120), glow_pad=26)

        bar_w, bar_h = 620, 20
        bar_x0, bar_y0 = 540 - bar_w // 2, 268
        cnt_cache, fill_cache = {}, {}

        def get_cnt_sp(cnt: int) -> Tuple[np.ndarray, np.ndarray]:
            if cnt not in cnt_cache:
                cnt_cache[cnt] = make_text_sprite(f"SHARDS: {cnt}", font_big, (255, 255, 255), (95, 225, 255) if cnt < 220 else (255, 190, 60), glow_pad=16)
            return cnt_cache[cnt]

        def get_fill_sp(pct_i: int) -> Tuple[np.ndarray, np.ndarray]:
            if pct_i not in fill_cache:
                fill_cache[pct_i] = make_text_sprite(f"TANK FILL: {pct_i}%", font_sub, (195, 212, 245), None, glow_pad=8)
            return fill_cache[pct_i]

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
        rng_sh = np.random.default_rng(777)

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None
            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)
                sh = float(st["shake"])
                sx_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                sy_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                tx0, tx1, ty0, ty1 = int(x0_t) + sx_off, int(x1_t) + sx_off, int(y0_t) + sy_off, int(y1_t) + sy_off
                ly_lim = int(limit_y) + sy_off

                # Red dashed 100% LIMIT line
                for dx in range(tx0 + 8, tx1 - 16, 30):
                    cv2.line(frame, (dx, ly_lim), (min(dx + 16, tx1 - 8), ly_lim), limit_red, 4, cv2.LINE_AA)
                cv2.putText(frame, "100% LIMIT", (tx1 - 165, ly_lim - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.72, limit_red, 2, cv2.LINE_AA)

                # Glass tank rim
                f_bar = st["fill"] / 100.0
                bar_col = sample_stops_bgr(stops, f_bar)
                rim_col = lerp_color(tank_rim, limit_red if f_bar > 0.85 else bar_col, 0.25 + 0.55 * f_bar)
                cv2.rectangle(frame, (tx0, ty0), (tx1, ty1), rim_col, 6, cv2.LINE_AA)

                # Crystal shards (faceted glowing hexagons)
                px_a, py_a, pr_a, pa_a, pf_a, arm_a = st["x"], st["y"], st["r"], st["ang"], st["fracs"], st["armed"]
                m_cnt = len(px_a)
                g_mul = 0.45 if m_cnt < 40 else (0.22 if m_cnt < 150 else 0.11)
                for oi in range(m_cnt):
                    cx_o = float(px_a[oi]) + sx_off
                    cy_o = float(py_a[oi]) + sy_off
                    ro = float(pr_a[oi])
                    ocol = sample_stops_bgr(stops, float(pf_a[oi]))
                    pts = hex_poly(cx_o, cy_o, ro, float(pa_a[oi]))
                    cv2.fillConvexPoly(frame, pts, lerp_color(ocol, (14, 14, 34), 0.30), cv2.LINE_AA)
                    pts_in = hex_poly(cx_o - ro * 0.08, cy_o - ro * 0.08, ro * 0.68, float(pa_a[oi]) + 0.1)
                    cv2.fillConvexPoly(frame, pts_in, lerp_color(ocol, (255, 255, 255), 0.22), cv2.LINE_AA)
                    edge_col = (255, 255, 255) if (bool(arm_a[oi]) and st["phase"] == "play") else lerp_color(ocol, (255, 255, 255), 0.48)
                    cv2.polylines(frame, [pts], True, edge_col, 2, cv2.LINE_AA)
                    cv2.circle(glow, (int(cx_o) // 4, int(cy_o) // 4), max(2, int(ro) // 4 + 1), (int(ocol[0] * g_mul), int(ocol[1] * g_mul), int(ocol[2] * g_mul)), -1, cv2.LINE_AA)

                # Vertical sweeping slicer laser beam
                ba = float(st["beam_a"])
                if ba > 0.02:
                    lx_i = int(round(float(st["lx"]))) + sx_off
                    fl = float(st["laser_flash"])
                    bc = lerp_color(laser_bgr, (255, 255, 255), fl * 0.45)
                    b_out = (int(bc[0] * ba), int(bc[1] * ba), int(bc[2] * ba))
                    cv2.line(frame, (lx_i, ty0), (lx_i, ty1), b_out, int(10 + fl * 10), cv2.LINE_AA)
                    cv2.line(frame, (lx_i, ty0), (lx_i, ty1), (int(255 * ba), int(255 * ba), int(255 * ba)), int(3 + fl * 3), cv2.LINE_AA)
                    cv2.line(glow, (lx_i // 4, ty0 // 4), (lx_i // 4, ty1 // 4), (int(b_out[0] * 0.7), int(b_out[1] * 0.7), int(b_out[2] * 0.7)), 3, cv2.LINE_AA)
                    for ey in (ty0, ty1):
                        cv2.circle(frame, (lx_i, ey), 10, b_out, -1, cv2.LINE_AA)
                        cv2.circle(frame, (lx_i, ey), 4, (int(255 * ba), int(255 * ba), int(255 * ba)), -1, cv2.LINE_AA)

                if st["shock_a"] > 0.02:
                    sa = float(st["shock_a"])
                    cv2.circle(frame, (540 + sx_off, int(limit_y) + sy_off), int(round(st["shock_r"])), (int(180 * sa), int(180 * sa), int(255 * sa)), 9, cv2.LINE_AA)

                for px_p, py_p, pcol, psz, pa_p in st["particles"]:
                    if pa_p <= 0.03:
                        continue
                    cv2.circle(frame, (int(px_p) + sx_off, int(py_p) + sy_off), max(1, int(round(psz))), (int(pcol[0] * pa_p), int(pcol[1] * pa_p), int(pcol[2] * pa_p)), -1, cv2.LINE_AA)

                blur = cv2.GaussianBlur(glow, (0, 0), 5.4)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # Mobile-safe HUD
                blit_sprite(frame, hook_sp, 540, 168, 0.96)
                blit_sprite(frame, get_cnt_sp(int(st["n"])), 540, 226, 1.0)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (68, 36, 26), -1)
                fw = max(0, min(bar_w, int(round(bar_w * f_bar))))
                if fw > 0:
                    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fw, bar_y0 + bar_h), bar_col, -1)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (190, 145, 118), 2, cv2.LINE_AA)
                blit_sprite(frame, get_fill_sp(int(round(st["fill"]))), 540, 316, 0.92)

                if st["banner_a"] > 0.02:
                    blit_sprite(frame, banner_sp, 540, 960, float(st["banner_a"]))
                blit_sprite(frame, title_sp, 540, 1555, 0.94)
                blit_sprite(frame, sub_sp, 540, 1608, 0.80)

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
        print("Usage: python prism_slicer.py <episode.json> [output.mp4]")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_mp4 = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(cfg["output"])
    render_video(cfg, out_mp4)


if __name__ == "__main__":
    main()

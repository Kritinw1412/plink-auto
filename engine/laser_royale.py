"""Battle Royale: Shrinking Laser Ring — 48 numbered neon orbs battle gravity & a rotating plasma spoke until 1 champion survives, seamless loop."""
from __future__ import annotations

import colorsys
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


def distinct_colors_bgr(n: int) -> List[Tuple[int, int, int]]:
    out = []
    for i in range(n):
        hue = (i * 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.84, 1.0)
        out.append((int(round(b * 255)), int(round(g * 255)), int(round(r * 255))))
    return out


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
    rng = np.random.default_rng(1010)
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


def draw_outlined_num(frame: np.ndarray, text: str, cx: int, cy: int, font_scale: float = 0.62, thick: int = 2) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
    org = (cx - tw // 2, cy + th // 2)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (8, 10, 24), thick + 4, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA)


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


def initial_formation(cfg: dict, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric 2-ring formation (20 inner + 28 outer) leaving safe grace gap from laser spoke."""
    n = int(cfg["num_orbs"])
    rng = np.random.default_rng(seed)
    x = np.zeros(n, dtype=np.float64)
    y = np.zeros(n, dtype=np.float64)
    vx = np.zeros(n, dtype=np.float64)
    vy = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i < 20:
            ang = (i / 20.0) * math.tau + 0.14
            rr = 215.0
        else:
            ang = ((i - 20) / float(n - 20)) * math.tau + 0.08
            rr = 365.0
        x[i] = math.cos(ang) * rr
        y[i] = math.sin(ang) * rr
        spd = float(rng.uniform(410.0, 560.0))
        va = ang + float(rng.uniform(-0.7, 0.7)) + math.pi * 0.5
        vx[i] = math.cos(va) * spd
        vy[i] = math.sin(va) * spd
    return x, y, vx, vy


def step_royale(
    x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, alive: np.ndarray,
    ring_r: float, theta: float, laser_active: bool, cfg: dict, dt: float,
) -> List[int]:
    orb_r = float(cfg["orb_radius"])
    grav = float(cfg["gravity"])
    rest = float(cfg["restitution"])
    min_sp = float(cfg["min_speed"])
    max_sp = float(cfg["max_speed"])

    idxs = np.flatnonzero(alive)
    if idxs.size == 0:
        return []

    vy[idxs] += grav * dt
    x[idxs] += vx[idxs] * dt
    y[idxs] += vy[idxs] * dt

    # Pairwise elastic collisions among alive orbs
    m = idxs.size
    if m >= 2:
        px = x[idxs]
        py = y[idxs]
        min_d = 2.0 * orb_r
        dx = px[None, :] - px[:, None]
        dy = py[None, :] - py[:, None]
        d2 = dx * dx + dy * dy
        iu, ju = np.triu_indices(m, k=1)
        hits = np.flatnonzero(d2[iu, ju] < min_d * min_d)
        for h_i in hits:
            i = int(idxs[iu[h_i]])
            j = int(idxs[ju[h_i]])
            ddx = x[j] - x[i]
            ddy = y[j] - y[i]
            d = math.hypot(ddx, ddy)
            if d < 1e-6:
                nx, ny, ov = 1.0, 0.0, min_d * 0.5
            else:
                nx, ny = ddx / d, ddy / d
                ov = (min_d - d) * 0.5
            x[i] -= nx * ov
            y[i] -= ny * ov
            x[j] += nx * ov
            y[j] += ny * ov
            rvx, rvy = vx[j] - vx[i], vy[j] - vy[i]
            vn = rvx * nx + rvy * ny
            if vn < 0.0:
                imp = -(1.0 + rest) * vn * 0.5
                vx[i] -= imp * nx
                vy[i] -= imp * ny
                vx[j] += imp * nx
                vy[j] += imp * ny

    # Shrinking ring bounce + speed clamp
    lim = max(orb_r + 12.0, ring_r - orb_r)
    for i_a in idxs:
        i = int(i_a)
        d = math.hypot(x[i], y[i])
        if d > lim and d > 1e-6:
            nx, ny = x[i] / d, y[i] / d
            x[i] = nx * lim
            y[i] = ny * lim
            vn = vx[i] * nx + vy[i] * ny
            if vn > 0.0:
                vx[i] = (vx[i] - 2.0 * vn * nx) * rest
                vy[i] = (vy[i] - 2.0 * vn * ny) * rest
        sp = math.hypot(vx[i], vy[i])
        if sp < min_sp and sp > 1e-6:
            vx[i] *= min_sp / sp
            vy[i] *= min_sp / sp
        elif sp > max_sp:
            vx[i] *= max_sp / sp
            vy[i] *= max_sp / sp

    # Lethal laser spoke check (only when >1 alive)
    eliminated: List[int] = []
    if laser_active and idxs.size > 1:
        ux, uy = math.cos(theta), math.sin(theta)
        nx, ny = -uy, ux
        # Check perpendicular distance to ray from (0,0) to (ring_r * ux, ring_r * uy)
        alive_left = int(idxs.size)
        for i_a in idxs:
            if alive_left <= 1:
                break
            i = int(i_a)
            proj = x[i] * ux + y[i] * uy
            if proj >= 0.0 and proj <= ring_r:
                perp = abs(x[i] * nx + y[i] * ny)
                if perp < orb_r * 0.72:
                    alive[i] = False
                    eliminated.append(i)
                    alive_left -= 1
    return eliminated


def ring_radius_at(t: float, cfg: dict) -> float:
    rs, re = float(cfg["r_start"]), float(cfg["r_end"])
    u = min(1.0, max(0.0, t / float(cfg["shrink_sec"])))
    return rs + (re - rs) * u


def is_beam_firing(t: float, cfg: dict) -> Tuple[bool, float]:
    """Rhythmic honest laser cycle: dim dashed charge guide -> bright lethal plasma fire."""
    if t < 2.0:
        return False, min(1.0, t / 2.0) * 0.45
    period = float(cfg.get("pulse_period", 2.8))
    on_sec = float(cfg.get("pulse_on_sec", 0.34))
    phase = (t - 2.0) % period
    charge_dur = period - on_sec
    if phase >= charge_dur:
        return True, 1.0
    return False, (phase / charge_dur) ** 2.0


def simulate_fast(cfg: dict, seed: int, max_sec: float = 82.0) -> dict | None:
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_f = 1.0 / fps
    dt = dt_f / substeps
    n = int(cfg["num_orbs"])
    omega = float(cfg["laser_omega"])

    x, y, vx, vy = initial_formation(cfg, seed)
    alive = np.ones(n, dtype=bool)

    for f_idx in range(1, int(max_sec * fps) + 1):
        tf = f_idx * dt_f
        rr = ring_radius_at(tf, cfg)
        for si in range(substeps):
            t_sub = (f_idx - 1) * dt_f + (si + 1) * dt
            firing, _ = is_beam_firing(t_sub, cfg)
            elims = step_royale(x, y, vx, vy, alive, rr, t_sub * omega, firing, cfg, dt)
            if elims and int(np.sum(alive)) == 1:
                champ = int(np.flatnonzero(alive)[0]) + 1
                return {"seed": seed, "t_climax": tf, "champ": champ}
    return None


def calibrate_seed(cfg: dict) -> Tuple[int, float]:
    """Search clean seed/pulse_on_sec so natural 1-survivor finish lands in [59.5, 74.0]s."""
    best = None
    omega = float(cfg["laser_omega"])
    for seed in range(20261000, 20261025):
        res = simulate_fast(cfg, seed, max_sec=80.0)
        if res:
            if best is None or abs(res["t_climax"] - 64.5) < abs(best["t_climax"] - 64.5):
                best = res
            if 59.5 <= res["t_climax"] <= 74.0:
                print(f"[CALIBRATE] seed={res['seed']} omega={omega} climax={res['t_climax']:.2f}s champ=#{res['champ']}", flush=True)
                return int(res["seed"]), omega
    if best is not None:
        print(f"[CALIBRATE-FALLBACK] seed={best['seed']} omega={omega} climax={best['t_climax']:.2f}s champ=#{best['champ']}", flush=True)
        return int(best["seed"]), omega
    raise RuntimeError("calibrate_seed: no run reached 1 survivor.")


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h = int(cfg["width"]), int(cfg["height"])
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_f = 1.0 / fps
    dt = dt_f / substeps
    cx, cy = int(cfg["center"][0]), int(cfg["center"][1])
    n = int(cfg["num_orbs"])
    orb_r = float(cfg["orb_radius"])
    r_start = float(cfg["r_start"])
    hold_sec = float(cfg["climax_hold_sec"])
    reform_sec = float(cfg["reform_sec"])
    pal = cfg["palette"]
    ring_base = hex_to_bgr(pal["ring_base"])
    laser_bgr = hex_to_bgr(pal["laser_glow"])
    scale_hz = list(cfg["scale_hz"])
    orb_cols = distinct_colors_bgr(n)

    if cfg.get("seed") is not None:
        seed, omega = int(cfg["seed"]), float(cfg["laser_omega"])
    else:
        seed, omega = calibrate_seed(cfg)
    cfg = dict(cfg, laser_omega=omega)

    x0, y0, vx0, vy0 = initial_formation(cfg, seed)
    x, y, vx, vy = x0.copy(), y0.copy(), vx0.copy(), vy0.copy()
    alive = np.ones(n, dtype=bool)
    grace = 2.0
    rng_fx = np.random.default_rng(seed + 123)
    particles: List[Particle] = []
    audio_events: List[Tuple[str, float, float, float, int]] = []
    frames: List[dict] = []
    shake = 0.0
    t_climax: float | None = None
    champ_idx = 0

    def step_fx(dt_s: float) -> None:
        nonlocal shake
        shake *= 0.82
        nxt: List[Particle] = []
        for p in particles:
            p.life -= dt_s
            if p.life > 0:
                p.x += p.vx * dt_s
                p.y += p.vy * dt_s
                p.vx *= 0.95
                p.vy *= 0.95
                nxt.append(p)
        particles[:] = nxt

    def snap(phase: str, rr: float, th: float, al_mask: np.ndarray, px: np.ndarray, py: np.ndarray,
             alive_cnt: int, beam_on: bool = True, beam_firing: bool = False, beam_charge: float = 0.0,
             banner_a: float = 0.0, shock_r: float = 0.0, shock_a: float = 0.0,
             o_scale: float = 1.0) -> None:
        frames.append({
            "phase": phase, "rr": rr, "th": th, "alive": al_mask.copy(), "alive_cnt": alive_cnt,
            "x": px.copy(), "y": py.copy(), "beam_on": beam_on, "beam_firing": beam_firing, "beam_charge": beam_charge,
            "shake": shake, "banner_a": banner_a, "shock_r": shock_r, "shock_a": shock_a, "o_scale": o_scale,
            "particles": [(p.x, p.y, p.color, p.size, p.life / p.max_life) for p in particles],
        })

    # Frame 0 — full 48-orb symmetric ring
    snap("play", r_start, 0.0, alive, x0, y0, n, beam_on=True, beam_firing=False, beam_charge=0.0)

    for f_idx in range(1, int(84.0 * fps) + 1):
        tf = f_idx * dt_f
        step_fx(dt_f)
        rr = ring_radius_at(tf, cfg)
        hit_climax = False
        th_now = tf * omega
        firing_f, charge_f = False, 0.0
        for si in range(substeps):
            t_sub = (f_idx - 1) * dt_f + (si + 1) * dt
            th_now = t_sub * omega
            firing_f, charge_f = is_beam_firing(t_sub, cfg)
            elims = step_royale(x, y, vx, vy, alive, rr, th_now, firing_f, cfg, dt)
            if elims:
                for ei in elims:
                    c_e = orb_cols[ei]
                    shake = max(shake, 3.0 + (1.0 - int(np.sum(alive)) / n) * 6.0)
                    for _ in range(12):
                        a_s = float(rng_fx.uniform(0, math.tau))
                        sp_s = float(rng_fx.uniform(110, 390))
                        particles.append(Particle(float(x[ei]), float(y[ei]), math.cos(a_s) * sp_s, math.sin(a_s) * sp_s, lerp_color(c_e, (255, 255, 255), 0.45), 0.45, 0.45, float(rng_fx.uniform(3.0, 6.0))))
                    pan_e = float(np.clip(float(x[ei]) / max(rr, 100.0) * 0.72, -0.75, 0.75))
                    left = int(np.sum(alive))
                    note_idx = min(len(scale_hz) - 1, max(0, int((1.0 - left / n) * (len(scale_hz) - 1))))
                    audio_events.append(("bounce", t_sub, float(np.clip(0.55 + 0.45 * (1.0 - left / n), 0.5, 1.0)), pan_e, note_idx))
                if int(np.sum(alive)) == 1:
                    t_climax = tf
                    champ_idx = int(np.flatnonzero(alive)[0])
                    hit_climax = True
                    for _ in range(110):
                        a_c = float(rng_fx.uniform(0, math.tau))
                        sp_c = float(rng_fx.uniform(220, 760))
                        particles.append(Particle(float(x[champ_idx]), float(y[champ_idx]), math.cos(a_c) * sp_c, math.sin(a_c) * sp_c, lerp_color((61, 200, 255), (255, 255, 255), float(rng_fx.uniform(0, 0.8))), 1.25, 1.25, float(rng_fx.uniform(4.0, 8.5))))
                    audio_events.append(("shatter", tf, 1.25, 0.0, 12))
                    shake = 20.0
                    break
        if hit_climax:
            snap("climax", rr, th_now, alive, x, y, 1, beam_on=False, banner_a=1.0, shock_r=30.0, shock_a=1.0)
            break
        snap("play", rr, th_now, alive, x, y, int(np.sum(alive)), beam_on=True, beam_firing=firing_f, beam_charge=charge_f)

    if t_climax is None:
        raise RuntimeError(f"Seed {seed} did not reach 1 champion.")

    # Climax hold (1.25s) — champion glides to center spotlight
    hold_f = int(round(hold_sec * fps))
    rr_end = ring_radius_at(t_climax, cfg)
    cx_end, cy_end = float(x[champ_idx]), float(y[champ_idx])
    for i in range(1, hold_f + 1):
        u = i / hold_f
        e = ease_in_out_cubic(min(1.0, u * 1.4))
        step_fx(dt_f)
        px_h = x.copy()
        py_h = y.copy()
        px_h[champ_idx] = (1.0 - e) * cx_end
        py_h[champ_idx] = (1.0 - e) * cy_end
        ba = min(1.0, u * 4.5) * (1.0 if u < 0.78 else max(0.0, (1.0 - u) / 0.22))
        snap("climax", rr_end, 0.0, alive, px_h, py_h, 1, beam_on=False, banner_a=ba, shock_r=30.0 + u * 480.0, shock_a=max(0.0, (1.0 - u) ** 1.35), o_scale=1.0 + 0.9 * e)

    # Seamless reform (2.35s) — ring expands to 445px, champion splits back into exact Frame-0 48-orb ring!
    ref_f = int(round(reform_sec * fps))
    t_reform = t_climax + hold_sec
    all_alive = np.ones(n, dtype=bool)
    for i in range(1, ref_f + 1):
        u = i / ref_f
        e = ease_in_out_cubic(u)
        step_fx(dt_f)
        if u > 0.72:
            fade = max(0.0, (1.0 - u) / 0.28)
            for p in particles:
                p.life = min(p.life, p.max_life * fade)
        cur_r = (1.0 - e) * rr_end + e * r_start
        cur_x = e * x0
        cur_y = e * y0
        cur_cnt = max(1, int(round((1.0 - e) * 1 + e * n)))
        if i == ref_f:
            particles.clear()
            shake = 0.0
            snap("reform", r_start, 0.0, all_alive, x0, y0, n, beam_on=True, o_scale=1.0)
        else:
            snap("reform", cur_r, 0.0, all_alive, cur_x, cur_y, cur_cnt, beam_on=u > 0.70, o_scale=1.0)

    duration = len(frames) / fps
    print(f"      Simulated {len(frames)} frames | duration={duration:.4f}s | climax={t_climax:.2f}s | champ=#{champ_idx+1} | audio_events={len(audio_events)}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "ep10_audio.wav"
        print("[2/3] Synthesizing procedural D-minor audio with circular reverb...", flush=True)
        render_audio(audio_events, duration=duration, scale_hz=scale_hz, t_climax=t_climax, t_reform=t_reform, out_wav_path=wav_path, sr=48000, master_gain_db=-1.5)

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 44)
        font_big = ImageFont.truetype(font_path, 68)
        font_sub = ImageFont.truetype(font_path, 34)
        font_title = ImageFont.truetype(font_path, 52)
        font_banner = ImageFont.truetype(font_path, 86)

        bg = build_background(w, h, cx, cy, pal["bg_center"], pal["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (255, 195, 65), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], font_title, (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        banner_sp = make_text_sprite(f"CHAMPION #{champ_idx + 1}!", font_banner, (255, 245, 195), (255, 185, 45), glow_pad=26)

        bar_w, bar_h = 620, 20
        bar_x0, bar_y0 = cx - bar_w // 2, 268
        al_cache, rg_cache = {}, {}

        def get_al_sp(cnt: int) -> Tuple[np.ndarray, np.ndarray]:
            if cnt not in al_cache:
                al_cache[cnt] = make_text_sprite(f"ALIVE: {cnt} / {n}", font_big, (255, 255, 255), (95, 225, 255) if cnt > 12 else (255, 95, 130), glow_pad=16)
            return al_cache[cnt]

        def get_rg_sp(pct_i: int) -> Tuple[np.ndarray, np.ndarray]:
            if pct_i not in rg_cache:
                rg_cache[pct_i] = make_text_sprite(f"RING SIZE: {pct_i}%", font_sub, (195, 212, 245), None, glow_pad=8)
            return rg_cache[pct_i]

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
        rng_sh = np.random.default_rng(1001)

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

                rr = float(st["rr"])
                ring_pct = (rr / r_start) * 100.0
                prog_elim = 1.0 - (st["alive_cnt"] / n)
                rim_col = lerp_color(ring_base, laser_bgr, min(1.0, prog_elim * 0.9))
                cv2.circle(frame, (acx, acy), int(round(rr)), rim_col, 7, cv2.LINE_AA)
                cv2.circle(glow, (acx // 4, acy // 4), max(1, int(round(rr / 4.0))), (rim_col[0] // 2, rim_col[1] // 2, rim_col[2] // 2), 2, cv2.LINE_AA)

                # Rotating laser spoke: dashed charging guide -> bright lethal plasma fire
                if st["beam_on"]:
                    th = float(st["th"])
                    ex = acx + int(round(math.cos(th) * rr))
                    ey = acy + int(round(math.sin(th) * rr))
                    if st["beam_firing"]:
                        cv2.line(frame, (acx, acy), (ex, ey), laser_bgr, 16, cv2.LINE_AA)
                        cv2.line(frame, (acx, acy), (ex, ey), (255, 255, 255), 5, cv2.LINE_AA)
                        cv2.line(glow, (acx // 4, acy // 4), (ex // 4, ey // 4), laser_bgr, 4, cv2.LINE_AA)
                        cv2.circle(frame, (acx, acy), 14, laser_bgr, -1, cv2.LINE_AA)
                        cv2.circle(frame, (acx, acy), 6, (255, 255, 255), -1, cv2.LINE_AA)
                    else:
                        ch = float(st["beam_charge"])
                        cc = lerp_color((60, 48, 95), laser_bgr, 0.25 + 0.75 * ch)
                        segs = 14
                        for si in range(0, segs, 2):
                            u0, u1 = si / segs, min(1.0, (si + 1.0) / segs)
                            p0 = (acx + int(round(math.cos(th) * rr * u0)), acy + int(round(math.sin(th) * rr * u0)))
                            p1 = (acx + int(round(math.cos(th) * rr * u1)), acy + int(round(math.sin(th) * rr * u1)))
                            cv2.line(frame, p0, p1, cc, int(2 + ch * 4), cv2.LINE_AA)
                        cv2.circle(frame, (acx, acy), 10, cc, -1, cv2.LINE_AA)
                        cv2.circle(frame, (acx, acy), 4, (220, 220, 255), -1, cv2.LINE_AA)

                if st["shock_a"] > 0.02:
                    sa = float(st["shock_a"])
                    cv2.circle(frame, (acx, acy), int(round(st["shock_r"])), (int(120 * sa), int(225 * sa), int(255 * sa)), 10, cv2.LINE_AA)

                # Orbs
                labels = []
                cur_r = max(6, int(round(orb_r * float(st["o_scale"]))))
                al_mask = st["alive"]
                px_a, py_a = st["x"], st["y"]
                for oi in range(n):
                    if not bool(al_mask[oi]):
                        continue
                    ix = acx + int(round(float(px_a[oi])))
                    iy = acy + int(round(float(py_a[oi])))
                    ocol = orb_cols[oi]
                    cv2.circle(frame, (ix, iy), cur_r, lerp_color(ocol, (12, 12, 28), 0.35), -1, cv2.LINE_AA)
                    cv2.circle(frame, (ix, iy), max(3, cur_r - 3), ocol, -1, cv2.LINE_AA)
                    cv2.circle(frame, (ix - max(1, cur_r // 4), iy - max(1, cur_r // 4)), max(2, cur_r // 4), lerp_color(ocol, (255, 255, 255), 0.65), -1, cv2.LINE_AA)
                    cv2.circle(frame, (ix, iy), cur_r, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(glow, (ix // 4, iy // 4), max(2, cur_r // 4 + 1), (int(ocol[0] * 0.32), int(ocol[1] * 0.32), int(ocol[2] * 0.32)), -1, cv2.LINE_AA)
                    labels.append((ix, iy, str(oi + 1), float(st["o_scale"])))

                for px_p, py_p, pcol_p, psz, pa_p in st["particles"]:
                    if pa_p <= 0.03:
                        continue
                    cv2.circle(frame, (acx + int(px_p), acy + int(py_p)), max(1, int(round(psz))), (int(pcol_p[0] * pa_p), int(pcol_p[1] * pa_p), int(pcol_p[2] * pa_p)), -1, cv2.LINE_AA)

                blur = cv2.GaussianBlur(glow, (0, 0), 5.6)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # Crisp dark-outlined orb numbers AFTER bloom
                for ix, iy, txt, osc in labels:
                    draw_outlined_num(frame, txt, ix, iy, 0.56 * osc, max(2, int(round(2 * osc))))

                # Mobile-safe HUD
                blit_sprite(frame, hook_sp, cx, 168, 0.96)
                blit_sprite(frame, get_al_sp(int(st["alive_cnt"])), cx, 226, 1.0)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (68, 36, 26), -1)
                fw = max(0, min(bar_w, int(round(bar_w * (ring_pct / 100.0)))))
                if fw > 0:
                    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fw, bar_y0 + bar_h), rim_col, -1)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (190, 145, 118), 2, cv2.LINE_AA)
                blit_sprite(frame, get_rg_sp(int(round(ring_pct))), cx, 316, 0.92)

                if st["banner_a"] > 0.02:
                    blit_sprite(frame, banner_sp, cx, 780, float(st["banner_a"]))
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
        print("Usage: python laser_royale.py <episode.json> [output.mp4]")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_mp4 = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(cfg["output"])
    render_video(cfg, out_mp4)


if __name__ == "__main__":
    main()

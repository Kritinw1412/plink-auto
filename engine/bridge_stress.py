"""Bridge Stress Limit — heavy orbs rain onto a flexing crystal bridge until live weight hits 100% and snaps it cleanly, seamless loop."""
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
    rng = np.random.default_rng(909)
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


def bridge_y(px: float, sag: float, br: dict) -> Tuple[float, float, float]:
    """Return (deck_top_y, normal_x, normal_y) for parabolic deflected bridge."""
    x0, x1, y_base = float(br["x0"]), float(br["x1"]), float(br["y_base"])
    cx = 0.5 * (x0 + x1)
    hw = 0.5 * (x1 - x0)
    u = max(-1.0, min(1.0, (px - cx) / hw))
    y_top = y_base + sag * (1.0 - u * u)
    # Derivative dy/dx = -2*sag*u / hw -> upward normal (-dy/dx, 1) normalized? In screen coords y grows downward, so upward normal is (dy/dx, -1)
    slope = -2.0 * sag * u / hw
    nx, ny = slope, -1.0
    ln = math.hypot(nx, ny)
    return y_top, nx / ln, ny / ln


def dropper_x(t: float, cfg: dict) -> float:
    br = cfg["bridge"]
    cx = 0.5 * (float(br["x0"]) + float(br["x1"]))
    return cx + math.sin(t * float(cfg["drop_sweep_omega"])) * 270.0


def build_crack_paths(br: dict, seed: int) -> List[Tuple[float, List[Tuple[float, float]]]]:
    """Precomputed jagged fracture crack lines appearing at 40%, 65%, 80%, 92% load."""
    rng = np.random.default_rng(seed + 44)
    thresholds = [40.0, 65.0, 80.0, 92.0]
    cracks = []
    for k, th in enumerate(thresholds):
        cx = 540.0 + float((k - 1.5) * 45.0 + rng.uniform(-28, 28))
        pts = [(0.0, -14.0)]
        cur_x, cur_y = 0.0, -14.0
        for step in range(4):
            cur_x += float(rng.uniform(-12.0, 12.0))
            cur_y += float(rng.uniform(5.0, 9.0))
            pts.append((cur_x, cur_y))
        cracks.append((th, [(cx + dx, dy) for dx, dy in pts]))
    return cracks


def step_orbs(
    x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray, r: np.ndarray,
    n: int, sag: float, bridge_intact: bool, cfg: dict, dt: float,
) -> float:
    br = cfg["bridge"]
    x0, x1 = float(br["x0"]), float(br["x1"])
    grav = float(cfg["gravity"])
    rest = float(cfg["restitution"])
    w_rest = float(cfg["wall_restitution"])
    damp = float(cfg["damping"])

    if n == 0:
        return 0.0

    vy[:n] += grav * dt
    vx[:n] *= damp
    vy[:n] *= damp
    x[:n] += vx[:n] * dt
    y[:n] += vy[:n] * dt

    # Pairwise orb-orb collisions
    if n >= 2:
        px, py, pr = x[:n], y[:n], r[:n]
        dx = px[None, :] - px[:, None]
        dy = py[None, :] - py[:, None]
        sr = pr[None, :] + pr[:, None]
        d2 = dx * dx + dy * dy
        iu, ju = np.triu_indices(n, k=1)
        hits = np.flatnonzero(d2[iu, ju] < (sr[iu, ju] ** 2))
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
            mi, mj = r[i] * r[i], r[j] * r[j]
            inv_s = 1.0 / (mi + mj)
            x[i] -= nx * ov * 2.0 * (mj * inv_s)
            y[i] -= ny * ov * 2.0 * (mj * inv_s)
            x[j] += nx * ov * 2.0 * (mi * inv_s)
            y[j] += ny * ov * 2.0 * (mi * inv_s)
            rvx, rvy = vx[j] - vx[i], vy[j] - vy[i]
            vn = rvx * nx + rvy * ny
            if vn < 0.0:
                imp = -(1.0 + rest) * vn * inv_s * mi * mj
                vx[i] -= imp * nx / mi
                vy[i] -= imp * ny / mi
                vx[j] += imp * nx / mj
                vy[j] += imp * ny / mj

    load_weight = 0.0
    for i in range(n):
        ri = float(r[i])
        if x[i] - ri < x0:
            x[i] = x0 + ri
            vx[i] = abs(vx[i]) * w_rest
        elif x[i] + ri > x1:
            x[i] = x1 - ri
            vx[i] = -abs(vx[i]) * w_rest
        if bridge_intact:
            y_deck, bnx, bny = bridge_y(float(x[i]), sag, br)
            if y[i] + ri > y_deck:
                pen = (y[i] + ri) - y_deck
                x[i] += bnx * pen
                y[i] += bny * pen
                vn = vx[i] * bnx + vy[i] * bny
                if vn < 0.0:
                    vx[i] -= (1.0 + rest) * vn * bnx
                    vy[i] -= (1.0 + rest) * vn * bny
                vx[i] *= 0.94
            if y[i] >= y_deck - 480.0 and y[i] <= y_deck + 10.0:
                load_weight += (ri / 30.0) ** 2
    return load_weight


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h = int(cfg["width"]), int(cfg["height"])
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_f = 1.0 / fps
    dt = dt_f / substeps
    br = cfg["bridge"]
    bx0, bx1, by_base = float(br["x0"]), float(br["x1"]), float(br["y_base"])
    b_thick = float(br["thickness"])
    max_sag = float(br["max_sag"])
    max_load = float(br["max_load"])
    drop_y = float(cfg["drop_y"])
    interval = float(cfg["drop_interval"])
    r_min, r_max = float(cfg["orb_r_min"]), float(cfg["orb_r_max"])
    hold_sec = float(cfg["climax_hold_sec"])
    reform_sec = float(cfg["reform_sec"])
    pal = cfg["palette"]
    wall_rim = hex_to_bgr(pal["wall_rim"])
    stops = [(float(p), hex_to_bgr(c)) for p, c in pal["orb_stops"]]
    scale_hz = list(cfg["scale_hz"])

    # Deterministic calibration (pick a clean seed hitting 100% load in [59.5, 72.0]s)
    seed = int(cfg["seed"]) if cfg.get("seed") is not None else 20269007
    print(f"[1/3] Simulating honest Bridge Stress Limit (seed={seed})...", flush=True)
    rng = np.random.default_rng(seed)
    rng_fx = np.random.default_rng(seed + 55)
    cracks = build_crack_paths(br, seed)
    cracked_played = set()

    max_cap = 140
    x = np.zeros(max_cap, dtype=np.float64)
    y = np.zeros(max_cap, dtype=np.float64)
    vx = np.zeros(max_cap, dtype=np.float64)
    vy = np.zeros(max_cap, dtype=np.float64)
    r = np.zeros(max_cap, dtype=np.float64)
    orb_f = np.zeros(max_cap, dtype=np.float32)
    n = 0
    next_drop = 0.20
    sag = 0.0
    load_pct = 0.0
    shake = 0.0
    particles: List[Particle] = []
    audio_events: List[Tuple[str, float, float, float, int]] = []
    frames: List[dict] = []
    t_climax: float | None = None
    dx0 = dropper_x(0.0, cfg)
    next_r = float(rng.uniform(r_min, r_max))

    def step_fx(dt_s: float) -> None:
        nonlocal shake
        shake *= 0.84
        nxt: List[Particle] = []
        for p in particles:
            p.life -= dt_s
            if p.life > 0:
                p.x += p.vx * dt_s
                p.y += p.vy * dt_s
                p.vy += 600.0 * dt_s
                nxt.append(p)
        particles[:] = nxt

    def snap(phase: str, dx_p: float, prev_r: float, n_cur: int, l_pct: float, sag_p: float,
             hinge_deg: float = 0.0, banner_a: float = 0.0, o_alpha: float = 1.0) -> None:
        frames.append({
            "phase": phase, "dx": dx_p, "prev_r": prev_r, "n": n_cur, "load": l_pct, "sag": sag_p,
            "hinge_deg": hinge_deg, "shake": shake, "banner_a": banner_a, "o_alpha": o_alpha,
            "x": x[:n_cur].copy(), "y": y[:n_cur].copy(), "r": r[:n_cur].copy(), "f": orb_f[:n_cur].copy(),
            "particles": [(p.x, p.y, p.color, p.size, p.life / p.max_life) for p in particles],
        })

    # Frame 0 — empty intact bridge
    snap("play", dx0, next_r, 0, 0.0, 0.0)

    for f_idx in range(1, int(84.0 * fps) + 1):
        tf = f_idx * dt_f
        step_fx(dt_f)
        dx_now = dropper_x(tf, cfg)
        if tf >= next_drop and n < max_cap:
            x[n] = dx_now
            y[n] = drop_y
            vx[n] = float(rng.uniform(-35.0, 35.0))
            vy[n] = 90.0
            r[n] = next_r
            orb_f[n] = min(1.0, n / 75.0)
            n += 1
            pan_d = float(np.clip((dx_now - 540.0) / 400.0, -0.75, 0.75))
            audio_events.append(("bounce", tf, float(np.clip(0.32 + 0.55 * (load_pct / 100.0), 0.3, 0.9)), pan_d, min(len(scale_hz) - 1, (n // 6) % len(scale_hz))))
            next_r = float(rng.uniform(r_min, r_max))
            next_drop += interval

        for _ in range(substeps):
            lw = step_orbs(x, y, vx, vy, r, n, sag, True, cfg, dt)
            load_pct = min(100.0, (lw / max_load) * 100.0)
            target_sag = max_sag * ((load_pct / 100.0) ** 1.45)
            sag += (target_sag - sag) * 0.10

        # Crack warning flashes/sparks at thresholds
        for th, _ in cracks:
            if load_pct >= th and th not in cracked_played:
                cracked_played.add(th)
                shake = max(shake, 4.5 + th * 0.08)
                audio_events.append(("bounce", tf, 0.85, 0.0, 10))
                for _ in range(18):
                    a_p = float(rng_fx.uniform(0, math.tau))
                    s_p = float(rng_fx.uniform(90, 320))
                    particles.append(Particle(540.0 + float(rng_fx.uniform(-90, 90)), by_base + sag, math.cos(a_p) * s_p, math.sin(a_p) * s_p, (100, 180, 255), 0.55, 0.55, 4.0))

        if load_pct >= 100.0:
            t_climax = tf
            shake = 24.0
            audio_events.append(("shatter", tf, 1.25, 0.0, 11))
            for _ in range(120):
                a_s = float(rng_fx.uniform(0, math.tau))
                sp_s = float(rng_fx.uniform(180, 760))
                particles.append(Particle(540.0 + float(rng_fx.uniform(-70, 70)), by_base + sag, math.cos(a_s) * sp_s, math.sin(a_s) * sp_s, lerp_color((107, 59, 255), (255, 255, 255), float(rng_fx.uniform(0, 0.65))), 1.25, 1.25, float(rng_fx.uniform(3.5, 8.5))))
            snap("climax", dx_now, next_r, n, 100.0, sag, hinge_deg=0.0, banner_a=1.0)
            break

        snap("play", dx_now, next_r, n, load_pct, sag)

    if t_climax is None:
        raise RuntimeError(f"Seed {seed} did not reach 100% bridge load.")

    # Climax hold (1.25s) — bridge snaps in center, both halves swing downward while pile cascades into abyss!
    hold_f = int(round(hold_sec * fps))
    dx_end = dropper_x(t_climax, cfg)
    hinge = 0.0
    for i in range(1, hold_f + 1):
        u = i / hold_f
        step_fx(dt_f)
        for _ in range(substeps):
            step_orbs(x, y, vx, vy, r, n, sag, False, cfg, dt)
        hinge = min(82.0, (u ** 1.45) * 105.0)
        ba = min(1.0, u * 4.5) * (1.0 if u < 0.72 else max(0.0, (1.0 - u) / 0.28))
        snap("climax", dx_end, next_r, n, 100.0, sag, hinge_deg=hinge, banner_a=ba)

    # Seamless reform (2.25s) — bridge hinges lift back cleanly, fade straight to Frame 0 state
    ref_f = int(round(reform_sec * fps))
    t_reform = t_climax + hold_sec
    for i in range(1, ref_f + 1):
        u = i / ref_f
        e = ease_in_out_cubic(u)
        step_fx(dt_f)
        for _ in range(substeps):
            step_orbs(x, y, vx, vy, r, n, sag, False, cfg, dt)
        if u > 0.65:
            fade = max(0.0, (1.0 - u) / 0.35)
            for p in particles:
                p.life = min(p.life, p.max_life * fade)
        cur_hinge = (1.0 - e) * hinge
        cur_sag = (1.0 - e) * sag
        cur_load = (1.0 - e) * 100.0
        cur_dx = (1.0 - e) * dx_end + e * dx0
        cur_n = int(round((1.0 - e) * n))
        if i == ref_f:
            particles.clear()
            shake = 0.0
            snap("reform", dx0, frames[0]["prev_r"], 0, 0.0, 0.0, hinge_deg=0.0, o_alpha=0.0)
        else:
            snap("reform", cur_dx, frames[0]["prev_r"], n, cur_load, cur_sag, hinge_deg=cur_hinge, o_alpha=max(0.0, 1.0 - e * 1.4))

    duration = len(frames) / fps
    print(f"      Simulated {len(frames)} frames | duration={duration:.4f}s | climax={t_climax:.2f}s | orbs={n} | audio_events={len(audio_events)}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "ep09_audio.wav"
        print("[2/3] Synthesizing procedural D-minor audio with circular reverb...", flush=True)
        render_audio(audio_events, duration=duration, scale_hz=scale_hz, t_climax=t_climax, t_reform=t_reform, out_wav_path=wav_path, sr=48000, master_gain_db=-1.5)

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 44)
        font_big = ImageFont.truetype(font_path, 68)
        font_sub = ImageFont.truetype(font_path, 34)
        font_title = ImageFont.truetype(font_path, 52)
        font_banner = ImageFont.truetype(font_path, 86)

        bg = build_background(w, h, 540, 960, pal["bg_center"], pal["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (255, 165, 65), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], font_title, (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        banner_sp = make_text_sprite("BRIDGE SNAPPED!", font_banner, (255, 240, 195), (255, 75, 110), glow_pad=26)

        bar_w, bar_h = 620, 20
        bar_x0, bar_y0 = 540 - bar_w // 2, 268
        load_cache, cnt_cache = {}, {}

        def get_load_sp(lp: int) -> Tuple[np.ndarray, np.ndarray]:
            if lp not in load_cache:
                g = (255, 85, 105) if lp >= 80 else ((255, 195, 65) if lp >= 50 else (95, 225, 255))
                load_cache[lp] = make_text_sprite(f"LOAD: {lp}%", font_big, (255, 255, 255), g, glow_pad=16)
            return load_cache[lp]

        def get_cnt_sp(cnt: int) -> Tuple[np.ndarray, np.ndarray]:
            if cnt not in cnt_cache:
                cnt_cache[cnt] = make_text_sprite(f"ORBS ON BRIDGE: {cnt}", font_sub, (195, 212, 245), None, glow_pad=8)
            return cnt_cache[cnt]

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
        rng_sh = np.random.default_rng(999)

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None
            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)
                sh = float(st["shake"])
                sx_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                sy_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0

                f_load = st["load"] / 100.0
                b_col = sample_stops_bgr(stops, f_load)

                # Side glass walls holding the pile over the bridge
                cv2.line(frame, (int(bx0) + sx_off, 430 + sy_off), (int(bx0) + sx_off, int(by_base) + sy_off), wall_rim, 4, cv2.LINE_AA)
                cv2.line(frame, (int(bx1) + sx_off, 430 + sy_off), (int(bx1) + sx_off, int(by_base) + sy_off), wall_rim, 4, cv2.LINE_AA)
                # Anchor pillars
                for ax in (int(bx0) + sx_off, int(bx1) + sx_off):
                    cv2.circle(frame, (ax, int(by_base) + sy_off), 18, lerp_color(b_col, (255, 255, 255), 0.25), -1, cv2.LINE_AA)
                    cv2.circle(frame, (ax, int(by_base) + sy_off), 18, (255, 255, 255), 2, cv2.LINE_AA)

                # Dropper preview
                dx_i = int(round(float(st["dx"]))) + sx_off
                pr_prev = int(round(float(st["prev_r"])))
                cv2.circle(frame, (dx_i, int(drop_y) + sy_off), pr_prev, lerp_color(stops[0][1], (14, 14, 34), 0.3), -1, cv2.LINE_AA)
                cv2.circle(frame, (dx_i, int(drop_y) + sy_off), max(2, pr_prev - 3), stops[0][1], -1, cv2.LINE_AA)

                # Crystal bridge deck (intact curved beam OR 2 hinged snapping halves)
                hinge_deg = float(st["hinge_deg"])
                cur_sag = float(st["sag"])
                if hinge_deg <= 0.1:
                    xs_d = np.linspace(bx0, bx1, 25)
                    top_pts = [[px + sx_off, bridge_y(px, cur_sag, br)[0] + sy_off] for px in xs_d]
                    bot_pts = [[px + sx_off, bridge_y(px, cur_sag, br)[0] + b_thick + sy_off] for px in reversed(xs_d)]
                    poly = np.round(np.array(top_pts + bot_pts, dtype=np.float32)).astype(np.int32)
                    cv2.fillPoly(frame, [poly], lerp_color(b_col, (20, 20, 42), 0.35), cv2.LINE_AA)
                    cv2.polylines(frame, [poly], True, lerp_color(b_col, (255, 255, 255), 0.55), 3, cv2.LINE_AA)
                    cv2.polylines(glow, [poly // 4], True, (int(b_col[0] * 0.6), int(b_col[1] * 0.6), int(b_col[2] * 0.6)), 2, cv2.LINE_AA)
                    # Draw active fracture cracks
                    for th, cpts in cracks:
                        if st["load"] >= th:
                            arr_c = np.round(np.array([[cx_p + sx_off, bridge_y(cx_p, cur_sag, br)[0] + dy_p + 14.0 + sy_off] for cx_p, dy_p in cpts], dtype=np.float32)).astype(np.int32)
                            cv2.polylines(frame, [arr_c], False, (255, 255, 255), 3, cv2.LINE_AA)
                else:
                    hr = math.radians(hinge_deg)
                    half_w = 0.5 * (bx1 - bx0)
                    for side in (-1, 1):
                        piv_x = (bx0 if side == -1 else bx1) + sx_off
                        piv_y = by_base + sy_off
                        ang = hr if side == -1 else (math.pi - hr)
                        ux, uy = math.cos(ang), math.sin(ang)
                        nx_p, ny_p = -uy * side, ux * side
                        pts = [
                            [piv_x, piv_y],
                            [piv_x + ux * half_w, piv_y + uy * half_w],
                            [piv_x + ux * half_w + nx_p * b_thick, piv_y + uy * half_w + ny_p * b_thick],
                            [piv_x + nx_p * b_thick, piv_y + ny_p * b_thick],
                        ]
                        poly = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
                        cv2.fillPoly(frame, [poly], lerp_color(b_col, (20, 20, 42), 0.35), cv2.LINE_AA)
                        cv2.polylines(frame, [poly], True, lerp_color(b_col, (255, 255, 255), 0.5), 3, cv2.LINE_AA)

                # Orbs
                oa = float(st["o_alpha"])
                if oa > 0.02:
                    ox_a, oy_a, or_a, of_a = st["x"], st["y"], st["r"], st["f"]
                    for oi in range(len(ox_a)):
                        ix = int(round(float(ox_a[oi]))) + sx_off
                        iy = int(round(float(oy_a[oi]))) + sy_off
                        if iy > h + 60:
                            continue
                        rr = max(3, int(round(float(or_a[oi]))))
                        ocol = sample_stops_bgr(stops, float(of_a[oi]))
                        ocol_s = (int(ocol[0] * oa), int(ocol[1] * oa), int(ocol[2] * oa))
                        cv2.circle(frame, (ix, iy), rr, lerp_color(ocol_s, (12, 12, 28), 0.35), -1, cv2.LINE_AA)
                        cv2.circle(frame, (ix, iy), max(2, rr - 3), ocol_s, -1, cv2.LINE_AA)
                        cv2.circle(frame, (ix - max(1, rr // 4), iy - max(1, rr // 4)), max(2, rr // 3), lerp_color(ocol_s, (255, 255, 255), 0.55 * oa), -1, cv2.LINE_AA)
                        cv2.circle(glow, (ix // 4, iy // 4), max(2, rr // 4 + 1), (int(ocol_s[0] * 0.25), int(ocol_s[1] * 0.25), int(ocol_s[2] * 0.25)), -1, cv2.LINE_AA)

                for px_p, py_p, pcol_p, psz, pa_p in st["particles"]:
                    if pa_p <= 0.03:
                        continue
                    cv2.circle(frame, (int(px_p) + sx_off, int(py_p) + sy_off), max(1, int(round(psz))), (int(pcol_p[0] * pa_p), int(pcol_p[1] * pa_p), int(pcol_p[2] * pa_p)), -1, cv2.LINE_AA)

                blur = cv2.GaussianBlur(glow, (0, 0), 5.4)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # Mobile-safe HUD
                blit_sprite(frame, hook_sp, 540, 168, 0.96)
                blit_sprite(frame, get_load_sp(int(round(st["load"]))), 540, 226, 1.0)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (68, 36, 26), -1)
                fw = max(0, min(bar_w, int(round(bar_w * f_load))))
                if fw > 0:
                    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fw, bar_y0 + bar_h), b_col, -1)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (190, 145, 118), 2, cv2.LINE_AA)
                hud_cnt = int(st["n"]) if st["phase"] != "reform" else int(round(f_load * st["n"]))
                blit_sprite(frame, get_cnt_sp(hud_cnt), 540, 316, 0.92)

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
        print("Usage: python bridge_stress.py <episode.json> [output.mp4]")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_mp4 = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(cfg["output"])
    render_video(cfg, out_mp4)


if __name__ == "__main__":
    main()

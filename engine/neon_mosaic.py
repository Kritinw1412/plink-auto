"""Plink Neon Shard Collider Reveal — 100% original neon crystal quad-split reveal engine (1 -> 16,384 facets), seamless loop."""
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
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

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
    dist = np.sqrt(((xx - cx) / 590.0) ** 2 + ((yy - cy) / 860.0) ** 2)
    t = np.clip(dist, 0.0, 1.0) ** 1.35
    c_in = np.array(hex_to_bgr(center_hex), dtype=np.float32)
    c_out = np.array(hex_to_bgr(edge_hex), dtype=np.float32)
    bg = c_in[None, None, :] * (1.0 - t[:, :, None]) + c_out[None, None, :] * t[:, :, None]
    rng = np.random.default_rng(10101)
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
        ga = (glow_a.astype(np.float32) / 255.0) * 0.56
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


def load_square_art(img_path: Path, boost_contrast: float = 1.22, boost_color: float = 1.28) -> np.ndarray:
    """Center-crop source artwork to crisp square RGB, enhanced slightly for vibrant neon mosaic readability."""
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    im = im.crop((left, top, left + side, top + side))
    im = ImageEnhance.Contrast(im).enhance(boost_contrast)
    im = ImageEnhance.Color(im).enhance(boost_color)
    return np.array(im, dtype=np.uint8)[:, :, ::-1].copy()  # BGR


def build_mosaic_levels(src_bgr: np.ndarray, board_size: int = 860) -> List[np.ndarray]:
    """Precompute 8 crisp faceted crystal mosaic levels: 1x1, 2x2, 4x4, 8x8, 16x16, 32x32, 64x64, 128x128."""
    levels: List[np.ndarray] = []
    grids = [1, 2, 4, 8, 16, 32, 64, 128]
    for g in grids:
        small = cv2.resize(src_bgr, (g, g), interpolation=cv2.INTER_AREA)
        canvas = cv2.resize(small, (board_size, board_size), interpolation=cv2.INTER_NEAREST)
        if g <= 64:
            # Draw sleek beveled crystal facet grid lines (deeper on coarser levels, razor crisp on fine levels)
            cell = board_size / g
            line_w = max(1, int(round(4 - math.log2(g) * 0.55)))
            dark = np.zeros_like(canvas)
            bright = np.zeros_like(canvas)
            for k in range(1, g):
                p = int(round(k * cell))
                cv2.line(dark, (p, 0), (p, board_size), (1, 1, 1), line_w)
                cv2.line(dark, (0, p), (board_size, p), (1, 1, 1), line_w)
                if g <= 16:
                    cv2.line(bright, (p - line_w, 0), (p - line_w, board_size), (1, 1, 1), 1)
                    cv2.line(bright, (0, p - line_w), (board_size, p - line_w), (1, 1, 1), 1)
            canvas = np.where(dark > 0, (canvas.astype(np.float32) * 0.35).astype(np.uint8), canvas)
            if g <= 16:
                canvas = np.where(bright > 0, np.clip(canvas.astype(np.int16) + 38, 0, 255).astype(np.uint8), canvas)
        else:
            # 128x128 final reveal: whisper-subtle 1px micro-grid so you still feel the 16,384 crystal tiles
            cell = board_size / g
            mask = np.ones((board_size, board_size), dtype=np.float32)
            for k in range(1, g):
                p = int(round(k * cell))
                if 0 <= p < board_size:
                    mask[p, :] = 0.88
                    mask[:, p] = 0.88
            canvas = np.clip(canvas.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
        levels.append(canvas)
    return levels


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


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h = int(cfg["width"]), int(cfg["height"])
    fps = int(cfg["fps"])
    board_size = int(cfg.get("board_size", 860))
    bx0 = (w - board_size) // 2
    by0 = int(cfg.get("board_y0", 515))
    bx1, by1 = bx0 + board_size, by0 + board_size
    cx, cy = w // 2, by0 + board_size // 2

    pal = cfg["palette"]
    scale_hz = list(cfg["scale_hz"])
    bounces_per_wave = list(cfg.get("bounces_per_wave", [8, 8, 9, 9, 10, 10, 11]))
    hold_sec = float(cfg.get("reveal_hold_sec", 4.2))
    reform_sec = float(cfg.get("reform_sec", 2.4))
    seed = int(cfg.get("seed", 2026101))
    art_path = Path(cfg["artwork"])

    src_bgr = load_square_art(art_path)
    levels = build_mosaic_levels(src_bgr, board_size=board_size)
    grids = [1, 2, 4, 8, 16, 32, 64, 128]
    counts = [g * g for g in grids]

    # Live physics Plink Orb bouncing honestly inside the crystal vault; wall hits charge each quad-split wave!
    rng = np.random.default_rng(seed)
    orb_r = 22.0
    substeps = 6
    dt_f = 1.0 / fps
    dt = dt_f / substeps
    grav = 560.0
    speed_target = 1020.0

    ox0 = bx0 + board_size * 0.5
    oy0 = by0 + board_size * 0.28
    ovx0 = 760.0
    ovy0 = 680.0
    ox, oy, ovx, ovy = ox0, oy0, ovx0, ovy0

    wave = 0  # 0..7 (7 => 128x128 = 16,384 revealed!)
    wave_bounces = 0
    total_bounces = 0
    wave_flash = 0.0
    shake = 0.0
    trail: List[Tuple[float, float]] = []
    particles: List[Particle] = []
    audio_events: List[Tuple[str, float, float, float, int]] = []
    frames: List[dict] = []
    rng_fx = np.random.default_rng(seed + 77)
    t_reveal: float | None = None

    def step_fx(dt_s: float) -> None:
        nonlocal wave_flash, shake
        wave_flash *= 0.84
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

    def snap(phase: str, wv: int, prev_wv: int, blend: float, charge_p: float, ox_p: float, oy_p: float,
             orb_a: float = 1.0, banner_a: float = 0.0, reveal_glow: float = 0.0) -> None:
        frames.append({
            "phase": phase, "wave": wv, "prev_wave": prev_wv, "blend": blend,
            "charge": charge_p, "ox": ox_p, "oy": oy_p, "orb_a": orb_a,
            "wave_flash": wave_flash, "shake": shake, "banner_a": banner_a,
            "reveal_glow": reveal_glow, "trail": list(trail),
            "particles": [(p.x, p.y, p.color, p.size, p.life / p.max_life) for p in particles],
        })

    # Frame 0 — exact initial state (1 giant neon facet + orb at (ox0, oy0))
    snap("play", 0, 0, 1.0, 0.0, ox0, oy0)

    blend_timer = 0.0
    prev_wave = 0
    max_play_frames = int(105.0 * fps)
    for f_idx in range(1, max_play_frames + 1):
        tf = f_idx * dt_f
        step_fx(dt_f)
        blend_timer = min(1.0, blend_timer + dt_f * 2.8)
        hit_reveal = False

        for si in range(substeps):
            t_sub = (f_idx - 1) * dt_f + (si + 1) * dt
            ovy += grav * dt
            ox += ovx * dt
            oy += ovy * dt
            bounced = False
            if ox - orb_r < bx0:
                ox = bx0 + orb_r
                ovx = abs(ovx)
                bounced = True
            elif ox + orb_r > bx1:
                ox = bx1 - orb_r
                ovx = -abs(ovx)
                bounced = True
            if oy - orb_r < by0:
                oy = by0 + orb_r
                ovy = abs(ovy)
                bounced = True
            elif oy + orb_r > by1:
                oy = by1 - orb_r
                ovy = -abs(ovy)
                bounced = True

            if bounced:
                sp = math.hypot(ovx, ovy)
                if sp > 1e-6:
                    ovx *= speed_target / sp
                    ovy *= speed_target / sp
                # Tiny deterministic tangent deflection so orb sweeps all quadrants organically
                ang_j = float(rng.uniform(-0.08, 0.08))
                ca, sa = math.cos(ang_j), math.sin(ang_j)
                ovx, ovy = ovx * ca - ovy * sa, ovx * sa + ovy * ca

                wave_bounces += 1
                total_bounces += 1
                pan = float(np.clip((ox - 540.0) / 430.0, -0.75, 0.75))
                n_idx = (wave * 2 + (total_bounces % 4)) % len(scale_hz)
                audio_events.append(("bounce", t_sub, float(np.clip(0.38 + wave * 0.07, 0.35, 0.85)), pan, n_idx))

                for _ in range(5):
                    a_s = float(rng_fx.uniform(0, math.tau))
                    sp_s = float(rng_fx.uniform(110, 320))
                    particles.append(Particle(ox, oy, math.cos(a_s) * sp_s, math.sin(a_s) * sp_s, (255, 220, 85) if wave >= 5 else (255, 240, 60), 0.34, 0.34, 3.8))

                need = bounces_per_wave[wave]
                if wave_bounces >= need:
                    prev_wave = wave
                    wave += 1
                    wave_bounces = 0
                    blend_timer = 0.0
                    wave_flash = 1.0
                    shake = 6.0 + wave * 1.9
                    audio_events.append(("shatter", t_sub, float(np.clip(0.75 + wave * 0.07, 0.75, 1.25)), 0.0, min(11, wave + 3)))
                    for _ in range(42 if wave < 7 else 120):
                        a_w = float(rng_fx.uniform(0, math.tau))
                        s_w = float(rng_fx.uniform(180, 680))
                        col_w = (61, 200, 255) if wave == 7 else (255, 95, 180)
                        particles.append(Particle(cx + float(rng_fx.uniform(-220, 220)), cy + float(rng_fx.uniform(-220, 220)), math.cos(a_w) * s_w, math.sin(a_w) * s_w, lerp_color(col_w, (255, 255, 255), float(rng_fx.uniform(0, 0.6))), 0.85 if wave < 7 else 1.25, 1.25, float(rng_fx.uniform(3.5, 7.5))))
                    if wave >= 7:
                        t_reveal = tf
                        hit_reveal = True
                        break

        trail.append((ox, oy))
        if len(trail) > 16:
            trail.pop(0)

        need_now = bounces_per_wave[min(wave, len(bounces_per_wave) - 1)]
        ch_now = 1.0 if hit_reveal else (wave_bounces / need_now)
        snap("reveal" if hit_reveal else "play", wave, prev_wave, blend_timer, ch_now, ox, oy, orb_a=0.0 if hit_reveal else 1.0, banner_a=1.0 if hit_reveal else 0.0, reveal_glow=1.0 if hit_reveal else 0.0)
        if hit_reveal:
            break

    if t_reveal is None:
        raise RuntimeError("Failed to reach 16,384 reveal within max_play_frames")

    # Reveal hold (4.2s) — clean full 16,384 mosaic with punchline!
    hold_f = int(round(hold_sec * fps))
    trail.clear()
    for i in range(1, hold_f + 1):
        u = i / hold_f
        step_fx(dt_f)
        ba = min(1.0, u * 5.0)
        rg = 0.65 + 0.35 * math.sin(u * math.tau * 2.0)
        snap("reveal", 7, 7, 1.0, 1.0, ox, oy, orb_a=0.0, banner_a=ba, reveal_glow=rg)

    # Seamless reform (2.4s) — crossfade waves cleanly back to Frame 0 (1x1 + exact orb position)
    ref_f = int(round(reform_sec * fps))
    t_reform = t_reveal + hold_sec
    for i in range(1, ref_f + 1):
        u = i / ref_f
        e = ease_in_out_cubic(u)
        step_fx(dt_f)
        if u > 0.68:
            fade = max(0.0, (1.0 - u) / 0.32)
            for p in particles:
                p.life = min(p.life, p.max_life * fade)
        if i == ref_f:
            particles.clear()
            wave_flash = 0.0
            shake = 0.0
            snap("reform", 0, 0, 1.0, 0.0, ox0, oy0, orb_a=1.0, banner_a=0.0, reveal_glow=0.0)
        else:
            cur_w = int(round((1.0 - e) * 7))
            cur_ox = (1.0 - e) * ox + e * ox0
            cur_oy = (1.0 - e) * oy + e * oy0
            snap("reform", cur_w, cur_w, 1.0, 0.0, cur_ox, cur_oy, orb_a=e, banner_a=max(0.0, 1.0 - e * 2.2), reveal_glow=max(0.0, 1.0 - e * 1.5))

    duration = len(frames) / fps
    print(f"[{cfg['episode']}] Simulated {len(frames)} frames | duration={duration:.4f}s | reveal={t_reveal:.2f}s | bounces={total_bounces}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        render_audio(audio_events, duration=duration, scale_hz=scale_hz, t_climax=t_reveal, t_reform=t_reform, out_wav_path=wav_path, sr=48000, master_gain_db=-1.5)

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 42)
        font_big = ImageFont.truetype(font_path, 70)
        font_sub = ImageFont.truetype(font_path, 34)
        font_punch1 = ImageFont.truetype(font_path, 44)
        font_punch2 = ImageFont.truetype(font_path, 46)

        bg = build_background(w, h, 540, 960, pal["bg_center"], pal["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (85, 225, 255), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], ImageFont.truetype(font_path, 50), (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        punch1_sp = make_text_sprite(cfg["reveal_line1"], font_punch1, (255, 255, 255), None, glow_pad=10)
        punch2_sp = make_text_sprite(cfg["reveal_line2"], font_punch2, (255, 212, 85), (255, 160, 40), glow_pad=14)

        cnt_cache, chg_cache = {}, {}

        def get_cnt_sp(wv: int) -> Tuple[np.ndarray, np.ndarray]:
            if wv not in cnt_cache:
                val = counts[min(wv, 7)]
                unit = "FACET" if val == 1 else "FACETS"
                g_rgb = (255, 195, 55) if wv >= 7 else (85, 225, 255)
                cnt_cache[wv] = make_text_sprite(f"{val:,} {unit}", font_big, (255, 232, 140) if wv >= 7 else (255, 255, 255), g_rgb, glow_pad=16)
            return cnt_cache[wv]

        def get_chg_sp(pct_i: int, wv: int) -> Tuple[np.ndarray, np.ndarray]:
            key = (pct_i, wv >= 7)
            if key not in chg_cache:
                txt = "128 × 128 NEON REVEAL" if wv >= 7 else f"SPLIT CHARGE: {pct_i}%"
                chg_cache[key] = make_text_sprite(txt, font_sub, (255, 215, 105) if wv >= 7 else (195, 212, 245), None, glow_pad=8)
            return chg_cache[key]

        bar_w, bar_h = 620, 20
        bar_x0, bar_y0 = 540 - bar_w // 2, 268
        rim_base = hex_to_bgr(pal["rim_base"])
        rim_gold = (72, 205, 255)  # BGR warm gold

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

        t_ren = time.time()
        ffmpeg_log = Path(tmpdir) / "ffmpeg_err.log"
        bw, bh = w // 4, h // 4
        rng_sh = np.random.default_rng(102)

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None
            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)
                sh = float(st["shake"])
                sx_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                sy_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                x0, y0 = max(0, min(w - board_size, bx0 + sx_off)), max(0, min(h - board_size, by0 + sy_off))
                x1, y1 = x0 + board_size, y0 + board_size

                wv = int(st["wave"])
                pwv = int(st["prev_wave"])
                bl = float(st["blend"])
                if wv != pwv and bl < 0.99:
                    tile_img = cv2.addWeighted(levels[pwv], 1.0 - bl, levels[wv], bl, 0.0)
                else:
                    tile_img = levels[wv]
                frame[y0:y1, x0:x1] = tile_img

                # Laser grid cut flash on each quad-split!
                wf = float(st["wave_flash"])
                if wf > 0.04 and wv <= 7:
                    g_cur = grids[wv]
                    if g_cur <= 64:
                        fc = (int(255 * wf), int(225 * wf), int(120 * wf))
                        step = board_size / g_cur
                        for k in range(1, g_cur):
                            pk = int(round(k * step))
                            cv2.line(frame, (x0 + pk, y0), (x0 + pk, y1), fc, 2 if g_cur <= 16 else 1, cv2.LINE_AA)
                            cv2.line(frame, (x0, y0 + pk), (x1, y0 + pk), fc, 2 if g_cur <= 16 else 1, cv2.LINE_AA)
                    else:
                        # Golden reveal border flash
                        cv2.addWeighted(frame[y0:y1, x0:x1], 1.0, np.full_like(frame[y0:y1, x0:x1], (45, 95, 120)), wf * 0.65, 0.0, dst=frame[y0:y1, x0:x1])

                # Vault border glow (cyan -> magenta -> radiant gold on reveal)
                rg = float(st["reveal_glow"])
                rim_col = lerp_color(rim_base, rim_gold, rg if wv >= 7 else (wv / 7.0) * 0.55)
                cv2.rectangle(frame, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), rim_col, 7, cv2.LINE_AA)
                cv2.rectangle(glow, ((x0 - 4) // 4, (y0 - 4) // 4), ((x1 + 4) // 4, (y1 + 4) // 4), (int(rim_col[0] * 0.55), int(rim_col[1] * 0.55), int(rim_col[2] * 0.55)), 2, cv2.LINE_AA)

                # Live Plink bouncing orb + additive trail
                oa = float(st["orb_a"])
                if oa > 0.03:
                    tr = st["trail"]
                    if len(tr) >= 2 and st["phase"] == "play":
                        tl = np.zeros_like(frame)
                        for ti in range(1, len(tr)):
                            frac = (ti / len(tr)) ** 1.4
                            p1 = (int(round(tr[ti - 1][0])) + sx_off, int(round(tr[ti - 1][1])) + sy_off)
                            p2 = (int(round(tr[ti][0])) + sx_off, int(round(tr[ti][1])) + sy_off)
                            cv2.line(tl, p1, p2, (int(255 * frac * 0.45), int(242 * frac * 0.45), int(56 * frac * 0.45)), max(2, int(orb_r * frac * 0.9)), cv2.LINE_AA)
                        cv2.add(frame, tl, dst=frame)
                    iox = int(round(float(st["ox"]))) + sx_off
                    ioy = int(round(float(st["oy"]))) + sy_off
                    oc = (int(255 * oa), int(242 * oa), int(56 * oa))
                    cv2.circle(frame, (iox, ioy), int(orb_r), (int(20 * oa), int(20 * oa), int(38 * oa)), -1, cv2.LINE_AA)
                    cv2.circle(frame, (iox, ioy), int(orb_r) - 3, oc, -1, cv2.LINE_AA)
                    cv2.circle(frame, (iox - 5, ioy - 5), 7, (int(255 * oa), int(255 * oa), int(255 * oa)), -1, cv2.LINE_AA)
                    cv2.circle(frame, (iox, ioy), int(orb_r), (int(255 * oa), int(255 * oa), int(255 * oa)), 2, cv2.LINE_AA)
                    cv2.circle(glow, (iox // 4, ioy // 4), max(2, int(orb_r) // 4 + 2), (int(oc[0] * 0.65), int(oc[1] * 0.65), int(oc[2] * 0.65)), -1, cv2.LINE_AA)

                for px_p, py_p, pcol, psz, pa_p in st["particles"]:
                    if pa_p <= 0.03:
                        continue
                    cv2.circle(frame, (int(px_p) + sx_off, int(py_p) + sy_off), max(1, int(round(psz))), (int(pcol[0] * pa_p), int(pcol[1] * pa_p), int(pcol[2] * pa_p)), -1, cv2.LINE_AA)

                blur = cv2.GaussianBlur(glow, (0, 0), 5.6)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # Mobile-safe Top HUD
                blit_sprite(frame, hook_sp, 540, 168, 0.96)
                blit_sprite(frame, get_cnt_sp(wv), 540, 226, 1.0)
                prog = (wv + float(st["charge"])) / 7.0 if wv < 7 else 1.0
                if st["phase"] == "reform":
                    prog = wv / 7.0
                bar_col = rim_gold if wv >= 7 else lerp_color((255, 242, 56), (180, 66, 255), prog)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (68, 36, 26), -1)
                fw = max(0, min(bar_w, int(round(bar_w * prog))))
                if fw > 0:
                    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fw, bar_y0 + bar_h), bar_col, -1)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (190, 145, 118), 2, cv2.LINE_AA)
                blit_sprite(frame, get_chg_sp(int(round(float(st["charge"]) * 100)), wv), 540, 316, 0.92)

                # Bottom text swaps smoothly to punchline on 16,384 reveal!
                ba = float(st["banner_a"])
                if ba > 0.04:
                    blit_sprite(frame, punch1_sp, 540, 1495, ba)
                    blit_sprite(frame, punch2_sp, 540, 1555, ba)
                else:
                    blit_sprite(frame, title_sp, 540, 1515, 0.94)
                    blit_sprite(frame, sub_sp, 540, 1568, 0.80)

                proc.stdin.write(frame.tobytes())
                if (idx + 1) % 900 == 0 or idx == len(frames) - 1:
                    el = time.time() - t_ren
                    print(f"      Frame {idx + 1}/{len(frames)} ({(idx + 1) / max(el, 1e-4):.1f} fps)", flush=True)

            proc.stdin.close()
            ret = proc.wait()
        if ret != 0:
            err_txt = ffmpeg_log.read_text(encoding="utf-8", errors="replace") if ffmpeg_log.exists() else ""
            raise RuntimeError(f"FFmpeg failed ({ret}):\n{err_txt[-1200:]}")
        print(f"DONE in {time.time() - t0:.1f}s -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python neon_mosaic.py <episode.json> [output.mp4]")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_mp4 = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(cfg["output"])
    render_video(cfg, out_mp4)


if __name__ == "__main__":
    main()

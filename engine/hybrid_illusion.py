"""Plink Hybrid Illusion Swap — real low-pass Heart vs high-pass candid Side-Eye Dog photo hybrid illusion, seamless loop."""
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
from neon_mosaic import blit_sprite, build_background, ease_in_out_cubic, hex_to_bgr, lerp_color, make_text_sprite  # noqa: E402


def make_heart_decoy(size: int) -> np.ndarray:
    """Crisp glowing neon heart on obsidian indigo for the low-frequency decoy layer."""
    img = np.full((size, size, 3), (38, 18, 14), dtype=np.uint8)
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xs - size * 0.5) / (size * 0.34)
    ny = -(ys - size * 0.48) / (size * 0.34) + 0.10
    # Implicit heart equation (x^2 + y^2 - 1)^3 - x^2 y^3 <= 0
    val = (nx * nx + ny * ny - 1.0) ** 3 - (nx * nx) * (ny ** 3)
    heart_mask = (val <= 0.0).astype(np.float32)
    heart_soft = cv2.GaussianBlur(heart_mask, (0, 0), 28.0)
    heart_core = cv2.GaussianBlur(heart_mask, (0, 0), 8.0)
    # Rich magenta-pink-coral gradient inside heart
    c_pink = np.array([175, 58, 255], dtype=np.float32)   # BGR neon pink
    c_gold = np.array([95, 200, 255], dtype=np.float32)   # BGR warm highlight
    grad = np.clip((ys / size - 0.15) / 0.7, 0.0, 1.0)[:, :, None]
    fill = c_gold * (1.0 - grad) + c_pink * grad
    out = img.astype(np.float32) * (1.0 - heart_soft[:, :, None] * 0.92) + fill * heart_core[:, :, None] * 0.95
    return np.clip(out, 0, 255).astype(np.uint8)


def load_photo_bgr(path: Path, size: int) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    side = min(w, h)
    im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize((size, size), Image.Resampling.LANCZOS)
    im = ImageEnhance.Contrast(im).enhance(1.16)
    im = ImageEnhance.Color(im).enhance(1.10)
    return np.array(im, dtype=np.uint8)[:, :, ::-1].copy()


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
    bs = int(cfg.get("board_size", 860))
    bx0 = (w - bs) // 2
    by0 = int(cfg.get("board_y0", 515))
    bx1, by1 = bx0 + bs, by0 + bs
    cx, cy = w // 2, by0 + bs // 2

    photo = load_photo_bgr(Path(cfg["artwork"]), bs).astype(np.float32)
    heart = make_heart_decoy(bs).astype(np.float32)
    # Real frequency separation (Hybrid Image math!)
    decoy_lf = cv2.GaussianBlur(heart, (0, 0), 34.0)
    photo_lf = cv2.GaussianBlur(photo, (0, 0), 14.0)
    photo_hf = photo - photo_lf  # pure high-frequency edges/eyes/fur detail

    play_sec = float(cfg.get("play_sec", 57.5))
    hold_sec = float(cfg.get("reveal_hold_sec", 4.7))
    reform_sec = float(cfg.get("reform_sec", 2.6))
    duration = play_sec + hold_sec + reform_sec
    total_frames = int(round(duration * fps))
    play_frames = int(round(play_sec * fps))
    hold_frames = int(round(hold_sec * fps))
    scale_hz = list(cfg["scale_hz"])
    seed = int(cfg.get("seed", 2026207))
    rng = np.random.default_rng(seed)
    rng_fx = np.random.default_rng(seed + 19)

    # Live physics Plink Orb bouncing honestly around the vault rim
    orb_r = 18.0
    substeps = 5
    dt_f = 1.0 / fps
    dt = dt_f / substeps
    ox0, oy0 = bx0 + bs * 0.5, by0 + bs * 0.22
    ox, oy, ovx, ovy = ox0, oy0, 680.0, 610.0
    speed_t = 920.0
    trail: List[Tuple[float, float]] = []
    particles: List[Particle] = []
    audio_events: List[Tuple[str, float, float, float, int]] = []

    # Subtle rhythmic wave milestones
    wave_times = [play_sec * f for f in (0.18, 0.36, 0.54, 0.72, 0.88, 1.00)]
    wave_idx = 0
    flash = 0.0
    shake = 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        # Step 1: pre-simulate orb & audio events
        orb_states = [(ox0, oy0, [], 0.0, 0.0, 0)]
        wave_cur = 0
        for f_idx in range(1, total_frames):
            tf = f_idx * dt_f
            flash *= 0.85
            shake *= 0.84
            nxt_p: List[Particle] = []
            for p in particles:
                p.life -= dt_f
                if p.life > 0:
                    p.x += p.vx * dt_f
                    p.y += p.vy * dt_f
                    p.vx *= 0.95
                    p.vy *= 0.95
                    nxt_p.append(p)
            particles = nxt_p

            if f_idx <= play_frames:
                for si in range(substeps):
                    t_sub = (f_idx - 1) * dt_f + (si + 1) * dt
                    ovy += 360.0 * dt
                    ox += ovx * dt
                    oy += ovy * dt
                    b = False
                    if ox - orb_r < bx0: ox = bx0 + orb_r; ovx = abs(ovx); b = True
                    elif ox + orb_r > bx1: ox = bx1 - orb_r; ovx = -abs(ovx); b = True
                    if oy - orb_r < by0: oy = by0 + orb_r; ovy = abs(ovy); b = True
                    elif oy + orb_r > by1: oy = by1 - orb_r; ovy = -abs(ovy); b = True
                    if b:
                        sp = math.hypot(ovx, ovy)
                        if sp > 1e-6:
                            ovx *= speed_t / sp; ovy *= speed_t / sp
                        aj = float(rng.uniform(-0.08, 0.08))
                        ca, sa = math.cos(aj), math.sin(aj)
                        ovx, ovy = ovx * ca - ovy * sa, ovx * sa + ovy * ca
                        pan = float(np.clip((ox - 540.0) / 430.0, -0.75, 0.75))
                        audio_events.append(("bounce", t_sub, float(np.clip(0.32 + wave_cur * 0.07, 0.3, 0.8)), pan, (wave_cur * 2 + f_idx) % len(scale_hz)))
                        for _ in range(4):
                            a_s = float(rng_fx.uniform(0, math.tau))
                            sp_s = float(rng_fx.uniform(90, 260))
                            particles.append(Particle(ox, oy, math.cos(a_s) * sp_s, math.sin(a_s) * sp_s, (255, 220, 85), 0.32, 0.32, 3.5))
                if wave_idx < len(wave_times) and tf >= wave_times[wave_idx]:
                    wave_idx += 1
                    wave_cur = wave_idx
                    flash = 0.85 if wave_idx < 6 else 1.0
                    shake = 6.0 if wave_idx < 6 else 16.0
                    audio_events.append(("shatter", tf, 0.85 if wave_idx < 6 else 1.25, 0.0, min(11, wave_idx + 4)))
                    for _ in range(36 if wave_idx < 6 else 100):
                        a_w = float(rng_fx.uniform(0, math.tau))
                        sp_w = float(rng_fx.uniform(160, 620))
                        particles.append(Particle(cx, cy, math.cos(a_w) * sp_w, math.sin(a_w) * sp_w, (90, 220, 255) if wave_idx == 6 else (180, 95, 255), 0.85, 0.85, float(rng_fx.uniform(3.0, 7.0))))
                trail.append((ox, oy))
                if len(trail) > 16: trail.pop(0)
                orb_states.append((ox, oy, list(trail), flash, shake, wave_cur))
            elif f_idx <= play_frames + hold_frames:
                trail.clear()
                orb_states.append((ox, oy, [], flash, shake, 6))
            else:
                u_r = (f_idx - play_frames - hold_frames) / max(1, total_frames - 1 - play_frames - hold_frames)
                e_r = ease_in_out_cubic(min(1.0, u_r))
                if f_idx == total_frames - 1:
                    particles.clear()
                    orb_states.append((ox0, oy0, [], 0.0, 0.0, 0))
                else:
                    orb_states.append(((1.0 - e_r) * ox + e_r * ox0, (1.0 - e_r) * oy + e_r * oy0, [], 0.0, 0.0, 6))

        wav_path = Path(tmpdir) / "audio.wav"
        render_audio(audio_events, duration=duration, scale_hz=scale_hz, t_climax=play_sec, t_reform=play_sec + hold_sec, out_wav_path=wav_path, sr=48000, master_gain_db=-1.5)

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 40)
        font_big = ImageFont.truetype(font_path, 66)
        font_sub = ImageFont.truetype(font_path, 34)
        font_title = ImageFont.truetype(font_path, 50)

        bg = build_background(w, h, 540, 960, cfg["palette"]["bg_center"], cfg["palette"]["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (255, 95, 195), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], font_title, (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        p1_sp = make_text_sprite(cfg["reveal_line1"], ImageFont.truetype(font_path, 44), (255, 255, 255), None, glow_pad=10)
        p2_sp = make_text_sprite(cfg["reveal_line2"], ImageFont.truetype(font_path, 46), (255, 212, 85), (255, 160, 40), glow_pad=14)

        pct_cache, sub_cache = {}, {}

        def get_pct_sp(pct_i: int, done: bool) -> Tuple[np.ndarray, np.ndarray]:
            k = (pct_i, done)
            if k not in pct_cache:
                txt = "REVEALED!" if done else f"SHIFT: {pct_i}%"
                pct_cache[k] = make_text_sprite(txt, font_big, (255, 232, 140) if done else (255, 255, 255), (255, 195, 55) if done else (85, 225, 255), glow_pad=16)
            return pct_cache[k]

        def get_sub_lbl(done: bool) -> Tuple[np.ndarray, np.ndarray]:
            if done not in sub_cache:
                t = "WHEN DID IT CHANGE?!" if done else "HYBRID FREQUENCY ILLUSION"
                sub_cache[done] = make_text_sprite(t, font_sub, (255, 215, 105) if done else (195, 212, 245), None, glow_pad=8)
            return sub_cache[done]

        bar_w, bar_h = 620, 20
        bar_x0, bar_y0 = 540 - bar_w // 2, 268
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_log = Path(tmpdir) / "ffmpeg_err.log"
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

        print(f"[{cfg['episode']}] Rendering {total_frames} frames ({duration:.2f}s) -> {out_mp4}", flush=True)
        bw, bh = w // 4, h // 4
        rng_sh = np.random.default_rng(207)

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None
            for idx in range(total_frames):
                ox_i, oy_i, tr, fl, sh, wv_c = orb_states[idx]
                if idx <= play_frames:
                    prog = idx / max(1, play_frames)
                    # Real Hybrid shift: low-freq Heart dominates early while high-freq dog sneaks in!
                    alpha_hf = (prog ** 1.35) * 1.15
                    alpha_lf_decoy = max(0.0, 1.0 - (prog ** 1.65))
                    alpha_base = max(0.0, (prog - 0.50) / 0.50) ** 1.4
                    done = (idx == play_frames)
                    banner_a = 1.0 if done else 0.0
                    orb_a = 0.0 if done else 1.0
                elif idx <= play_frames + hold_frames:
                    prog = 1.0
                    alpha_hf, alpha_lf_decoy, alpha_base = 1.0, 0.0, 1.0
                    done = True
                    u_h = (idx - play_frames) / max(1, hold_frames)
                    banner_a = min(1.0, u_h * 5.0)
                    orb_a = 0.0
                else:
                    u_r = (idx - play_frames - hold_frames) / max(1, total_frames - 1 - play_frames - hold_frames)
                    e_r = ease_in_out_cubic(min(1.0, u_r))
                    prog = 1.0 - e_r
                    alpha_hf = 1.0 - e_r
                    alpha_lf_decoy = e_r
                    alpha_base = 1.0 - e_r
                    done = False
                    banner_a = max(0.0, 1.0 - e_r * 2.2)
                    orb_a = e_r

                # Exact frame 0 lock on last frame
                if idx == 0 or idx == total_frames - 1:
                    prog, alpha_hf, alpha_lf_decoy, alpha_base = 0.0, 0.0, 1.0, 0.0
                    done, banner_a, orb_a = False, 0.0, 1.0

                blend = decoy_lf * alpha_lf_decoy + photo_lf * alpha_base + photo_hf * alpha_hf
                tile = np.clip(blend, 0, 255).astype(np.uint8)

                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)
                sx_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                sy_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                x0, y0 = max(0, min(w - bs, bx0 + sx_off)), max(0, min(h - bs, by0 + sy_off))
                x1, y1 = x0 + bs, y0 + bs
                frame[y0:y1, x0:x1] = tile

                if fl > 0.05:
                    cv2.addWeighted(frame[y0:y1, x0:x1], 1.0, np.full_like(frame[y0:y1, x0:x1], (45, 75, 110)), fl * 0.45, 0.0, dst=frame[y0:y1, x0:x1])

                rim_col = lerp_color((153, 97, 73), (72, 205, 255) if done else (180, 72, 255), prog)
                cv2.rectangle(frame, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), rim_col, 7, cv2.LINE_AA)
                cv2.rectangle(glow, ((x0 - 4) // 4, (y0 - 4) // 4), ((x1 + 4) // 4, (y1 + 4) // 4), (rim_col[0] // 2, rim_col[1] // 2, rim_col[2] // 2), 2, cv2.LINE_AA)

                # Center focus dot during illusion build-up
                if not done and prog > 0.02 and prog < 0.94:
                    cv2.circle(frame, (cx + sx_off, cy + sy_off), 8, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(frame, (cx + sx_off, cy + sy_off), 5, (85, 255, 255), -1, cv2.LINE_AA)

                if orb_a > 0.03:
                    if len(tr) >= 2:
                        tl = np.zeros_like(frame)
                        for ti in range(1, len(tr)):
                            fr = (ti / len(tr)) ** 1.4
                            cv2.line(tl, (int(tr[ti - 1][0]) + sx_off, int(tr[ti - 1][1]) + sy_off), (int(tr[ti][0]) + sx_off, int(tr[ti][1]) + sy_off), (int(255 * fr * 0.42), int(242 * fr * 0.42), int(56 * fr * 0.42)), max(2, int(orb_r * fr * 0.85)), cv2.LINE_AA)
                        cv2.add(frame, tl, dst=frame)
                    ix, iy = int(ox_i) + sx_off, int(oy_i) + sy_off
                    cv2.circle(frame, (ix, iy), int(orb_r), (int(255 * orb_a), int(242 * orb_a), int(56 * orb_a)), -1, cv2.LINE_AA)
                    cv2.circle(frame, (ix, iy), int(orb_r), (int(255 * orb_a), int(255 * orb_a), int(255 * orb_a)), 2, cv2.LINE_AA)

                blur = cv2.GaussianBlur(glow, (0, 0), 5.6)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                blit_sprite(frame, hook_sp, 540, 168, 0.96)
                blit_sprite(frame, get_pct_sp(int(round(prog * 100)), done), 540, 226, 1.0)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (68, 36, 26), -1)
                fw = max(0, min(bar_w, int(round(bar_w * prog))))
                if fw > 0:
                    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fw, bar_y0 + bar_h), rim_col, -1)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (190, 145, 118), 2, cv2.LINE_AA)
                blit_sprite(frame, get_sub_lbl(done), 540, 316, 0.92)

                if banner_a > 0.04:
                    blit_sprite(frame, p1_sp, 540, 1495, banner_a)
                    blit_sprite(frame, p2_sp, 540, 1555, banner_a)
                else:
                    blit_sprite(frame, title_sp, 540, 1515, 0.94)
                    blit_sprite(frame, sub_sp, 540, 1568, 0.80)

                proc.stdin.write(frame.tobytes())
                if (idx + 1) % 900 == 0 or idx == total_frames - 1:
                    print(f"      Frame {idx + 1}/{total_frames}", flush=True)
            proc.stdin.close()
            ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg failed ({ret})")
        print(f"DONE in {time.time() - t0:.1f}s -> {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_mp4 = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(cfg["output"])
    render_video(cfg, out_mp4)


if __name__ == "__main__":
    main()

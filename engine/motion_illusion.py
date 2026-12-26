"""Plink Pause-Proof Motion Illusion — Structure-from-Motion random-dot kinematogram that ONLY reveals the candid cat photo while playing!"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFont

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from audio_synth import render_audio  # noqa: E402
from neon_mosaic import blit_sprite, build_background, ease_in_out_cubic, lerp_color, make_text_sprite  # noqa: E402


def load_photo_bgr(path: Path, size: int) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    w, h = im.size
    side = min(w, h)
    im = im.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)).resize((size, size), Image.Resampling.LANCZOS)
    im = ImageEnhance.Contrast(im).enhance(1.18)
    return np.array(im, dtype=np.uint8)[:, :, ::-1].copy()


def build_depth_mask(photo_bgr: np.ndarray) -> np.ndarray:
    """High-contrast foreground mask from face luminance + central oval + edge detail for Structure-from-Motion."""
    s = photo_bgr.shape[0]
    gray = cv2.cvtColor(photo_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    oval = 1.0 - np.clip((((xx - s * 0.5) / (s * 0.38)) ** 2 + ((yy - s * 0.50) / (s * 0.42)) ** 2), 0.0, 1.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.clip(np.hypot(gx, gy) * 1.4, 0.0, 1.0)
    fg = np.clip(gray * 0.72 + edges * 0.65, 0.0, 1.0) * (oval ** 0.55)
    return (fg > 0.32).astype(np.uint8)


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h = int(cfg["width"]), int(cfg["height"])
    fps = int(cfg["fps"])
    bs = int(cfg.get("board_size", 860))
    bx0 = (w - bs) // 2
    by0 = int(cfg.get("board_y0", 515))
    cx, cy = w // 2, by0 + bs // 2

    photo = load_photo_bgr(Path(cfg["artwork"]), bs)
    fg_mask = build_depth_mask(photo)
    num_dots = int(cfg.get("num_dots", 11000))
    seed = int(cfg.get("seed", 2026208))
    rng = np.random.default_rng(seed)

    # Random dot field coordinates inside [0, bs)
    dx = rng.uniform(0, bs, size=num_dots).astype(np.float32)
    dy = rng.uniform(0, bs, size=num_dots).astype(np.float32)
    # Two-frame-style crisp dot luminance (pure bright cyan/white/indigo so ANY single frame looks like static noise!)
    dot_r = rng.integers(2, 5, size=num_dots)
    base_palette = np.array([[255, 240, 195], [255, 210, 85], [255, 130, 190], [220, 225, 255]], dtype=np.float32)
    dot_col_noise = base_palette[rng.integers(0, len(base_palette), size=num_dots)]

    play_sec = float(cfg.get("play_sec", 57.5))
    hold_sec = float(cfg.get("reveal_hold_sec", 4.7))
    reform_sec = float(cfg.get("reform_sec", 2.6))
    duration = play_sec + hold_sec + reform_sec
    total_frames = int(round(duration * fps))
    play_frames = int(round(play_sec * fps))
    hold_frames = int(round(hold_sec * fps))
    scale_hz = list(cfg["scale_hz"])

    # Rhythmic pulse audio events synced to motion reversals
    audio_events: List[Tuple[str, float, float, float, int]] = []
    for k in range(int(play_sec / 0.85)):
        t_ev = k * 0.85 + 0.12
        prog = t_ev / play_sec
        audio_events.append(("bounce", t_ev, float(np.clip(0.28 + 0.45 * prog, 0.25, 0.78)), 0.45 * math.sin(k * 1.1), (k * 2) % len(scale_hz)))
    audio_events.append(("shatter", play_sec, 1.25, 0.0, 11))

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        render_audio(audio_events, duration=duration, scale_hz=scale_hz, t_climax=play_sec, t_reform=play_sec + hold_sec, out_wav_path=wav_path, sr=48000, master_gain_db=-1.5)

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 40)
        font_big = ImageFont.truetype(font_path, 66)
        font_sub = ImageFont.truetype(font_path, 34)
        font_title = ImageFont.truetype(font_path, 50)

        bg = build_background(w, h, 540, 960, cfg["palette"]["bg_center"], cfg["palette"]["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (85, 225, 255), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], font_title, (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        p1_sp = make_text_sprite(cfg["reveal_line1"], ImageFont.truetype(font_path, 44), (255, 255, 255), None, glow_pad=10)
        p2_sp = make_text_sprite(cfg["reveal_line2"], ImageFont.truetype(font_path, 46), (255, 212, 85), (255, 160, 40), glow_pad=14)

        pct_cache, sub_cache = {}, {}

        def get_pct_sp(pct_i: int, done: bool) -> Tuple[np.ndarray, np.ndarray]:
            k = (pct_i, done)
            if k not in pct_cache:
                txt = "LOCKED 100%!" if done else f"CLARITY: {pct_i}%"
                pct_cache[k] = make_text_sprite(txt, font_big, (255, 232, 140) if done else (255, 255, 255), (255, 195, 55) if done else (85, 225, 255), glow_pad=16)
            return pct_cache[k]

        def get_sub_lbl(done: bool) -> Tuple[np.ndarray, np.ndarray]:
            if done not in sub_cache:
                t = "DID YOU SEE IT BEFORE 100%?" if done else "PAUSE ANY FRAME — IT VANISHES"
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

        # Precompute Frame-0 dot positions for exact seam lock
        dx0, dy0 = dx.copy(), dy.copy()
        print(f"[{cfg['episode']}] Rendering {total_frames} frames ({duration:.2f}s) -> {out_mp4}", flush=True)
        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None
            for idx in range(total_frames):
                if idx == 0 or idx == total_frames - 1:
                    cur_dx, cur_dy = dx0, dy0
                    prog, photo_mix, done, banner_a = 0.0, 0.0, False, 0.0
                elif idx <= play_frames:
                    tf = idx / fps
                    prog = idx / play_frames
                    # Structure-from-Motion: foreground dots drift OPPOSITE to background dots!
                    ix_m = np.clip(dx.astype(np.int32), 0, bs - 1)
                    iy_m = np.clip(dy.astype(np.int32), 0, bs - 1)
                    is_fg = fg_mask[iy_m, ix_m] > 0
                    vel_x = math.cos(tf * 1.45) * 2.8
                    vel_y = math.sin(tf * 1.15) * 1.1
                    dx = np.mod(dx + np.where(is_fg, vel_x, -vel_x * 0.85), bs)
                    dy = np.mod(dy + np.where(is_fg, vel_y, -vel_y * 0.85), bs)
                    cur_dx, cur_dy = dx, dy
                    # Slowly bleed photo color into the motion dots starting at 38%
                    photo_mix = max(0.0, (prog - 0.38) / 0.62) ** 1.65 * 0.82
                    done = (idx == play_frames)
                    banner_a = 1.0 if done else 0.0
                elif idx <= play_frames + hold_frames:
                    cur_dx, cur_dy = dx, dy
                    prog, photo_mix, done = 1.0, 1.0, True
                    u_h = (idx - play_frames) / max(1, hold_frames)
                    banner_a = min(1.0, u_h * 5.0)
                else:
                    u_r = (idx - play_frames - hold_frames) / max(1, total_frames - 1 - play_frames - hold_frames)
                    e_r = ease_in_out_cubic(min(1.0, u_r))
                    cur_dx = (1.0 - e_r) * dx + e_r * dx0
                    cur_dy = (1.0 - e_r) * dy + e_r * dy0
                    prog = 1.0 - e_r
                    photo_mix = 1.0 - e_r
                    done = False
                    banner_a = max(0.0, 1.0 - e_r * 2.2)

                # Vectorized fast dot rendering onto vault
                tile = np.full((bs, bs, 3), (32, 14, 10), dtype=np.uint8)
                ix = np.clip(cur_dx.astype(np.int32), 0, bs - 2)
                iy = np.clip(cur_dy.astype(np.int32), 0, bs - 2)
                if photo_mix < 0.99:
                    sampled = photo[iy, ix].astype(np.float32)
                    cols = np.clip(dot_col_noise * (1.0 - photo_mix * 0.85) + sampled * (photo_mix * 0.85), 0, 255).astype(np.uint8)
                    tile[iy, ix] = cols
                    tile[iy, ix + 1] = cols
                    tile[iy + 1, ix] = cols
                    tile[iy + 1, ix + 1] = cols
                if photo_mix > 0.15:
                    # Smooth crossfade to crystal photo on lock
                    a_img = max(0.0, (photo_mix - 0.15) / 0.85) ** 1.3
                    tile = cv2.addWeighted(tile, 1.0 - a_img, photo, a_img, 0.0)

                frame = bg.copy()
                frame[by0:by0 + bs, bx0:bx0 + bs] = tile
                rim_col = lerp_color((153, 97, 73), (72, 205, 255) if done else (255, 200, 75), prog)
                cv2.rectangle(frame, (bx0 - 4, by0 - 4), (bx0 + bs + 4, by0 + bs + 4), rim_col, 7, cv2.LINE_AA)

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

"""Plink Anamorphic Perspective Trick — stretched unreadable photo streaks snap into crystal-sharp candid hamster when camera pitches straight!"""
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
    im = ImageEnhance.Contrast(im).enhance(1.16)
    im = ImageEnhance.Color(im).enhance(1.12)
    return np.array(im, dtype=np.uint8)[:, :, ::-1].copy()


def warp_anamorphic(photo: np.ndarray, tilt: float, bs: int) -> np.ndarray:
    """Real perspective homography: tilt=1.0 extreme unreadable vertical streak; tilt=0.0 straight-on sharp photo."""
    # Source square corners
    src = np.float32([[0, 0], [bs, 0], [bs, bs], [0, bs]])
    # Destination corners interpolate from anamorphic zoomed trapezoid (top far stretched, bottom tight) -> crisp square
    # When tilt=1.0: crop extreme vertical center stretch + severe perspective shear!
    pad_top = bs * 0.42 * tilt
    pad_bot = -bs * 0.24 * tilt
    stretch_y = 1.0 + 4.8 * tilt
    cy_off = (bs * 0.5) * (1.0 - stretch_y)
    src_crop = np.float32([
        [0, max(0.0, bs * 0.41 * tilt)],
        [bs, max(0.0, bs * 0.41 * tilt)],
        [bs, min(float(bs), bs - bs * 0.41 * tilt)],
        [0, min(float(bs), bs - bs * 0.41 * tilt)],
    ])
    dst = np.float32([
        [pad_top, 0],
        [bs - pad_top, 0],
        [bs - pad_bot, bs],
        [pad_bot, bs],
    ])
    H = cv2.getPerspectiveTransform(src_crop, dst)
    warped = cv2.warpPerspective(photo, H, (bs, bs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(32, 14, 10))
    return warped


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h = int(cfg["width"]), int(cfg["height"])
    fps = int(cfg["fps"])
    bs = int(cfg.get("board_size", 860))
    bx0 = (w - bs) // 2
    by0 = int(cfg.get("board_y0", 515))

    photo = load_photo_bgr(Path(cfg["artwork"]), bs)
    scan_sec = float(cfg.get("scan_sec", 48.0))
    pitch_sec = float(cfg.get("pitch_sec", 9.5))
    hold_sec = float(cfg.get("reveal_hold_sec", 4.7))
    reform_sec = float(cfg.get("reform_sec", 2.6))
    duration = scan_sec + pitch_sec + hold_sec + reform_sec
    total_frames = int(round(duration * fps))
    scan_f = int(round(scan_sec * fps))
    pitch_f = int(round(pitch_sec * fps))
    hold_f = int(round(hold_sec * fps))
    scale_hz = list(cfg["scale_hz"])

    # Rhythmic scanning audio + rising pitch sweep chime
    audio_events: List[Tuple[str, float, float, float, int]] = []
    for k in range(int(scan_sec / 0.9)):
        t_ev = k * 0.9 + 0.1
        audio_events.append(("bounce", t_ev, float(np.clip(0.28 + 0.35 * (t_ev / scan_sec), 0.25, 0.7)), 0.55 * math.sin(k * 0.9), (k * 2) % 8))
    for k in range(8):
        audio_events.append(("bounce", scan_sec + k * (pitch_sec / 8.0), 0.65 + k * 0.04, 0.0, min(len(scale_hz) - 1, 4 + k)))
    audio_events.append(("shatter", scan_sec + pitch_sec, 1.25, 0.0, 11))

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "audio.wav"
        render_audio(audio_events, duration=duration, scale_hz=scale_hz, t_climax=scan_sec + pitch_sec, t_reform=scan_sec + pitch_sec + hold_sec, out_wav_path=wav_path, sr=48000, master_gain_db=-1.5)

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 40)
        font_big = ImageFont.truetype(font_path, 66)
        font_sub = ImageFont.truetype(font_path, 34)
        font_title = ImageFont.truetype(font_path, 50)

        bg = build_background(w, h, 540, 960, cfg["palette"]["bg_center"], cfg["palette"]["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (255, 195, 65), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], font_title, (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        p1_sp = make_text_sprite(cfg["reveal_line1"], ImageFont.truetype(font_path, 44), (255, 255, 255), None, glow_pad=10)
        p2_sp = make_text_sprite(cfg["reveal_line2"], ImageFont.truetype(font_path, 46), (255, 212, 85), (255, 160, 40), glow_pad=14)

        ang_cache, sub_cache = {}, {}

        def get_ang_sp(deg: int, done: bool) -> Tuple[np.ndarray, np.ndarray]:
            k = (deg, done)
            if k not in ang_cache:
                txt = "ANGLE: 0° SHARP!" if done else f"CAMERA TILT: {deg}°"
                ang_cache[k] = make_text_sprite(txt, font_big, (255, 232, 140) if done else (255, 255, 255), (255, 195, 55) if done else (85, 225, 255), glow_pad=16)
            return ang_cache[k]

        def get_sub_lbl(done: bool) -> Tuple[np.ndarray, np.ndarray]:
            if done not in sub_cache:
                t = "ANAMORPHIC OPTICAL ILLUSION" if done else "WAIT FOR THE CAMERA TO TILT..."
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

        # Precompute extreme anamorphic base texture (tile revealed gradually during scan phase!)
        streak_img = warp_anamorphic(photo, 1.0, bs)
        print(f"[{cfg['episode']}] Rendering {total_frames} frames ({duration:.2f}s) -> {out_mp4}", flush=True)
        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None
            for idx in range(total_frames):
                if idx == 0 or idx == total_frames - 1:
                    tilt = 1.0
                    scan_u = 0.0
                    done, banner_a = False, 0.0
                    tile = np.full((bs, bs, 3), (32, 14, 10), dtype=np.uint8)
                    tile[:, :8] = streak_img[:, :8]
                elif idx <= scan_f:
                    # Scanning beam progressively paints stretched unreadable anamorphic streaks left->right
                    scan_u = idx / scan_f
                    tilt = 1.0 - 0.14 * (scan_u ** 1.8)
                    done, banner_a = False, 0.0
                    if tilt > 0.99:
                        full_t = streak_img
                    else:
                        full_t = warp_anamorphic(photo, tilt, bs)
                    tile = np.full((bs, bs, 3), (32, 14, 10), dtype=np.uint8)
                    cut = max(8, int(round(bs * scan_u)))
                    tile[:, :cut] = full_t[:, :cut]
                    # Bright cyan scanning laser line
                    cv2.line(tile, (cut, 0), (cut, bs), (255, 240, 80), 6, cv2.LINE_AA)
                    cv2.line(tile, (cut, 0), (cut, bs), (255, 255, 255), 2, cv2.LINE_AA)
                elif idx <= scan_f + pitch_f:
                    u_p = (idx - scan_f) / pitch_f
                    e_p = ease_in_out_cubic(u_p)
                    tilt = (1.0 - e_p) * 0.86
                    scan_u = 1.0
                    done = (idx == scan_f + pitch_f)
                    banner_a = 1.0 if done else 0.0
                    tile = photo.copy() if tilt < 0.005 else warp_anamorphic(photo, tilt, bs)
                elif idx <= scan_f + pitch_f + hold_f:
                    tilt = 0.0
                    scan_u = 1.0
                    done = True
                    u_h = (idx - scan_f - pitch_f) / max(1, hold_f)
                    banner_a = min(1.0, u_h * 5.0)
                    tile = photo.copy()
                else:
                    u_r = (idx - scan_f - pitch_f - hold_f) / max(1, total_frames - 1 - scan_f - pitch_f - hold_f)
                    e_r = ease_in_out_cubic(min(1.0, u_r))
                    tilt = e_r
                    done = False
                    banner_a = max(0.0, 1.0 - e_r * 2.2)
                    full_t = warp_anamorphic(photo, tilt, bs)
                    cut = max(8, int(round(bs * (1.0 - e_r))))
                    tile = np.full((bs, bs, 3), (32, 14, 10), dtype=np.uint8)
                    tile[:, :cut] = full_t[:, :cut]

                deg = int(round(tilt * 78.0))
                prog = 1.0 - tilt
                frame = bg.copy()
                frame[by0:by0 + bs, bx0:bx0 + bs] = tile
                rim_col = lerp_color((153, 97, 73), (72, 205, 255) if done else (180, 95, 255), prog)
                cv2.rectangle(frame, (bx0 - 4, by0 - 4), (bx0 + bs + 4, by0 + bs + 4), rim_col, 7, cv2.LINE_AA)

                blit_sprite(frame, hook_sp, 540, 168, 0.96)
                blit_sprite(frame, get_ang_sp(deg, done), 540, 226, 1.0)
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

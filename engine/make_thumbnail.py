"""Editable Plink thumbnail pattern generator (100% automated, zero AI regeneration).

Single editable config: `e:\\Anti-short\\thumbnail_template.json`

Usage:
  python engine/make_thumbnail.py upload_pack/ep11.json
  python engine/make_thumbnail.py --all
  python engine/make_thumbnail.py upload_pack/ep11.json --video-path path/to/video.mp4 --out cover.jpg
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = ROOT_DIR / "thumbnail_template.json"
OUT_DIR = ROOT_DIR / "thumbnails"


def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def load_font(tpl: dict, size: int) -> ImageFont.FreeTypeFont:
    candidates = [tpl.get("font_path", "")] + list(tpl.get("fallback_fonts", []))
    for p in candidates:
        if p and Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def extract_ep_label(episode_id: str, yt_title: str) -> str:
    m = re.search(r"EP\.?\s*(\d+)", yt_title, re.I)
    if m:
        return f"EP.{int(m.group(1)):02d}"
    m2 = re.match(r"^ep(\d+)", episode_id, re.I)
    if m2:
        return f"EP.{int(m2.group(1)):02d}"
    return "SIM"


def extract_short_title(manifest: dict) -> str:
    yt_title = str(manifest.get("youtube", {}).get("title", "")).strip()
    # Remove trailing "| EP.XX" or "— coded physics simulation ..."
    short = re.split(r"\s*[|—]\s*", yt_title)[0].strip()
    short = re.sub(r"\s+", " ", short)
    if len(short) > 34:
        words = short.split()
        short = " ".join(words[:5])
    return short.upper()


def wrap_title_lines(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bb = draw.textbbox((0, 0), cand, font=font)
        if (bb[2] - bb[0]) <= max_w:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines[:2]


def extract_peak_frame_rgb(video_path: Path, frame_pct: float) -> Tuple[np.ndarray, float]:
    """Extract peak-action RGB frame at `frame_pct` and return (rgb_array, duration_sec)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for thumbnail: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    dur = total / max(fps, 1.0)
    target_idx = max(0, min(total - 1, int(round(total * float(frame_pct)))))
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, bgr = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, bgr = cap.read()
    cap.release()
    if not ok or bgr is None:
        raise RuntimeError(f"Failed reading frame {target_idx} from {video_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dur


def generate_thumbnail(
    manifest: dict,
    video_path: Path,
    out_path: Path,
    template_path: Path = TEMPLATE_PATH,
) -> Path:
    tpl = json.loads(template_path.read_text(encoding="utf-8"))
    tw, th = int(tpl["width"]), int(tpl["height"])
    frame_pct = float(tpl.get("frame_pct", 0.88))
    cols = tpl["colors"]
    cyan = hex_to_rgb(cols["accent_cyan"])
    gold = hex_to_rgb(cols["accent_gold"])
    badge_bg = hex_to_rgb(cols["badge_bg"])
    title_col = hex_to_rgb(cols["title_text"])
    footer_col = hex_to_rgb(cols["footer_text"])
    border_col = hex_to_rgb(cols["border"])
    vig_rgb = tuple(int(c) for c in cols.get("vignette_rgb", [6, 9, 24]))
    vig_strength = float(tpl.get("vignette_strength", 0.72))

    rgb, _ = extract_peak_frame_rgb(video_path, frame_pct)
    base = Image.fromarray(rgb).resize((tw, th), Image.Resampling.LANCZOS)
    base = ImageEnhance.Contrast(base).enhance(float(tpl.get("contrast_boost", 1.12)))
    base = ImageEnhance.Color(base).enhance(float(tpl.get("color_boost", 1.14)))

    # Smooth top & bottom dark vignettes (keep video HUD at y=150..320 and arena 100% clear)
    arr = np.array(base, dtype=np.float32)
    yy = np.linspace(0.0, 1.0, th, dtype=np.float32)[:, None, None]
    top_v = np.clip((0.12 - yy) / 0.12, 0.0, 1.0) ** 1.2 * (vig_strength * 0.9)
    bot_v = np.clip((yy - 0.80) / 0.20, 0.0, 1.0) ** 1.15 * 0.92
    alpha_v = np.clip(top_v + bot_v, 0.0, 0.94)
    vig_arr = np.array(vig_rgb, dtype=np.float32)[None, None, :]
    arr = arr * (1.0 - alpha_v) + vig_arr * alpha_v
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")

    overlay = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # 1. Subtle glowing inner Plink frame border
    pad = 30
    draw.rounded_rectangle((pad, pad, tw - pad, th - pad), radius=42, outline=(*border_col, 155), width=5)

    # 2. Top-left brand + episode pill badge (sits cleanly above every video's built-in HUD!)
    ep_id = str(manifest.get("episode", video_path.stem))
    yt_title = str(manifest.get("youtube", {}).get("title", ""))
    ep_lbl = extract_ep_label(ep_id, yt_title)
    badge_text = f"{tpl.get('brand_badge', 'PLINK')}   •   {ep_lbl}"
    f_badge = load_font(tpl, int(tpl.get("badge_font_size", 36)))
    bb = draw.textbbox((0, 0), badge_text, font=f_badge)
    bw = (bb[2] - bb[0]) + 60
    bh = (bb[3] - bb[1]) + 28
    bx0, by0 = 64, 52
    draw.rounded_rectangle((bx0, by0, bx0 + bw, by0 + bh), radius=bh // 2, fill=(*badge_bg, 236), outline=(*cyan, 235), width=4)
    draw.text((bx0 + 30 - bb[0], by0 + 14 - bb[1]), badge_text, font=f_badge, fill=(255, 255, 255, 255))

    # Top-right matching gold status chip
    chip_text = "60 FPS SIM"
    f_chip = load_font(tpl, 26)
    cbb = draw.textbbox((0, 0), chip_text, font=f_chip)
    cw = (cbb[2] - cbb[0]) + 44
    ch = bh
    cx0 = tw - 64 - cw
    draw.rounded_rectangle((cx0, by0, cx0 + cw, by0 + ch), radius=ch // 2, fill=(*badge_bg, 224), outline=(*gold, 210), width=3)
    draw.text((cx0 + 22 - cbb[0], by0 + (ch - (cbb[3] - cbb[1])) // 2 - cbb[1]), chip_text, font=f_chip, fill=(*footer_col, 255))

    # 3. Clean lower-third bold title + gold CTA pill (zero overlap with video HUD or center simulation!)
    short_title = extract_short_title(manifest)
    f_title = load_font(tpl, int(tpl.get("title_font_size", 76)) - 14)
    lines = wrap_title_lines(draw, short_title, f_title, tw - 160)
    glow_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    # Place CTA pill anchored near bottom safe border
    footer_txt = str(tpl.get("footer_text", "WATCH TILL THE END")).upper()
    f_foot = load_font(tpl, int(tpl.get("footer_font_size", 34)) - 2)
    fbb = draw.textbbox((0, 0), footer_txt, font=f_foot)
    fw = (fbb[2] - fbb[0]) + 72
    fh = (fbb[3] - fbb[1]) + 28
    fx0 = (tw - fw) // 2
    fy0 = 1782
    draw.rounded_rectangle((fx0, fy0, fx0 + fw, fy0 + fh), radius=fh // 2, fill=(*badge_bg, 236), outline=(*gold, 235), width=4)
    draw.text((fx0 + 36 - fbb[0], fy0 + 14 - fbb[1]), footer_txt, font=f_foot, fill=(*footer_col, 255))

    # Stack title line(s) right above the CTA pill
    total_th = 0
    l_sizes = []
    for ln in lines:
        lbb = draw.textbbox((0, 0), ln, font=f_title)
        l_sizes.append((ln, lbb))
        total_th += (lbb[3] - lbb[1]) + 16
    line_y = fy0 - 26 - total_th + 16
    for ln, lbb in l_sizes:
        lw = lbb[2] - lbb[0]
        lh = lbb[3] - lbb[1]
        lx = (tw - lw) // 2 - lbb[0]
        ly = line_y - lbb[1]
        gd.text((lx, ly), ln, font=f_title, fill=(*cyan, 155))
        draw.text((lx, ly), ln, font=f_title, fill=(*title_col, 255), stroke_width=7, stroke_fill=(6, 9, 24, 245))
        line_y += lh + 16

    glow_blur = glow_layer.filter(ImageFilter.GaussianBlur(radius=14))
    out_img = Image.alpha_composite(canvas, glow_blur)
    out_img = Image.alpha_composite(out_img, overlay).convert("RGB")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path, format="JPEG", quality=int(tpl.get("jpeg_quality", 92)), subsampling=0, optimize=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Plink pattern thumbnails from template + video")
    parser.add_argument("manifest", nargs="?", type=Path, help="Episode manifest JSON (upload_pack/epNN.json)")
    parser.add_argument("--video-path", type=Path, default=None, help="Override video path")
    parser.add_argument("--out", type=Path, default=None, help="Override output JPEG path")
    parser.add_argument("--template", type=Path, default=TEMPLATE_PATH, help="Path to thumbnail_template.json")
    parser.add_argument("--all", action="store_true", help="Generate thumbnails for all queued items with local videos")
    args = parser.parse_args()

    if args.all:
        q = json.loads((ROOT_DIR / "schedule_queue.json").read_text(encoding="utf-8"))
        made = 0
        for it in q.get("items", []):
            m_path = ROOT_DIR / it["manifest"]
            if not m_path.exists():
                continue
            man = json.loads(m_path.read_text(encoding="utf-8"))
            vp = Path(man["video"])
            if not vp.exists():
                continue
            out_p = OUT_DIR / f"{man['episode']}_thumb.jpg"
            generate_thumbnail(man, vp, out_p, args.template)
            made += 1
        print(f"Generated {made} thumbnail(s) in {OUT_DIR}")
        return

    if not args.manifest:
        parser.error("Provide a manifest JSON or use --all")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    video_path = args.video_path if args.video_path else Path(manifest["video"])
    out_path = args.out if args.out else (OUT_DIR / f"{manifest.get('episode', video_path.stem)}_thumb.jpg")
    saved = generate_thumbnail(manifest, video_path, out_path, args.template)
    print(f"Saved thumbnail -> {saved} ({saved.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

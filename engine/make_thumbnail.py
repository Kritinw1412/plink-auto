"""Editable Plink thumbnail pattern generator v2 (Studio High-CTR Design).

Single editable config: `e:\\Anti-short\\thumbnail_template.json`

Usage:
  python engine/make_thumbnail.py upload_pack/ep11.json
  python engine/make_thumbnail.py --all
  python engine/make_thumbnail.py --grid-preview upload_pack/ep01.json upload_pack/ep11.json upload_pack/ep55.json
  python engine/make_thumbnail.py upload_pack/ep11.json --video-path path/to/video.mp4 --out cover.jpg
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Sequence, Tuple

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


def _split_balanced_two_lines(words: list[str]) -> list[str]:
    if len(words) <= 2:
        return [" ".join(words)]
    best_idx = 1
    best_diff = 10**9
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        diff = abs(len(l1) - len(l2))
        if diff < best_diff:
            best_diff = diff
            best_idx = i
    return [" ".join(words[:best_idx]), " ".join(words[best_idx:])]


def extract_hook_lines(manifest: dict, tpl: dict, episode_id: str) -> list[str]:
    overrides = tpl.get("title_overrides", {}) or {}
    if episode_id in overrides and str(overrides[episode_id]).strip():
        raw = str(overrides[episode_id]).strip().upper()
        return [ln.strip() for ln in raw.splitlines() if ln.strip()][:2]

    yt_title = str(manifest.get("youtube", {}).get("title", "")).strip()
    short = re.split(r"\s*[|—–]\s*", yt_title)[0].strip()
    short = re.sub(r"\s+", " ", short)
    # Remove filler question/hook prefixes
    short = re.sub(r"^(?:what\s+happens\s+when|can|could|will|does|do|watch)\s+", "", short, flags=re.I)
    short = re.sub(r"[\.\!\?]+$", "", short).strip()
    words = [w.upper() for w in short.split() if w.strip()]

    # Drop filler words if the headline is longer than 4 words (never slice off the final noun!)
    if len(words) > 4:
        drop_set = {"A", "AN", "THE", "OF", "TO", "IN", "AT", "JUST", "REALLY", "VERY", "THAT", "THIS", "WITH", "FROM"}
        filtered = [w for w in words if w not in drop_set]
        if len(filtered) >= 2:
            words = filtered
    if len(words) > 4:
        adj_drop = {"SPINNING", "ROTATING", "BOUNCING", "FALLING", "GROWING", "SINGLE", "GIANT", "MASSIVE", "RANDOM", "INFINITE"}
        filtered = [w for i, w in enumerate(words) if (w not in adj_drop) or (i == len(words) - 1)]
        if len(filtered) >= 2:
            words = filtered
    if len(words) > 5:
        words = words[:2] + words[-3:]

    if not words:
        return ["PLINK"]
    if len(words) <= 2:
        return [" ".join(words)]
    return _split_balanced_two_lines(words)


def _score_arena_frame(bgr: np.ndarray) -> float:
    """Score frame vibrancy + edge energy + balanced brightness in the center arena."""
    h, w = bgr.shape[:2]
    crop = bgr[int(h * 0.22) : int(h * 0.78), int(w * 0.10) : int(w * 0.90)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    val = hsv[:, :, 2].astype(np.float32) / 255.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_energy = float(np.mean(np.hypot(gx, gy))) / 60.0

    bright_cov = float(np.mean((val > 0.25) & (val < 0.96)))
    whiteout_penalty = max(0.0, float(np.mean(val > 0.95)) - 0.18) * 3.0
    dark_penalty = max(0.0, 0.08 - float(np.mean(val > 0.20))) * 4.0

    sat_mean = float(np.mean(sat))
    sat_p90 = float(np.percentile(sat, 90))
    return (sat_mean * 2.2) + (sat_p90 * 1.1) + (edge_energy * 1.4) + (bright_cov * 1.3) - whiteout_penalty - dark_penalty


def select_peak_frame_rgb(video_path: Path, candidate_pcts: Sequence[float]) -> Tuple[np.ndarray, float, float]:
    """Sample candidate timestamps and return (best_rgb, chosen_pct, duration_sec)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video for thumbnail: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    dur = total / max(fps, 1.0)

    best_score = -1e9
    best_bgr = None
    best_pct = float(candidate_pcts[-1]) if candidate_pcts else 0.84

    for pct in candidate_pcts:
        idx = max(0, min(total - 1, int(round(total * float(pct)))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            continue
        score = _score_arena_frame(bgr)
        if score > best_score:
            best_score = score
            best_bgr = bgr
            best_pct = float(pct)

    if best_bgr is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, best_bgr = cap.read()
        if not ok or best_bgr is None:
            cap.release()
            raise RuntimeError(f"Failed reading any frame from {video_path}")
        best_pct = 0.0

    cap.release()
    return cv2.cvtColor(best_bgr, cv2.COLOR_BGR2RGB), best_pct, dur


def zoom_and_crop_hero(rgb: np.ndarray, tw: int, th: int, zoom: float, y_offset: float) -> Image.Image:
    """Scale source frame into target and zoom onto the center simulation arena."""
    src = Image.fromarray(rgb)
    sw, sh = src.size
    target_aspect = tw / th
    src_aspect = sw / sh

    if src_aspect > target_aspect:
        base_h = sh
        base_w = int(round(sh * target_aspect))
    else:
        base_w = sw
        base_h = int(round(sw / target_aspect))

    z = max(1.0, float(zoom))
    crop_w = int(round(base_w / z))
    crop_h = int(round(base_h / z))

    cx = sw * 0.5
    cy = sh * (0.5 - float(y_offset))
    x0 = int(round(cx - crop_w / 2))
    y0 = int(round(cy - crop_h / 2))
    x0 = max(0, min(sw - crop_w, x0))
    y0 = max(0, min(sh - crop_h, y0))

    return src.crop((x0, y0, x0 + crop_w, y0 + crop_h)).resize((tw, th), Image.Resampling.LANCZOS)


def apply_studio_grading(img: Image.Image, grading: dict, fade_rgb: Tuple[int, int, int]) -> Image.Image:
    contrast = float(grading.get("contrast_boost", 1.16))
    color = float(grading.get("color_boost", 1.22))
    sharpen_pct = int(grading.get("sharpen_percent", 130))
    top_solid_end = float(grading.get("top_solid_end", 0.165))
    top_fade_end = float(grading.get("top_fade_end", 0.245))
    bot_fade_start = float(grading.get("bottom_fade_start", 0.835))
    bot_solid_start = float(grading.get("bottom_solid_start", 0.875))
    rad_vig = float(grading.get("radial_vignette", 0.30))

    graded = ImageEnhance.Contrast(img).enhance(contrast)
    graded = ImageEnhance.Color(graded).enhance(color)
    graded = graded.filter(ImageFilter.UnsharpMask(radius=1.8, percent=sharpen_pct, threshold=3))

    arr = np.array(graded, dtype=np.float32)
    th, tw = arr.shape[:2]

    yy = np.linspace(0.0, 1.0, th, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, tw, dtype=np.float32)[None, :]

    # Smooth obsidian top curtain: solid over baked-in video HUD, smooth cubic ease into hero
    top_span = max(top_fade_end - top_solid_end, 1e-4)
    top_t = np.clip((top_fade_end - yy) / top_span, 0.0, 1.0)
    top_alpha = (top_t * top_t * (3.0 - 2.0 * top_t))  # smoothstep 0..1

    # Smooth obsidian bottom curtain: hides baked-in bottom title & keeps YT/TikTok UI clean
    bot_span = max(bot_solid_start - bot_fade_start, 1e-4)
    bot_t = np.clip((yy - bot_fade_start) / bot_span, 0.0, 1.0)
    bot_alpha = (bot_t * bot_t * (3.0 - 2.0 * bot_t))  # smoothstep 0..1

    # Subtle radial spotlight vignette centered on the simulation hero
    dy = (yy - 0.56) / 0.50
    dx = (xx - 0.50) / 0.62
    dist = np.sqrt(dx * dx + dy * dy)
    rad_t = np.clip((dist - 0.60) / 0.80, 0.0, 1.0)
    rad_alpha = (rad_t ** 1.6) * rad_vig

    alpha = np.clip(np.maximum(np.maximum(top_alpha, bot_alpha), rad_alpha), 0.0, 1.0)
    alpha3 = alpha[:, :, None]
    fade_arr = np.array(fade_rgb, dtype=np.float32)[None, None, :]
    arr = arr * (1.0 - alpha3) + fade_arr * alpha3
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")


def draw_tracked_centered(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int],
    tracking: float,
) -> float:
    widths = [draw.textlength(ch, font=font) for ch in text]
    total_w = sum(widths) + max(0, len(text) - 1) * tracking
    cur_x = center_x - total_w * 0.5
    for ch, w in zip(text, widths):
        draw.text((cur_x, y), ch, font=font, fill=fill)
        cur_x += w + tracking
    return total_w


def fit_headline_font(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    tpl: dict,
    max_width: int,
    max_size: int,
    min_size: int,
    stroke_w: int,
) -> ImageFont.FreeTypeFont:
    for size in range(max_size, min_size - 1, -2):
        f = load_font(tpl, size)
        ok = True
        for ln in lines:
            bb = draw.textbbox((0, 0), ln, font=f, stroke_width=stroke_w)
            if (bb[2] - bb[0]) > max_width:
                ok = False
                break
        if ok:
            return f
    return load_font(tpl, min_size)


def generate_thumbnail(
    manifest: dict,
    video_path: Path,
    out_path: Path,
    template_path: Path = TEMPLATE_PATH,
) -> Path:
    tpl = json.loads(template_path.read_text(encoding="utf-8"))
    tw, th = int(tpl["width"]), int(tpl["height"])
    candidate_pcts = tpl.get("candidate_frame_pcts", [0.62, 0.70, 0.78, 0.84, 0.88])
    hero_zoom = float(tpl.get("hero_zoom", 1.24))
    hero_y_offset = float(tpl.get("hero_y_offset", 0.02))

    cols = tpl["colors"]
    kicker_col = hex_to_rgb(cols.get("kicker_text", "#DCE6F5"))
    primary_col = hex_to_rgb(cols.get("title_primary", "#FFFFFF"))
    highlight_col = hex_to_rgb(cols.get("title_highlight", "#FFD23F"))
    stroke_rgb = tuple(int(c) for c in cols.get("stroke_rgb", [7, 10, 22]))
    fade_rgb = tuple(int(c) for c in cols.get("fade_rgb", [6, 9, 20]))

    typo = tpl.get("typography", {})
    kicker_size = int(typo.get("kicker_size", 30))
    kicker_tracking = float(typo.get("kicker_tracking", 5))
    kicker_y = int(typo.get("kicker_y", 280))
    hl_max_size = int(typo.get("headline_max_size", 124))
    hl_min_size = int(typo.get("headline_min_size", 84))
    hl_y = int(typo.get("headline_y", 330))
    hl_max_w = int(typo.get("headline_max_width", 900))
    line_spacing_ratio = float(typo.get("line_spacing_ratio", 0.96))
    stroke_w = int(typo.get("stroke_width", 9))

    rgb, _, _ = select_peak_frame_rgb(video_path, candidate_pcts)
    zoomed = zoom_and_crop_hero(rgb, tw, th, hero_zoom, hero_y_offset)
    canvas = apply_studio_grading(zoomed, tpl.get("grading", {}), fade_rgb)

    shadow_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    text_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(text_layer)

    ep_id = str(manifest.get("episode", video_path.stem))
    yt_title = str(manifest.get("youtube", {}).get("title", ""))
    ep_lbl = extract_ep_label(ep_id, yt_title)
    kicker_text = f"{tpl.get('brand_kicker', 'PLINK')}  •  {ep_lbl}"

    # 1. Subtle tracked micro-kicker strictly inside 3:4 safe zone (NO pill box)
    f_kicker = load_font(tpl, kicker_size)
    draw_tracked_centered(sd, tw * 0.5, kicker_y + 4, kicker_text, f_kicker, (0, 0, 0, 185), kicker_tracking)
    draw_tracked_centered(td, tw * 0.5, kicker_y, kicker_text, f_kicker, (*kicker_col, 232), kicker_tracking)

    # 2. Massive editorial two-tone headline strictly inside 3:4 safe zone
    lines = extract_hook_lines(manifest, tpl, ep_id)
    f_hl = fit_headline_font(td, lines, tpl, hl_max_w, hl_max_size, hl_min_size, stroke_w)

    # Compute consistent line height based on font metrics so vertical rhythm is tight
    ref_bb = td.textbbox((0, 0), "Hg", font=f_hl, stroke_width=stroke_w)
    font_line_h = int(round((ref_bb[3] - ref_bb[1]) * line_spacing_ratio))

    cur_y = hl_y
    if len(lines) == 1:
        ln = lines[0]
        words = ln.split()
        if len(words) >= 2:
            lead = " ".join(words[:-1]) + " "
            accent = words[-1]
            full_bb = td.textbbox((0, 0), ln, font=f_hl, stroke_width=stroke_w)
            lead_w = td.textlength(lead, font=f_hl)
            start_x = (tw - (full_bb[2] - full_bb[0])) * 0.5 - full_bb[0]
            draw_y = cur_y - full_bb[1]
            # Soft deep shadow
            sd.text((start_x, draw_y + 12), ln, font=f_hl, fill=(0, 0, 0, 200), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 200))
            # Crisp main text
            td.text((start_x, draw_y), lead, font=f_hl, fill=(*primary_col, 255), stroke_width=stroke_w, stroke_fill=(*stroke_rgb, 248))
            td.text((start_x + lead_w, draw_y), accent, font=f_hl, fill=(*highlight_col, 255), stroke_width=stroke_w, stroke_fill=(*stroke_rgb, 248))
        else:
            bb = td.textbbox((0, 0), ln, font=f_hl, stroke_width=stroke_w)
            lx = (tw - (bb[2] - bb[0])) * 0.5 - bb[0]
            ly = cur_y - bb[1]
            sd.text((lx, ly + 12), ln, font=f_hl, fill=(0, 0, 0, 200), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 200))
            td.text((lx, ly), ln, font=f_hl, fill=(*highlight_col, 255), stroke_width=stroke_w, stroke_fill=(*stroke_rgb, 248))
    else:
        for idx, ln in enumerate(lines):
            fill_rgb = primary_col if idx == 0 else highlight_col
            bb = td.textbbox((0, 0), ln, font=f_hl, stroke_width=stroke_w)
            lx = (tw - (bb[2] - bb[0])) * 0.5 - bb[0]
            ly = cur_y - bb[1]
            sd.text((lx, ly + 12), ln, font=f_hl, fill=(0, 0, 0, 200), stroke_width=stroke_w, stroke_fill=(0, 0, 0, 200))
            td.text((lx, ly), ln, font=f_hl, fill=(*fill_rgb, 255), stroke_width=stroke_w, stroke_fill=(*stroke_rgb, 248))
            cur_y += font_line_h

    shadow_blur = shadow_layer.filter(ImageFilter.GaussianBlur(radius=16))
    out_img = Image.alpha_composite(canvas, shadow_blur)
    out_img = Image.alpha_composite(out_img, text_layer).convert("RGB")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_path, format="JPEG", quality=int(tpl.get("jpeg_quality", 93)), subsampling=0, optimize=True)
    return out_path


def render_grid_preview(
    thumb_paths: Sequence[Path],
    out_path: Path,
    template_path: Path = TEMPLATE_PATH,
) -> Path:
    """Render top row: IG 3:4 profile grid crop (y=240..1680), bottom row: full 9:16 covers."""
    tpl = json.loads(template_path.read_text(encoding="utf-8"))
    bg = (14, 14, 16)
    gutter = 24
    pad = 40
    header_h = 56
    tile_w = 360
    ig_h = int(round(tile_w * (4 / 3)))      # 480
    full_h = int(round(tile_w * (16 / 9)))   # 640

    n = len(thumb_paths)
    canvas_w = pad * 2 + n * tile_w + max(0, n - 1) * gutter
    canvas_h = pad + header_h + ig_h + pad + header_h + full_h + pad

    sheet = Image.new("RGB", (canvas_w, canvas_h), bg)
    draw = ImageDraw.Draw(sheet)
    f_lbl = load_font(tpl, 24)

    draw.text((pad, pad + 8), "INSTAGRAM 3:4 PROFILE GRID (CENTER CROP y=240..1680)", font=f_lbl, fill=(220, 230, 245))
    y_ig = pad + header_h

    y_lbl2 = y_ig + ig_h + pad
    draw.text((pad, y_lbl2 + 8), "FULL 9:16 YOUTUBE SHORTS / REELS / TIKTOK COVERS", font=f_lbl, fill=(220, 230, 245))
    y_full = y_lbl2 + header_h

    for i, tp in enumerate(thumb_paths):
        im = Image.open(tp).convert("RGB")
        w, h = im.size
        # 3:4 center crop proportional to 1080x1920 -> y=240..1680
        crop_top = int(round(h * (240 / 1920)))
        crop_bot = int(round(h * (1680 / 1920)))
        ig_crop = im.crop((0, crop_top, w, crop_bot)).resize((tile_w, ig_h), Image.Resampling.LANCZOS)
        full_tile = im.resize((tile_w, full_h), Image.Resampling.LANCZOS)

        x = pad + i * (tile_w + gutter)
        sheet.paste(ig_crop, (x, y_ig))
        sheet.paste(full_tile, (x, y_full))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=92, subsampling=0, optimize=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Plink v2 studio thumbnails from template + video")
    parser.add_argument("manifest", nargs="?", type=Path, help="Episode manifest JSON (upload_pack/epNN.json)")
    parser.add_argument("--video-path", type=Path, default=None, help="Override video path")
    parser.add_argument("--out", type=Path, default=None, help="Override output JPEG path")
    parser.add_argument("--template", type=Path, default=TEMPLATE_PATH, help="Path to thumbnail_template.json")
    parser.add_argument("--all", action="store_true", help="Generate thumbnails for all queued items with local videos")
    parser.add_argument("--grid-preview", nargs="+", type=Path, default=None, help="Generate covers for manifests + thumbnails/grid_preview.jpg")
    args = parser.parse_args()

    if args.grid_preview:
        saved_paths: list[Path] = []
        for mp in args.grid_preview:
            man = json.loads(mp.read_text(encoding="utf-8"))
            vp = Path(man["video"])
            out_p = OUT_DIR / f"{man.get('episode', vp.stem)}_thumb.jpg"
            saved = generate_thumbnail(man, vp, out_p, args.template)
            print(f"Saved thumbnail -> {saved} ({saved.stat().st_size / 1024:.1f} KB)")
            saved_paths.append(saved)
        grid_out = args.out if args.out else (OUT_DIR / "grid_preview.jpg")
        saved_grid = render_grid_preview(saved_paths, grid_out, args.template)
        print(f"Saved grid preview -> {saved_grid} ({saved_grid.stat().st_size / 1024:.1f} KB)")
        return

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
        parser.error("Provide a manifest JSON, --all, or --grid-preview")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    video_path = args.video_path if args.video_path else Path(manifest["video"])
    out_path = args.out if args.out else (OUT_DIR / f"{manifest.get('episode', video_path.stem)}_thumb.jpg")
    saved = generate_thumbnail(manifest, video_path, out_path, args.template)
    print(f"Saved thumbnail -> {saved} ({saved.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

"""Editable Plink thumbnail pattern generator v4 (Anti-AI Engineering Studio / A24 x Teenage Engineering).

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

DEFAULT_STUDIO_PALETTE = ["#FF5E3A", "#F5B731", "#B8F24B", "#58B8F0", "#F25C78"]


def hex_to_rgb(hex_str: str) -> Tuple[int, int, int]:
    h = hex_str.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _load_font_from_candidates(candidates: Sequence[str], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if not p:
            continue
        fp = Path(p)
        if not fp.is_absolute():
            fp = ROOT_DIR / fp
        if fp.exists():
            return ImageFont.truetype(str(fp), size)
    return ImageFont.load_default()


def load_font(tpl: dict, size: int) -> ImageFont.FreeTypeFont:
    candidates = [tpl.get("font_path", "")] + list(tpl.get("fallback_fonts", []))
    return _load_font_from_candidates(candidates, size)


def load_mono_font(tpl: dict, size: int) -> ImageFont.FreeTypeFont:
    candidates = [tpl.get("mono_font_path", "")] + list(tpl.get("mono_fallback_fonts", [])) + list(tpl.get("fallback_fonts", []))
    return _load_font_from_candidates(candidates, size)


def extract_ep_number(episode_id: str, yt_title: str) -> int | None:
    m = re.search(r"EP\.?\s*(\d+)", yt_title, re.I)
    if m:
        return int(m.group(1))
    m2 = re.match(r"^ep(\d+)", episode_id, re.I)
    if m2:
        return int(m2.group(1))
    return None


def extract_telemetry(manifest: dict, tpl: dict, episode_id: str) -> str:
    overrides = tpl.get("telemetry_overrides", {}) or {}
    if episode_id in overrides and str(overrides[episode_id]).strip():
        return str(overrides[episode_id]).strip().upper()

    yt_title = str(manifest.get("youtube", {}).get("title", ""))
    yt_desc = str(manifest.get("youtube", {}).get("description", ""))
    for src in (yt_title, yt_desc):
        for m in re.finditer(r"\b(\d{1,4}\s+[A-Za-z]{3,12})\b", src):
            cand = m.group(1).upper()
            if any(skip in cand for skip in ("EP ", "FPS", "HTTP", "COM", "WATCH", "SEED")):
                continue
            if len(cand) <= 16:
                return cand
    return "REAL PHYSICS"


def format_kicker(tpl: dict, manifest: dict, episode_id: str, yt_title: str) -> str:
    brand = str(tpl.get("brand_kicker", "PLINK")).strip()
    ep_num = extract_ep_number(episode_id, yt_title)
    telemetry = extract_telemetry(manifest, tpl, episode_id)
    fmt = str(tpl.get("kicker_format", "SIM_{ep:02d} // {telemetry}")).strip()
    if ep_num is not None:
        try:
            return fmt.format(ep=ep_num, brand=brand, telemetry=telemetry)
        except Exception:
            return f"SIM_{ep_num:02d} // {telemetry}"
    return f"SIM // {telemetry}"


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

    thumb_hl = str(manifest.get("thumbnail_headline", "")).strip()
    if thumb_hl:
        raw = thumb_hl.upper()
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()][:2]
        if lines:
            return lines

    yt_title = str(manifest.get("youtube", {}).get("title", "")).strip()
    # Strip #hashtags and non-ASCII emojis so vidIQ SEO titles never pollute thumbnails
    yt_title = re.sub(r"#\S+", "", yt_title)
    yt_title = re.sub(r"[^\x00-\x7F]+", " ", yt_title)
    short = re.split(r"\s*[|—–:]\s*", yt_title)[0].strip()
    short = re.sub(r"\s+", " ", short)
    short = re.sub(r"^(?:what\s+happens\s+when|can|could|will|does|do|watch)\s+", "", short, flags=re.I)
    short = re.sub(r"[\.\!\?]+$", "", short).strip()
    words = [w.upper() for w in short.split() if w.strip()]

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
    """Score frame by bright neon pixel ratio + Canny edge density + balanced exposure."""
    h, w = bgr.shape[:2]
    crop = bgr[int(h * 0.22) : int(h * 0.78), int(w * 0.10) : int(w * 0.90)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    neon_ratio = float(np.mean((val > 180) & (sat > 90)))
    bright_ratio = float(np.mean((val > 65) & (val < 248)))
    whiteout_penalty = max(0.0, float(np.mean(val > 246)) - 0.16) * 4.0
    dark_penalty = max(0.0, 0.06 - float(np.mean(val > 55))) * 5.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0))

    sat_mean = float(np.mean(sat)) / 255.0
    return (neon_ratio * 6.5) + (edge_density * 14.0) + (bright_ratio * 1.4) + (sat_mean * 1.2) - whiteout_penalty - dark_penalty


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
    best_pct = float(candidate_pcts[-1]) if candidate_pcts else 0.80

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


def extract_dominant_neon_rgb(rgb: np.ndarray, fallback_rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Extract brightest saturated neon hue from center arena."""
    h, w = rgb.shape[:2]
    crop = rgb[int(h * 0.25) : int(h * 0.80), int(w * 0.10) : int(w * 0.90)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    mask = (S >= 115) & (V >= 150)
    if int(np.sum(mask)) < 50:
        return fallback_rgb

    h_sel = H[mask].astype(np.float32)
    s_sel = S[mask].astype(np.float32)
    v_sel = V[mask].astype(np.float32)
    weights = (s_sel / 255.0) * (v_sel / 255.0)

    hist, bin_edges = np.histogram(h_sel, bins=36, range=(0.0, 180.0), weights=weights)
    peak_bin = int(np.argmax(hist))
    lo, hi = bin_edges[peak_bin], bin_edges[peak_bin + 1]
    in_bin = (h_sel >= lo) & (h_sel < hi) if peak_bin < 35 else (h_sel >= lo) & (h_sel <= hi)
    if int(np.sum(in_bin)) > 0:
        w_bin = weights[in_bin]
        h_peak = float(np.sum(h_sel[in_bin] * w_bin) / max(float(np.sum(w_bin)), 1e-6))
        s_peak = float(np.sum(s_sel[in_bin] * w_bin) / max(float(np.sum(w_bin)), 1e-6))
    else:
        h_peak = float((lo + hi) * 0.5)
        s_peak = 220.0

    s_out = int(np.clip(max(s_peak, 210.0), 0, 245))
    v_out = 245
    h_out = int(np.clip(round(h_peak), 0, 179))
    hsv_px = np.uint8([[[h_out, s_out, v_out]]])
    rgb_px = cv2.cvtColor(hsv_px, cv2.COLOR_HSV2RGB)[0, 0]
    return (int(rgb_px[0]), int(rgb_px[1]), int(rgb_px[2]))


def _rgb_hue_cv(rgb: Tuple[int, int, int]) -> float:
    px = np.uint8([[[rgb[0], rgb[1], rgb[2]]]])
    return float(cv2.cvtColor(px, cv2.COLOR_RGB2HSV)[0, 0, 0])


def pick_studio_matte_accent(
    rgb: np.ndarray,
    palette_hex: Sequence[str],
    fallback_rgb: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    """Snap frame's dominant hue to the nearest restrained curated studio matte swatch."""
    dom = extract_dominant_neon_rgb(rgb, fallback_rgb)
    dom_h = _rgb_hue_cv(dom)
    swatches = [hex_to_rgb(hx) for hx in (palette_hex or DEFAULT_STUDIO_PALETTE)]
    if not swatches:
        return fallback_rgb

    best_col = swatches[0]
    best_dist = 999.0
    for sw in swatches:
        sw_h = _rgb_hue_cv(sw)
        diff = abs(dom_h - sw_h)
        circ_dist = min(diff, 180.0 - diff)
        if circ_dist < best_dist:
            best_dist = circ_dist
            best_col = sw
    return best_col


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


def apply_radial_chromatic_aberration(arr_rgb: np.ndarray, shift_px: float) -> np.ndarray:
    """Subtle optical lens dispersion: shift R left / B right near outer edges only."""
    if shift_px <= 0.05:
        return arr_rgb
    h, w = arr_rgb.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    nx = (xs - cx) / max(cx, 1.0)
    ny = (ys - cy) / max(cy, 1.0)
    r = np.sqrt(nx * nx + ny * ny)
    weight = np.clip((r - 0.30) / 0.70, 0.0, 1.0) ** 1.8

    # Shift R left -> sample from x + dx; shift B right -> sample from x - dx
    dx = (shift_px * weight).astype(np.float32)
    r_ch = cv2.remap(arr_rgb[:, :, 0], xs + dx, ys, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b_ch = cv2.remap(arr_rgb[:, :, 2], xs - dx, ys, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = arr_rgb.copy()
    out[:, :, 0] = r_ch
    out[:, :, 2] = b_ch
    return out


def apply_studio_grading(
    img: Image.Image,
    grading: dict,
    bg_rgb: Tuple[int, int, int],
    accent_rgb: Tuple[int, int, int],
) -> Image.Image:
    bloom_thresh = float(grading.get("bloom_threshold", 210))
    bloom_radius = int(grading.get("bloom_blur_radius", 16))
    bloom_opacity = float(grading.get("bloom_opacity", 0.18))
    midtone_lift = float(grading.get("midtone_lift", 1.06))
    contrast = float(grading.get("contrast_boost", 1.12))
    color = float(grading.get("color_boost", 0.88))
    sharpen_pct = int(grading.get("sharpen_percent", 145))
    center_lift_op = float(grading.get("center_lift_opacity", 0.06))
    top_solid_end = float(grading.get("top_solid_end", 0.168))
    top_fade_end = float(grading.get("top_fade_end", 0.318))
    bot_fade_start = float(grading.get("bottom_fade_start", 0.740))
    bot_solid_start = float(grading.get("bottom_solid_start", 0.875))
    rad_vig = float(grading.get("radial_vignette", 0.50))
    ca_shift = float(grading.get("chromatic_aberration_px", 1.8))

    # Crisp base enhancement + restrained desaturation + razor-sharp vector edge sharpen
    base = ImageEnhance.Contrast(img).enhance(contrast)
    base = ImageEnhance.Color(base).enhance(color)
    base = base.filter(ImageFilter.UnsharpMask(radius=1.4, percent=sharpen_pct, threshold=2))

    arr = np.array(base, dtype=np.float32)
    th, tw = arr.shape[:2]

    # 1. Tight Vector Bloom (hugs crisp edges without muddy AI fog)
    if bloom_opacity > 0 and bloom_radius > 0:
        hsv_u8 = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        val_f = hsv_u8[:, :, 2].astype(np.float32)
        bloom_mask = np.clip((val_f - bloom_thresh) / max(255.0 - bloom_thresh, 1.0), 0.0, 1.0)
        bright_src = arr * bloom_mask[:, :, None]
        ksize = max(3, bloom_radius * 2 + 1)
        bloom_layer = cv2.GaussianBlur(bright_src, (ksize, ksize), sigmaX=bloom_radius * 0.55)
        arr = np.clip(arr + bloom_layer * bloom_opacity, 0.0, 255.0)

    # 2. Subtle Midtone Lift + Black Point Lock toward #060914
    luma = (0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]) / 255.0
    bg_arr = np.array(bg_rgb, dtype=np.float32)[None, None, :]

    lifted = np.power(np.clip(arr / 255.0, 0.0, 1.0), 1.0 / max(midtone_lift, 0.5)) * 255.0
    mid_weight = np.clip((luma - 0.12) / 0.35, 0.0, 1.0)[:, :, None]
    arr = arr * (1.0 - mid_weight) + lifted * mid_weight

    lock_t = np.clip((0.08 - luma) / 0.08, 0.0, 1.0)
    lock_alpha = (lock_t * lock_t)[:, :, None] * 0.88
    arr = arr * (1.0 - lock_alpha) + bg_arr * lock_alpha

    # 3. Restrained Center Lift (y=960)
    yy = np.linspace(0.0, 1.0, th, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, tw, dtype=np.float32)[None, :]
    dy_lift = (yy - 0.50) / 0.38
    dx_lift = (xx - 0.50) / 0.52
    r_lift = np.sqrt(dx_lift * dx_lift + dy_lift * dy_lift)
    lift_mask = np.clip(1.0 - r_lift, 0.0, 1.0) ** 2.0
    accent_arr = np.array(accent_rgb, dtype=np.float32)[None, None, :]
    arr = np.clip(arr + accent_arr * (lift_mask[:, :, None] * center_lift_op), 0.0, 255.0)

    # 4. Top & Bottom Obsidian Gradient Scrims + Edge Vignette
    top_span = max(top_fade_end - top_solid_end, 1e-4)
    top_t = np.clip((top_fade_end - yy) / top_span, 0.0, 1.0)
    top_alpha = top_t * top_t * (3.0 - 2.0 * top_t)

    bot_span = max(bot_solid_start - bot_fade_start, 1e-4)
    bot_t = np.clip((yy - bot_fade_start) / bot_span, 0.0, 1.0)
    bot_alpha = bot_t * bot_t * (3.0 - 2.0 * bot_t)

    dy = (yy - 0.54) / 0.50
    dx = (xx - 0.50) / 0.58
    dist = np.sqrt(dx * dx + dy * dy)
    rad_t = np.clip((dist - 0.52) / 0.85, 0.0, 1.0)
    rad_alpha = (rad_t ** 1.65) * rad_vig

    alpha = np.clip(np.maximum(np.maximum(top_alpha, bot_alpha), rad_alpha), 0.0, 1.0)
    alpha3 = alpha[:, :, None]
    arr = arr * (1.0 - alpha3) + bg_arr * alpha3

    # 5. Subtle radial optical chromatic aberration on simulation layer (keeps UI/text razor-sharp!)
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    arr_u8 = apply_radial_chromatic_aberration(arr_u8, ca_shift)
    return Image.fromarray(arr_u8, mode="RGB").convert("RGBA")


def apply_film_grain(img: Image.Image, grain_strength: float) -> Image.Image:
    """Apply subtle deterministic monochrome film grain to eliminate dark banding & plastic look."""
    if grain_strength <= 0:
        return img
    arr = np.array(img, dtype=np.float32)
    h, w = arr.shape[:2]
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, grain_strength * 255.0, size=(h, w, 1)).astype(np.float32)
    out = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def draw_safezone_crosshairs(draw: ImageDraw.ImageDraw, tw: int, tpl: dict) -> None:
    """Draw razor-sharp 1px engineering crosshairs (+) at the 4 corners of the 3:4 safe zone."""
    md = tpl.get("micro_details", {}) or {}
    if not md.get("enable_crosshairs", True):
        return
    cols = tpl.get("colors", {})
    ch_rgb = tuple(int(c) for c in cols.get("crosshair_rgb", [161, 161, 170]))
    ch_alpha = int(cols.get("crosshair_alpha", 48))
    arm = int(md.get("crosshair_arm_px", 9))
    thick = int(md.get("crosshair_thickness", 1))
    inset_x = int(md.get("crosshair_inset_x", 72))
    y_top = int(md.get("crosshair_y_top", 272))
    y_bot = int(md.get("crosshair_y_bot", 1648))

    fill = (*ch_rgb, ch_alpha)
    pts = [
        (inset_x, y_top),
        (tw - inset_x, y_top),
        (inset_x, y_bot),
        (tw - inset_x, y_bot),
    ]
    for cx, cy in pts:
        draw.line([(cx - arm, cy), (cx + arm, cy)], fill=fill, width=thick)
        draw.line([(cx, cy - arm), (cx, cy + arm)], fill=fill, width=thick)


def _measure_tracked_chars(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    tracking: float,
) -> Tuple[list[float], float]:
    advs: list[float] = []
    for ch in text:
        advs.append(float(draw.textlength(ch, font=font)))
    total = sum(advs) + max(0, len(text) - 1) * tracking
    return advs, total


def _draw_tracked_line_layered(
    shadow_draw: ImageDraw.ImageDraw,
    glow_draw: ImageDraw.ImageDraw | None,
    text_draw: ImageDraw.ImageDraw,
    center_x: float,
    baseline_y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    tracking: float,
    stroke_w: int,
    stroke_rgb: Tuple[int, int, int],
    char_colors: list[Tuple[int, int, int]],
    glow_mask_flags: list[bool] | None = None,
    glow_color: Tuple[int, int, int] = (255, 255, 255),
    shadow_offset_y: float = 12.0,
    shadow_rgb: Tuple[int, int, int] = (6, 9, 20),
    shadow_alpha: int = 175,
) -> None:
    advs, total_w = _measure_tracked_chars(text_draw, text, font, tracking)
    start_x = center_x - total_w * 0.5

    xs: list[float] = []
    cx = start_x
    for adv in advs:
        xs.append(cx)
        cx += adv + tracking

    shadow_pad = stroke_w + 6
    for i, (ch, x) in enumerate(zip(text, xs)):
        if ch == " ":
            continue
        shadow_draw.text(
            (x, baseline_y + shadow_offset_y),
            ch,
            font=font,
            fill=(*shadow_rgb, shadow_alpha),
            stroke_width=shadow_pad,
            stroke_fill=(*shadow_rgb, shadow_alpha),
        )
        if glow_draw is not None and glow_mask_flags and glow_mask_flags[i]:
            glow_draw.text((x, baseline_y), ch, font=font, fill=(*glow_color, 255))

    for ch, x in zip(text, xs):
        if ch == " ":
            continue
        text_draw.text(
            (x, baseline_y),
            ch,
            font=font,
            fill=(*stroke_rgb, 250),
            stroke_width=stroke_w,
            stroke_fill=(*stroke_rgb, 250),
        )

    for ch, x, col in zip(text, xs, char_colors):
        if ch == " ":
            continue
        text_draw.text((x, baseline_y), ch, font=font, fill=(*col, 255))


def draw_tracked_centered(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: Tuple[int, int, int, int],
    tracking: float,
) -> float:
    advs, total_w = _measure_tracked_chars(draw, text, font, tracking)
    cur_x = center_x - total_w * 0.5
    for ch, adv in zip(text, advs):
        draw.text((cur_x, y), ch, font=font, fill=fill)
        cur_x += adv + tracking
    return total_w


def fit_headline_font(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    tpl: dict,
    max_width: int,
    max_size: int,
    min_size: int,
    tracking: float,
    stroke_w: int,
) -> ImageFont.FreeTypeFont:
    for size in range(max_size, min_size - 1, -2):
        f = load_font(tpl, size)
        ok = True
        for ln in lines:
            _, total_w = _measure_tracked_chars(draw, ln, f, tracking)
            if (total_w + stroke_w * 2) > max_width:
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
    candidate_pcts = tpl.get("candidate_frame_pcts", [0.45, 0.55, 0.65, 0.72, 0.80, 0.86])
    hero_zoom = float(tpl.get("hero_zoom", 1.15))
    hero_y_offset = float(tpl.get("hero_y_offset", 0.02))

    cols = tpl["colors"]
    bg_rgb = hex_to_rgb(cols.get("bg_hex", "#060914"))
    kicker_col = hex_to_rgb(cols.get("kicker_text", "#A1A1AA"))
    kicker_alpha = int(cols.get("kicker_alpha", 220))
    primary_col = hex_to_rgb(cols.get("title_primary", "#F4F4F5"))
    fallback_accent = hex_to_rgb(cols.get("fallback_accent", "#FF5E3A"))
    accent_setting = str(cols.get("accent_color", "auto_studio_matte")).strip()
    studio_palette = list(cols.get("studio_palette", DEFAULT_STUDIO_PALETTE))
    stroke_rgb = tuple(int(c) for c in cols.get("stroke_rgb", [6, 9, 20]))

    typo = tpl.get("typography", {})
    kicker_size = int(typo.get("kicker_size", 25))
    kicker_tracking = float(typo.get("kicker_tracking", 3))
    kicker_y = int(typo.get("kicker_y", 286))
    hl_max_size = int(typo.get("headline_max_size", 112))
    hl_min_size = int(typo.get("headline_min_size", 92))
    hl_y = int(typo.get("headline_y", 334))
    hl_max_w = int(typo.get("headline_max_width", 900))
    hl_tracking = float(typo.get("headline_tracking", -2.5))
    line_spacing_ratio = float(typo.get("line_spacing_ratio", 1.04))
    stroke_w = int(typo.get("stroke_width", 7))
    glow_radius = int(typo.get("accent_glow_radius", 0))
    glow_alpha = int(typo.get("accent_glow_alpha", 0))
    shadow_blur_radius = int(typo.get("shadow_blur_radius", 20))
    shadow_alpha = int(typo.get("shadow_alpha", 175))

    grading = tpl.get("grading", {})
    grain_strength = float(grading.get("grain_strength", 0.020))

    # 1. Select best peak-action frame & pick restrained matte studio accent
    rgb, _, _ = select_peak_frame_rgb(video_path, candidate_pcts)
    accent_mode = accent_setting.lower()
    if accent_mode == "auto_studio_matte":
        accent_rgb = pick_studio_matte_accent(rgb, studio_palette, fallback_accent)
    elif accent_mode == "auto_dominant_neon":
        accent_rgb = extract_dominant_neon_rgb(rgb, fallback_accent)
    elif accent_setting.startswith("#") and len(accent_setting) in (7, 4):
        accent_rgb = hex_to_rgb(accent_setting)
    else:
        accent_rgb = fallback_accent

    # 2. Zoom hero & apply anti-AI studio grading pipeline
    zoomed = zoom_and_crop_hero(rgb, tw, th, hero_zoom, hero_y_offset)
    canvas = apply_studio_grading(zoomed, grading, bg_rgb, accent_rgb)

    use_glow = glow_radius > 0 and glow_alpha > 0
    shadow_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    glow_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0)) if use_glow else None
    gd = ImageDraw.Draw(glow_layer) if glow_layer is not None else None
    ui_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    ud = ImageDraw.Draw(ui_layer)
    text_layer = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    td = ImageDraw.Draw(text_layer)

    # 3. 1px razor-sharp hairline crosshairs at 4 corners of 3:4 safe zone
    draw_safezone_crosshairs(ud, tw, tpl)

    ep_id = str(manifest.get("episode", video_path.stem))
    yt_title = str(manifest.get("youtube", {}).get("title", ""))
    kicker_text = format_kicker(tpl, manifest, ep_id, yt_title)

    # 4. Monospace telemetry micro-tag (JetBrains Mono Medium)
    f_kicker = load_mono_font(tpl, kicker_size)
    draw_tracked_centered(sd, tw * 0.5, kicker_y + 2, kicker_text, f_kicker, (*bg_rgb, 150), kicker_tracking)
    draw_tracked_centered(td, tw * 0.5, kicker_y, kicker_text, f_kicker, (*kicker_col, kicker_alpha), kicker_tracking)

    # 5. Matte flat editorial headline (ZERO outer glow by default!)
    lines = extract_hook_lines(manifest, tpl, ep_id)
    f_hl = fit_headline_font(td, lines, tpl, hl_max_w, hl_max_size, hl_min_size, hl_tracking, stroke_w)

    ref_bb = td.textbbox((0, 0), "Hg", font=f_hl, stroke_width=stroke_w)
    font_line_h = int(round((ref_bb[3] - ref_bb[1]) * line_spacing_ratio))

    cur_y = hl_y
    if len(lines) == 1:
        ln = lines[0]
        bb = td.textbbox((0, 0), ln, font=f_hl, stroke_width=stroke_w)
        draw_y = cur_y - bb[1]
        words = ln.split()
        if len(words) >= 2:
            split_pos = len(" ".join(words[:-1])) + 1
            char_cols = [primary_col if i < split_pos else accent_rgb for i in range(len(ln))]
            glow_flags = [i >= split_pos for i in range(len(ln))]
        else:
            char_cols = [accent_rgb for _ in ln]
            glow_flags = [True for _ in ln]

        _draw_tracked_line_layered(
            sd, gd, td,
            center_x=tw * 0.5,
            baseline_y=draw_y,
            text=ln,
            font=f_hl,
            tracking=hl_tracking,
            stroke_w=stroke_w,
            stroke_rgb=stroke_rgb,
            char_colors=char_cols,
            glow_mask_flags=glow_flags,
            glow_color=accent_rgb,
            shadow_offset_y=12.0,
            shadow_rgb=bg_rgb,
            shadow_alpha=shadow_alpha,
        )
    else:
        for idx, ln in enumerate(lines):
            bb = td.textbbox((0, 0), ln, font=f_hl, stroke_width=stroke_w)
            draw_y = cur_y - bb[1]
            is_accent = idx == (len(lines) - 1)
            line_col = accent_rgb if is_accent else primary_col
            char_cols = [line_col for _ in ln]
            glow_flags = [is_accent for _ in ln]
            _draw_tracked_line_layered(
                sd, gd, td,
                center_x=tw * 0.5,
                baseline_y=draw_y,
                text=ln,
                font=f_hl,
                tracking=hl_tracking,
                stroke_w=stroke_w,
                stroke_rgb=stroke_rgb,
                char_colors=char_cols,
                glow_mask_flags=glow_flags,
                glow_color=accent_rgb,
                shadow_offset_y=12.0,
                shadow_rgb=bg_rgb,
                shadow_alpha=shadow_alpha,
            )
            cur_y += font_line_h

    shadow_blur = shadow_layer.filter(ImageFilter.GaussianBlur(radius=shadow_blur_radius))
    out_img = Image.alpha_composite(canvas, ui_layer)
    out_img = Image.alpha_composite(out_img, shadow_blur)
    if glow_layer is not None:
        glow_blur = glow_layer.filter(ImageFilter.GaussianBlur(radius=glow_radius))
        g_arr = np.array(glow_blur, dtype=np.float32)
        g_arr[:, :, 3] *= (glow_alpha / 255.0)
        glow_scaled = Image.fromarray(np.clip(g_arr, 0, 255).astype(np.uint8), mode="RGBA")
        out_img = Image.alpha_composite(out_img, glow_scaled)
    out_img = Image.alpha_composite(out_img, text_layer).convert("RGB")

    # 6. Subtle 2% monochrome film grain
    out_img = apply_film_grain(out_img, grain_strength)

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
    parser = argparse.ArgumentParser(description="Generate Plink v4 anti-AI studio thumbnails")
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

"""Generate studio-grade Plink YouTube avatar (1024x1024) & banner (2560x1440) with 2x SSAA + neon bloom."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


def radial_bg(w: int, h: int, cx: float, cy: float, rx: float, ry: float,
              c_in_hex: str = "#131933", c_out_hex: str = "#06070D") -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dist = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    t = np.clip(dist, 0.0, 1.0) ** 1.3
    c_in = np.array(hex_to_bgr(c_in_hex), dtype=np.float32)
    c_out = np.array(hex_to_bgr(c_out_hex), dtype=np.float32)
    bg = c_in[None, None, :] * (1.0 - t[:, :, None]) + c_out[None, None, :] * t[:, :, None]
    rng = np.random.default_rng(2026)
    noise = rng.integers(-2, 3, size=(h, w, 1), dtype=np.int16)
    return np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def multi_bloom(glow: np.ndarray) -> np.ndarray:
    b1 = cv2.GaussianBlur(glow, (0, 0), 9.0)
    b2 = cv2.GaussianBlur(glow, (0, 0), 26.0)
    b3 = cv2.GaussianBlur(glow, (0, 0), 58.0)
    return cv2.addWeighted(cv2.addWeighted(b1, 0.85, b2, 0.65, 0), 1.0, b3, 0.45, 0)


def draw_tracked_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    cx: float,
    cy: float,
    tracking: float,
    fill: Tuple[int, int, int, int],
) -> None:
    widths = [draw.textbbox((0, 0), ch, font=font)[2] - draw.textbbox((0, 0), ch, font=font)[0] for ch in text]
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    bbox_ref = draw.textbbox((0, 0), "H", font=font)
    th = bbox_ref[3] - bbox_ref[1]
    x = cx - total_w * 0.5
    y = cy - th * 0.5 - bbox_ref[1]
    for ch, cw in zip(text, widths):
        bb = draw.textbbox((0, 0), ch, font=font)
        draw.text((x - bb[0], y), ch, font=font, fill=fill)
        x += cw + tracking


def make_avatar(out_path: Path) -> None:
    # 2x supersampled (2048 -> 1024)
    size = 2048
    cx = cy = size // 2
    canvas = radial_bg(size, size, cx, cy, 980.0, 980.0, "#151C3A", "#06070D")
    glow = np.zeros_like(canvas)

    # 3 sleek concentric neon rings with clean open gaps & generous padding for circle crop
    rings = [
        (330, -52.0, 22.0, hex_to_bgr("#38F2FF"), 28),
        (465, 118.0, 17.0, hex_to_bgr("#B066FF"), 26),
        (600, -148.0, 14.0, hex_to_bgr("#FFC857"), 26),
    ]
    for r, gap_center_deg, gap_half_deg, col, th in rings:
        sd = gap_center_deg + gap_half_deg
        ed = gap_center_deg + 360.0 - gap_half_deg
        cv2.ellipse(canvas, (cx, cy), (r, r), 0.0, sd, ed, col, th, cv2.LINE_AA)
        cv2.ellipse(glow, (cx, cy), (r, r), 0.0, sd, ed, col, th + 10, cv2.LINE_AA)
        # Bright end-cap dots framing gap
        for s in (-1.0, 1.0):
            a = math.radians(gap_center_deg + s * gap_half_deg)
            ex, ey = int(round(cx + math.cos(a) * r)), int(round(cy + math.sin(a) * r))
            cv2.circle(canvas, (ex, ey), th // 2 + 6, lerp_color(col, (255, 255, 255), 0.55), -1, cv2.LINE_AA)
            cv2.circle(glow, (ex, ey), th // 2 + 12, col, -1, cv2.LINE_AA)

    # Subtle bounce ripple on inner cyan ring where the orb just ricocheted
    hit_a = math.radians(145.0)
    hx, hy = cx + math.cos(hit_a) * 330, cy + math.sin(hit_a) * 330
    cv2.circle(canvas, (int(hx), int(hy)), 78, lerp_color(hex_to_bgr("#38F2FF"), (255, 255, 255), 0.3), 6, cv2.LINE_AA)
    cv2.circle(glow, (int(hx), int(hy)), 84, hex_to_bgr("#38F2FF"), 10, cv2.LINE_AA)

    # Curved luminous comet trail from bounce point toward upper-right orb position
    p0 = np.array([hx, hy], dtype=np.float32)
    p1 = np.array([cx - 60, cy + 40], dtype=np.float32)
    p2 = np.array([cx + 128, cy - 118], dtype=np.float32)
    steps = 48
    pts = []
    for k in range(steps + 1):
        t = k / steps
        pt = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2
        pts.append((int(round(pt[0])), int(round(pt[1]))))
    for k in range(1, len(pts)):
        f = k / len(pts)
        tc = lerp_color(hex_to_bgr("#38F2FF"), (255, 255, 255), f * 0.85)
        tc_s = (int(tc[0] * f * 0.9), int(tc[1] * f * 0.9), int(tc[2] * f * 0.9))
        cv2.line(canvas, pts[k - 1], pts[k], tc_s, max(2, int(round(62 * f))), cv2.LINE_AA)
        cv2.line(glow, pts[k - 1], pts[k], tc_s, max(4, int(round(78 * f))), cv2.LINE_AA)

    # Primary luminous white orb
    ox, oy = int(round(p2[0])), int(round(p2[1]))
    cv2.circle(canvas, (ox, oy), 68, (220, 245, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (ox, oy), 52, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(glow, (ox, oy), 92, (255, 248, 220), -1, cv2.LINE_AA)

    # Subtle cyan/gold dual rim glow on inner orb halo
    cv2.circle(canvas, (ox, oy), 82, hex_to_bgr("#38F2FF"), 3, cv2.LINE_AA)

    # Composite multi-layer bloom
    bloom = multi_bloom(glow)
    out = cv2.add(canvas, bloom)

    # Downsample cleanly to 1024x1024
    final = cv2.resize(out, (1024, 1024), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), final, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    print(f"Avatar saved: {out_path} ({final.shape[1]}x{final.shape[0]}, {out_path.stat().st_size / 1e3:.1f} KB)")


def make_banner(out_path: Path, font_path: str) -> None:
    # Render directly at 2560x1440 with smooth anti-aliased overlays
    w, h = 2560, 1440
    cx, cy = w // 2, h // 2
    canvas = radial_bg(w, h, cx, cy, 1180.0, 560.0, "#141A36", "#06070D")
    glow = np.zeros_like(canvas)

    # 1. Subtle fading geometric grid tiles on far wings (nod to Territory War)
    ts = 72
    cyan = hex_to_bgr("#26E6FF")
    gold = hex_to_bgr("#FFB830")
    violet = hex_to_bgr("#A864FF")
    for r in range(0, h // ts + 1):
        for c in range(0, w // ts + 1):
            tx = c * ts + ts * 0.5
            ty = r * ts + ts * 0.5
            dx_norm = abs(tx - cx) / (w * 0.5)
            dy_norm = abs(ty - cy) / (h * 0.5)
            # Only appear softly in outer wings and near middle band
            wing_fade = max(0.0, min(1.0, (dx_norm - 0.36) / 0.48))
            vert_fade = max(0.0, 1.0 - max(0.0, (dy_norm - 0.45) / 0.55))
            alpha = wing_fade * vert_fade * 0.22
            if alpha > 0.025 and ((r * 7 + c * 13) % 5 != 0):
                base_col = cyan if tx < cx else gold
                edge_col = (int(base_col[0] * alpha), int(base_col[1] * alpha), int(base_col[2] * alpha))
                fill_col = (int(base_col[0] * alpha * 0.22), int(base_col[1] * alpha * 0.22), int(base_col[2] * alpha * 0.22))
                x0, y0 = c * ts + 4, r * ts + 4
                x1, y1 = x0 + ts - 8, y0 + ts - 8
                cv2.rectangle(canvas, (x0, y0), (x1, y1), fill_col, -1)
                cv2.rectangle(canvas, (x0, y0), (x1, y1), edge_col, 1, cv2.LINE_AA)

    # 2. Sleek symmetric orbital ring arcs framing the center safe strip (1546x423 -> x:507..2053, y:508..931)
    # Left orbital emblem (cyan/violet)
    lx, ly = 720, cy
    for r, sd, ed, col, th in [
        (135, 110, 325, cyan, 7),
        (185, 35, 250, violet, 5),
        (235, 195, 340, gold, 4),
    ]:
        cv2.ellipse(canvas, (lx, ly), (r, r), 0.0, sd, ed, col, th, cv2.LINE_AA)
        cv2.ellipse(glow, (lx, ly), (r, r), 0.0, sd, ed, col, th + 5, cv2.LINE_AA)
    # Left glowing orb + trail
    l_pts = [(lx - 90, ly + 40), (lx - 15, ly - 55), (lx + 68, ly - 24)]
    for k in range(1, 20):
        f = k / 20.0
        pt_a = (1 - (k - 1) / 20.0) ** 2 * np.array(l_pts[0]) + 2 * (1 - (k - 1) / 20.0) * ((k - 1) / 20.0) * np.array(l_pts[1]) + ((k - 1) / 20.0) ** 2 * np.array(l_pts[2])
        pt_b = (1 - f) ** 2 * np.array(l_pts[0]) + 2 * (1 - f) * f * np.array(l_pts[1]) + f ** 2 * np.array(l_pts[2])
        tc = lerp_color(cyan, (255, 255, 255), f)
        cv2.line(canvas, tuple(np.round(pt_a).astype(int)), tuple(np.round(pt_b).astype(int)),
                 (int(tc[0] * f * 0.7), int(tc[1] * f * 0.7), int(tc[2] * f * 0.7)), max(2, int(round(16 * f))), cv2.LINE_AA)
    cv2.circle(canvas, l_pts[2], 18, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(glow, l_pts[2], 32, cyan, -1, cv2.LINE_AA)

    # Right orbital emblem (gold/violet mirror)
    rx, ry = w - 720, cy
    for r, sd, ed, col, th in [
        (135, 215, 430, gold, 7),
        (185, 290, 505, violet, 5),
        (235, 200, 345, cyan, 4),
    ]:
        cv2.ellipse(canvas, (rx, ry), (r, r), 0.0, sd, ed, col, th, cv2.LINE_AA)
        cv2.ellipse(glow, (rx, ry), (r, r), 0.0, sd, ed, col, th + 5, cv2.LINE_AA)
    r_pts = [(rx + 90, ry - 40), (rx + 15, ry + 55), (rx - 68, ry + 24)]
    for k in range(1, 20):
        f = k / 20.0
        pt_a = (1 - (k - 1) / 20.0) ** 2 * np.array(r_pts[0]) + 2 * (1 - (k - 1) / 20.0) * ((k - 1) / 20.0) * np.array(r_pts[1]) + ((k - 1) / 20.0) ** 2 * np.array(r_pts[2])
        pt_b = (1 - f) ** 2 * np.array(r_pts[0]) + 2 * (1 - f) * f * np.array(r_pts[1]) + f ** 2 * np.array(r_pts[2])
        tc = lerp_color(gold, (255, 255, 255), f)
        cv2.line(canvas, tuple(np.round(pt_a).astype(int)), tuple(np.round(pt_b).astype(int)),
                 (int(tc[0] * f * 0.7), int(tc[1] * f * 0.7), int(tc[2] * f * 0.7)), max(2, int(round(16 * f))), cv2.LINE_AA)
    cv2.circle(canvas, r_pts[2], 18, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(glow, r_pts[2], 32, gold, -1, cv2.LINE_AA)

    # Very subtle wide background ring sweeping above/below safe zone (desktop richness)
    cv2.circle(canvas, (cx, cy), 560, (38, 46, 78), 2, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 720, (28, 34, 58), 2, cv2.LINE_AA)

    # 3. Crisp center typography strictly inside YouTube mobile safe strip
    txt_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    glow_img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dt = ImageDraw.Draw(txt_img)
    dg = ImageDraw.Draw(glow_img)

    font_big = ImageFont.truetype(font_path, 168)
    font_sub = ImageFont.truetype(font_path, 34)

    # Dual-tone soft glow behind PLINK (cyan left, gold right)
    draw_tracked_text(dg, "PLINK", font_big, cx - 8, cy - 26, tracking=34.0, fill=(56, 242, 255, 190))
    draw_tracked_text(dg, "PLINK", font_big, cx + 8, cy - 26, tracking=34.0, fill=(255, 200, 87, 170))
    draw_tracked_text(dt, "PLINK", font_big, cx, cy - 26, tracking=34.0, fill=(255, 255, 255, 255))

    # Thin luminous accent divider bar
    bar_half = 175
    for x in range(cx - bar_half, cx + bar_half):
        u = (x - (cx - bar_half)) / (2.0 * bar_half)
        bc = lerp_color(cyan, gold, u)
        cv2.line(canvas, (x, cy + 78), (x, cy + 80), bc, 2, cv2.LINE_AA)
        cv2.line(glow, (x, cy + 78), (x, cy + 80), bc, 5, cv2.LINE_AA)

    # Clean lowercase tagline matching channel description verbatim
    draw_tracked_text(dt, "coded simulations. watch till the end.", font_sub, cx, cy + 124, tracking=3.5, fill=(195, 210, 238, 230))

    # Composite glow layers
    g_arr = np.array(glow_img, dtype=np.uint8)[:, :, :3][:, :, ::-1]
    glow = cv2.add(glow, g_arr)
    canvas = cv2.add(canvas, multi_bloom(glow))

    # Alpha-composite crisp white foreground text on top
    t_arr = np.array(txt_img, dtype=np.uint8)
    fg_a = (t_arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    fg_bgr = t_arr[:, :, :3][:, :, ::-1].astype(np.float32)
    final = np.clip(canvas.astype(np.float32) * (1.0 - fg_a) + fg_bgr * fg_a, 0, 255).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), final, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    size_mb = out_path.stat().st_size / 1e6
    print(f"Banner saved: {out_path} ({final.shape[1]}x{final.shape[0]}, {size_mb:.2f} MB)")


if __name__ == "__main__":
    brand_dir = Path(r"e:\Anti-short\assets\brand")
    font = r"C:\Windows\Fonts\bahnschrift.ttf"
    make_avatar(brand_dir / "plink_avatar.png")
    make_banner(brand_dir / "plink_banner.png", font)

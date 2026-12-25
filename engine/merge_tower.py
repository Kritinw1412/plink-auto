"""Neon Merge Tower (Suika Physics) — honest dropping orbs merge same numbers (2->4->...->256), seamless loop."""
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
    rng = np.random.default_rng(808)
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


def draw_outlined_text(frame: np.ndarray, text: str, cx: int, cy: int, font_scale: float, thick: int) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
    org = (cx - tw // 2, cy + th // 2)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (8, 10, 24), thick + 6, cv2.LINE_AA)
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


@dataclass
class Shockwave:
    x: float
    y: float
    r: float
    max_r: float
    color: Tuple[int, int, int]
    life: float
    max_life: float


def step_orbs(
    x: List[float], y: List[float], vx: List[float], vy: List[float], tier: List[int],
    tier_r: List[float], cfg: dict, dt: float,
) -> List[Tuple[float, float, int]]:
    tk = cfg["tank"]
    x0, x1, y0, y1 = float(tk["x0"]), float(tk["x1"]), float(tk["y0"]), float(tk["y1"])
    grav = float(cfg["gravity"])
    w_rest = float(cfg["wall_restitution"])
    o_rest = float(cfg["orb_restitution"])
    damp = float(cfg["damping"])
    max_tier = len(tier_r) - 1

    n = len(x)
    if n == 0:
        return []

    px = np.array(x, dtype=np.float64)
    py = np.array(y, dtype=np.float64)
    pvx = np.array(vx, dtype=np.float64)
    pvy = np.array(vy, dtype=np.float64)
    pt = np.array(tier, dtype=np.int32)
    pr = np.array([tier_r[t] for t in pt], dtype=np.float64)

    pvy += grav * dt
    pvx *= damp
    pvy *= damp
    px += pvx * dt
    py += pvy * dt

    merges: List[Tuple[float, float, int]] = []
    removed = set()

    if n >= 2:
        dx = px[None, :] - px[:, None]
        dy = py[None, :] - py[:, None]
        sr = pr[None, :] + pr[:, None]
        d2 = dx * dx + dy * dy
        iu, ju = np.triu_indices(n, k=1)
        hits = np.flatnonzero(d2[iu, ju] < (sr[iu, ju] ** 2))
        for h_i in hits:
            i = int(iu[h_i])
            j = int(ju[h_i])
            if i in removed or j in removed:
                continue
            ti = int(pt[i])
            tj = int(pt[j])
            if ti == tj and ti < max_tier:
                # Honest midpoint merge conserving momentum
                mi = pr[i] * pr[i]
                mj = pr[j] * pr[j]
                mx = (px[i] * mi + px[j] * mj) / (mi + mj)
                my = (py[i] * mi + py[j] * mj) / (mi + mj)
                mvx = (pvx[i] * mi + pvx[j] * mj) / (mi + mj)
                mvy = min((pvy[i] * mi + pvy[j] * mj) / (mi + mj) - 95.0, -70.0)
                nt = ti + 1
                px[i], py[i], pvx[i], pvy[i] = mx, my, mvx, mvy
                pt[i] = nt
                pr[i] = tier_r[nt]
                removed.add(j)
                merges.append((float(mx), float(my), nt))
                continue

            ddx = px[j] - px[i]
            ddy = py[j] - py[i]
            min_d = pr[i] + pr[j]
            d = math.hypot(ddx, ddy)
            if d < 1e-6:
                nx, ny, ov = 1.0, 0.0, min_d * 0.5
            else:
                nx, ny = ddx / d, ddy / d
                ov = (min_d - d) * 0.5
            mi = pr[i] * pr[i]
            mj = pr[j] * pr[j]
            inv_s = 1.0 / (mi + mj)
            px[i] -= nx * ov * 2.0 * (mj * inv_s)
            py[i] -= ny * ov * 2.0 * (mj * inv_s)
            px[j] += nx * ov * 2.0 * (mi * inv_s)
            py[j] += ny * ov * 2.0 * (mi * inv_s)
            rvx = pvx[j] - pvx[i]
            rvy = pvy[j] - pvy[i]
            vn = rvx * nx + rvy * ny
            if vn < 0.0:
                imp = -(1.0 + o_rest) * vn * inv_s * mi * mj
                pvx[i] -= imp * nx / mi
                pvy[i] -= imp * ny / mi
                pvx[j] += imp * nx / mj
                pvy[j] += imp * ny / mj

    # Walls
    for i in range(n):
        if i in removed:
            continue
        ri = pr[i]
        if px[i] - ri < x0:
            px[i] = x0 + ri
            pvx[i] = abs(pvx[i]) * w_rest
        elif px[i] + ri > x1:
            px[i] = x1 - ri
            pvx[i] = -abs(pvx[i]) * w_rest
        if py[i] + ri > y1:
            py[i] = y1 - ri
            if pvy[i] > 0:
                pvy[i] = -pvy[i] * w_rest
            pvx[i] *= 0.94
        elif py[i] - ri < y0:
            py[i] = y0 + ri
            pvy[i] = abs(pvy[i]) * w_rest

    if removed:
        keep = [i for i in range(n) if i not in removed]
        x[:] = [float(px[i]) for i in keep]
        y[:] = [float(py[i]) for i in keep]
        vx[:] = [float(pvx[i]) for i in keep]
        vy[:] = [float(pvy[i]) for i in keep]
        tier[:] = [int(pt[i]) for i in keep]
    else:
        x[:] = px.tolist()
        y[:] = py.tolist()
        vx[:] = pvx.tolist()
        vy[:] = pvy.tolist()
        tier[:] = pt.tolist()
    return merges


def dropper_x(t: float, cfg: dict) -> float:
    tk = cfg["tank"]
    cx = 0.5 * (float(tk["x0"]) + float(tk["x1"]))
    amp = 0.5 * (float(tk["x1"]) - float(tk["x0"])) - 62.0
    return cx + math.sin(t * float(cfg["drop_sweep_omega"])) * amp


def simulate_fast(cfg: dict, seed: int, max_sec: float = 82.0) -> dict | None:
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_f = 1.0 / fps
    dt = dt_f / substeps
    tier_r = [float(t["r"]) for t in cfg["tiers"]]
    target_t = len(tier_r) - 1
    probs = list(cfg["drop_probs"])
    interval = float(cfg["drop_interval"])
    drop_y = float(cfg["drop_y"])
    max_orbs = int(cfg["max_orbs"])
    rng = np.random.default_rng(seed)

    x: List[float] = []
    y: List[float] = []
    vx: List[float] = []
    vy: List[float] = []
    tier: List[int] = []
    next_drop = 0.15
    merges_cnt = 0
    highest = 0
    t_64 = t_128 = None

    for f_idx in range(1, int(max_sec * fps) + 1):
        tf = f_idx * dt_f
        if tf >= next_drop and len(x) < max_orbs:
            dt_tier = int(rng.choice([0, 1, 2], p=probs))
            x.append(dropper_x(tf, cfg))
            y.append(drop_y)
            vx.append(float(rng.uniform(-25.0, 25.0)))
            vy.append(40.0)
            tier.append(dt_tier)
            highest = max(highest, dt_tier)
            next_drop += interval
        for _ in range(substeps):
            ms = step_orbs(x, y, vx, vy, tier, tier_r, cfg, dt)
            if ms:
                merges_cnt += len(ms)
                for _, _, nt in ms:
                    if nt > highest:
                        highest = nt
                    if nt >= 5 and t_64 is None:
                        t_64 = tf
                    if nt >= 6 and t_128 is None:
                        t_128 = tf
                    if nt >= target_t:
                        return {"seed": seed, "t_climax": tf, "merges": merges_cnt, "t_64": t_64, "t_128": t_128}
    return None


def calibrate_seed(cfg: dict) -> int:
    best = None
    best_score = 1e9
    for seed in range(20268000, 20268025):
        res = simulate_fast(cfg, seed, max_sec=82.0)
        if not res:
            continue
        tc = res["t_climax"]
        if 59.5 <= tc <= 76.0:
            score = abs(tc - 66.0)
            if score < best_score:
                best_score = score
                best = res
            if score < 4.0:
                break
    if best is None:
        for seed in range(20268000, 20268025):
            res = simulate_fast(cfg, seed, max_sec=85.0)
            if res and 59.5 <= res["t_climax"] <= 82.0:
                print(f"[CALIBRATE-FALLBACK] seed={res['seed']} climax={res['t_climax']:.2f}s merges={res['merges']}", flush=True)
                return int(res["seed"])
        raise RuntimeError("calibrate_seed: no seed forged 256 in [59.5, 82.0]s")
    print(f"[CALIBRATE] seed={best['seed']} climax={best['t_climax']:.2f}s merges={best['merges']} (t64={best['t_64'] or 0:.1f}s, t128={best['t_128'] or 0:.1f}s)", flush=True)
    return int(best["seed"])


def render_video(cfg: dict, out_mp4: Path) -> None:
    t0 = time.time()
    w, h = int(cfg["width"]), int(cfg["height"])
    fps = int(cfg["fps"])
    substeps = int(cfg["substeps"])
    dt_f = 1.0 / fps
    dt = dt_f / substeps
    tk = cfg["tank"]
    x0_t, x1_t, y0_t, y1_t = float(tk["x0"]), float(tk["x1"]), float(tk["y0"]), float(tk["y1"])
    limit_y = float(tk["limit_y"])
    tiers = cfg["tiers"]
    tier_r = [float(t["r"]) for t in tiers]
    tier_v = [int(t["val"]) for t in tiers]
    tier_c = [hex_to_bgr(t["hex"]) for t in tiers]
    target_t = len(tier_r) - 1
    probs = list(cfg["drop_probs"])
    interval = float(cfg["drop_interval"])
    drop_y = float(cfg["drop_y"])
    max_orbs = int(cfg["max_orbs"])
    hold_sec = float(cfg["climax_hold_sec"])
    reform_sec = float(cfg["reform_sec"])
    pal = cfg["palette"]
    tank_rim = hex_to_bgr(pal["tank_rim"])
    limit_red = hex_to_bgr(pal["limit_red"])
    scale_hz = list(cfg["scale_hz"])

    seed = int(cfg["seed"]) if cfg.get("seed") is not None else calibrate_seed(cfg)
    rng = np.random.default_rng(seed)
    rng_fx = np.random.default_rng(seed + 88)

    x: List[float] = []
    y: List[float] = []
    vx: List[float] = []
    vy: List[float] = []
    tier: List[int] = []
    next_drop = 0.15
    merges_cnt = 0
    highest = 0
    next_tier_preview = int(rng.choice([0, 1, 2], p=probs))
    particles: List[Particle] = []
    waves: List[Shockwave] = []
    audio_events: List[Tuple[str, float, float, float, int]] = []
    frames: List[dict] = []
    shake = 0.0
    t_climax: float | None = None
    dx0 = dropper_x(0.0, cfg)

    def step_fx(dt_s: float) -> None:
        nonlocal shake
        shake *= 0.82
        np_list: List[Particle] = []
        for p in particles:
            p.life -= dt_s
            if p.life > 0:
                p.x += p.vx * dt_s
                p.y += p.vy * dt_s
                p.vx *= 0.95
                p.vy *= 0.95
                np_list.append(p)
        particles[:] = np_list
        nw: List[Shockwave] = []
        for sw in waves:
            sw.life -= dt_s
            if sw.life > 0:
                sw.r += (sw.max_r - sw.r) * 0.22
                nw.append(sw)
        waves[:] = nw

    def snap(phase: str, dx_p: float, prev_t: int, high_t: int, m_cnt: int,
             ox: List[float], oy: List[float], ot: List[int], o_scale: float = 1.0,
             banner_a: float = 0.0) -> None:
        frames.append({
            "phase": phase, "dx": dx_p, "prev_t": prev_t, "high_t": high_t, "merges": m_cnt,
            "x": list(ox), "y": list(oy), "t": list(ot), "o_scale": o_scale,
            "shake": shake, "banner_a": banner_a,
            "particles": [(p.x, p.y, p.color, p.size, p.life / p.max_life) for p in particles],
            "waves": [(sw.x, sw.y, sw.r, sw.color, sw.life / sw.max_life) for sw in waves],
        })

    # Frame 0 — empty tank, dropper at dx0
    snap("play", dx0, next_tier_preview, 0, 0, [], [], [])

    for f_idx in range(1, int(86.0 * fps) + 1):
        tf = f_idx * dt_f
        step_fx(dt_f)
        dx_now = dropper_x(tf, cfg)
        if tf >= next_drop and len(x) < max_orbs:
            x.append(dx_now)
            y.append(drop_y)
            vx.append(float(rng.uniform(-25.0, 25.0)))
            vy.append(40.0)
            tier.append(next_tier_preview)
            highest = max(highest, next_tier_preview)
            pan_d = float(np.clip((dx_now - 540.0) / 410.0, -0.75, 0.75))
            audio_events.append(("bounce", tf, 0.28, pan_d, next_tier_preview))
            next_tier_preview = int(rng.choice([0, 1, 2], p=probs))
            next_drop += interval

        hit_climax = False
        for si in range(substeps):
            t_sub = (f_idx - 1) * dt_f + (si + 1) * dt
            ms = step_orbs(x, y, vx, vy, tier, tier_r, cfg, dt)
            if ms:
                for mx, my, nt in ms:
                    merges_cnt += 1
                    highest = max(highest, nt)
                    col_m = tier_c[nt]
                    waves.append(Shockwave(mx, my, tier_r[nt] * 0.5, tier_r[nt] * 2.2, col_m, 0.36, 0.36))
                    shake = max(shake, 1.8 + nt * 1.4)
                    if len(particles) < 260:
                        for _ in range(min(14, 5 + nt * 2)):
                            a_p = float(rng_fx.uniform(0, math.tau))
                            s_p = float(rng_fx.uniform(100, 320 + nt * 40))
                            particles.append(Particle(mx, my, math.cos(a_p) * s_p, math.sin(a_p) * s_p, lerp_color(col_m, (255, 255, 255), 0.4), 0.42, 0.42, float(rng_fx.uniform(3.0, 6.0))))
                    pan_m = float(np.clip((mx - 540.0) / 410.0, -0.75, 0.75))
                    audio_events.append(("bounce", t_sub, float(np.clip(0.55 + nt * 0.08, 0.5, 1.0)), pan_m, min(len(scale_hz) - 1, nt + 3)))
                    if nt >= target_t:
                        t_climax = tf
                        hit_climax = True
                        for _ in range(110):
                            a_b = float(rng_fx.uniform(0, math.tau))
                            s_b = float(rng_fx.uniform(220, 820))
                            particles.append(Particle(mx, my, math.cos(a_b) * s_b, math.sin(a_b) * s_b, lerp_color((61, 200, 255), (255, 255, 255), float(rng_fx.uniform(0, 0.85))), 1.2, 1.2, float(rng_fx.uniform(4.0, 8.5))))
                        waves.append(Shockwave(mx, my, tier_r[nt], 620.0, (61, 200, 255), 0.85, 0.85))
                        audio_events.append(("shatter", tf, 1.2, 0.0, 12))
                        shake = 22.0
                        break
            if hit_climax:
                break

        snap("climax" if hit_climax else "play", dx_now, next_tier_preview, highest, merges_cnt, x, y, tier, banner_a=1.0 if hit_climax else 0.0)
        if hit_climax:
            break

    if t_climax is None:
        raise RuntimeError(f"Seed {seed} did not forge 256 orb.")

    cx_end, cy_end, ct_end = list(x), list(y), list(tier)
    dx_end = dropper_x(t_climax, cfg)
    hold_f = int(round(hold_sec * fps))
    for i in range(1, hold_f + 1):
        u = i / hold_f
        step_fx(dt_f)
        ba = min(1.0, u * 4.5) * (1.0 if u < 0.78 else max(0.0, (1.0 - u) / 0.22))
        snap("climax", dx_end, next_tier_preview, target_t, merges_cnt, cx_end, cy_end, ct_end, banner_a=ba)

    # Seamless reform back to exact Frame 0 empty tank + dropper at dx0
    ref_f = int(round(reform_sec * fps))
    t_reform = t_climax + hold_sec
    for i in range(1, ref_f + 1):
        u = i / ref_f
        e = ease_in_out_cubic(u)
        step_fx(dt_f)
        if u > 0.70:
            fade = max(0.0, (1.0 - u) / 0.30)
            for p in particles:
                p.life = min(p.life, p.max_life * fade)
        cur_dx = (1.0 - e) * dx_end + e * dx0
        if i == ref_f:
            particles.clear()
            waves.clear()
            shake = 0.0
            snap("reform", dx0, frames[0]["prev_t"], 0, 0, [], [], [])
        else:
            sc = max(0.0, 1.0 - e)
            cur_high = int(round((1.0 - e) * target_t))
            cur_m = int(round((1.0 - e) * merges_cnt))
            snap("reform", cur_dx, frames[0]["prev_t"], cur_high, cur_m, cx_end, cy_end, ct_end, o_scale=sc)

    duration = len(frames) / fps
    print(f"      Simulated {len(frames)} frames | duration={duration:.4f}s | climax={t_climax:.2f}s | merges={merges_cnt} | audio_events={len(audio_events)}", flush=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "ep08_audio.wav"
        print("[2/3] Synthesizing procedural D-minor audio with circular reverb...", flush=True)
        render_audio(audio_events, duration=duration, scale_hz=scale_hz, t_climax=t_climax, t_reform=t_reform, out_wav_path=wav_path, sr=48000, master_gain_db=-1.5)

        font_path = r"C:\Windows\Fonts\bahnschrift.ttf"
        font_hook = ImageFont.truetype(font_path, 44)
        font_big = ImageFont.truetype(font_path, 66)
        font_sub = ImageFont.truetype(font_path, 34)
        font_title = ImageFont.truetype(font_path, 52)
        font_banner = ImageFont.truetype(font_path, 82)

        bg = build_background(w, h, 540, 960, pal["bg_center"], pal["bg_edge"])
        hook_sp = make_text_sprite(cfg["hook"], font_hook, (255, 255, 255), (120, 220, 255), glow_pad=12)
        title_sp = make_text_sprite(cfg["title"], font_title, (255, 255, 255), (160, 185, 255), glow_pad=14)
        sub_sp = make_text_sprite(cfg["subtitle"], font_sub, (185, 205, 240), None, glow_pad=8)
        banner_sp = make_text_sprite("256 SUPERNOVA!", font_banner, (255, 245, 195), (255, 185, 45), glow_pad=26)

        bar_w, bar_h = 620, 20
        bar_x0, bar_y0 = 540 - bar_w // 2, 268
        hi_cache, m_cache = {}, {}

        def get_hi_sp(ht: int) -> Tuple[np.ndarray, np.ndarray]:
            if ht not in hi_cache:
                v = tier_v[min(ht, len(tier_v) - 1)]
                hi_cache[ht] = make_text_sprite(f"HIGHEST: {v} / 256", font_big, (255, 255, 255), (95, 225, 255) if ht < 6 else (255, 195, 65), glow_pad=16)
            return hi_cache[ht]

        def get_m_sp(mc: int) -> Tuple[np.ndarray, np.ndarray]:
            if mc not in m_cache:
                m_cache[mc] = make_text_sprite(f"MERGES: {mc}", font_sub, (195, 212, 245), None, glow_pad=8)
            return m_cache[mc]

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
        rng_sh = np.random.default_rng(888)

        with open(ffmpeg_log, "wb") as err_f:
            proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=err_f)
            assert proc.stdin is not None
            for idx, st in enumerate(frames):
                frame = bg.copy()
                glow = np.zeros((bh, bw, 3), dtype=np.uint8)
                sh = float(st["shake"])
                sx_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                sy_off = int(round(rng_sh.uniform(-sh, sh))) if sh > 0.35 else 0
                tx0, tx1, ty0, ty1 = int(x0_t) + sx_off, int(x1_t) + sx_off, int(y0_t) + sy_off, int(y1_t) + sy_off
                ly_lim = int(limit_y) + sy_off

                # Red warning line
                for dx_l in range(tx0 + 8, tx1 - 16, 30):
                    cv2.line(frame, (dx_l, ly_lim), (min(dx_l + 16, tx1 - 8), ly_lim), limit_red, 3, cv2.LINE_AA)
                cv2.putText(frame, "DANGER LINE", (tx1 - 185, ly_lim - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, limit_red, 2, cv2.LINE_AA)

                # Tank border
                f_bar = float(st["high_t"]) / float(target_t)
                bar_col = tier_c[min(int(st["high_t"]), len(tier_c) - 1)]
                rim_col = lerp_color(tank_rim, bar_col, 0.25 + 0.50 * f_bar)
                cv2.rectangle(frame, (tx0, ty0), (tx1, ty1), rim_col, 6, cv2.LINE_AA)

                # Oscillating dropper guide + preview orb
                dx_i = int(round(float(st["dx"]))) + sx_off
                pt_prev = int(st["prev_t"])
                pcol = tier_c[pt_prev]
                pr_prev = int(tier_r[pt_prev])
                cv2.line(frame, (dx_i, int(drop_y) + sy_off + pr_prev), (dx_i, ty1), (42, 48, 80), 1, cv2.LINE_AA)
                cv2.circle(frame, (dx_i, int(drop_y) + sy_off), pr_prev, lerp_color(pcol, (14, 14, 34), 0.3), -1, cv2.LINE_AA)
                cv2.circle(frame, (dx_i, int(drop_y) + sy_off), max(2, pr_prev - 3), pcol, -1, cv2.LINE_AA)

                # Shockwaves
                for wx, wy, wr, wcol, wa in st["waves"]:
                    cv2.circle(frame, (int(wx) + sx_off, int(wy) + sy_off), max(1, int(wr)), (int(wcol[0] * wa), int(wcol[1] * wa), int(wcol[2] * wa)), 6, cv2.LINE_AA)

                # Orbs
                sc = float(st["o_scale"])
                ox_l, oy_l, ot_l = st["x"], st["y"], st["t"]
                if sc > 0.04:
                    labels = []
                    for oi in range(len(ox_l)):
                        ix = int(round(ox_l[oi])) + sx_off
                        iy = int(round(oy_l[oi])) + sy_off
                        tt = int(ot_l[oi])
                        rr = max(3, int(round(tier_r[tt] * sc)))
                        ocol = tier_c[tt]
                        cv2.circle(frame, (ix, iy), rr, lerp_color(ocol, (12, 12, 28), 0.35), -1, cv2.LINE_AA)
                        cv2.circle(frame, (ix, iy), max(2, rr - 4), ocol, -1, cv2.LINE_AA)
                        cv2.circle(frame, (ix - max(1, rr // 4), iy - max(1, rr // 4)), max(2, rr // 4), lerp_color(ocol, (255, 255, 255), 0.65), -1, cv2.LINE_AA)
                        cv2.circle(frame, (ix, iy), rr, lerp_color(ocol, (255, 255, 255), 0.45), 2, cv2.LINE_AA)
                        cv2.circle(glow, (ix // 4, iy // 4), max(2, rr // 4 + 1), (int(ocol[0] * 0.30), int(ocol[1] * 0.30), int(ocol[2] * 0.30)), -1, cv2.LINE_AA)
                        if rr >= 18:
                            labels.append((ix, iy, str(tier_v[tt]), rr))
                else:
                    labels = []

                # Particles
                for px_p, py_p, pcol_p, psz, pa_p in st["particles"]:
                    if pa_p <= 0.03:
                        continue
                    cv2.circle(frame, (int(px_p) + sx_off, int(py_p) + sy_off), max(1, int(round(psz))), (int(pcol_p[0] * pa_p), int(pcol_p[1] * pa_p), int(pcol_p[2] * pa_p)), -1, cv2.LINE_AA)

                blur = cv2.GaussianBlur(glow, (0, 0), 5.6)
                cv2.add(frame, cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR), dst=frame)

                # Crisp dark-outlined tier numbers AFTER bloom
                for ix, iy, txt, rr in labels:
                    fs = float(np.clip(rr / 42.0, 0.56, 2.05))
                    draw_outlined_text(frame, txt, ix, iy, fs, max(2, int(round(fs * 2.4))))

                # Mobile-safe HUD
                blit_sprite(frame, hook_sp, 540, 168, 0.96)
                blit_sprite(frame, get_hi_sp(int(st["high_t"])), 540, 226, 1.0)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (68, 36, 26), -1)
                fw = max(0, min(bar_w, int(round(bar_w * f_bar))))
                if fw > 0:
                    cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + fw, bar_y0 + bar_h), bar_col, -1)
                cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x0 + bar_w, bar_y0 + bar_h), (190, 145, 118), 2, cv2.LINE_AA)
                blit_sprite(frame, get_m_sp(int(st["merges"])), 540, 316, 0.92)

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
        print("Usage: python merge_tower.py <episode.json> [output.mp4]")
        sys.exit(1)
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_mp4 = Path(sys.argv[2]) if len(sys.argv) >= 3 else Path(cfg["output"])
    render_video(cfg, out_mp4)


if __name__ == "__main__":
    main()

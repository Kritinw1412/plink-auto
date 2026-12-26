"""Extract, optimize, generate upload_pack manifests, register SHA-256, and queue 94 Duet episodes in strict order.

Includes: EP11-EP100 (90 episodes) + EP105-EP108 (4 episodes).
Excludes: EP109-EP123_math_cup (repetitive duplicates) and EP201-EP209 (rejected).
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DUET_DIR = ROOT / "duet"
RENDERS_DIR = ROOT / "renders"
UP_DIR = ROOT / "upload_pack"
REG_PATH = ROOT / "published_registry.json"
QUEUE_PATH = ROOT / "schedule_queue.json"
RELEASE_BASE = "https://github.com/Kritinw1412/plink-auto/releases/download/videos"

INCLUDE_ZIPS = [
    "plink_ep11-ep20.zip",
    "plink_ep21-ep30.zip",
    "plink_ep31-ep40.zip",
    "plink_ep41-ep50.zip",
    "plink_ep51-ep60.zip",
    "plink_ep61-ep70.zip",
    "plink_ep71-ep80.zip",
    "plink_ep81-ep90.zip",
    "plink_ep91-ep100.zip",
    "ep105_every_roll.zip",
    "ep106_ink_on_water.zip",
    "ep107_one_line.zip",
    "ep108_math_cup.zip",
]

SLOTS_HOURS = [9, 13, 18, 22]
TZ_BKK = timezone(timedelta(hours=7))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ep_num(stem: str) -> int:
    m = re.match(r"^ep(\d+)_", stem.lower())
    if not m:
        raise ValueError(f"Cannot parse episode number from {stem}")
    return int(m.group(1))


def parse_docstring(py_text: str, ep_num: int, stem: str) -> Tuple[str, str]:
    """Extract clean human title and 1-2 sentence hook description from Duet module docstring."""
    slug_title = re.sub(r"^ep\d+_", "", stem).replace("_", " ").title()
    title = slug_title
    desc = f"real coded physics simulation — watch till the end! did you predict the outcome?"

    m_doc = re.search(r'"""(.*?)"""', py_text, re.S)
    if not m_doc:
        return title, desc
    doc = m_doc.group(1).strip()
    lines = [ln.strip() for ln in doc.splitlines()]

    # First line often: PLINK EP11 - "LAST STRING"     coded simulations. watch till the end.
    if lines:
        m_q = re.search(r'"([^"]+)"', lines[0])
        if m_q:
            raw_t = m_q.group(1).strip()
            title = raw_t.title() if raw_t.isupper() else raw_t

    # Grab first prose paragraph before Needs:/HONEST RULES:/Usage:
    prose: List[str] = []
    started = False
    for ln in lines[1:]:
        if not ln:
            if started and prose:
                break
            continue
        if any(ln.startswith(k) for k in ("Needs:", "HONEST RULES", "Usage:", "pip ", "python ", "Runs ")):
            break
        started = True
        prose.append(ln)
    if prose:
        joined = " ".join(prose)
        joined = re.sub(r"\s+", " ", joined).strip()
        if len(joined) > 220:
            joined = joined[:217].rsplit(" ", 1)[0] + "..."
        desc = joined
    return title, desc


def compress_ep13(mp4_path: Path) -> None:
    size_mb = mp4_path.stat().st_size / 1e6
    if size_mb <= 65.0:
        print(f"[SKIP] {mp4_path.name} already compact ({size_mb:.1f} MB)")
        return
    print(f"[COMPRESS] {mp4_path.name} ({size_mb:.1f} MB -> CRF 23)...", flush=True)
    tmp_out = mp4_path.with_suffix(".tmp.mp4")
    subprocess.check_call([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(mp4_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(tmp_out),
    ])
    new_mb = tmp_out.stat().st_size / 1e6
    if new_mb > 65.0:
        print(f"[COMPRESS-RETRY] Still {new_mb:.1f} MB, trying CRF 26...", flush=True)
        tmp_out2 = mp4_path.with_suffix(".tmp2.mp4")
        subprocess.check_call([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(mp4_path),
            "-c:v", "libx264", "-preset", "medium", "-crf", "26", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            "-movflags", "+faststart",
            str(tmp_out2),
        ])
        tmp_out.unlink(missing_ok=True)
        tmp_out = tmp_out2
        new_mb = tmp_out.stat().st_size / 1e6
    tmp_out.replace(mp4_path)
    raw = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(mp4_path)],
        text=True,
    )
    info = json.loads(raw)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    print(f"[COMPRESSED] {mp4_path.name}: {size_mb:.1f} MB -> {new_mb:.1f} MB | {vs['width']}x{vs['height']} | {vs['r_frame_rate']} | {float(vs['duration']):.2f}s", flush=True)


def next_slots(start_after_iso: str, count: int) -> List[str]:
    dt_last = datetime.fromisoformat(start_after_iso).astimezone(TZ_BKK)
    slots: List[str] = []
    cur_date = dt_last.date()
    while len(slots) < count:
        for hr in SLOTS_HOURS:
            cand = datetime(cur_date.year, cur_date.month, cur_date.day, hr, 0, 0, tzinfo=TZ_BKK)
            if cand > dt_last:
                slots.append(cand.isoformat())
                if len(slots) == count:
                    break
        cur_date += timedelta(days=1)
    return slots


def main() -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    UP_DIR.mkdir(parents=True, exist_ok=True)

    extracted: List[Tuple[int, str, str, str]] = []  # (ep_num, stem, title, desc)

    for zname in INCLUDE_ZIPS:
        zp = DUET_DIR / zname
        if not zp.exists():
            raise FileNotFoundError(f"Missing expected zip: {zp}")
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            mp4s = sorted([n for n in names if n.lower().endswith(".mp4")])
            pys = {Path(n).stem.lower(): n for n in names if n.lower().endswith(".py")}
            for m in mp4s:
                stem = Path(m).stem
                ep_num = parse_ep_num(stem)
                out_mp4 = RENDERS_DIR / f"{stem}.mp4"
                if not out_mp4.exists() or out_mp4.stat().st_size != zf.getinfo(m).file_size:
                    with zf.open(m) as src, open(out_mp4, "wb") as dst:
                        while True:
                            buf = src.read(4 * 1024 * 1024)
                            if not buf:
                                break
                            dst.write(buf)
                py_text = ""
                py_key = stem.lower()
                if py_key in pys:
                    py_text = zf.read(pys[py_key]).decode("utf-8", errors="replace")
                title, desc = parse_docstring(py_text, ep_num, stem)
                extracted.append((ep_num, stem, title, desc))

    # Strict ascending numerical sort
    extracted.sort(key=lambda t: t[0])
    assert len(extracted) == 94, f"Expected 94 Duet episodes, got {len(extracted)}"
    print(f"Extracted {len(extracted)} Duet MP4s (EP{extracted[0][0]} .. EP{extracted[-1][0]}).", flush=True)

    # Compress oversized ep13_rps_war.mp4
    ep13_path = RENDERS_DIR / "ep13_rps_war.mp4"
    compress_ep13(ep13_path)

    # Write upload_pack/epNN.json and update published_registry.json
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    eps_reg: Dict[str, dict] = reg.setdefault("episodes", {})

    for ep_num, stem, title, desc in extracted:
        mp4_path = RENDERS_DIR / f"{stem}.mp4"
        sha = sha256_file(mp4_path)
        yt_title = f"{title} — coded physics simulation | EP.{ep_num}"
        if len(yt_title) > 95:
            yt_title = f"{title} | EP.{ep_num}"
        full_desc = f"{desc}\n\ncoded simulations. watch till the end.\n\n#satisfying #simulation #physics #oddlysatisfying #loop #shorts"
        reel_cap = f"{title.lower()} — {desc}\n\n#satisfying #simulation #physics #oddlysatisfying #loop #reels"
        tt_cap = f"{title} — {desc} #satisfying #simulation #physics #loop"
        slug_tag = re.sub(r"[^a-z0-9]+", "", title.lower())[:24] or "simulation"
        manifest = {
            "episode": stem,
            "video": str(mp4_path),
            "mode": "draft",
            "schedule_at": None,
            "youtube": {
                "title": yt_title[:100],
                "description": full_desc,
                "tags": [slug_tag, "satisfying", "simulation", "physics", "oddlysatisfying", "loop", "shorts", "plink"],
                "category_id": "24",
            },
            "facebook": {"caption": reel_cap[:2000]},
            "instagram": {"caption": reel_cap[:2000]},
            "tiktok": {"caption": tt_cap[:2000], "privacy_level": "SELF_ONLY"},
        }
        (UP_DIR / f"ep{ep_num}.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        existing = eps_reg.get(stem, {})
        eps_reg[stem] = {
            "video": f"renders/{stem}.mp4",
            "sha256": sha,
            "platforms": existing.get("platforms", {}),
        }

    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {REG_PATH} ({len(eps_reg)} total episodes tracked).", flush=True)

    # Rebuild queue cleanly: keep ep02..ep10 exactly, append 94 Duet episodes strictly ordered
    qdata = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    base_items = [it for it in qdata.get("items", []) if re.match(r"^ep0?[2-9]$|^ep10$", it.get("id", ""))]
    base_items.sort(key=lambda it: it["schedule_at"])
    last_iso = base_items[-1]["schedule_at"]
    slots = next_slots(last_iso, len(extracted))

    new_items = list(base_items)
    for (ep_num, stem, _, _), sched in zip(extracted, slots):
        new_items.append({
            "id": f"ep{ep_num}",
            "manifest": f"upload_pack/ep{ep_num}.json",
            "video_url": f"{RELEASE_BASE}/{stem}.mp4",
            "platforms": ["yt", "fb", "ig", "tt"],
            "mode": "public",
            "schedule_at": sched,
            "status": "pending",
        })

    qdata["_comment"] = "4 videos/day auto-publish queue (09:00, 13:00, 18:00, 22:00 GMT+7). EP02-EP10 + Duet EP11-EP100, EP105-EP108."
    qdata["items"] = new_items
    QUEUE_PATH.write_text(json.dumps(qdata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Updated {QUEUE_PATH}: {len(new_items)} items ({new_items[0]['id']} @ {new_items[0]['schedule_at']} -> {new_items[-1]['id']} @ {new_items[-1]['schedule_at']})", flush=True)

    # Save exact ordered list of 94 MP4 paths for batch gh release upload
    list_file = ROOT / "duet_upload_list.txt"
    list_file.write_text("\n".join(f"renders/{stem}.mp4" for _, stem, _, _ in extracted) + "\n", encoding="utf-8")
    print(f"Wrote {list_file} ({len(extracted)} lines).", flush=True)


if __name__ == "__main__":
    main()

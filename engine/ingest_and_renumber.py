"""Ingest 94 new unique Duet episodes (ep124-ep127, ep138-ep227), compress >95MB files,
upload to GitHub Release `videos`, and renumber the entire queue sequentially EP01-EP125.

Usage:
  python engine/ingest_and_renumber.py --extract-and-compress
  python engine/ingest_and_renumber.py --manifests-and-queue
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DUET = ROOT / "Duet"
RENDERS = ROOT / "renders"
PACK = ROOT / "upload_pack"
QUEUE_PATH = ROOT / "schedule_queue.json"
REG_PATH = ROOT / "published_registry.json"
RELEASE_BASE = "https://github.com/Kritinw1412/plink-auto/releases/download/videos/"

# Skip duplicate ep194_stroke_it_smooth (keep ep194_brush_it_flat) and ep127_tune_samples.zip
SKIP_MP4_STEMS = {"ep194_stroke_it_smooth"}


def collect_new_zip_entries() -> List[Tuple[int, str, Path, str, str]]:
    """Return sorted list of (orig_num, stem, zip_path, mp4_name, py_name)."""
    entries: List[Tuple[int, str, Path, str, str]] = []
    for zp in sorted(DUET.glob("*.zip")):
        if re.match(r"plink_ep(11|21|31|41|51|61|71|81|91)-", zp.name):
            continue
        if re.match(r"ep(10[5-9]|11\d|12[0-3])_", zp.name):
            continue
        if "tune_samples" in zp.name:
            continue
        with zipfile.ZipFile(zp) as zf:
            names = zf.namelist()
            mp4s = sorted(n for n in names if n.endswith(".mp4"))
            pys = {Path(n).stem: n for n in names if n.endswith(".py")}
            for mp4_n in mp4s:
                stem = Path(mp4_n).stem
                if stem in SKIP_MP4_STEMS:
                    continue
                m = re.search(r"ep(\d+)", stem, re.I)
                orig_num = int(m.group(1)) if m else 9999
                entries.append((orig_num, stem, zp, mp4_n, pys.get(stem, "")))
    entries.sort(key=lambda x: (x[0], x[1]))
    return entries


def extract_and_compress() -> None:
    RENDERS.mkdir(parents=True, exist_ok=True)
    entries = collect_new_zip_entries()
    print(f"Found {len(entries)} unique new episodes to extract/verify.")
    assert len(entries) == 94, f"Expected 94 unique new episodes, got {len(entries)}"

    extracted = 0
    for orig_num, stem, zp, mp4_n, _ in entries:
        out_mp4 = RENDERS / f"{stem}.mp4"
        if not out_mp4.exists() or out_mp4.stat().st_size == 0:
            with zipfile.ZipFile(zp) as zf:
                with zf.open(mp4_n) as src, open(out_mp4, "wb") as dst:
                    while True:
                        chunk = src.read(1 << 20)
                        if not chunk:
                            break
                        dst.write(chunk)
            extracted += 1
    print(f"Extracted {extracted} new MP4(s) (skipped existing).")

    oversized = []
    for _, stem, _, _, _ in entries:
        p = RENDERS / f"{stem}.mp4"
        mb = p.stat().st_size / (1024 * 1024)
        if mb > 95.0:
            oversized.append((stem, p, mb))

    print(f"Oversized (>95 MB) count: {len(oversized)}")
    for stem, src, old_mb in oversized:
        tmp = src.with_suffix(".tmp.mp4")
        print(f"  Compressing {stem} ({old_mb:.1f} MB) with crf=26...")
        cmd = [
            "ffmpeg", "-y", "-i", str(src),
            "-c:v", "libx264", "-crf", "26", "-preset", "fast",
            "-pix_fmt", "yuv420p", "-c:a", "copy",
            "-movflags", "+faststart", str(tmp),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        new_mb = tmp.stat().st_size / (1024 * 1024)
        if new_mb > 95.0:
            print(f"    Still {new_mb:.1f} MB > 95 MB, retrying crf=28...")
            cmd[6] = "28"
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            new_mb = tmp.stat().st_size / (1024 * 1024)
        assert new_mb <= 95.0, f"{stem} still oversized: {new_mb:.1f} MB"
        tmp.replace(src)
        print(f"    -> {new_mb:.1f} MB OK")

    # Final verification
    for _, stem, _, _, _ in entries:
        p = RENDERS / f"{stem}.mp4"
        mb = p.stat().st_size / (1024 * 1024)
        assert p.exists() and 0.5 < mb <= 95.0, f"Bad file {stem}: {mb:.1f} MB"
    print(f"All 94 new MP4s verified in {RENDERS} (all <= 95 MB).")


def read_py_doc(zp: Path, py_name: str) -> Tuple[str, str]:
    if not py_name:
        return "", ""
    with zipfile.ZipFile(zp) as zf:
        txt = zf.read(py_name).decode("utf-8", errors="ignore")
    dm = re.search(r'"""(.*?)"""', txt, re.S)
    if not dm:
        return "", ""
    raw = dm.group(1)
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    title_line = lines[0] if lines else ""
    body_lines = []
    for ln in lines[1:]:
        low = ln.lower()
        if low.startswith("run:") or low.startswith("usage:") or low.startswith("output:"):
            continue
        if low.startswith("honest rules"):
            continue
        body_lines.append(ln.lstrip("*-• ").strip())
    body = " ".join(body_lines)
    body = re.sub(r"\s+", " ", body).strip()
    if len(body) > 360:
        cut = body[:355]
        last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        body = cut[: last_dot + 1] if last_dot > 120 else (cut.rstrip(" ,;:-") + ".")
    if body and body[-1] not in ".!?":
        body += "."
    return title_line, body


def pretty_name_from_stem(stem: str) -> str:
    s = re.sub(r"^ep\d+_", "", stem, flags=re.I)
    words = s.replace("_", " ").strip().split()
    out = []
    for w in words:
        if w.lower() == "vs":
            out.append("vs")
        else:
            out.append(w.title())
    return " ".join(out)


def make_headline(name: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9\s\-&]", "", name).strip().upper()
    clean = re.sub(r"\s+", " ", clean)
    words = clean.split()
    if len(words) <= 2:
        return clean
    if len(words) == 3:
        return f"{words[0]}\n{words[1]} {words[2]}" if len(clean) <= 16 else f"{words[0]} {words[1]}\n{words[2]}"
    mid = len(words) // 2
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])


CORE_TAGS = [
    "physics", "simulation", "loop", "satisfying", "shorts", "plink",
    "oddly satisfying", "physics simulation", "satisfying simulation",
    "satisfying loop", "satisfying video", "youtube shorts",
    "coded simulation", "asmr", "relaxing", "satisfying animation",
]

ARCH_CONFIG = {
    "war": {
        "kw": ["shield", "vs", "war", "battle", "thousand", "survive", "cup"],
        "tmpls": [
            "{name}: Which Side Survives This Clash? {e} #simulation #satisfying #shorts",
            "{name}: Pick Your Side Before 0:05! {e} #simulation #physics #shorts",
            "{name}: Only One Comes Out Unbroken! {e} #physics #satisfying #shorts",
        ],
        "emojis": ["\U0001f451", "\U0001f4a5", "\U0001f3c6", "\u26a1"],
        "tags": ["battle simulation", "who wins", "vs simulation", "satisfying destruction"],
        "ctas": [
            "Pick your side before 0:05 — did your pick survive? Comment below!",
            "Who had the smarter physics advantage? Drop your answer in the comments.",
        ],
    },
    "race": {
        "kw": ["run", "race", "spiral", "slide", "roll", "fall", "drop", "wheel", "gear", "step", "stair", "round", "sweep", "turn"],
        "tmpls": [
            "{name}: Watch Real Physics Make This Flow! {e} #satisfying #simulation #loop",
            "{name}: Oddly Satisfying Motion Till the End! {e} #simulation #satisfying #shorts",
            "{name}: Wait for That Final Click! {e} #physics #satisfying #shorts",
            "{name}: Pure Momentum, Zero Fakes! {e} #simulation #physics #loop",
        ],
        "emojis": ["\U0001f300", "\U0001f3af", "\u26a1", "\U0001f525"],
        "tags": ["marble race", "physics motion", "satisfying loop", "kinetic art"],
        "ctas": [
            "Which moment felt the most satisfying? Drop the timestamp below!",
            "Wait for the final second — did you catch the seamless reset? Comment below.",
        ],
    },
    "craft": {
        "kw": ["zip", "peel", "braid", "wrap", "fold", "unfold", "stitch", "lace", "comb", "brush", "stroke", "press", "cut", "slice", "screw", "flat", "shut", "clap", "fit", "pack", "nest", "snap", "stack", "pile", "layer", "fill", "pop", "dome", "socket", "line", "corner", "tile", "cube", "globe", "plane", "bloom", "flower", "bud", "fan", "door", "gate", "chain", "pull", "push", "send", "let", "move", "trade", "quiet", "inside", "edge", "water", "bowl", "pump", "shape", "shuffle", "twist", "knock", "stick"],
        "tmpls": [
            "{name}: Strangely Satisfying Coded Physics! {e} #oddlysatisfying #simulation #shorts",
            "{name}: Wait Until the Very Last Piece! {e} #satisfying #simulation #loop",
            "{name}: So Clean It Feels Illegal! {e} #satisfying #physics #shorts",
            "{name}: Can You Watch Without Blinking? {e} #oddlysatisfying #physics #shorts",
        ],
        "emojis": ["\u2728", "\U0001f3af", "\U0001f631", "\U0001f9e0", "\U0001f525"],
        "tags": ["satisfying 3d", "oddly satisfying video", "procedural art", "visual asmr"],
        "ctas": [
            "Rate the satisfaction from 1 to 10 in the comments!",
            "Which second gave your brain the biggest dopamine hit? Tell us below.",
            "Watch it loop once more — did you notice how clean the final fit is?",
        ],
    },
}


def pick_arch(name: str, body: str) -> str:
    n_low = name.lower()
    if any(k in n_low for k in ("shield", "1 vs", "one vs", "vs ")):
        return "war"
    scores = {}
    for k, cfg in ARCH_CONFIG.items():
        scores[k] = sum(3 for kw in cfg["kw"] if kw in n_low) + sum(1 for kw in cfg["kw"] if kw in body.lower())
    best = max(scores, key=lambda k: (scores[k], k == "craft"))
    return best if scores[best] > 0 else "craft"


def build_tags(name: str, arch_key: str, max_chars: int = 440) -> list[str]:
    ep_tag = re.sub(r"\s+", " ", name.lower()).strip()
    cands = CORE_TAGS[:7] + ([ep_tag] if ep_tag and ep_tag != "plink" else []) + ARCH_CONFIG[arch_key]["tags"] + CORE_TAGS[7:]
    seen, out, cur = set(), [], 0
    for raw in cands:
        t = re.sub(r"\s+", " ", raw.strip().lower())
        if not t or t == "oddlysatisfying" or t in seen:
            continue
        add = len(t) if not out else len(t) + 1
        if cur + add > max_chars:
            continue
        seen.add(t)
        out.append(t)
        cur += add
    return out


def build_unique_title(name: str, arch_key: str, seq_ep: int, used: set[str]) -> str:
    cfg = ARCH_CONFIG[arch_key]
    tmpls = cfg["tmpls"]
    emojis = cfg["emojis"]
    for off in range(len(tmpls) + 4):
        tmpl = tmpls[(seq_ep + off) % len(tmpls)]
        e = emojis[(seq_ep + off) % len(emojis)]
        t = re.sub(r"\s+", " ", tmpl.format(name=name, e=e)).strip()
        if len(t) > 98:
            short_n = " ".join(name.split()[:3])
            t = re.sub(r"\s+", " ", tmpl.format(name=short_n, e=e)).strip()
        if t not in used and len(t) <= 98:
            used.add(t)
            return t
    fb = f"{name} (EP.{seq_ep}): Pure Physics Satisfying Loop! \u2728 #simulation #satisfying #shorts"
    used.add(fb)
    return fb


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_slug(stem: str) -> str:
    s = re.sub(r"^ep\d+_", "", stem, flags=re.I)
    return re.sub(r"[^a-z0-9_]+", "_", s.lower()).strip("_")


def build_manifests_and_queue() -> None:
    # Load existing queue (already pulled from origin/main)
    old_q = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    old_by_id = {it["id"]: it for it in old_q["items"]}

    # Existing manifests for EP01-EP10 + selected old Duet EP11, EP15, EP42, EP52, EP107, EP108-EP123
    # Snapshot them into memory FIRST before rewriting upload_pack/ep11..ep125.json!
    old_manifest_cache: Dict[str, dict] = {}
    for eid in (["ep01", "ep02"] + [f"ep{n:02d}" for n in range(3, 11)] + ["ep11", "ep15", "ep42", "ep52", "ep107"] + [f"ep{n}" for n in range(108, 124)]):
        mp = PACK / f"{eid}.json"
        if mp.exists():
            old_manifest_cache[eid] = json.loads(mp.read_text(encoding="utf-8"))

    # Seed used_titles with EP01-EP10 titles (unchanged)
    used_titles: set[str] = set()
    for n in range(1, 11):
        eid = f"ep{n:02d}"
        if eid in old_manifest_cache:
            used_titles.add(old_manifest_cache[eid]["youtube"]["title"])

    # Build ordered sequence for EP11..EP125
    plan: List[dict] = []

    # 1. Existing 5 curated Duet picks -> EP11..EP15
    for old_id in ("ep11", "ep15", "ep42", "ep52", "ep107"):
        m = old_manifest_cache[old_id]
        mp4_file = Path(m["video"]).name
        plan.append({"kind": "existing", "old_id": old_id, "manifest": m, "mp4_file": mp4_file, "slug": make_slug(Path(mp4_file).stem)})

    # 2. Existing 16 Math Cup -> EP16..EP31
    for n in range(108, 124):
        old_id = f"ep{n}"
        m = old_manifest_cache[old_id]
        mp4_file = Path(m["video"]).name
        plan.append({"kind": "existing", "old_id": old_id, "manifest": m, "mp4_file": mp4_file, "slug": "math_cup"})

    # 3. 94 new unique Duet episodes -> EP32..EP125
    new_entries = collect_new_zip_entries()
    assert len(new_entries) == 94, f"Expected 94 new entries, got {len(new_entries)}"
    for orig_num, stem, zp, mp4_n, py_n in new_entries:
        plan.append({"kind": "new", "orig_num": orig_num, "stem": stem, "zp": zp, "py_name": py_n, "mp4_file": f"{stem}.mp4", "slug": make_slug(stem)})

    assert len(plan) == 115, f"Expected 115 items for EP11..EP125, got {len(plan)}"

    # Load registry (preserve all existing published entries!)
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    reg_eps = reg.setdefault("episodes", {})

    # Write upload_pack/ep11.json .. ep125.json and prepare queue items
    seq_queue_items: List[dict] = []
    for i, entry in enumerate(plan):
        seq_ep = 11 + i  # 11..125
        ep_key = f"ep{seq_ep:02d}" if seq_ep < 100 else f"ep{seq_ep}"
        mp4_file = entry["mp4_file"]
        mp4_path = RENDERS / mp4_file
        assert mp4_path.exists(), f"Missing MP4: {mp4_path}"
        ep_full_id = f"{ep_key}_{entry['slug']}"

        if entry["kind"] == "existing":
            m = json.loads(json.dumps(entry["manifest"]))
            m["episode"] = ep_full_id
            m["video"] = str(mp4_path).replace("e:\\", "E:\\")
            # Ensure title stays unique
            t = m["youtube"]["title"]
            if t in used_titles:
                t = f"{t.split(' #')[0]} ({ep_key.upper()}) #{t.split(' #', 1)[1]}"
            used_titles.add(t)
            m["youtube"]["title"] = t
        else:
            stem = entry["stem"]
            name = pretty_name_from_stem(stem)
            if stem == "ep126_one_vs_thousand":
                name = "1 vs 1,000"
            elif stem == "ep127_singing_spiral":
                name = "The Singing Spiral"
            elif stem == "ep146_one_becomes_32":
                name = "One Becomes 32"
            title_line, body = read_py_doc(entry["zp"], entry["py_name"])
            arch_key = pick_arch(name, body)
            new_title = build_unique_title(name, arch_key, seq_ep, used_titles)
            hl = make_headline(name)
            hook = f"{name}: Pure coded physics simulation — watch every piece fall into place!"
            if arch_key == "war":
                hook = f"{name}: Same fair rules, zero cheats — which side wins?"
            elif arch_key == "race":
                hook = f"{name}: Real equations and smooth momentum from frame one."
            mech = body if body else "Zero pre-baked animation. Every motion follows honest physics rules from the very first frame to the satisfying finish."
            cta = ARCH_CONFIG[arch_key]["ctas"][seq_ep % len(ARCH_CONFIG[arch_key]["ctas"])]
            tag_slug = re.sub(r"[^a-z0-9]+", "", name.lower())[:20] or "simulation"

            yt_ht = f"#{tag_slug} #satisfying #simulation #physics #oddlysatisfying #loop #shorts"
            rl_ht = f"#{tag_slug} #satisfying #simulation #physics #oddlysatisfying #loop #reels"
            tt_ht = "#satisfying #simulation #physics #loop"
            tt_body = f"{hook} {cta}"
            max_tt = 215 - len(tt_ht) - 1
            if len(tt_body) > max_tt:
                tt_body = tt_body[: max_tt - 1].rsplit(" ", 1)[0] + "\u2026"

            m = {
                "episode": ep_full_id,
                "video": str(mp4_path).replace("e:\\", "E:\\"),
                "mode": "draft",
                "schedule_at": None,
                "thumbnail_headline": hl,
                "youtube": {
                    "title": new_title,
                    "description": f"{hook}\n\n{mech}\n\n{cta}\n\n{yt_ht}",
                    "tags": build_tags(name, arch_key),
                    "category_id": "24",
                },
                "facebook": {"caption": f"{hook}\n\n{mech}\n\n{cta}\n\n{rl_ht}"},
                "instagram": {"caption": f"{hook}\n\n{mech}\n\n{cta}\n\n{rl_ht}"},
                "tiktok": {"caption": f"{tt_body} {tt_ht}", "privacy_level": "SELF_ONLY"},
            }

        (PACK / f"{ep_key}.json").write_text(json.dumps(m, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        if ep_full_id not in reg_eps:
            reg_eps[ep_full_id] = {
                "sha256": sha256_file(mp4_path),
                "platforms": {},
            }

        seq_queue_items.append({
            "id": ep_key,
            "manifest": f"upload_pack/{ep_key}.json",
            "video_url": f"{RELEASE_BASE}{mp4_file}",
            "platforms": ["yt", "fb", "ig", "tt"],
            "mode": "public",
            "schedule_at": "",
            "status": "pending",
        })

    # Rebuild full queue preserving published/partial ep02 (and ep01 if already published!)
    final_done: List[dict] = []
    final_pending: List[dict] = []

    for keep_id in ("ep02", "ep01"):
        it = old_by_id.get(keep_id)
        if not it:
            continue
        if it.get("status") != "pending":
            final_done.append(it)
        else:
            final_pending.append(it)

    for n in range(3, 11):
        eid = f"ep{n:02d}"
        it = old_by_id.get(eid)
        if it and it.get("status") != "pending":
            final_done.append(it)
        elif it:
            final_pending.append(it)

    final_pending.extend(seq_queue_items)

    # Multi-Market 4 videos/day slots (GMT+7): 01:00, 08:00, 12:00, 20:00
    SLOTS = [(1, 0), (8, 0), (12, 0), (20, 0)]
    bkk = timezone(timedelta(hours=7))
    now_bkk = datetime.now(bkk)
    # Start from the first upcoming slot >= 2026-12-27 12:00+07:00
    if final_pending and final_pending[0]["id"] == "ep01" and now_bkk < datetime(2026, 12, 27, 12, 0, tzinfo=bkk):
        day = datetime(2026, 12, 27, tzinfo=bkk)
        slot_idx = 2  # 12:00
    else:
        day = datetime(2026, 12, 27, tzinfo=bkk)
        slot_idx = 3  # 20:00
        while day.replace(hour=SLOTS[slot_idx][0], minute=SLOTS[slot_idx][1]) <= now_bkk + timedelta(minutes=5):
            slot_idx += 1
            if slot_idx >= len(SLOTS):
                slot_idx = 0
                day += timedelta(days=1)

    for it in final_pending:
        hr, mn = SLOTS[slot_idx]
        it["schedule_at"] = day.replace(hour=hr, minute=mn, second=0, microsecond=0).isoformat()
        slot_idx += 1
        if slot_idx >= len(SLOTS):
            slot_idx = 0
            day += timedelta(days=1)

    new_q = {
        "_comment": "Multi-Market 4 videos/day queue (01:00, 08:00, 12:00, 20:00 GMT+7 — TH+US+EU). Sequentially renumbered EP01-EP125.",
        "items": final_done + final_pending,
    }
    QUEUE_PATH.write_text(json.dumps(new_q, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    REG_PATH.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote EP11..EP125 manifests (115 files) | done={len(final_done)} pending={len(final_pending)}")
    print(f"First pending: {final_pending[0]['id']} @ {final_pending[0]['schedule_at']}")
    print(f"Last  pending: {final_pending[-1]['id']} @ {final_pending[-1]['schedule_at']}")
    print(f"Sample mapping: EP11={plan[0]['mp4_file']}, EP12={plan[1]['mp4_file']}, EP16={plan[5]['mp4_file']}, EP32={plan[21]['mp4_file']}, EP36={plan[25]['mp4_file']}, EP125={plan[-1]['mp4_file']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract-and-compress", action="store_true")
    ap.add_argument("--manifests-and-queue", action="store_true")
    args = ap.parse_args()
    if args.extract_and_compress:
        extract_and_compress()
    if args.manifests_and_queue:
        build_manifests_and_queue()

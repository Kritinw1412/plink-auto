"""Cloud/local queue runner for scheduled Anti-Short uploads (works PC-OFF on GitHub Actions).

Key reliability & anti-overlap guarantees:
1. Pre-schedules native platforms (YouTube `publishAt`, Facebook `scheduled_publish_time`)
   up to `--preschedule-hours` ahead so they publish at the exact target time regardless of
   GitHub Actions cron delay.
2. Limits live-publish items (IG/TT or overdue YT/FB) to `--max-per-run` (default: 1) and
   enforces `--min-gap-minutes` (default: 150) cooldown from the last live run so clips never
   pile up back-to-back.
3. Skips any platform already marked `ok: true` in `item["results"]` (on top of the SHA-256
   dedup guard in `published_registry.json`) and merges results instead of overwriting them.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QUEUE = ROOT_DIR / "schedule_queue.json"
UPLOADER = ROOT_DIR / "engine" / "upload_all.py"

NATIVE_SCHEDULE_PLATFORMS = ("yt", "fb")


def parse_dt(iso_str: str) -> datetime:
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def download_video(url: str, dst: Path) -> None:
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def save_queue(queue_path: Path, data: dict) -> None:
    queue_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get_pending_platforms(item: dict) -> List[str]:
    configured = list(item.get("platforms", ["yt", "fb", "ig", "tt"]))
    results = item.get("results") or {}
    return [p for p in configured if not (isinstance(results.get(p), dict) and results[p].get("ok") is True)]


def get_last_live_run(items: List[dict]) -> Optional[datetime]:
    latest: Optional[datetime] = None
    for it in items:
        ran_at = it.get("ran_at")
        if not ran_at:
            continue
        if it.get("status") not in ("done", "partial"):
            continue
        try:
            dt = parse_dt(ran_at)
        except Exception:
            continue
        if latest is None or dt > latest:
            latest = dt
    return latest


def run_uploader(
    manifest_path: Path,
    video_url: Optional[str],
    platforms: List[str],
    mode: str,
    schedule_at: Optional[str],
    dry_run: bool,
) -> Tuple[int, Optional[Dict[str, dict]], Optional[str]]:
    """Invoke upload_all.py for the given platforms. Returns (returncode, parsed_results, error)."""
    if dry_run:
        return 0, {p: {"ok": True, "dry_run": True, "mode": mode, "schedule_at": schedule_at} for p in platforms}, None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["mode"] = mode
    manifest["schedule_at"] = schedule_at
    if video_url:
        manifest["video_url"] = video_url

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        tmp_manifest = tmp_dir / "manifest.json"
        local_video = Path(manifest.get("video", ""))
        if not local_video.exists():
            if not video_url:
                return 1, None, "No local video file and no video_url provided."
            local_video = tmp_dir / "video.mp4"
            print(f"      Downloading {video_url} ...", flush=True)
            download_video(video_url, local_video)
            manifest["video"] = str(local_video)
        tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        cmd = [
            sys.executable, "-u", str(UPLOADER),
            str(tmp_manifest),
            "--platforms", ",".join(platforms),
            "--video-path", str(local_video),
        ]
        if video_url:
            cmd += ["--video-url", video_url]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        print(proc.stdout, flush=True)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, flush=True)

        summary_marker = "=== SUMMARY ==="
        if summary_marker in proc.stdout:
            raw_json = proc.stdout.split(summary_marker, 1)[1].strip()
            try:
                return proc.returncode, json.loads(raw_json), None
            except Exception as exc:
                return proc.returncode, None, f"Failed to parse uploader summary: {exc}"
        return proc.returncode, None, None if proc.returncode == 0 else f"Uploader exited with code {proc.returncode}"


def merge_results(item: dict, new_results: Optional[Dict[str, dict]]) -> Dict[str, dict]:
    merged: Dict[str, dict] = dict(item.get("results") or {})
    if new_results:
        for p, res in new_results.items():
            # Never overwrite a previously succeeded platform result with a failure.
            if isinstance(merged.get(p), dict) and merged[p].get("ok") is True and not res.get("ok"):
                continue
            merged[p] = res
    item["results"] = merged
    return merged


def evaluate_item_status(item: dict) -> str:
    configured = list(item.get("platforms", ["yt", "fb", "ig", "tt"]))
    results = item.get("results") or {}
    ok_count = sum(1 for p in configured if isinstance(results.get(p), dict) and results[p].get("ok") is True)
    if ok_count == len(configured) and len(configured) > 0:
        return "done"
    if ok_count > 0:
        return "partial"
    return "error"


def run_queue(
    queue_path: Path,
    dry_run: bool = False,
    max_per_run: int = 1,
    min_gap_minutes: int = 150,
    preschedule_hours: int = 48,
    min_preschedule_lead_minutes: int = 15,
    max_preschedule_per_run: int = 4,
    now_override: Optional[datetime] = None,
) -> int:
    data = json.loads(queue_path.read_text(encoding="utf-8"))
    items = data.get("items", [])
    now = (now_override or datetime.now(timezone.utc)).astimezone(timezone.utc)
    print(
        f"=== QUEUE RUN @ {format_utc(now)} | {len(items)} item(s) | "
        f"max_per_run={max_per_run} min_gap={min_gap_minutes}m preschedule={preschedule_hours}h ===",
        flush=True,
    )

    last_live = get_last_live_run(items)
    cooldown_until: Optional[datetime] = None
    if last_live and min_gap_minutes > 0:
        candidate = last_live + timedelta(minutes=min_gap_minutes)
        if now < candidate:
            cooldown_until = candidate
            print(
                f"[COOLDOWN] Last live upload was at {format_utc(last_live)}; "
                f"next live upload allowed at {format_utc(cooldown_until)}.",
                flush=True,
            )

    live_count = 0
    preschedule_count = 0
    changed = False

    # Sort pending items chronologically so oldest due items always go first.
    pending_items = [it for it in items if it.get("status") == "pending" and it.get("schedule_at")]
    pending_items.sort(key=lambda it: parse_dt(it["schedule_at"]))

    # Pass 1: Live-publish due items (strictly capped + cooldown protected).
    for item in pending_items:
        item_id = item.get("id", "unknown")
        sched_str = item["schedule_at"]
        sched_dt = parse_dt(sched_str)
        if now < sched_dt:
            continue

        remaining = get_pending_platforms(item)
        if not remaining:
            item["status"] = "done"
            changed = True
            if not dry_run:
                save_queue(queue_path, data)
            print(f"[SKIP] {item_id}: all platforms already succeeded -> marked done.", flush=True)
            continue

        if cooldown_until is not None:
            print(
                f"[WAIT-COOLDOWN] {item_id}: due at {sched_str}, waiting until {format_utc(cooldown_until)}",
                flush=True,
            )
            continue

        if live_count >= max_per_run:
            print(
                f"[DEFER] {item_id}: due at {sched_str}, deferred (max_per_run={max_per_run} reached).",
                flush=True,
            )
            continue

        live_count += 1
        manifest_path = ROOT_DIR / item["manifest"]
        mode = item.get("mode", "public")
        video_url = item.get("video_url")
        print(
            f"\n[DUE] {item_id} -> platforms={','.join(remaining)} | mode={mode} | manifest={manifest_path.name}",
            flush=True,
        )
        if dry_run:
            print(f"      (dry-run) would live-upload {item_id} to {remaining} (url={video_url})")
            continue

        rc, parsed, err = run_uploader(
            manifest_path=manifest_path,
            video_url=video_url,
            platforms=remaining,
            mode=mode,
            schedule_at=None,  # Publish immediately once due!
            dry_run=False,
        )
        if err and not parsed:
            item["status"] = "error"
            item["last_error"] = err
        else:
            merge_results(item, parsed)
            item["status"] = evaluate_item_status(item) if parsed is not None else ("done" if rc == 0 else "error")

        item["ran_at"] = format_utc(now)
        changed = True
        save_queue(queue_path, data)

    # Pass 2: Pre-schedule future YT/FB items within the preschedule window.
    if preschedule_hours > 0 and max_preschedule_per_run > 0:
        min_lead_dt = now + timedelta(minutes=min_preschedule_lead_minutes)
        max_ahead_dt = now + timedelta(hours=preschedule_hours)
        for item in pending_items:
            if item.get("status") != "pending":
                continue
            item_id = item.get("id", "unknown")
            sched_str = item["schedule_at"]
            sched_dt = parse_dt(sched_str)
            if sched_dt <= now:
                continue
            if sched_dt < min_lead_dt:
                print(
                    f"[WAIT] {item_id}: due soon at {sched_str} (< {min_preschedule_lead_minutes}m lead for native schedule).",
                    flush=True,
                )
                continue
            if sched_dt > max_ahead_dt:
                print(f"[WAIT] {item_id}: due at {sched_str}", flush=True)
                continue

            remaining = get_pending_platforms(item)
            pre_platforms = [p for p in remaining if p in NATIVE_SCHEDULE_PLATFORMS]
            if not pre_platforms:
                print(f"[WAIT-IG/TT] {item_id}: native platforms already scheduled; waiting for {sched_str}", flush=True)
                continue

            if preschedule_count >= max_preschedule_per_run:
                print(f"[WAIT] {item_id}: preschedule limit ({max_preschedule_per_run}) reached.", flush=True)
                continue

            preschedule_count += 1
            manifest_path = ROOT_DIR / item["manifest"]
            video_url = item.get("video_url")
            print(
                f"\n[PRESCHEDULE] {item_id} -> platforms={','.join(pre_platforms)} | schedule_at={sched_str}",
                flush=True,
            )
            if dry_run:
                print(f"      (dry-run) would pre-schedule {item_id} on {pre_platforms} for {sched_str}")
                continue

            rc, parsed, err = run_uploader(
                manifest_path=manifest_path,
                video_url=video_url,
                platforms=pre_platforms,
                mode="schedule",
                schedule_at=sched_str,
                dry_run=False,
            )
            if parsed:
                merge_results(item, parsed)
                item["prescheduled_at"] = format_utc(now)
                # Mark done only if ALL configured platforms have succeeded (e.g., no IG/TT left).
                if not get_pending_platforms(item):
                    item["status"] = "done"
                changed = True
                save_queue(queue_path, data)
            elif err:
                print(f"      [WARN] preschedule failed for {item_id}: {err}", file=sys.stderr, flush=True)

    if changed and not dry_run:
        print(f"\nUpdated {queue_path}", flush=True)

    print(f"Queue finished (live={live_count}, prescheduled={preschedule_count}).", flush=True)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scheduled Anti-Short upload queue")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE, help="Path to schedule_queue.json")
    parser.add_argument("--dry-run", action="store_true", help="Inspect due/preschedule items without uploading")
    parser.add_argument("--max-per-run", type=int, default=1, help="Max live-publish items per run (default: 1)")
    parser.add_argument("--min-gap-minutes", type=int, default=150, help="Min minutes between live uploads (default: 150)")
    parser.add_argument("--preschedule-hours", type=int, default=48, help="Hours ahead to pre-schedule YT/FB (default: 48)")
    parser.add_argument(
        "--min-preschedule-lead-minutes",
        type=int,
        default=15,
        help="Minimum lead time in minutes required for native YT/FB scheduling (default: 15)",
    )
    parser.add_argument(
        "--max-preschedule-per-run",
        type=int,
        default=4,
        help="Max upcoming items to pre-schedule YT/FB per run (default: 4)",
    )
    args = parser.parse_args()
    sys.exit(
        run_queue(
            args.queue,
            dry_run=args.dry_run,
            max_per_run=args.max_per_run,
            min_gap_minutes=args.min_gap_minutes,
            preschedule_hours=args.preschedule_hours,
            min_preschedule_lead_minutes=args.min_preschedule_lead_minutes,
            max_preschedule_per_run=args.max_preschedule_per_run,
        )
    )


if __name__ == "__main__":
    main()

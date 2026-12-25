"""Cloud/local queue runner for scheduled Anti-Short uploads (works PC-OFF on GitHub Actions)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_QUEUE = ROOT_DIR / "schedule_queue.json"
UPLOADER = ROOT_DIR / "engine" / "upload_all.py"


def parse_dt(iso_str: str) -> datetime:
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def download_video(url: str, dst: Path) -> None:
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def run_queue(queue_path: Path, dry_run: bool = False) -> int:
    data = json.loads(queue_path.read_text(encoding="utf-8"))
    items = data.get("items", [])
    now = datetime.now(timezone.utc)
    print(f"=== QUEUE RUN @ {now.strftime('%Y-%m-%dT%H:%M:%SZ')} | {len(items)} item(s) ===", flush=True)

    changed = False
    due_count = 0

    for item in items:
        if item.get("status") != "pending":
            continue
        sched_str = item.get("schedule_at")
        if not sched_str:
            print(f"[SKIP] {item.get('id')}: missing schedule_at")
            continue
        sched_dt = parse_dt(sched_str)
        if now < sched_dt:
            print(f"[WAIT] {item.get('id')}: due at {sched_str}")
            continue

        due_count += 1
        item_id = item.get("id", "unknown")
        manifest_path = ROOT_DIR / item["manifest"]
        platforms = ",".join(item.get("platforms", ["yt", "fb", "ig", "tt"]))
        video_url = item.get("video_url")

        print(f"\n[DUE] {item_id} -> platforms={platforms} | manifest={manifest_path.name}", flush=True)
        if dry_run:
            print(f"      (dry-run) would upload mode={item.get('mode', 'draft')} url={video_url}")
            continue

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if item.get("mode"):
            manifest["mode"] = item["mode"]
        # Do not pass past schedule_at down to YT/FB APIs — publish immediately once due!
        manifest["schedule_at"] = None
        if video_url:
            manifest["video_url"] = video_url

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir = Path(tmpdir)
            tmp_manifest = tmp_dir / "manifest.json"
            local_video = Path(manifest.get("video", ""))
            if not local_video.exists():
                if not video_url:
                    item["status"] = "error"
                    item["last_error"] = "No local video file and no video_url provided."
                    changed = True
                    continue
                local_video = tmp_dir / "video.mp4"
                print(f"      Downloading {video_url} ...", flush=True)
                download_video(video_url, local_video)
                manifest["video"] = str(local_video)
            tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

            cmd = [
                sys.executable, "-u", str(UPLOADER),
                str(tmp_manifest),
                "--platforms", platforms,
                "--video-path", str(local_video),
            ]
            if video_url:
                cmd += ["--video-url", video_url]

            proc = subprocess.run(cmd, capture_output=True, text=True)
            print(proc.stdout, flush=True)
            if proc.stderr:
                print(proc.stderr, file=sys.stderr, flush=True)

            # Parse summary JSON from stdout if present
            summary_marker = "=== SUMMARY ==="
            if summary_marker in proc.stdout:
                raw_json = proc.stdout.split(summary_marker, 1)[1].strip()
                try:
                    results = json.loads(raw_json)
                    item["results"] = results
                    ok_all = all(v.get("ok") for v in results.values()) and len(results) > 0
                    ok_any = any(v.get("ok") for v in results.values())
                    item["status"] = "done" if ok_all else ("partial" if ok_any else "error")
                except Exception:
                    item["status"] = "error"
            else:
                item["status"] = "done" if proc.returncode == 0 else "error"

            item["ran_at"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            changed = True

    if changed and not dry_run:
        queue_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {queue_path}", flush=True)

    print(f"Queue finished ({due_count} due item(s)).")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run scheduled Anti-Short upload queue")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE, help="Path to schedule_queue.json")
    parser.add_argument("--dry-run", action="store_true", help="Inspect due items without uploading")
    args = parser.parse_args()
    sys.exit(run_queue(args.queue, dry_run=args.dry_run))


if __name__ == "__main__":
    main()

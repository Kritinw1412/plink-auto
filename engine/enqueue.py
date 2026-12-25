"""Add a scheduled episode to schedule_queue.json (optionally uploading MP4 to GitHub Release 'videos' & pushing).

Usage:
  python engine/enqueue.py upload_pack/ep02.json --at "2026-12-26T18:00:00+07:00" --platforms yt,fb,ig,tt --mode draft --push
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
QUEUE_PATH = ROOT_DIR / "schedule_queue.json"
RELEASE_TAG = "videos"


def ensure_release_and_upload(video_path: Path, tag: str = RELEASE_TAG) -> str:
    if not shutil.which("gh"):
        raise RuntimeError("`gh` CLI not found; pass --video-url explicitly or install GitHub CLI.")
    # Ensure release exists (create if missing)
    view = subprocess.run(["gh", "release", "view", tag], cwd=str(ROOT_DIR), capture_output=True, text=True)
    if view.returncode != 0:
        subprocess.check_call(
            ["gh", "release", "create", tag, "--title", "Plink Videos", "--notes", "Rendered MP4 assets for scheduled publishing."],
            cwd=str(ROOT_DIR),
        )
    # Upload/overwrite asset
    subprocess.check_call(
        ["gh", "release", "upload", tag, str(video_path), "--clobber"],
        cwd=str(ROOT_DIR),
    )
    repo_slug = subprocess.check_output(
        ["gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"],
        cwd=str(ROOT_DIR),
        text=True,
    ).strip()
    return f"https://github.com/{repo_slug}/releases/download/{tag}/{video_path.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Queue a rendered Anti-Short episode for cloud auto-publishing")
    parser.add_argument("manifest", type=Path, help="Episode manifest JSON (e.g. upload_pack/ep02.json)")
    parser.add_argument("--at", required=True, help="ISO timestamp e.g. 2026-12-26T18:00:00+07:00")
    parser.add_argument("--platforms", default="yt,fb,ig,tt", help="Comma-separated: yt,fb,ig,tt")
    parser.add_argument("--mode", default="draft", choices=["draft", "public"], help="Publish mode")
    parser.add_argument("--video-url", default=None, help="Existing public HTTPS URL (skips gh release upload)")
    parser.add_argument("--tag", default=RELEASE_TAG, help="GitHub Release tag (default: videos)")
    parser.add_argument("--push", action="store_true", help="Commit & push schedule_queue.json to trigger cloud queue")
    parser.add_argument("--id", dest="item_id", default=None, help="Custom queue item ID")
    args = parser.parse_args()

    manifest_abs = args.manifest.resolve()
    manifest = json.loads(manifest_abs.read_text(encoding="utf-8"))
    video_path = Path(manifest["video"])
    video_url = args.video_url

    if not video_url and video_path.exists():
        print(f"Uploading {video_path.name} to GitHub Release '{args.tag}' ...", flush=True)
        video_url = ensure_release_and_upload(video_path, tag=args.tag)
        print(f"Uploaded -> {video_url}", flush=True)

    rel_manifest = manifest_abs.relative_to(ROOT_DIR).as_posix()
    item_id = args.item_id or f"{manifest.get('episode', manifest_abs.stem)}_{args.at[:10]}"
    platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]

    queue = json.loads(QUEUE_PATH.read_text(encoding="utf-8")) if QUEUE_PATH.exists() else {"items": []}
    items = queue.setdefault("items", [])
    entry = {
        "id": item_id,
        "manifest": rel_manifest,
        "video_url": video_url,
        "platforms": platforms,
        "mode": args.mode,
        "schedule_at": args.at,
        "status": "pending",
    }
    items.append(entry)
    QUEUE_PATH.write_text(json.dumps(queue, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Queued '{item_id}' @ {args.at} -> {platforms} ({args.mode})")

    if args.push:
        subprocess.check_call(["git", "add", "schedule_queue.json"], cwd=str(ROOT_DIR))
        subprocess.check_call(["git", "commit", "-m", f"queue: schedule {item_id} @ {args.at}"], cwd=str(ROOT_DIR))
        subprocess.check_call(["git", "push"], cwd=str(ROOT_DIR))
        print("Pushed schedule_queue.json to GitHub.")


if __name__ == "__main__":
    main()

"""Official-API 1-command uploader for YouTube Shorts, Facebook Reels, Instagram Reels, and TikTok.

Usage:
  python engine/upload_all.py upload_pack/ep01.json --dry-run
  python engine/upload_all.py upload_pack/ep01.json --platforms yt,fb,ig,tt

Credentials are loaded strictly from `e:\\Anti-short\\.env` (never hardcoded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ENV = ROOT_DIR / ".env"
REGISTRY_PATH = ROOT_DIR / "published_registry.json"
ALL_PLATFORMS = ("yt", "fb", "ig", "tt")
META_API_VERSION = os.environ.get("META_GRAPH_VERSION", "v27.0")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_registry(path: Path = REGISTRY_PATH) -> dict:
    if not path.exists():
        return {"episodes": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(reg: dict, path: Path = REGISTRY_PATH) -> None:
    path.write_text(json.dumps(reg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def find_existing_upload(reg: dict, episode_id: str, video_sha: str, platform: str) -> Tuple[str, dict] | None:
    episodes = reg.get("episodes", {})
    ep_entry = episodes.get(episode_id)
    if ep_entry:
        p_info = ep_entry.get("platforms", {}).get(platform)
        if p_info:
            return episode_id, p_info
    for ep_id, ep_data in episodes.items():
        p_info = ep_data.get("platforms", {}).get(platform)
        if not p_info:
            continue
        if ep_data.get("sha256") == video_sha or p_info.get("sha256") == video_sha:
            return ep_id, p_info
    return None


def record_upload(
    reg: dict,
    episode_id: str,
    video_path: Path,
    video_sha: str,
    platform: str,
    res: dict,
    path: Path = REGISTRY_PATH,
) -> None:
    episodes = reg.setdefault("episodes", {})
    try:
        rel_video = video_path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        rel_video = video_path.name
    ep_entry = episodes.setdefault(
        episode_id,
        {"video": rel_video, "sha256": video_sha, "platforms": {}},
    )
    ep_entry.setdefault("video", rel_video)
    ep_entry["sha256"] = video_sha

    rec_id = res.get("video_id") or res.get("media_id") or res.get("container_id") or res.get("publish_id")
    state = res.get("state") or res.get("status") or res.get("mode") or "uploaded"
    entry: dict = {
        "state": state,
        "id": rec_id,
        "url": res.get("url"),
        "sha256": video_sha,
        "uploaded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    post_id = None
    if isinstance(res.get("response"), dict):
        post_id = res["response"].get("post_id")
    if post_id:
        entry["post_id"] = post_id
    ep_entry.setdefault("platforms", {})[platform] = entry
    save_registry(reg, path)


def print_status_table(reg: dict) -> None:
    episodes = reg.get("episodes", {})
    if not episodes:
        print("No episodes recorded in published_registry.json")
        return
    headers = ["Episode", "YT", "FB", "IG", "TT"]
    rows: List[List[str]] = []
    for ep_id in sorted(episodes.keys()):
        plats = episodes[ep_id].get("platforms", {})
        row = [ep_id]
        for p in ALL_PLATFORMS:
            info = plats.get(p)
            if not info:
                row.append("-")
            else:
                row.append(str(info.get("state") or "uploaded"))
        rows.append(row)
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    sep = "-+-".join("-" * w for w in widths)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(*r))


def load_dotenv(path: Path) -> Dict[str, str]:
    env: Dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def get_env(env_map: Dict[str, str], key: str, default: str = "") -> str:
    return os.environ.get(key) or env_map.get(key) or default


def probe_video(video_path: Path) -> Tuple[int, int, float, str, str, int]:
    """Return (width, height, duration_sec, vcodec, acodec, size_bytes)."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(video_path)],
        text=True,
    )
    info = json.loads(out)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    aus = [s for s in info["streams"] if s["codec_type"] == "audio"]
    w, h = int(vs["width"]), int(vs["height"])
    dur = float(vs.get("duration") or info["format"]["duration"])
    vcodec = str(vs.get("codec_name", ""))
    acodec = str(aus[0].get("codec_name", "")) if aus else "none"
    size_bytes = video_path.stat().st_size
    return w, h, dur, vcodec, acodec, size_bytes


def parse_schedule_iso(schedule_str: str | None) -> Tuple[str | None, int | None]:
    """Return (rfc3339_utc, unix_ts) or (None, None)."""
    if not schedule_str:
        return None, None
    dt = datetime.fromisoformat(schedule_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt_utc = dt.astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), int(dt_utc.timestamp())


# ---------------------------------------------------------------------------
# 1. YouTube Shorts (Data API v3 OAuth2 resumable upload)
# ---------------------------------------------------------------------------
def sanitize_youtube_text(text: str) -> str:
    """YouTube Data API rejects '<' and '>' in snippet titles/descriptions."""
    return (
        text.replace("->", "→")
        .replace("<-", "←")
        .replace("<", "‹")
        .replace(">", "›")
    )


def upload_youtube(manifest: dict, video_path: Path, env_map: Dict[str, str]) -> dict:
    try:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload
    except ImportError as exc:
        raise RuntimeError(
            "Missing YouTube deps. Run: pip install google-api-python-client google-auth-oauthlib google-auth-httplib2"
        ) from exc

    scopes = ["https://www.googleapis.com/auth/youtube.upload"]
    secrets_path = Path(get_env(env_map, "YT_CLIENT_SECRETS", str(ROOT_DIR / "secrets" / "yt_client_secrets.json")))
    token_path = Path(get_env(env_map, "YT_TOKEN_FILE", str(ROOT_DIR / "secrets" / "yt_token.json")))

    if not secrets_path.exists():
        raise RuntimeError(f"YT_CLIENT_SECRETS not found: {secrets_path}")

    creds = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), scopes)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(str(secrets_path), scopes)
            creds = flow.run_local_server(port=0)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(creds.to_json(), encoding="utf-8")

    yt = build("youtube", "v3", credentials=creds)
    yt_cfg = manifest.get("youtube", {})
    sched_iso, _ = parse_schedule_iso(manifest.get("schedule_at"))
    mode = manifest.get("mode", "draft")  # draft | public | schedule

    status_body: dict = {"selfDeclaredMadeForKids": False}
    if mode == "schedule" and sched_iso:
        status_body["privacyStatus"] = "private"
        status_body["publishAt"] = sched_iso
    elif mode == "public":
        status_body["privacyStatus"] = "public"
    else:
        status_body["privacyStatus"] = "private"

    body = {
        "snippet": {
            "title": sanitize_youtube_text(yt_cfg["title"])[:100],
            "description": sanitize_youtube_text(yt_cfg["description"]),
            "tags": yt_cfg.get("tags", []),
            "categoryId": str(yt_cfg.get("category_id", "24")),
        },
        "status": status_body,
    }
    media = MediaFileUpload(str(video_path), chunksize=8 * 1024 * 1024, resumable=True, mimetype="video/mp4")
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            print(f"    [YT] Upload {int(status.progress() * 100)}%", flush=True)
    video_id = resp["id"]
    # Auto-generate and attach Plink pattern thumbnail (non-fatal if channel lacks custom thumbnail access)
    try:
        import tempfile
        engine_dir = str(Path(__file__).resolve().parent)
        if engine_dir not in sys.path:
            sys.path.insert(0, engine_dir)
        from make_thumbnail import generate_thumbnail
        with tempfile.TemporaryDirectory() as tmpdir:
            thumb_path = generate_thumbnail(manifest, video_path, Path(tmpdir) / "cover.jpg")
            yt.thumbnails().set(videoId=video_id, media_body=MediaFileUpload(str(thumb_path), mimetype="image/jpeg")).execute()
        print("    [YT] Thumbnail uploaded automatically.", flush=True)
    except Exception as exc:
        print(f"    [YT] WARN: thumbnail skipped ({exc})", flush=True)
    out = {"video_id": video_id, "url": f"https://youtube.com/shorts/{video_id}", "status": status_body["privacyStatus"]}
    if "publishAt" in status_body:
        out["publishAt"] = status_body["publishAt"]
    return out


# ---------------------------------------------------------------------------
# 2. Facebook Reels (Meta Graph API 3-step upload)
# ---------------------------------------------------------------------------
def upload_facebook(manifest: dict, video_path: Path, env_map: Dict[str, str]) -> dict:
    page_id = get_env(env_map, "META_PAGE_ID")
    token = get_env(env_map, "META_ACCESS_TOKEN")
    if not page_id or not token:
        raise RuntimeError("Missing META_PAGE_ID or META_ACCESS_TOKEN in .env")

    base = f"https://graph.facebook.com/{META_API_VERSION}/{page_id}/video_reels"
    # Step 1: start upload session
    r1 = requests.post(base, data={"upload_phase": "start", "access_token": token}, timeout=30)
    r1.raise_for_status()
    j1 = r1.json()
    video_id = j1["video_id"]
    upload_url = j1["upload_url"]

    # Step 2: upload binary
    size = video_path.stat().st_size
    with open(video_path, "rb") as f:
        r2 = requests.post(
            upload_url,
            headers={
                "Authorization": f"OAuth {token}",
                "offset": "0",
                "file_size": str(size),
            },
            data=f,
            timeout=300,
        )
    r2.raise_for_status()

    # Step 3: finish & set state
    fb_cfg = manifest.get("facebook", {})
    _, sched_ts = parse_schedule_iso(manifest.get("schedule_at"))
    mode = manifest.get("mode", "draft")
    finish_data = {
        "upload_phase": "finish",
        "video_id": video_id,
        "description": fb_cfg.get("caption", ""),
        "access_token": token,
    }
    if mode == "schedule" and sched_ts:
        finish_data["video_state"] = "SCHEDULED"
        finish_data["scheduled_publish_time"] = str(sched_ts)
    elif mode == "public":
        finish_data["video_state"] = "PUBLISHED"
    else:
        finish_data["video_state"] = "DRAFT"

    r3 = requests.post(base, data=finish_data, timeout=60)
    r3.raise_for_status()
    return {"video_id": video_id, "state": finish_data["video_state"], "response": r3.json()}


# ---------------------------------------------------------------------------
# 3. Instagram Reels (Graph API resumable container upload)
# ---------------------------------------------------------------------------
def upsert_env(path: Path, updates: Dict[str, str]) -> None:
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    seen = set()
    new_lines = []
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k = s.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                seen.add(k)
                continue
        new_lines.append(line)
    for k, v in updates.items():
        if k not in seen:
            new_lines.append(f"{k}={v}")
    path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def refresh_tiktok_token(env_map: Dict[str, str], env_path: Path | None = None) -> str:
    """Refresh TIKTOK_ACCESS_TOKEN using TIKTOK_REFRESH_TOKEN if credentials are available."""
    client_key = get_env(env_map, "TIKTOK_CLIENT_KEY")
    client_secret = get_env(env_map, "TIKTOK_CLIENT_SECRET")
    refresh_token = get_env(env_map, "TIKTOK_REFRESH_TOKEN")
    if not (client_key and client_secret and refresh_token):
        return get_env(env_map, "TIKTOK_ACCESS_TOKEN")

    resp = requests.post(
        "https://open.tiktokapis.com/v2/oauth/token/",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        data={
            "client_key": client_key,
            "client_secret": client_secret,
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
        timeout=30,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"TikTok token refresh failed ({resp.status_code}): {resp.text}")
    data = resp.json()
    new_access = data.get("access_token") or data.get("data", {}).get("access_token")
    new_refresh = data.get("refresh_token") or data.get("data", {}).get("refresh_token")
    if not new_access:
        raise RuntimeError(f"TikTok token refresh returned no access_token: {data}")
    env_map["TIKTOK_ACCESS_TOKEN"] = new_access
    updates = {"TIKTOK_ACCESS_TOKEN": new_access}
    if new_refresh:
        env_map["TIKTOK_REFRESH_TOKEN"] = new_refresh
        updates["TIKTOK_REFRESH_TOKEN"] = new_refresh
    if env_path and env_path.exists():
        upsert_env(env_path, updates)
    print("    [TT] Access token refreshed automatically.", flush=True)
    return new_access


def upload_instagram(manifest: dict, video_path: Path, env_map: Dict[str, str]) -> dict:
    import tempfile

    ig_id = get_env(env_map, "META_IG_USER_ID")
    token = get_env(env_map, "META_ACCESS_TOKEN")
    if not ig_id or not token:
        raise RuntimeError("Missing META_IG_USER_ID or META_ACCESS_TOKEN in .env")

    ig_cfg = manifest.get("instagram", {})
    video_url = manifest.get("video_url") or ig_cfg.get("video_url")
    cover_url = manifest.get("cover_url") or ig_cfg.get("cover_url")
    thumb_offset_ms = None
    try:
        tpl_pct = 0.88
        tpl_p = ROOT_DIR / "thumbnail_template.json"
        if tpl_p.exists():
            tpl_pct = float(json.loads(tpl_p.read_text(encoding="utf-8")).get("frame_pct", 0.88))
        _, _, dur_s, _, _, _ = probe_video(video_path)
        thumb_offset_ms = max(0, int(dur_s * tpl_pct * 1000))
    except Exception:
        thumb_offset_ms = None

    if video_url:
        # Preferred reliable IG Graph API flow using a public HTTPS video_url (e.g. GitHub Release asset)
        ig_payload = {
            "media_type": "REELS",
            "video_url": video_url,
            "caption": ig_cfg.get("caption", ""),
            "share_to_feed": "true",
            "access_token": token,
        }
        if cover_url:
            ig_payload["cover_url"] = cover_url
        elif thumb_offset_ms is not None:
            ig_payload["thumb_offset"] = str(thumb_offset_ms)
        r1 = requests.post(
            f"https://graph.facebook.com/{META_API_VERSION}/{ig_id}/media",
            data=ig_payload,
            timeout=30,
        )
        if r1.status_code >= 400:
            raise RuntimeError(f"IG video_url container create failed ({r1.status_code}): {r1.text}")
        container_id = r1.json()["id"]
        print(f"    [IG] Created container {container_id} via video_url -> waiting for processing...", flush=True)
    else:
        # Fallback: resumable rupload binary transfer
        r1 = requests.post(
            f"https://graph.facebook.com/{META_API_VERSION}/{ig_id}/media",
            data={
                "media_type": "REELS",
                "upload_type": "resumable",
                "caption": ig_cfg.get("caption", ""),
                "share_to_feed": "true",
                "access_token": token,
            },
            timeout=30,
        )
        if r1.status_code >= 400:
            raise RuntimeError(f"IG container create failed ({r1.status_code}): {r1.text}")
        j1 = r1.json()
        container_id = j1["id"]
        rupload_url = j1.get("uri") or f"https://rupload.facebook.com/ig-api-upload/{META_API_VERSION}/{container_id}"

        with tempfile.TemporaryDirectory() as tmpdir:
            ig_mp4 = Path(tmpdir) / "ig_reel.mp4"
            subprocess.check_call(
                [
                    "ffmpeg", "-y", "-loglevel", "error",
                    "-i", str(video_path),
                    "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
                    "-pix_fmt", "yuv420p", "-r", "30",
                    "-b:v", "4000k", "-maxrate", "4500k", "-bufsize", "8000k",
                    "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
                    "-movflags", "+faststart",
                    str(ig_mp4),
                ]
            )
            size = ig_mp4.stat().st_size
            print(f"    [IG] Encoded compliant MP4 ({size / 1e6:.2f} MB) -> uploading...", flush=True)
            with open(ig_mp4, "rb") as f:
                r2 = requests.post(
                    rupload_url,
                    headers={
                        "Authorization": f"OAuth {token}",
                        "Content-Type": "application/octet-stream",
                        "offset": "0",
                        "file_size": str(size),
                    },
                    data=f,
                    timeout=300,
                )
        if r2.status_code >= 400:
            raise RuntimeError(f"IG binary upload failed ({r2.status_code}): {r2.text}")

    # Step 3: poll container processing status
    for _ in range(30):
        rp = requests.get(
            f"https://graph.facebook.com/{META_API_VERSION}/{container_id}",
            params={"fields": "status_code,status", "access_token": token},
            timeout=30,
        )
        rp.raise_for_status()
        st = rp.json().get("status_code")
        if st == "FINISHED":
            break
        if st == "ERROR":
            raise RuntimeError(f"IG processing error: {rp.json()}")
        time.sleep(5)
    else:
        raise RuntimeError(f"IG container {container_id} timed out waiting for FINISHED")

    # Note: IG Graph API publishes immediately when mode == public (otherwise leave container ready).
    if manifest.get("mode", "draft") == "public":
        r3 = requests.post(
            f"https://graph.facebook.com/{META_API_VERSION}/{ig_id}/media_publish",
            data={"creation_id": container_id, "access_token": token},
            timeout=30,
        )
        r3.raise_for_status()
        return {"media_id": r3.json().get("id"), "state": "PUBLISHED"}
    return {"container_id": container_id, "state": "READY_CONTAINER_NOT_PUBLISHED"}


# ---------------------------------------------------------------------------
# 4. TikTok (Content Posting API v2 — FILE_UPLOAD chunked)
# ---------------------------------------------------------------------------
def upload_tiktok(manifest: dict, video_path: Path, env_map: Dict[str, str], env_path: Path | None = None) -> dict:
    # Auto-refresh token if refresh credentials exist (expires every 2h)
    token = get_env(env_map, "TIKTOK_ACCESS_TOKEN")
    if get_env(env_map, "TIKTOK_REFRESH_TOKEN") and get_env(env_map, "TIKTOK_CLIENT_KEY") and get_env(env_map, "TIKTOK_CLIENT_SECRET"):
        try:
            token = refresh_tiktok_token(env_map, env_path)
        except Exception as exc:
            print(f"    [TT] WARN: token refresh skipped ({exc}); using current token.", flush=True)
    if not token:
        raise RuntimeError("Missing TIKTOK_ACCESS_TOKEN in .env")

    tt_cfg = manifest.get("tiktok", {})
    size = video_path.stat().st_size
    chunk_size = 10 * 1024 * 1024
    if size <= chunk_size:
        chunk_size = size
    # TikTok requires floor(video_size / chunk_size) where the final chunk carries the remainder bytes.
    total_chunks = max(1, size // chunk_size)
    mode = manifest.get("mode", "draft")

    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8"}
    inbox_url = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
    inbox_payload = {
        "source_info": {
            "source": "FILE_UPLOAD",
            "video_size": size,
            "chunk_size": chunk_size,
            "total_chunk_count": total_chunks,
        }
    }
    actual_mode = "INBOX_DRAFT"
    if mode == "public":
        direct_url = "https://open.tiktokapis.com/v2/post/publish/video/init/"
        direct_payload = {
            "post_info": {
                "title": tt_cfg.get("caption", "")[:2200],
                "privacy_level": tt_cfg.get("privacy_level", "SELF_ONLY"),
                "disable_duet": False,
                "disable_comment": False,
                "disable_stitch": False,
            },
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": size,
                "chunk_size": chunk_size,
                "total_chunk_count": total_chunks,
            },
        }
        r1 = requests.post(direct_url, headers=headers, json=direct_payload, timeout=30)
        if r1.status_code >= 400:
            print(
                f"    [TT] WARN: direct public init rejected ({r1.status_code}); falling back to INBOX_DRAFT.",
                flush=True,
            )
            r1 = requests.post(inbox_url, headers=headers, json=inbox_payload, timeout=30)
            actual_mode = "INBOX_DRAFT"
        else:
            actual_mode = "DIRECT"
    else:
        # Draft upload goes to creator's TikTok inbox so you review before posting
        r1 = requests.post(inbox_url, headers=headers, json=inbox_payload, timeout=30)
        actual_mode = "INBOX_DRAFT"

    if r1.status_code >= 400:
        raise RuntimeError(f"TikTok init failed ({r1.status_code}): {r1.text}")
    data = r1.json().get("data", {})
    publish_id = data["publish_id"]
    upload_url = data["upload_url"]

    with open(video_path, "rb") as f:
        for i in range(total_chunks):
            start = i * chunk_size
            chunk = f.read() if i == total_chunks - 1 else f.read(chunk_size)
            end = start + len(chunk) - 1
            ru = requests.put(
                upload_url,
                headers={
                    "Content-Range": f"bytes {start}-{end}/{size}",
                    "Content-Type": "video/mp4",
                },
                data=chunk,
                timeout=300,
            )
            if ru.status_code >= 400:
                raise RuntimeError(f"TikTok chunk {i + 1} failed ({ru.status_code}): {ru.text}")
            print(f"    [TT] Chunk {i + 1}/{total_chunks} uploaded ({len(chunk) / 1e6:.2f} MB)", flush=True)

    return {"publish_id": publish_id, "mode": actual_mode}


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload Anti-Short video via official APIs (YT, FB, IG, TT)")
    parser.add_argument("manifest", nargs="?", type=Path, help="Path to episode upload manifest JSON")
    parser.add_argument("--platforms", default="yt,fb,ig,tt", help="Comma-separated: yt,fb,ig,tt")
    parser.add_argument("--env", type=Path, default=DEFAULT_ENV, help="Path to .env credentials file")
    parser.add_argument("--video-url", type=str, default=None, help="Public HTTPS URL for IG video_url mode")
    parser.add_argument("--video-path", type=Path, default=None, help="Override local video file path")
    parser.add_argument("--status", action="store_true", help="Print published status matrix and exit")
    parser.add_argument("--force", action="store_true", help="Bypass anti-duplicate registry guard")
    parser.add_argument("--dry-run", action="store_true", help="Validate video, payloads & .env without uploading")
    args = parser.parse_args()

    reg = load_registry()
    if args.status:
        print_status_table(reg)
        return

    if not args.manifest:
        parser.error("the following arguments are required: manifest (unless --status is used)")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.video_url:
        manifest["video_url"] = args.video_url
    video_path = args.video_path if args.video_path else Path(manifest["video"])
    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    episode_id = manifest.get("episode") or video_path.stem
    video_sha = file_sha256(video_path)

    w, h, dur, vcodec, acodec, size_b = probe_video(video_path)
    print(f"=== VIDEO CHECK: {video_path.name} ({episode_id}) ===")
    print(f"Spec     : {w}x{h} | {dur:.2f}s | {vcodec}/{acodec} | {size_b / 1e6:.2f} MB")
    print(f"SHA-256  : {video_sha[:16]}...")
    ok_spec = (w == 1080 and h == 1920 and dur >= 62.0 and dur <= 180.0 and vcodec == "h264" and acodec == "aac")
    print(f"Monetize : {'PASS' if ok_spec else 'CHECK WARN'} (9:16, 62-180s, H.264/AAC)")

    env_map = load_dotenv(args.env)
    platforms = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    print(f"Mode     : {manifest.get('mode', 'draft')} | Schedule: {manifest.get('schedule_at') or 'none'}")
    print(f"Targets  : {', '.join(platforms)} | Force: {args.force}")

    key_checks = {
        "yt": ["YT_CLIENT_SECRETS"],
        "fb": ["META_PAGE_ID", "META_ACCESS_TOKEN"],
        "ig": ["META_IG_USER_ID", "META_ACCESS_TOKEN"],
        "tt": ["TIKTOK_ACCESS_TOKEN"],
    }

    if args.dry_run:
        print("\n=== DRY RUN PAYLOAD & ENV CHECK ===")
        for p in platforms:
            existing = None if args.force else find_existing_upload(reg, episode_id, video_sha, p)
            if existing:
                matched_ep, info = existing
                rec_id = info.get("id") or "n/a"
                print(
                    f"[{p.upper()}] SKIP (ALREADY UPLOADED: ep={matched_ep}, state={info.get('state')}, id={rec_id})"
                )
                continue
            req_keys = key_checks.get(p, [])
            status = []
            for k in req_keys:
                val = get_env(env_map, k)
                if k == "YT_CLIENT_SECRETS":
                    present = bool(val) and Path(val).exists()
                else:
                    present = bool(val)
                status.append(f"{k}={'OK' if present else 'MISSING'}")
            cfg_key = {"yt": "youtube", "fb": "facebook", "ig": "instagram", "tt": "tiktok"}[p]
            section = manifest.get(cfg_key, {})
            preview = section.get("title") or section.get("caption", "").splitlines()[0]
            print(f"[{p.upper()}] {', '.join(status)} | preview: {preview[:70]}")
        print("\nDry run complete (no uploads performed).")
        return

    runners = {
        "yt": lambda m, vp, em: upload_youtube(m, vp, em),
        "fb": lambda m, vp, em: upload_facebook(m, vp, em),
        "ig": lambda m, vp, em: upload_instagram(m, vp, em),
        "tt": lambda m, vp, em: upload_tiktok(m, vp, em, args.env),
    }
    results: Dict[str, dict] = {}
    for p in platforms:
        if p not in runners:
            print(f"[{p.upper()}] SKIP unknown platform")
            continue
        existing = None if args.force else find_existing_upload(reg, episode_id, video_sha, p)
        if existing:
            matched_ep, info = existing
            rec_id = info.get("id") or "n/a"
            print(
                f"\n[{p.upper()}] SKIP duplicate (already uploaded: ep={matched_ep}, state={info.get('state')}, id={rec_id})",
                flush=True,
            )
            results[p] = {"ok": True, "skipped_duplicate": True, "existing": info}
            continue
        print(f"\n[{p.upper()}] Uploading...", flush=True)
        try:
            res = runners[p](manifest, video_path, env_map)
            results[p] = {"ok": True, **res}
            record_upload(reg, episode_id, video_path, video_sha, p, res)
            print(f"[{p.upper()}] OK -> {json.dumps(res, ensure_ascii=False)}")
        except Exception as exc:
            results[p] = {"ok": False, "error": str(exc)}
            print(f"[{p.upper()}] FAILED -> {exc}", file=sys.stderr)

    print("\n=== SUMMARY ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

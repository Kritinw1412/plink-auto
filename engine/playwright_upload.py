"""Playwright persistent-Chrome uploader (Draft/Review mode) for YouTube Studio, TikTok & Meta Business Suite.

Usage:
  1) First-time sign-in (saves session locally in e:\\Anti-short\\browser_profile):
     python engine/playwright_upload.py --login

  2) Upload an episode as Draft & pause for review before publishing:
     python engine/playwright_upload.py upload_pack/ep01.json --platforms yt,tt,meta

Notes:
  - Uses standard visible Chrome (`headless=False`), zero anti-bot spoofing.
  - If a login or verification prompt appears, complete it manually in the Chrome window and press Enter.
  - Always stops at Draft / Review so you can double-check and click Publish / Schedule yourself.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

from playwright.sync_api import BrowserContext, Page, sync_playwright

ROOT_DIR = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT_DIR / "browser_profile"

URLS = {
    "yt": "https://studio.youtube.com/",
    "tt": "https://www.tiktok.com/tiktokstudio/upload",
    "meta": "https://business.facebook.com/latest/reels_composer",
}


def launch_context(pw, profile_dir: Path) -> BrowserContext:
    profile_dir.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "user_data_dir": str(profile_dir),
        "headless": False,
        "viewport": {"width": 1366, "height": 860},
    }
    try:
        return pw.chromium.launch_persistent_context(channel="chrome", **kwargs)
    except Exception:
        print("[INFO] Chrome channel unavailable; falling back to Playwright Chromium.", flush=True)
        return pw.chromium.launch_persistent_context(**kwargs)


def wait_until_logged_in(page: Page, label: str, timeout_s: int = 300) -> bool:
    """Auto-poll every 2s until the user finishes signing in (no terminal input needed)."""
    if not needs_login(page.url):
        return True
    print(f"[{label}] Waiting for manual sign-in in Chrome window (up to {timeout_s}s)...", flush=True)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        page.wait_for_timeout(2000)
        if not needs_login(page.url):
            print(f"[{label}] Sign-in detected! Continuing automatically...", flush=True)
            page.wait_for_timeout(2500)
            return True
    print(f"[{label}] Timed out waiting for sign-in.", flush=True)
    return False


def wait_until_closed(ctx: BrowserContext) -> None:
    print("\n=== ALL TABS READY === Review/Publish/Save Draft in Chrome. Close Chrome when done.", flush=True)
    try:
        while True:
            open_pages = [p for p in ctx.pages if not p.is_closed()]
            if not open_pages:
                break
            time.sleep(1.0)
    except Exception:
        pass


def needs_login(url: str) -> bool:
    u = url.lower()
    return any(tok in u for tok in ("accounts.google.com", "/login", "checkpoint", "signin"))


def fill_youtube(page: Page, manifest: dict, video_path: Path) -> None:
    print("[YT] Opening YouTube Studio...", flush=True)
    page.goto(URLS["yt"], wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(3000)
    if needs_login(page.url):
        if not wait_until_logged_in(page, "YT"):
            return
        page.goto(URLS["yt"], wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(3000)

    # Open Create -> Upload videos
    try:
        create_btn = page.locator("ytcp-button#create-icon, button[aria-label*='Create'], button[aria-label*='สร้าง']").first
        create_btn.click(timeout=8000)
        page.wait_for_timeout(800)
        upload_item = page.locator("tp-yt-paper-item#text-item-0, tp-yt-paper-item:has-text('Upload'), tp-yt-paper-item:has-text('อัปโหลด')").first
        upload_item.click(timeout=8000)
        page.wait_for_timeout(1200)
    except Exception:
        # Try direct upload URL fallback
        print("[YT] Could not auto-click Create menu — waiting for file input directly.", flush=True)

    file_input = page.locator("input[type='file']").first
    file_input.set_input_files(str(video_path), timeout=20000)
    print(f"[YT] Attached {video_path.name}", flush=True)
    page.wait_for_timeout(4500)

    yt_cfg = manifest.get("youtube", {})
    title = yt_cfg.get("title", "")[:100]
    desc = yt_cfg.get("description", "")

    # Title & Description textboxes
    boxes = page.locator("#textbox[contenteditable='true']")
    if boxes.count() >= 1:
        boxes.nth(0).click()
        page.keyboard.press("Control+A")
        page.keyboard.press("Backspace")
        boxes.nth(0).fill(title)
        print(f"[YT] Title filled: {title}", flush=True)
    if boxes.count() >= 2:
        boxes.nth(1).click()
        page.keyboard.press("Control+A")
        page.keyboard.press("Backspace")
        boxes.nth(1).fill(desc)
        print("[YT] Description filled.", flush=True)

    # Audience: Not made for kids
    try:
        nmk = page.locator("tp-yt-paper-radio-button[name='VIDEO_MADE_FOR_KIDS_NOT_MFK']").first
        nmk.scroll_into_view_if_needed()
        nmk.click(timeout=5000)
        print("[YT] Selected: Not made for kids.", flush=True)
    except Exception:
        print("[YT] WARN: Could not auto-select 'Not made for kids' — please check manually.", flush=True)

    # Advance Next -> Next -> Next to Visibility (STOP before Publish!)
    for step in range(3):
        try:
            nxt = page.locator("#next-button, button:has-text('Next'), button:has-text('ถัดไป')").first
            nxt.click(timeout=5000)
            page.wait_for_timeout(1200)
        except Exception:
            break

    print("[YT] Ready at Visibility/Draft step. (Did NOT click Publish.)", flush=True)


def fill_tiktok(page: Page, manifest: dict, video_path: Path) -> None:
    print("[TT] Opening TikTok Studio Upload...", flush=True)
    page.goto(URLS["tt"], wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(4000)
    if needs_login(page.url):
        if not wait_until_logged_in(page, "TT"):
            return
        page.goto(URLS["tt"], wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(4000)

    try:
        file_input = page.locator("input[type='file'][accept*='video'], input[type='file']").first
        file_input.set_input_files(str(video_path), timeout=25000)
        print(f"[TT] Attached {video_path.name}", flush=True)
    except Exception as exc:
        print(f"[TT] WARN: Could not attach file automatically ({exc}). Please drag {video_path} manually.", flush=True)
        return

    page.wait_for_timeout(6000)
    caption = manifest.get("tiktok", {}).get("caption", "")
    if caption:
        try:
            ed = page.locator("div[contenteditable='true']").first
            ed.click(timeout=8000)
            page.keyboard.press("Control+A")
            page.keyboard.press("Backspace")
            page.keyboard.insert_text(caption)
            print("[TT] Caption filled.", flush=True)
        except Exception:
            print("[TT] WARN: Could not auto-fill caption — paste manually from upload_pack.", flush=True)

    print("[TT] Ready for review. (Did NOT click Post — check audio is Original and click Draft/Post.)", flush=True)


def fill_meta(page: Page, manifest: dict, video_path: Path) -> None:
    print("[META] Opening Meta Business Suite Reels Composer...", flush=True)
    page.goto(URLS["meta"], wait_until="domcontentloaded", timeout=60000)
    page.wait_for_timeout(4000)
    if needs_login(page.url):
        if not wait_until_logged_in(page, "META"):
            return
        page.goto(URLS["meta"], wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(4000)

    try:
        # Try direct file input first
        inputs = page.locator("input[type='file']")
        if inputs.count() > 0:
            inputs.first.set_input_files(str(video_path), timeout=20000)
            print(f"[META] Attached {video_path.name}", flush=True)
        else:
            add_btn = page.locator("button:has-text('Add video'), button:has-text('เพิ่มวิดีโอ'), div[role='button']:has-text('Add video'), div[role='button']:has-text('เพิ่มวิดีโอ')").first
            with page.expect_file_chooser(timeout=10000) as fc_info:
                add_btn.click()
            fc_info.value.set_files(str(video_path))
            print(f"[META] Attached {video_path.name} via chooser.", flush=True)
    except Exception as exc:
        print(f"[META] WARN: Could not attach file automatically ({exc}). Please click Add video and choose {video_path}.", flush=True)

    page.wait_for_timeout(5000)
    caption = manifest.get("facebook", {}).get("caption") or manifest.get("instagram", {}).get("caption", "")
    if caption:
        try:
            box = page.locator("div[contenteditable='true'], textarea").first
            box.click(timeout=8000)
            page.keyboard.insert_text(caption)
            print("[META] Caption filled.", flush=True)
        except Exception:
            print("[META] WARN: Could not auto-fill caption — paste manually from upload_pack.", flush=True)

    print("[META] Ready for review. (Did NOT click Publish — select FB Page + IG account and click Publish/Schedule.)", flush=True)


def run_login(profile_dir: Path) -> None:
    with sync_playwright() as pw:
        ctx = launch_context(pw, profile_dir)
        pages = ctx.pages
        p_yt = pages[0] if pages else ctx.new_page()
        p_yt.goto(URLS["yt"], wait_until="domcontentloaded", timeout=60000)
        p_tt = ctx.new_page()
        p_tt.goto(URLS["tt"], wait_until="domcontentloaded", timeout=60000)
        p_meta = ctx.new_page()
        p_meta.goto(URLS["meta"], wait_until="domcontentloaded", timeout=60000)
        print(f"Sign in to YouTube / TikTok / Meta in Chrome (session saves to {profile_dir}). Close Chrome when done.", flush=True)
        wait_until_closed(ctx)
        ctx.close()
    print("Login session saved.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Playwright persistent-Chrome Draft uploader (YT, TT, Meta FB+IG)")
    parser.add_argument("manifest", nargs="?", type=Path, help="Path to episode JSON manifest (e.g. upload_pack/ep01.json)")
    parser.add_argument("--login", action="store_true", help="Open Chrome to sign in once and save persistent profile")
    parser.add_argument("--platforms", default="yt,tt,meta", help="Comma-separated: yt,tt,meta")
    parser.add_argument("--profile", type=Path, default=PROFILE_DIR, help="Persistent Chrome profile directory")
    args = parser.parse_args()

    if args.login:
        run_login(args.profile)
        return

    if not args.manifest:
        parser.error("Provide a manifest JSON path or use --login")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    video_path = Path(manifest["video"])
    if not video_path.exists():
        print(f"ERROR: Video file not found: {video_path}", file=sys.stderr)
        sys.exit(1)

    platforms: List[str] = [p.strip().lower() for p in args.platforms.split(",") if p.strip()]
    print(f"=== PLAYWRIGHT DRAFT UPLOAD: {video_path.name} -> {', '.join(platforms)} ===", flush=True)

    with sync_playwright() as pw:
        ctx = launch_context(pw, args.profile)
        for i, plat in enumerate(platforms):
            page = ctx.pages[0] if (i == 0 and ctx.pages) else ctx.new_page()
            try:
                if plat == "yt":
                    fill_youtube(page, manifest, video_path)
                elif plat == "tt":
                    fill_tiktok(page, manifest, video_path)
                elif plat == "meta":
                    fill_meta(page, manifest, video_path)
                else:
                    print(f"[SKIP] Unknown platform: {plat}")
            except Exception as exc:
                print(f"[{plat.upper()}] ERROR: {exc}", file=sys.stderr)

        wait_until_closed(ctx)
        ctx.close()


if __name__ == "__main__":
    main()
